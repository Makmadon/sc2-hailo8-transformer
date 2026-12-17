"""
Arquitectura SC2HailoV2Actor & SC2HailoV2Critic (100% NCHW 4D Estática para Hailo-8).
Mejoras clave frente a V1:
  - Entrada Dual sin contaminación de canales: map_tensor [B, 16, 32, 32] + global_vec [B, 64, 1, 1].
  - Sin chunk_pool por franjas verticales: K=1 en lazo cerrado con 2 cabezales simultáneos (Macro + Micro).
  - Fusión global 16x16 (`nearest` + Concat + Conv 1x1) + bloques `HailoConvNeXtBlock2D` usando
    solo operadores nativos Hailo-8 (Conv2d 1x1/3x3, BatchNorm2d, ReLU, Nearest Upsample, AvgPool, ConvTranspose2d, Add)
    compilables en 1 solo contexto INT8 (`245,439` parámetros).
  - Decoder espacial ConvTranspose2d 16x16 -> 32x32 con skip-connection para emitir heatmaps
    espaciales condicionados por acción [B, 23, 32, 32] (14 canales Macro + 9 canales Micro).
"""

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    BOTTLENECK_H,
    BOTTLENECK_W,
    GLOBAL_DIM,
    GLOBAL_TOKENS,
    GRID_H,
    GRID_W,
    MACRO_TO_SPATIAL_IDX,
    MAP_CHANNELS,
    MICRO_TO_SPATIAL_IDX,
    NUM_MACRO,
    NUM_MICRO,
    NUM_SPATIAL_CHANNELS,
)


class HailoConvNeXtBlock2D(nn.Module):
    """Bloque residual ligero (Depthwise 3x3 + Pointwise 1x1) 100% fusionable en Hailo-8."""

    def __init__(self, channels: int, mlp_ratio: int = 2, dropout: float = 0.05):
        super().__init__()
        hidden = channels * mlp_ratio
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SC2HailoV2Actor(nn.Module):
    """
    Actor Dual-Branch 100% 4D estático para Hailo-8 (1 solo contexto INT8):
      Inputs:
        - map_tensor: [B, 16, 32, 32]
        - global_vec: [B, 64, 1, 1]
      Outputs:
        - macro_logits:   [B, 28, 1, 1]
        - micro_logits:   [B, 12, 1, 1]
        - spatial_logits: [B, 23, 32, 32] (14 canales macro + 9 canales micro condicionados por acción)
    """

    def __init__(
        self,
        map_channels: int = MAP_CHANNELS,
        global_dim: int = GLOBAL_DIM,
        stem_channels: int = 48,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 3,
        mlp_ratio: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        del n_heads  # Conservado por compatibilidad de firma con scripts previos
        self.d_model = d_model

        # Encoder espacial 32x32 -> 16x16
        self.stem_32 = nn.Sequential(
            nn.Conv2d(map_channels, stem_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
            HailoConvNeXtBlock2D(stem_channels, mlp_ratio=2, dropout=dropout),
        )
        self.down_16 = nn.Sequential(
            nn.Conv2d(stem_channels, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, d_model, BOTTLENECK_H, BOTTLENECK_W) * 0.02)

        # Encoder global [B, 64, 1, 1] -> [B, d_model, 1, 1]
        global_hidden = max(96, d_model)
        self.global_enc = nn.Sequential(
            nn.Conv2d(global_dim, global_hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(global_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(global_hidden, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )

        # Fusión Espacial + Global en cuello de botella 16x16
        self.fuse_16 = nn.Sequential(
            nn.Conv2d(d_model * 2, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )

        # Bloques residuales 4D Hailo-nativos (1 contexto INT8)
        self.blocks = nn.ModuleList([
            HailoConvNeXtBlock2D(d_model, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.final_norm_s = nn.BatchNorm2d(d_model)

        # Cabezales discretos Macro y Micro [B, 2*d_model, 1, 1] -> logits
        head_in = d_model * 2
        macro_hidden = max(96, d_model)
        micro_hidden = max(64, d_model)
        self.macro_head = nn.Sequential(
            nn.Conv2d(head_in, macro_hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(macro_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(macro_hidden, NUM_MACRO, kernel_size=1, bias=True),
        )
        self.micro_head = nn.Sequential(
            nn.Conv2d(head_in, micro_hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(micro_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(micro_hidden, NUM_MICRO, kernel_size=1, bias=True),
        )

        # Decoder espacial U-Net 16x16 -> 32x32 con skip connection
        self.up_32 = nn.Sequential(
            nn.ConvTranspose2d(d_model, stem_channels, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )
        self.spatial_head = nn.Sequential(
            nn.Conv2d(stem_channels * 2, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            HailoConvNeXtBlock2D(64, mlp_ratio=2, dropout=dropout),
            nn.Conv2d(64, NUM_SPATIAL_CHANNELS, kernel_size=1, bias=True),
        )

    def forward(
        self,
        map_tensor: torch.Tensor,
        global_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        skip_32 = self.stem_32(map_tensor)                     # [B, 48, 32, 32]
        x = self.down_16(skip_32) + self.pos_embed             # [B, 64, 16, 16]

        g_emb = self.global_enc(global_vec)                    # [B, 64, 1, 1]
        g_16 = F.interpolate(g_emb, size=(BOTTLENECK_H, BOTTLENECK_W), mode="nearest")
        x = self.fuse_16(torch.cat([x, g_16], dim=1))          # [B, 64, 16, 16]

        for blk in self.blocks:
            x = blk(x)

        x = self.final_norm_s(x)

        x_avg = F.avg_pool2d(x, kernel_size=(BOTTLENECK_H, BOTTLENECK_W))  # [B, 64, 1, 1]
        joint = torch.cat([x_avg, g_emb], dim=1)                           # [B, 128, 1, 1]

        macro_logits = self.macro_head(joint)                              # [B, 28, 1, 1]
        micro_logits = self.micro_head(joint)                              # [B, 12, 1, 1]

        up = self.up_32(x)                                                 # [B, 48, 32, 32]
        spatial_logits = self.spatial_head(torch.cat([up, skip_32], dim=1))  # [B, 23, 32, 32]
        return macro_logits, micro_logits, spatial_logits


class _CriticConvNeXtBlock2D(nn.Module):
    """Bloque residual con GroupNorm para el Crítico PPO (invariante al batch en RL)."""

    def __init__(self, channels: int, mlp_ratio: int = 2, dropout: float = 0.12, num_groups: int = 8):
        super().__init__()
        hidden = channels * mlp_ratio
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(num_groups, channels),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SC2HailoV2Critic(nn.Module):
    """
    Red Crítica de Valor V_phi(s) para PPO/GAE (solo entrenamiento en CPU/GPU, nunca se exporta al Hailo-8).
    Usa GroupNorm + Dropout para evitar inestabilidad de BatchNorm2d y sobreajuste en RL.
    """

    def __init__(
        self,
        map_channels: int = MAP_CHANNELS,
        global_dim: int = GLOBAL_DIM,
        hidden_dim: int = 96,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.map_enc = nn.Sequential(
            nn.Conv2d(map_channels, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True),
            _CriticConvNeXtBlock2D(hidden_dim, mlp_ratio=2, dropout=dropout, num_groups=8),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(8, hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.vec_enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(global_dim, 96),
            nn.LayerNorm(96),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4 + 96, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, map_tensor: torch.Tensor, global_vec: torch.Tensor) -> torch.Tensor:
        m_feat = self.map_enc(map_tensor).flatten(1)
        v_feat = self.vec_enc(global_vec)
        return self.head(torch.cat([m_feat, v_feat], dim=1)).squeeze(-1)


# ============================================================================
# Utilidades probabilísticas con Action Masking para BC y PPO
# ============================================================================

def compute_spatial_build_mask_np(map_obs: np.ndarray) -> np.ndarray:
    """
    Máscara espacial [1024] para construcción terrestre sin snap (Ch14 > 0 y Ch15 >= 0.5).
    Si todas las celdas quedaran en False, hace fallback a all-True.
    """
    m = map_obs[0] if map_obs.ndim == 4 else map_obs
    valid = ((m[14] > 0.0) & (m[15] >= 0.5)).reshape(-1)
    if not np.any(valid):
        return np.ones_like(valid, dtype=bool)
    return valid


def compute_spatial_build_mask_torch(
    map_obs: torch.Tensor,
    macro_id: torch.Tensor,
    build_masked_ids: torch.Tensor,
    selected_xy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Máscara espacial [B, 1024] idéntica a compute_spatial_build_mask_np, aplicada solo a
    acciones en `build_masked_ids`; el resto de acciones mantiene all-True.
    """
    bsz = map_obs.shape[0]
    cells = map_obs.shape[2] * map_obs.shape[3]
    valid = ((map_obs[:, 14] > 0.0) & (map_obs[:, 15] >= 0.5)).reshape(bsz, cells)
    empty = ~valid.any(dim=-1, keepdim=True)
    valid = valid | empty
    if selected_xy is not None:
        valid = valid.clone()
        valid.scatter_(1, selected_xy.unsqueeze(-1), True)
    needs_mask = torch.isin(macro_id, build_masked_ids).unsqueeze(-1)
    all_true = torch.ones((bsz, cells), dtype=torch.bool, device=map_obs.device)
    return torch.where(needs_mask, valid, all_true)


def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Enmascara acciones inválidas fijando sus logits a -1e9 antes del softmax."""
    return logits.masked_fill(~mask.bool(), -1e9)


def masked_categorical_stats(
    logits: torch.Tensor,
    actions: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula (log_prob, entropy) bajo una distribución categórica con máscara opcional."""
    if mask is not None:
        logits = apply_action_mask(logits, mask)
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    act_log_prob = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    # Evitar 0 * (-inf) = NaN cuando logits enmascarados tienen prob ~ 0
    entropy = -(probs * log_probs.clamp(min=-30.0)).sum(dim=-1)
    return act_log_prob, entropy


def masked_kl_divergence(
    logits_theta: torch.Tensor,
    logits_ref: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """KL(pi_ref || pi_theta) restringida a las acciones válidas (con ponderación opcional por muestra)."""
    if mask is not None:
        logits_theta = apply_action_mask(logits_theta, mask)
        logits_ref = apply_action_mask(logits_ref, mask)
    log_p_theta = F.log_softmax(logits_theta, dim=-1)
    p_ref = F.softmax(logits_ref, dim=-1)
    log_p_ref = F.log_softmax(logits_ref, dim=-1)
    kl_elem = p_ref * (log_p_ref.clamp(min=-30.0) - log_p_theta.clamp(min=-30.0))
    kl_per_sample = kl_elem.sum(dim=-1)
    if sample_weights is not None:
        w = sample_weights.float()
        return (kl_per_sample * w).sum() / w.sum().clamp(min=1.0)
    return kl_per_sample.mean()


def build_spatial_channel_luts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tablas de mapeo action_id -> canal espacial (0..22) en el dispositivo dado."""
    return (
        torch.tensor(MACRO_TO_SPATIAL_IDX, device=device, dtype=torch.long),
        torch.tensor(MICRO_TO_SPATIAL_IDX, device=device, dtype=torch.long),
    )


def select_spatial_channels(
    spatial_logits: torch.Tensor,
    macro_id: torch.Tensor,
    micro_id: torch.Tensor,
    macro_ch_lut: torch.Tensor,
    micro_ch_lut: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extrae el mapa espacial [B, 1024] del canal condicionado por (macro_id, micro_id)."""
    bsz = spatial_logits.shape[0]
    batch_idx = torch.arange(bsz, device=spatial_logits.device)
    m_ch = macro_ch_lut[macro_id]
    mi_ch = micro_ch_lut[micro_id]
    sm_flat = spatial_logits[batch_idx, m_ch].reshape(bsz, -1)
    smi_flat = spatial_logits[batch_idx, mi_ch].reshape(bsz, -1)
    return sm_flat, smi_flat


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_v2_to_onnx(
    model: SC2HailoV2Actor,
    onnx_path: str = "models/sc2_v2_actor.onnx",
    opset_version: int = 16,
) -> str:
    """
    Exporta SC2HailoV2Actor a ONNX 100% estático (Batch=1, archivo único sin .data externo)
    para Hailo Dataflow Compiler v3.34.0.
    """
    import onnx

    model_cpu = model.eval().to("cpu")
    dummy_map = torch.randn(1, MAP_CHANNELS, GRID_H, GRID_W, dtype=torch.float32)
    dummy_vec = torch.randn(1, GLOBAL_DIM, 1, 1, dtype=torch.float32)

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["map_tensor", "global_vec"],
        output_names=["macro_logits", "micro_logits", "spatial_logits"],
    )
    try:
        torch.onnx.export(model_cpu, (dummy_map, dummy_vec), onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, (dummy_map, dummy_vec), onnx_path, **export_kwargs)

    onnx_model = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(onnx_model, onnx_path, save_as_external_data=False)
    data_file = onnx_path + ".data"
    if os.path.exists(data_file):
        os.remove(data_file)

    onnx.checker.check_model(onnx.load(onnx_path))
    size_kb = os.path.getsize(onnx_path) / 1024.0
    print(f"[ONNX V2] Exportado y verificado (estático, 1 archivo, {size_kb:.1f} KB): {onnx_path}")
    return onnx_path
