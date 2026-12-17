"""
Entrenamiento Supervisado V2 (Behavior Cloning con Action Masking y Heatmap Espacial 32x32).
Optimizado para correr tanto en CPU multi-hilo (ej. Intel i5-11400 en WSL/Windows) como en GPU.
"""

import argparse
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import (
    GRID_H,
    GRID_W,
    NUM_MACRO,
    NUM_MICRO,
    SPATIAL_MACRO_IDS,
    SPATIAL_MICRO_IDS,
    V2Config,
    compute_file_sha1,
    load_policy_version_meta,
    save_policy_version_meta,
)
from .model import (
    SC2HailoV2Actor,
    apply_action_mask,
    build_spatial_channel_luts,
    count_parameters,
    export_v2_to_onnx,
    select_spatial_channels,
)
from .replay_dataset import load_bc_splits


def select_device(device_arg: str, cpu_threads: int) -> torch.device:
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _spatial_gaussian_ce(
    logits_flat: torch.Tensor,
    target_xy: torch.Tensor,
    sigma: float = 0.85,
) -> torch.Tensor:
    """Cross-entropy espacial con objetivo Gaussiano 2D suave sobre el grid 32x32."""
    if sigma <= 0.0:
        return F.cross_entropy(logits_flat, target_xy, reduction="none")
    device = logits_flat.device
    gy = torch.arange(GRID_H, device=device, dtype=torch.float32).view(1, GRID_H, 1)
    gx = torch.arange(GRID_W, device=device, dtype=torch.float32).view(1, 1, GRID_W)
    ty = (target_xy // GRID_W).float().view(-1, 1, 1)
    tx = (target_xy % GRID_W).float().view(-1, 1, 1)
    dist2 = (gx - tx) ** 2 + (gy - ty) ** 2
    target_dist = torch.exp(-dist2 / (2.0 * (sigma ** 2))).reshape(-1, GRID_H * GRID_W)
    target_dist = target_dist / target_dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_probs = F.log_softmax(logits_flat, dim=-1)
    return -(target_dist * log_probs).sum(dim=-1)


def compute_bc_loss(
    model: SC2HailoV2Actor,
    batch,
    device: torch.device,
    spatial_macro_ids: torch.Tensor,
    spatial_micro_ids: torch.Tensor,
    macro_ch_lut: Optional[torch.Tensor] = None,
    micro_ch_lut: Optional[torch.Tensor] = None,
    macro_class_weights: Optional[torch.Tensor] = None,
    micro_class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
    spatial_sigma: float = 0.85,
):
    map_obs, vec_obs, m_mask, mi_mask, t_macro, t_micro, t_mxy, t_mixy = [x.to(device) for x in batch]

    macro_logits, micro_logits, spatial_logits = model(map_obs, vec_obs)
    macro_logits = macro_logits.squeeze(-1).squeeze(-1)   # [B, 28]
    micro_logits = micro_logits.squeeze(-1).squeeze(-1)   # [B, 12]

    # Enmascarar acciones inválidas antes de la pérdida supervisada
    masked_macro = apply_action_mask(macro_logits, m_mask)
    masked_micro = apply_action_mask(micro_logits, mi_mask)

    loss_macro = F.cross_entropy(
        masked_macro, t_macro, weight=macro_class_weights, label_smoothing=label_smoothing
    )
    loss_micro = F.cross_entropy(
        masked_micro, t_micro, weight=micro_class_weights, label_smoothing=label_smoothing
    )

    # C9: Heatmap espacial condicionado por acción [B, 23, 32, 32] -> canal específico de (t_macro, t_micro)
    if macro_ch_lut is None or micro_ch_lut is None:
        macro_ch_lut, micro_ch_lut = build_spatial_channel_luts(device)
    s_macro_flat, s_micro_flat = select_spatial_channels(
        spatial_logits, t_macro, t_micro, macro_ch_lut, micro_ch_lut
    )

    is_sm = torch.isin(t_macro, spatial_macro_ids).float()
    is_smi = torch.isin(t_micro, spatial_micro_ids).float()

    ce_sm = (_spatial_gaussian_ce(s_macro_flat, t_mxy, sigma=spatial_sigma) * is_sm).sum() / is_sm.sum().clamp(min=1.0)
    ce_smi = (_spatial_gaussian_ce(s_micro_flat, t_mixy, sigma=spatial_sigma) * is_smi).sum() / is_smi.sum().clamp(min=1.0)

    total_loss = loss_macro + loss_micro + 0.5 * (ce_sm + ce_smi)

    with torch.no_grad():
        pred_macro = masked_macro.argmax(dim=-1)
        pred_micro = masked_micro.argmax(dim=-1)
        acc_macro = (pred_macro == t_macro).float().mean().item()
        acc_micro = (pred_micro == t_micro).float().mean().item()
        mac_active = t_macro != 0
        mic_active = t_micro != 0
        active_stats = {
            "macro_active_correct": int(((pred_macro == t_macro) & mac_active).sum().item()),
            "macro_active_total": int(mac_active.sum().item()),
            "micro_active_correct": int(((pred_micro == t_micro) & mic_active).sum().item()),
            "micro_active_total": int(mic_active.sum().item()),
        }
    return total_loss, acc_macro, acc_micro, active_stats


def _format_active_pct(correct: int, total: int) -> str:
    if total <= 0:
        return "N/A"
    return f"{100.0 * correct / total:.1f}%"


def train_bc(
    dataset_path: str,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 5e-4,
    device_arg: str = "auto",
    cpu_threads: int = 0,
    num_workers: int = 2,
    export_onnx: bool = True,
    cfg: Optional[V2Config] = None,
    macro_noop_weight: float = 1.0,
    micro_noop_weight: float = 1.0,
    label_smoothing: float = 0.0,
    spatial_sigma: float = 0.85,
    patience: int = 8,
):
    cfg = cfg or V2Config()
    device = select_device(device_arg, cpu_threads)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"No existe el dataset BC en '{dataset_path}'. "
            "Genera uno con 'python -m src.pc_sc2_client --collect-teacher' o 'python -m src.replay_dataset --extract-replays ...'"
        )

    train_ds, val_ds = load_bc_splits(dataset_path, val_ratio=0.15)
    sampler = train_ds.build_sampler()

    eff_workers = 0 if (os.name == "nt" and device.type == "cpu") else num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        sampler=sampler,
        drop_last=len(train_ds) > batch_size,
        num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = SC2HailoV2Actor(
        stem_channels=cfg.stem_channels,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        mlp_ratio=cfg.mlp_ratio,
        dropout=cfg.dropout,
    ).to(device)

    print(
        f"[BC V2] Device={device} | Params={count_parameters(model):,} | "
        f"Train={len(train_ds)} | Val={len(val_ds)} | Threads={torch.get_num_threads()} | "
        f"NO_OP_w=({macro_noop_weight:.2f},{micro_noop_weight:.2f})"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=max(float(cfg.weight_decay), 1e-3)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    sp_macro_t = torch.tensor(sorted(SPATIAL_MACRO_IDS), device=device, dtype=torch.long)
    sp_micro_t = torch.tensor(sorted(SPATIAL_MICRO_IDS), device=device, dtype=torch.long)
    macro_ch_lut, micro_ch_lut = build_spatial_channel_luts(device)
    macro_class_w = torch.ones(NUM_MACRO, dtype=torch.float32, device=device)
    macro_class_w[0] = float(macro_noop_weight)
    micro_class_w = torch.ones(NUM_MICRO, dtype=torch.float32, device=device)
    micro_class_w[0] = float(micro_noop_weight)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    os.makedirs(os.path.dirname(os.path.abspath(cfg.actor_weights)), exist_ok=True)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = tr_am = tr_ami = tr_steps = 0
        tr_mac_ok = tr_mac_tot = tr_mic_ok = tr_mic_tot = 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss, am, ami, act_stats = compute_bc_loss(
                model,
                batch,
                device,
                sp_macro_t,
                sp_micro_t,
                macro_ch_lut,
                micro_ch_lut,
                macro_class_weights=macro_class_w,
                micro_class_weights=micro_class_w,
                label_smoothing=label_smoothing,
                spatial_sigma=spatial_sigma,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.item())
            tr_am += am
            tr_ami += ami
            tr_mac_ok += act_stats["macro_active_correct"]
            tr_mac_tot += act_stats["macro_active_total"]
            tr_mic_ok += act_stats["micro_active_correct"]
            tr_mic_tot += act_stats["micro_active_total"]
            tr_steps += 1
        scheduler.step()

        model.eval()
        vl_loss = vl_am = vl_ami = vl_steps = 0
        vl_mac_ok = vl_mac_tot = vl_mic_ok = vl_mic_tot = 0
        with torch.no_grad():
            for batch in val_loader:
                loss, am, ami, act_stats = compute_bc_loss(
                    model,
                    batch,
                    device,
                    sp_macro_t,
                    sp_micro_t,
                    macro_ch_lut,
                    micro_ch_lut,
                    macro_class_weights=macro_class_w,
                    micro_class_weights=micro_class_w,
                    label_smoothing=label_smoothing,
                    spatial_sigma=spatial_sigma,
                )
                vl_loss += float(loss.item())
                vl_am += am
                vl_ami += ami
                vl_mac_ok += act_stats["macro_active_correct"]
                vl_mac_tot += act_stats["macro_active_total"]
                vl_mic_ok += act_stats["micro_active_correct"]
                vl_mic_tot += act_stats["micro_active_total"]
                vl_steps += 1

        tr_loss /= max(1, tr_steps)
        vl_loss /= max(1, vl_steps)
        dt = time.perf_counter() - t0
        print(
            f"Época [{ep:02d}/{epochs:02d}] ({dt:.1f}s) | "
            f"Train: {tr_loss:.4f} (Mac {100*tr_am/max(1,tr_steps):.1f}% [Act {_format_active_pct(tr_mac_ok, tr_mac_tot)}], "
            f"Mic {100*tr_ami/max(1,tr_steps):.1f}% [Act {_format_active_pct(tr_mic_ok, tr_mic_tot)}]) | "
            f"Val: {vl_loss:.4f} (Mac {100*vl_am/max(1,vl_steps):.1f}% [Act {_format_active_pct(vl_mac_ok, vl_mac_tot)}], "
            f"Mic {100*vl_ami/max(1,vl_steps):.1f}% [Act {_format_active_pct(vl_mic_ok, vl_mic_tot)}])"
        )

        if vl_loss <= best_val_loss:
            best_val_loss = vl_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), cfg.actor_weights)
            torch.save(model.state_dict(), cfg.bc_anchor_weights)
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                print(
                    f"[BC V2] Early stopping en época {ep:02d} "
                    f"(sin mejora en Val Loss durante {patience} épocas; mejor={best_val_loss:.4f})."
                )
                break

    print(f"[BC V2] Mejores pesos guardados en: {cfg.actor_weights} y ancla KL en: {cfg.bc_anchor_weights}")

    # Guardar muestras estratificadas a lo largo de validación para cuantización INT8 en Hailo DFC
    n_cal = min(max(cfg.calib_samples, 256), len(val_ds))
    cal_idx = np.linspace(0, len(val_ds) - 1, num=n_cal, dtype=int)
    np.savez_compressed(
        cfg.calib_path,
        map_tensor=val_ds.map_obs[cal_idx].astype(np.float32),
        global_vec=val_ds.vec_obs[cal_idx].astype(np.float32),
    )
    print(f"[BC V2] Calibración INT8 estratificada guardada ({n_cal} muestras): {cfg.calib_path}")

    if export_onnx:
        model.load_state_dict(torch.load(cfg.actor_weights, map_location="cpu", weights_only=True))
        export_v2_to_onnx(model, onnx_path=cfg.onnx_path, opset_version=cfg.onnx_opset)

    meta = load_policy_version_meta(cfg.policy_version_path)
    _, meta["actor_sha1"] = compute_file_sha1(cfg.actor_weights)
    _, meta["onnx_sha1"] = compute_file_sha1(cfg.onnx_path)
    meta.setdefault("policy_iter", 0)
    save_policy_version_meta(cfg.policy_version_path, meta)


if __name__ == "__main__":
    cfg = V2Config()
    parser = argparse.ArgumentParser(description="Preentrenamiento Supervisado (BC) SC2-Hailo8 V2")
    parser.add_argument("--dataset", type=str, default=cfg.bc_dataset_path)
    parser.add_argument("--epochs", type=int, default=cfg.bc_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.bc_lr)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=0, help="Hilos CPU PyTorch (0 = automático)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--macro-noop-weight", type=float, default=1.0)
    parser.add_argument("--micro-noop-weight", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--spatial-sigma", type=float, default=0.85)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    train_bc(
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_arg=args.device,
        cpu_threads=args.threads,
        num_workers=args.workers,
        export_onnx=not args.no_export,
        cfg=cfg,
        macro_noop_weight=args.macro_noop_weight,
        micro_noop_weight=args.micro_noop_weight,
        label_smoothing=args.label_smoothing,
        spatial_sigma=args.spatial_sigma,
        patience=args.patience,
    )
