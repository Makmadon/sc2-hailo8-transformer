"""
Configuración central de SC2-Hailo8-Transformer V2 (Terran-First, Dual-Branch 32x32 + Global Vector).
Diseñado para inferencia INT8 single-context en Hailo-8 (RPi 5) y entrenamiento CPU/GPU en WSL/Colab.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

# Dimensiones estáticas NCHW para Hailo-8
GRID_H: int = 32
GRID_W: int = 32
BOTTLENECK_H: int = 16
BOTTLENECK_W: int = 16
MAP_CHANNELS: int = 16
GLOBAL_DIM: int = 64
GLOBAL_TOKENS: int = 4

# Razas enemigas codificadas en global_vec
ENEMY_RACES: Dict[str, int] = {
    "Terran": 0,
    "Protoss": 1,
    "Zerg": 2,
    "Random": 3,
}

# ============================================================================
# Vocabulario Dual Terran (Macro = 28 acciones, Micro = 12 acciones)
# Ejecutados simultáneamente en cada tick (K=1, lazo cerrado) con Action Masking
# ============================================================================

MACRO_VOCAB: List[str] = [
    "MACRO_NO_OP",                  # 0
    "ASSIGN_MINERALS",              # 1
    "ASSIGN_GAS",                   # 2
    "TRAIN_SCV",                    # 3
    "BUILD_SUPPLY_DEPOT",           # 4  [espacial]
    "BUILD_REFINERY",               # 5  [espacial]
    "BUILD_COMMAND_CENTER",         # 6  [espacial]
    "BUILD_BARRACKS",               # 7  [espacial]
    "BUILD_FACTORY",                # 8  [espacial]
    "BUILD_STARPORT",               # 9  [espacial]
    "BUILD_ENGINEERING_BAY",        # 10 [espacial]
    "BUILD_ARMORY",                 # 11 [espacial]
    "BUILD_BUNKER",                 # 12 [espacial]
    "BUILD_MISSILE_TURRET",         # 13 [espacial]
    "UPGRADE_ORBITAL_COMMAND",      # 14 [espacial: CC objetivo]
    "BUILD_ADDON_TECHLAB",          # 15 [espacial: edificio producción]
    "BUILD_ADDON_REACTOR",          # 16 [espacial: edificio producción]
    "CALLDOWN_MULE",                # 17 [espacial: línea mineral]
    "TRAIN_MARINE",                 # 18
    "TRAIN_MARAUDER",               # 19
    "TRAIN_REAPER",                 # 20
    "TRAIN_HELLION",                # 21
    "TRAIN_SIEGE_TANK",             # 22
    "TRAIN_THOR_OR_CYCLONE",        # 23
    "TRAIN_MEDIVAC",                # 24
    "TRAIN_VIKING_OR_LIBERATOR",    # 25
    "RESEARCH_BIO_TECH",            # 26 (Stimpack / Combat Shield / Concussive)
    "RESEARCH_UPGRADES",            # 27 (+1/+2/+3 Armas y Armadura Bio/Mech)
]

MICRO_VOCAB: List[str] = [
    "MICRO_NO_OP",                  # 0
    "SCOUT_WITH_SCV_OR_REAPER",     # 1  [espacial]
    "SCANNER_SWEEP",                # 2  [espacial]
    "MOVE_ARMY",                    # 3  [espacial]
    "ATTACK_MOVE_ARMY",             # 4  [espacial]
    "FOCUS_FIRE_AREA",              # 5  [espacial]
    "KITE_RETREAT_ARMY",            # 6  [espacial]
    "USE_STIMPACK",                 # 7
    "SIEGE_TANKS_AT_AREA",          # 8  [espacial]
    "UNSIEGE_TANKS_TO_MOVE",        # 9  [espacial]
    "REPAIR_WITH_SCV",              # 10 [espacial]
    "LOWER_OR_RAISE_DEPOTS",        # 11
]

NUM_MACRO: int = len(MACRO_VOCAB)
NUM_MICRO: int = len(MICRO_VOCAB)

MACRO_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(MACRO_VOCAB)}
ID_TO_MACRO: Dict[int, str] = {i: name for i, name in enumerate(MACRO_VOCAB)}
MICRO_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(MICRO_VOCAB)}
ID_TO_MICRO: Dict[int, str] = {i: name for i, name in enumerate(MICRO_VOCAB)}

# Acciones que utilizan el heatmap espacial 32x32 correspondiente (C9: 1 canal por acción espacial)
SPATIAL_MACRO_IDS: Set[int] = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}
# Acciones de construcción terrestre sin snap que requieren máscara espacial estricta (P0)
SPATIAL_BUILD_MASKED_MACRO_IDS: Set[int] = {4, 7, 8, 9, 10, 11, 12, 13}
SPATIAL_MICRO_IDS: Set[int] = {1, 2, 3, 4, 5, 6, 8, 9, 10}
SPATIAL_MACRO_LIST: List[int] = sorted(SPATIAL_MACRO_IDS)  # 14 acciones espaciales macro
SPATIAL_MICRO_LIST: List[int] = sorted(SPATIAL_MICRO_IDS)  # 9 acciones espaciales micro
SPATIAL_MACRO_CHANNEL: Dict[int, int] = {aid: idx for idx, aid in enumerate(SPATIAL_MACRO_LIST)}  # canales 0..13
SPATIAL_MICRO_CHANNEL: Dict[int, int] = {
    aid: len(SPATIAL_MACRO_LIST) + idx for idx, aid in enumerate(SPATIAL_MICRO_LIST)
}  # canales 14..22
NUM_SPATIAL_CHANNELS: int = len(SPATIAL_MACRO_LIST) + len(SPATIAL_MICRO_LIST)  # 23 canales totales
MACRO_TO_SPATIAL_IDX: List[int] = [SPATIAL_MACRO_CHANNEL.get(i, 0) for i in range(NUM_MACRO)]
MICRO_TO_SPATIAL_IDX: List[int] = [
    SPATIAL_MICRO_CHANNEL.get(i, len(SPATIAL_MACRO_LIST)) for i in range(NUM_MICRO)
]

# Protocolo binario RPi5 <-> PC (v3: cabecera con versión de protocolo + hash de política + 23 canales espaciales)
PROTOCOL_MAGIC: int = 0x53433256  # 'SC2V'
PROTOCOL_VERSION: int = 3
MAP_BYTES: int = 1 * MAP_CHANNELS * GRID_H * GRID_W * 4       # 65,536 bytes
VEC_BYTES: int = 1 * GLOBAL_DIM * 1 * 1 * 4                   # 256 bytes
REQ_BYTES: int = MAP_BYTES + VEC_BYTES                        # 65,792 bytes
SPATIAL_CELLS: int = GRID_H * GRID_W                          # 1,024
REQ_HEADER_FMT: str = "!II"                                   # magic, protocol_version
REQ_HEADER_BYTES: int = 8
RESP_HEADER_FMT: str = "!IIIfQ"                               # magic, protocol_version, backend_code, latency_ms, policy_hash_u64
RESP_HEADER_BYTES: int = 24
RESP_BODY_FLOATS: int = NUM_MACRO + NUM_MICRO + NUM_SPATIAL_CHANNELS * SPATIAL_CELLS  # 23,592 floats
RESP_TOTAL_BYTES: int = RESP_HEADER_BYTES + RESP_BODY_FLOATS * 4                      # 94,392 bytes
REWARD_SCHEMA_VERSION: int = 2


def compute_file_sha1(path: Optional[str]) -> Tuple[int, str]:
    """Retorna (hash_u64, hex_16) de un artefacto (.hef / .onnx / .pth) o (0, '0'*16) si no existe."""
    if not path or not os.path.exists(path):
        return 0, "0" * 16
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.digest()[:8]
    u64 = int.from_bytes(digest, "big")
    return u64, f"{u64:016x}"


def load_policy_version_meta(meta_path: str) -> Dict[str, Any]:
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("reward_schema_version", 0)
                return data
        except Exception:
            pass
    return {
        "policy_iter": 0,
        "actor_sha1": "",
        "onnx_sha1": "",
        "hef_sha1": "",
        "trained_versions": [],
        "reward_schema_version": 0,
    }


def save_policy_version_meta(meta_path: str, meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(meta_path)), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def append_live_log(message: str, log_path: str = "models/rl_live_progress.log") -> None:
    """Registra una línea con marca de tiempo en la bitácora de progreso en vivo V2."""
    if not log_path:
        return
    try:
        import datetime

        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {message.rstrip()}\n")
    except Exception:
        pass


@dataclass
class V2Config:
    d_model: int = 64
    stem_channels: int = 48
    n_heads: int = 4
    num_layers: int = 3
    mlp_ratio: int = 2
    dropout: float = 0.05

    # Entrenamiento BC / PPO
    batch_size: int = 256
    bc_epochs: int = 20
    bc_lr: float = 5e-4
    rl_epochs: int = 3
    rl_lr: float = 1.5e-5
    weight_decay: float = 1e-4
    gamma: float = 0.995  # C10: horizonte ampliado (~200 pasos / ~70s con game_step=8)
    gae_lambda: float = 0.95
    ppo_clip: float = 0.20
    kl_beta: float = 0.05
    entropy_coef: float = 0.005
    spatial_entropy_coef: float = 0.02
    target_kl: float = 0.035  # Early-stopping PPO por divergencia KL aproximada (0 = desactivado)
    reward_schema_version: int = REWARD_SCHEMA_VERSION
    onnx_opset: int = 16
    calib_samples: int = 128

    # Red local RPi5
    lan_host: str = "0.0.0.0"
    lan_port: int = 5555

    # Rutas relativas al repositorio (compatibles con Windows y WSL)
    actor_weights: str = "models/sc2_v2_actor.pth"
    bc_anchor_weights: str = "models/sc2_v2_bc_anchor.pth"
    critic_weights: str = "models/sc2_v2_critic.pth"
    onnx_path: str = "models/sc2_v2_actor.onnx"
    hef_path: str = "models/sc2_v2_agent.hef"
    har_path: str = "models/sc2_v2_quantized.har"
    calib_path: str = "models/sc2_v2_calib.npz"
    rollout_path: str = "models/sc2_v2_rollouts.npz"
    bc_dataset_path: str = "data/sc2_v2_bc_dataset.npz"
    policy_version_path: str = "models/sc2_v2_policy_version.json"
    rollouts_archive_dir: str = "models/rollouts_archive"
    rl_history_path: str = "models/rl_training_history.jsonl"
    eval_history_path: str = "models/eval_history.jsonl"
    live_log_path: str = "models/rl_live_progress.log"
