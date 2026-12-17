"""
Cliente StarCraft II V2 (Terran, Lazo Cerrado K=1, Dual-Head Macro+Micro, Action Masking y PPO).
Modos soportados:
  1. Benchmark LAN (--bench): Verifica conectividad y latencia binaria v3 con RPi5 + Hailo-8.
  2. Jugar en vivo (--play [--human]): Control 100% neuronal por Hailo-8 (default) o ONNX local.
  3. Recolección BC Teacher (--collect-teacher): Demostraciones limpias Terran sin domain-shift.
  4. Recolección DAgger (--collect-dagger): Actúa la política (mezclada con beta), etiqueta el profesor.
  5. Recolección RL PPO (--collect-rl): Muestreo estocástico T=1.0 con backend local FP32 (default) o Hailo.
  6. Evaluación reproducible (--evaluate): Benchmark win-rate FP32 vs INT8 con semillas fijas.
"""

import argparse
import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

if os.name != "nt":
    _default_sc2 = os.environ.get("SC2PATH") or os.path.expanduser("~/StarCraftII")
    if os.path.exists(_default_sc2):
        os.environ.setdefault("SC2PF", os.environ.get("SC2PF", "Linux"))
        os.environ.setdefault("SC2PATH", _default_sc2)

from .actions import TerranActionExecutorV2
from .config import (
    GLOBAL_DIM,
    GRID_H,
    GRID_W,
    ID_TO_MACRO,
    ID_TO_MICRO,
    MACRO_TO_ID,
    MAP_CHANNELS,
    MICRO_TO_ID,
    NUM_MACRO,
    NUM_MICRO,
    NUM_SPATIAL_CHANNELS,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    REQ_HEADER_FMT,
    RESP_HEADER_BYTES,
    RESP_HEADER_FMT,
    RESP_TOTAL_BYTES,
    SPATIAL_CELLS,
    SPATIAL_BUILD_MASKED_MACRO_IDS,
    SPATIAL_MACRO_CHANNEL,
    SPATIAL_MACRO_IDS,
    SPATIAL_MACRO_LIST,
    SPATIAL_MICRO_CHANNEL,
    SPATIAL_MICRO_IDS,
    V2Config,
    append_live_log,
)
from .features import EpisodeTrackerV2, extract_state_and_masks, get_playable_bounds, world_to_grid


class SC2V2LANClient:
    """Cliente TCP binario v3 de ultra-baja latencia hacia el servidor RPi5 + Hailo-8."""

    def __init__(self, rpi_ip: str = "192.168.50.7", port: int = 5555, timeout: float = 15.0):
        self.rpi_ip = rpi_ip
        self.port = port
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self.policy_hash_u64: int = 0
        self.policy_version: str = "0" * 16
        self.backend_code: int = 0
        self._connect()

    def _connect(self):
        self.close()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(self.timeout)
        self.sock.connect((self.rpi_ip, self.port))
        print(f"[PC V2] Conectado a servidor Hailo-8 en {self.rpi_ip}:{self.port}")

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Conexión cerrada por el servidor RPi.")
            buf.extend(chunk)
        return bytes(buf)

    def request_logits(
        self,
        map_obs: np.ndarray,
        vec_obs: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]]:
        assert map_obs.shape == (1, MAP_CHANNELS, GRID_H, GRID_W)
        assert vec_obs.shape == (1, GLOBAL_DIM, 1, 1)

        payload = (
            struct.pack(REQ_HEADER_FMT, PROTOCOL_MAGIC, PROTOCOL_VERSION)
            + np.ascontiguousarray(map_obs, dtype=np.float32).tobytes()
            + np.ascontiguousarray(vec_obs, dtype=np.float32).tobytes()
        )

        for attempt in range(2):
            try:
                if self.sock is None:
                    self._connect()
                self.sock.sendall(payload)
                resp = self._recv_exact(RESP_TOTAL_BYTES)
                magic, proto_ver, backend_code, npu_ms, policy_hash_u64 = struct.unpack(
                    RESP_HEADER_FMT, resp[:RESP_HEADER_BYTES]
                )
                if magic != PROTOCOL_MAGIC or proto_ver != PROTOCOL_VERSION:
                    raise ValueError(
                        f"Cabecera inválida en respuesta (magic={hex(magic)}, proto={proto_ver} != {PROTOCOL_VERSION})"
                    )
                self.policy_hash_u64 = int(policy_hash_u64)
                self.policy_version = f"{self.policy_hash_u64:016x}"
                self.backend_code = int(backend_code)
                floats = np.frombuffer(resp, dtype=np.float32, offset=RESP_HEADER_BYTES)
                macro_l = floats[:NUM_MACRO].copy()
                micro_l = floats[NUM_MACRO : NUM_MACRO + NUM_MICRO].copy()
                spatial_l = (
                    floats[NUM_MACRO + NUM_MICRO :]
                    .reshape(NUM_SPATIAL_CHANNELS, GRID_H, GRID_W)
                    .copy()
                )
                return macro_l, micro_l, spatial_l, float(npu_ms), int(backend_code)
            except (socket.timeout, TimeoutError, ConnectionError, OSError, ValueError) as exc:
                print(f"[LAN Retry {attempt+1}/2] Error de red ({exc}), reconectando...")
                try:
                    self._connect()
                except Exception:
                    time.sleep(0.4)

        print("[LAN Error C4] Sin respuesta tras reintentos; retornando None.")
        return None

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None


def create_policy_client(backend: str, rpi_ip: str, port: int, onnx_path: str):
    if backend == "local":
        from .local_policy import LocalONNXPolicy

        return LocalONNXPolicy(onnx_path=onnx_path, intra_threads=1)
    return SC2V2LANClient(rpi_ip=rpi_ip, port=port)


def _masked_softmax_sample(
    logits: np.ndarray,
    mask: Optional[np.ndarray],
    rng: np.random.Generator,
    temperature: float = 1.0,
    greedy: bool = False,
) -> Tuple[int, float]:
    """
    Aplica máscara, softmax estable y retorna (acción_elegida, log_prob) bajo
    la distribución real con la que se muestreó (C6: coherencia temperatura vs log_prob).
    """
    masked = logits.astype(np.float64).copy()
    if mask is not None:
        masked[~mask] = -1e9

    if greedy or temperature <= 1e-4:
        shifted_1 = masked - np.max(masked)
        log_probs_1 = shifted_1 - np.log(np.sum(np.exp(shifted_1)))
        act = int(np.argmax(masked))
        return act, float(log_probs_1[act])

    scaled = masked / float(temperature)
    shifted = scaled - np.max(scaled)
    log_probs = shifted - np.log(np.sum(np.exp(shifted)))
    probs = np.exp(log_probs)
    probs /= np.sum(probs)
    act = int(rng.choice(len(logits), p=probs))
    return act, float(log_probs[act])


# ============================================================================
# Bloqueo atómico de archivos para recolección paralela multi-worker
# ============================================================================

class InterprocessFileLock:
    def __init__(self, lock_path: str, timeout: float = 60.0):
        self.lock_path = lock_path
        self.timeout = timeout
        self.fd = None

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                return self
            except FileExistsError:
                if time.time() - t0 > self.timeout:
                    try:
                        if time.time() - os.path.getmtime(self.lock_path) > 120.0:
                            os.remove(self.lock_path)
                    except OSError:
                        pass
                time.sleep(0.15)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None
        try:
            os.remove(self.lock_path)
        except OSError:
            pass


def append_v2_rollouts(ep_data: Dict[str, np.ndarray], ep_won: int, rollout_path: str, max_steps: int = 0) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(rollout_path)), exist_ok=True)
    lock_file = rollout_path + ".lock"
    step_keys = [
        "map_obs", "vec_obs", "macro_mask", "micro_mask",
        "macro_id", "micro_id", "macro_xy", "micro_xy",
        "behav_lp_macro", "behav_lp_micro", "behav_lp_s_macro", "behav_lp_s_micro",
        "rewards", "dones", "truncated", "backend_code", "policy_version",
    ]
    ep_t_map = ep_data.get(
        "trunc_final_map",
        np.zeros((0, MAP_CHANNELS, GRID_H, GRID_W), dtype=np.float32),
    ).astype(np.float32)
    ep_t_vec = ep_data.get(
        "trunc_final_vec",
        np.zeros((0, GLOBAL_DIM, 1, 1), dtype=np.float32),
    ).astype(np.float32)

    with InterprocessFileLock(lock_file):
        if os.path.exists(rollout_path):
            with np.load(rollout_path) as old:
                merged = {k: np.concatenate([old[k], ep_data[k]], axis=0) for k in step_keys}
                ep_wins = np.concatenate([old["ep_wins"], np.array([ep_won], dtype=np.int64)], axis=0)
                old_t_map = (
                    old["trunc_final_map"].astype(np.float32)
                    if "trunc_final_map" in old
                    else np.zeros((0, MAP_CHANNELS, GRID_H, GRID_W), dtype=np.float32)
                )
                old_t_vec = (
                    old["trunc_final_vec"].astype(np.float32)
                    if "trunc_final_vec" in old
                    else np.zeros((0, GLOBAL_DIM, 1, 1), dtype=np.float32)
                )
                trunc_final_map = np.concatenate([old_t_map, ep_t_map], axis=0)
                trunc_final_vec = np.concatenate([old_t_vec, ep_t_vec], axis=0)
        else:
            merged = {k: ep_data[k] for k in step_keys}
            ep_wins = np.array([ep_won], dtype=np.int64)
            trunc_final_map = ep_t_map
            trunc_final_vec = ep_t_vec

        # Fase 1.2: Si max_steps > 0, recortar únicamente en fronteras completas de episodio
        total_len = len(merged["rewards"])
        if max_steps > 0 and total_len > max_steps:
            ep_ends = np.flatnonzero(merged["dones"] | merged["truncated"])
            if len(ep_ends) >= 2:
                cut_idx = 0
                drop_eps = 0
                for k in range(len(ep_ends) - 1):
                    cand_cut = int(ep_ends[k]) + 1
                    if total_len - cand_cut <= max_steps:
                        cut_idx = cand_cut
                        drop_eps = k + 1
                        break
                if cut_idx == 0:
                    cut_idx = int(ep_ends[-2]) + 1
                    drop_eps = len(ep_ends) - 1
                drop_k = int(merged["truncated"][:cut_idx].sum())
                merged = {k: v[cut_idx:] for k, v in merged.items()}
                if drop_k > 0 and len(trunc_final_map) >= drop_k:
                    trunc_final_map = trunc_final_map[drop_k:]
                    trunc_final_vec = trunc_final_vec[drop_k:]
                if drop_eps > 0 and len(ep_wins) > drop_eps:
                    ep_wins = ep_wins[drop_eps:]
            elif len(ep_ends) == 0:
                drop_n = total_len - max_steps
                drop_k = int(merged["truncated"][:drop_n].sum())
                merged = {k: v[-max_steps:] for k, v in merged.items()}
                if drop_k > 0 and len(trunc_final_map) >= drop_k:
                    trunc_final_map = trunc_final_map[drop_k:]
                    trunc_final_vec = trunc_final_vec[drop_k:]

        tmp_path = rollout_path + ".tmp.npz"
        with open(tmp_path, "wb") as tmp_f:
            np.savez_compressed(
                tmp_f,
                ep_wins=ep_wins,
                trunc_final_map=trunc_final_map,
                trunc_final_vec=trunc_final_vec,
                **merged,
            )
        os.replace(tmp_path, rollout_path)
        return int(len(merged["rewards"]))


def append_bc_teacher_data(ep_data: Dict[str, np.ndarray], dataset_path: str, max_samples: int = 40000) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(dataset_path)), exist_ok=True)
    lock_file = dataset_path + ".lock"
    keys = ["map_obs", "vec_obs", "macro_mask", "micro_mask", "macro_id", "micro_id", "macro_xy", "micro_xy"]
    n_ep = len(ep_data["macro_id"])
    with InterprocessFileLock(lock_file):
        if os.path.exists(dataset_path):
            with np.load(dataset_path) as old:
                next_ep_id = int(old["episode_id"].max()) + 1 if ("episode_id" in old and len(old["episode_id"]) > 0) else 1
                old_ep_ids = old["episode_id"] if "episode_id" in old else np.zeros(len(old["macro_id"]), dtype=np.int64)
                merged = {k: np.concatenate([old[k], ep_data[k]], axis=0) for k in keys}
                merged["episode_id"] = np.concatenate([old_ep_ids, np.full(n_ep, next_ep_id, dtype=np.int64)], axis=0)
        else:
            merged = {k: ep_data[k] for k in keys}
            merged["episode_id"] = np.zeros(n_ep, dtype=np.int64)
        if len(merged["macro_id"]) > max_samples:
            merged = {k: v[-max_samples:] for k, v in merged.items()}
        tmp_path = dataset_path + ".tmp.npz"
        with open(tmp_path, "wb") as tmp_f:
            np.savez_compressed(tmp_f, **merged)
        os.replace(tmp_path, dataset_path)
        return int(len(merged["macro_id"]))


# ============================================================================
# Política Teacher Terran para generar datos BC sin domain-shift (--collect-teacher / --collect-dagger)
# ============================================================================

def choose_terran_teacher_actions(
    bot,
    macro_mask: np.ndarray,
    micro_mask: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[int, int, int, int]:
    """
    Maestro heurístico limpio sobre el espacio de acciones V2 para preentrenar (BC)
    un build order sólido de Bio-Tank-Medivac sin domain-shift.
    """
    from sc2.ids.unit_typeid import UnitTypeId

    bounds = get_playable_bounds(bot.game_info)
    main_pos = bot.townhalls.first.position if bot.townhalls else bot.start_location
    mgx, mgy = world_to_grid(main_pos, bounds)
    other_exps = [p for p in bot.expansion_locations_list if p.distance_to(bot.start_location) > 8.0]
    nat_pos = min(other_exps, key=lambda p: p.distance_to(bot.start_location)) if other_exps else main_pos
    ngx, ngy = world_to_grid(nat_pos, bounds)
    all_structs = bot.structures + bot.enemy_structures
    free_exps = [p for p in other_exps if not all_structs.closer_than(6.0, p)]
    next_exp_pos = min(free_exps, key=lambda p: p.distance_to(bot.start_location)) if free_exps else nat_pos
    expgx, expgy = world_to_grid(next_exp_pos, bounds)

    def near_cell(cx: int, cy: int, rad: int = 2) -> Tuple[int, int]:
        return (
            int(np.clip(cx + int(rng.integers(-rad, rad + 1)), 1, GRID_W - 2)),
            int(np.clip(cy + int(rng.integers(-rad, rad + 1)), 1, GRID_H - 2)),
        )

    macro_id = MACRO_TO_ID["MACRO_NO_OP"]
    macro_gx, macro_gy = near_cell(mgx, mgy, 1)

    n_bases = bot.townhalls.amount
    n_rax = bot.structures(UnitTypeId.BARRACKS).amount + bot.already_pending(UnitTypeId.BARRACKS)
    n_fac = bot.structures(UnitTypeId.FACTORY).amount + bot.already_pending(UnitTypeId.FACTORY)
    n_sp = bot.structures(UnitTypeId.STARPORT).amount + bot.already_pending(UnitTypeId.STARPORT)
    n_ebay = bot.structures(UnitTypeId.ENGINEERINGBAY).amount + bot.already_pending(UnitTypeId.ENGINEERINGBAY)
    n_gas = bot.gas_buildings.amount + bot.already_pending(UnitTypeId.REFINERY)
    n_marines = bot.units(UnitTypeId.MARINE).amount
    n_marauders = bot.units(UnitTypeId.MARAUDER).amount
    n_tanks = bot.units({UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}).amount
    n_medivacs = bot.units(UnitTypeId.MEDIVAC).amount

    fac_no_addon = [
        f for f in bot.structures(UnitTypeId.FACTORY).ready.idle
        if not f.has_add_on
    ]
    rax_no_addon = [
        r for r in bot.structures(UnitTypeId.BARRACKS).ready.idle
        if not r.has_add_on
    ]

    need_nat_cc = (
        n_bases < 2
        and bot.supply_workers >= 16
        and not bot.already_pending(UnitTypeId.COMMANDCENTER)
    )
    need_third_cc = (
        n_bases < 3
        and bot.time >= 360
        and not bot.already_pending(UnitTypeId.COMMANDCENTER)
    )
    base_threats = [
        eu for eu in bot.enemy_units
        if any(s.distance_to(eu) <= 22.0 for s in bot.structures)
    ] if bot.enemy_units else []
    need_fac = n_fac < 1 and n_rax >= 1
    need_sp = n_sp < 1 and n_fac >= 1
    save_for_cc = (
        need_nat_cc
        and bot.minerals < 400
        and n_marines >= 4
        and not base_threats
        and bot.time < 210.0
    )
    save_for_fac = need_fac and bot.vespene >= 100 and bot.minerals < 150 and n_marines >= 2

    if macro_mask[MACRO_TO_ID["ASSIGN_MINERALS"]] and bot.idle_worker_count > 0:
        macro_id = MACRO_TO_ID["ASSIGN_MINERALS"]
    elif macro_mask[MACRO_TO_ID["BUILD_SUPPLY_DEPOT"]] and bot.supply_left <= (3 if bot.supply_cap < 30 else 6) and not bot.already_pending(UnitTypeId.SUPPLYDEPOT):
        macro_id = MACRO_TO_ID["BUILD_SUPPLY_DEPOT"]
        macro_gx, macro_gy = near_cell(mgx, mgy, 2)
    elif macro_mask[MACRO_TO_ID["UPGRADE_ORBITAL_COMMAND"]]:
        macro_id = MACRO_TO_ID["UPGRADE_ORBITAL_COMMAND"]
        macro_gx, macro_gy = mgx, mgy
    elif macro_mask[MACRO_TO_ID["CALLDOWN_MULE"]]:
        macro_id = MACRO_TO_ID["CALLDOWN_MULE"]
        macro_gx, macro_gy = mgx, mgy
    elif macro_mask[MACRO_TO_ID["BUILD_BARRACKS"]] and n_rax < 1:
        macro_id = MACRO_TO_ID["BUILD_BARRACKS"]
        macro_gx, macro_gy = near_cell(mgx, mgy, 2)
    elif macro_mask[MACRO_TO_ID["BUILD_REFINERY"]] and n_gas < 1 and n_rax >= 1 and not bot.already_pending(UnitTypeId.REFINERY):
        macro_id = MACRO_TO_ID["BUILD_REFINERY"]
        macro_gx, macro_gy = mgx, mgy
    elif macro_mask[MACRO_TO_ID["ASSIGN_GAS"]]:
        macro_id = MACRO_TO_ID["ASSIGN_GAS"]
    elif macro_mask[MACRO_TO_ID["TRAIN_SCV"]] and bot.supply_workers < min(66, n_bases * 22):
        macro_id = MACRO_TO_ID["TRAIN_SCV"]
    elif macro_mask[MACRO_TO_ID["BUILD_COMMAND_CENTER"]] and (need_nat_cc or need_third_cc):
        macro_id = MACRO_TO_ID["BUILD_COMMAND_CENTER"]
        macro_gx, macro_gy = expgx, expgy
    elif macro_mask[MACRO_TO_ID["BUILD_FACTORY"]] and need_fac:
        macro_id = MACRO_TO_ID["BUILD_FACTORY"]
        macro_gx, macro_gy = near_cell(mgx, mgy, 2)
    elif macro_mask[MACRO_TO_ID["BUILD_STARPORT"]] and need_sp:
        macro_id = MACRO_TO_ID["BUILD_STARPORT"]
        macro_gx, macro_gy = near_cell(mgx, mgy, 2)
    elif macro_mask[MACRO_TO_ID["BUILD_ADDON_TECHLAB"]] and fac_no_addon:
        macro_id = MACRO_TO_ID["BUILD_ADDON_TECHLAB"]
        macro_gx, macro_gy = world_to_grid(fac_no_addon[0].position, bounds)
    elif macro_mask[MACRO_TO_ID["TRAIN_SIEGE_TANK"]] and n_tanks < 8:
        macro_id = MACRO_TO_ID["TRAIN_SIEGE_TANK"]
    elif macro_mask[MACRO_TO_ID["TRAIN_MEDIVAC"]] and n_medivacs < 4:
        macro_id = MACRO_TO_ID["TRAIN_MEDIVAC"]
    elif macro_mask[MACRO_TO_ID["BUILD_ADDON_TECHLAB"]] and rax_no_addon and bot.structures(UnitTypeId.BARRACKSTECHLAB).amount < (1 if n_rax <= 2 else 2):
        macro_id = MACRO_TO_ID["BUILD_ADDON_TECHLAB"]
        macro_gx, macro_gy = world_to_grid(rax_no_addon[0].position, bounds)
    elif macro_mask[MACRO_TO_ID["BUILD_ADDON_REACTOR"]] and rax_no_addon and bot.structures(UnitTypeId.BARRACKSREACTOR).amount < 2:
        macro_id = MACRO_TO_ID["BUILD_ADDON_REACTOR"]
        macro_gx, macro_gy = world_to_grid(rax_no_addon[0].position, bounds)
    elif macro_mask[MACRO_TO_ID["RESEARCH_BIO_TECH"]]:
        macro_id = MACRO_TO_ID["RESEARCH_BIO_TECH"]
    elif macro_mask[MACRO_TO_ID["RESEARCH_UPGRADES"]]:
        macro_id = MACRO_TO_ID["RESEARCH_UPGRADES"]
    elif not save_for_cc and not save_for_fac and macro_mask[MACRO_TO_ID["TRAIN_MARAUDER"]] and n_marauders * 2 < n_marines:
        macro_id = MACRO_TO_ID["TRAIN_MARAUDER"]
    elif not save_for_cc and not save_for_fac and macro_mask[MACRO_TO_ID["TRAIN_MARINE"]] and (n_marines < 8 or bot.minerals < 200 or n_rax >= min(5, 1 + n_bases * 2)):
        macro_id = MACRO_TO_ID["TRAIN_MARINE"]
    elif not save_for_cc and macro_mask[MACRO_TO_ID["BUILD_BARRACKS"]] and n_rax < min(5, 1 + n_bases * 2):
        macro_id = MACRO_TO_ID["BUILD_BARRACKS"]
        macro_gx, macro_gy = near_cell(mgx, mgy, 2)
    elif not save_for_cc and macro_mask[MACRO_TO_ID["BUILD_REFINERY"]] and n_gas < n_bases * 2 and n_rax >= 1 and not bot.already_pending(UnitTypeId.REFINERY):
        macro_id = MACRO_TO_ID["BUILD_REFINERY"]
        macro_gx, macro_gy = mgx, mgy
    elif not save_for_cc and macro_mask[MACRO_TO_ID["BUILD_ENGINEERING_BAY"]] and n_ebay < 1 and n_bases >= 2:
        macro_id = MACRO_TO_ID["BUILD_ENGINEERING_BAY"]
        macro_gx, macro_gy = near_cell(mgx, mgy, 2)
    elif not save_for_cc and not save_for_fac and macro_mask[MACRO_TO_ID["TRAIN_MARINE"]]:
        macro_id = MACRO_TO_ID["TRAIN_MARINE"]

    # Micro Teacher
    micro_id = MICRO_TO_ID["MICRO_NO_OP"]
    micro_gx, micro_gy = mgx, mgy
    enemy_spawn = bot.enemy_start_locations[0] if bot.enemy_start_locations else main_pos
    egx, egy = world_to_grid(enemy_spawn, bounds)
    army_units = bot.units.exclude_type({UnitTypeId.SCV, UnitTypeId.MULE})

    damaged_targets = [
        u for u in (bot.structures.ready + bot.units({UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED, UnitTypeId.MEDIVAC, UnitTypeId.THOR}))
        if u.is_mechanical and u.health_percentage < 0.80
    ]
    tanks_to_siege = [
        t for t in bot.units(UnitTypeId.SIEGETANK)
        if bot.enemy_units and bot.enemy_units.closer_than(13.0, t)
    ] if micro_mask[MICRO_TO_ID["SIEGE_TANKS_AT_AREA"]] else []
    tanks_to_unsiege = [
        s for s in bot.units(UnitTypeId.SIEGETANKSIEGED)
        if not bot.enemy_units or not bot.enemy_units.closer_than(15.0, s)
    ] if micro_mask[MICRO_TO_ID["UNSIEGE_TANKS_TO_MOVE"]] else []

    if micro_mask[MICRO_TO_ID["USE_STIMPACK"]]:
        micro_id = MICRO_TO_ID["USE_STIMPACK"]
    elif base_threats and micro_mask[MICRO_TO_ID["ATTACK_MOVE_ARMY"]]:
        micro_id = MICRO_TO_ID["ATTACK_MOVE_ARMY"]
        micro_gx, micro_gy = world_to_grid(base_threats[0].position, bounds)
    elif tanks_to_siege:
        micro_id = MICRO_TO_ID["SIEGE_TANKS_AT_AREA"]
        micro_gx, micro_gy = world_to_grid(tanks_to_siege[0].position, bounds)
    elif tanks_to_unsiege:
        micro_id = MICRO_TO_ID["UNSIEGE_TANKS_TO_MOVE"]
        micro_gx, micro_gy = world_to_grid(tanks_to_unsiege[0].position, bounds)
    elif micro_mask[MICRO_TO_ID["ATTACK_MOVE_ARMY"]] and (bot.supply_army >= 20 or (bot.enemy_units and bot.supply_army >= 12)):
        targets = bot.enemy_units + bot.enemy_structures
        if targets:
            t_pos = targets.closest_to(main_pos).position
            micro_gx, micro_gy = world_to_grid(t_pos, bounds)
        else:
            spawn_locs = list(bot.enemy_start_locations) if bot.enemy_start_locations else [main_pos]
            extra_exps = [
                p for p in sorted(other_exps, key=lambda p: p.distance_to(enemy_spawn))
                if all(p.distance_to(s) >= 6.0 for s in spawn_locs)
            ]
            sweep_locs = spawn_locs + extra_exps
            if not hasattr(bot, "_teacher_sweep_idx"):
                bot._teacher_sweep_idx = 0
                bot._teacher_sweep_t = float(bot.time)
            idx = int(bot._teacher_sweep_idx) % len(sweep_locs)
            arrived = bool(army_units) and sum(
                1 for u in army_units if u.distance_to(sweep_locs[idx]) < 12.0
            ) >= min(3, len(army_units))
            if arrived or (float(bot.time) - float(bot._teacher_sweep_t) >= 50.0):
                idx = (idx + 1) % len(sweep_locs)
                bot._teacher_sweep_idx = idx
                bot._teacher_sweep_t = float(bot.time)
            micro_gx, micro_gy = world_to_grid(sweep_locs[idx], bounds)
        micro_id = MICRO_TO_ID["ATTACK_MOVE_ARMY"]
    elif micro_mask[MICRO_TO_ID["SCOUT_WITH_SCV_OR_REAPER"]] and 75.0 < bot.time < 80.0:
        micro_id = MICRO_TO_ID["SCOUT_WITH_SCV_OR_REAPER"]
        micro_gx, micro_gy = egx, egy
    elif micro_mask[MICRO_TO_ID["REPAIR_WITH_SCV"]] and damaged_targets and rng.random() < 0.35:
        micro_id = MICRO_TO_ID["REPAIR_WITH_SCV"]
        micro_gx, micro_gy = world_to_grid(damaged_targets[0].position, bounds)
    elif micro_mask[MICRO_TO_ID["MOVE_ARMY"]] and 4 <= bot.supply_army < 10 and not bot.enemy_units and army_units and army_units.center.distance_to(nat_pos) > 10.0:
        micro_id = MICRO_TO_ID["MOVE_ARMY"]
        micro_gx, micro_gy = ngx, ngy

    return (
        macro_id,
        int(macro_gy * GRID_W + macro_gx),
        micro_id,
        int(micro_gy * GRID_W + micro_gx),
    )


# ============================================================================
# Bot en vivo V2 y Bucle de Partida
# ============================================================================

def launch_live_sc2_match(
    rpi_ip: str = os.environ.get("RPI_IP", "192.168.50.7"),
    port: int = int(os.environ.get("RPI_PORT", "5555")),
    map_name: str = "AbyssalReefLE",
    enemy_race: str = "Terran",
    difficulty: str = "Easy",
    realtime: bool = False,
    max_game_steps: int = 0,
    human_vs_ai: bool = False,
    collect_rl: bool = False,
    collect_teacher: bool = False,
    collect_dagger: bool = False,
    evaluate: bool = False,
    keep_all_teacher: bool = False,
    dagger_beta: float = 0.3,
    backend: str = "hailo",
    onnx_path: str = "models/sc2_v2_actor.onnx",
    strict_backend: bool = True,
    temperature: float = 1.0,
    greedy: bool = False,
    rollout_path: str = "models/sc2_v2_rollouts.npz",
    max_buffer_steps: int = 0,
    bc_dataset_path: str = "data/sc2_v2_bc_dataset.npz",
    wall_time_budget: float = 0.0,
    heartbeat_file: str = "",
    seed: Optional[int] = None,
    window_x: int = 50,
    window_y: int = 50,
    window_w: int = 960,
    window_h: int = 720,
) -> Dict[str, object]:
    if os.name != "nt" and os.environ.get("SC2PF") == "Linux":
        import sc2.wsl as _sc2_wsl

        _sc2_wsl.detect = lambda: None
        import sc2.paths as _sc2_paths

        _sc2_paths.PF = "Linux"

    from sc2 import maps
    from sc2.bot_ai import BotAI
    from sc2.data import Difficulty, Race, Result
    from sc2.main import run_game
    from sc2.player import Bot, Computer, Human

    cfg_v2 = V2Config()
    race_map = {"Terran": Race.Terran, "Protoss": Race.Protoss, "Zerg": Race.Zerg, "Random": Race.Random}
    diff_map = {
        "VeryEasy": Difficulty.VeryEasy,
        "Easy": Difficulty.Easy,
        "Medium": Difficulty.Medium,
        "Hard": Difficulty.Hard,
        "VeryHard": Difficulty.VeryHard,
    }

    summary: Dict[str, object] = {
        "won": 0,
        "truncated": False,
        "discarded": False,
        "result_str": "Unknown",
        "steps_recorded": 0,
        "total_buffer": 0,
        "reward_task": 0.0,
        "reward_shaping": 0.0,
        "avg_infer_ms": 0.0,
        "avg_rtt_ms": 0.0,
        "failed_steps": 0,
        "total_infer_steps": 0,
        "policy_version": "",
        "build_fail_rate": 0.0,
        "spatial_snap_dist_cells": 0.0,
    }

    class Hailo8TerranBotV2(BotAI):
        def __init__(self):
            super().__init__()
            self.policy_client = None
            self.executor = TerranActionExecutorV2()
            self.tracker = EpisodeTrackerV2()
            self.terrain_cache = None
            self.rng = np.random.default_rng(seed)
            self.match_start_wall = time.monotonic()
            self.reached_step_limit = False
            self.reached_wall_limit = False
            self.left_early = False
            self.last_npu_ms = 0.0
            self.last_rtt_ms = 0.0
            self.last_macro_name = "INIT"
            self.last_micro_name = "INIT"

            self.expected_backend_code = 3 if backend == "local" else (1 if backend == "hailo" else 0)
            self.episode_policy_version: Optional[str] = None
            self.total_inference_steps = 0
            self.failed_inference_steps = 0
            self.mismatched_backend_steps = 0
            self.infer_ms_sum = 0.0
            self.rtt_ms_sum = 0.0
            self.infer_ok_count = 0
            self.ep_step_count = 0
            self.ep_reward_task = 0.0
            self.ep_reward_shaping = 0.0
            self.final_map_obs: Optional[np.ndarray] = None
            self.final_vec_obs: Optional[np.ndarray] = None

            # Buffers de episodio
            self.buf_map: List[np.ndarray] = []
            self.buf_vec: List[np.ndarray] = []
            self.buf_mmask: List[np.ndarray] = []
            self.buf_mimask: List[np.ndarray] = []
            self.buf_mid: List[int] = []
            self.buf_miid: List[int] = []
            self.buf_mxy: List[int] = []
            self.buf_mixy: List[int] = []
            self.buf_lpm: List[float] = []
            self.buf_lpmi: List[float] = []
            self.buf_lpsm: List[float] = []
            self.buf_lpsmi: List[float] = []
            self.buf_bcode: List[int] = []
            self.buf_pver: List[str] = []
            self.buf_rew: List[float] = []

        def _touch_heartbeat(self):
            if not heartbeat_file:
                return
            try:
                with open(heartbeat_file, "w", encoding="utf-8") as hb:
                    hb.write(str(self.ep_step_count))
            except OSError:
                pass

        async def on_unit_destroyed(self, unit_tag: int):
            lost = self._structures_previous_map.get(unit_tag) or self._units_previous_map.get(unit_tag)
            if lost is None:
                return
            try:
                val = self.calculate_unit_value(lost.type_id)
                self.tracker.lost_value_total += float(val.minerals + val.vespene)
            except Exception:
                self.tracker.lost_value_total += 50.0

        async def on_start(self):
            self.client.game_step = 8 if ((collect_rl or collect_teacher or collect_dagger or evaluate) and not realtime) else 4
            self.match_start_wall = time.monotonic()
            self._touch_heartbeat()
            if not collect_teacher:
                self.policy_client = create_policy_client(
                    backend=backend, rpi_ip=rpi_ip, port=port, onnx_path=onnx_path
                )

        def _compute_pbrs_potential(self) -> float:
            """Potencial Φ(s) acotado por bases y reescalado (Fase 1.3) para alinear con terminal ±4.0."""
            score = self.state.score
            killed = float(score.killed_value_units + score.killed_value_structures)
            lost = self.tracker.lost_value_total
            army_val = float(score.total_value_units)
            useful_workers = min(float(self.supply_workers), 22.0 * max(1, int(self.townhalls.amount)))
            bases = float(self.townhalls.amount)
            upgs = float(len(self.state.upgrades))
            return (
                (killed - lost) / 12000.0
                + army_val / 12000.0
                + 0.002 * useful_workers
                + 0.06 * bases
                + 0.02 * upgs
            )

        def _compute_step_reward(self, terminal: bool = False) -> Tuple[float, float, float]:
            """PBRS (C7): r = r_task + (Phi(s') - Phi(s)), sin impuesto negativo por paso ni colapso en victoria."""
            phi = self._compute_pbrs_potential()
            if self.tracker.prev_phi is None:
                self.tracker.prev_phi = phi
                return 0.0, 0.0, 0.0
            r_shaping = phi - self.tracker.prev_phi
            self.tracker.prev_phi = phi

            r_task = 0.0
            if not terminal:
                if self.supply_left <= 0 and self.supply_cap < 200 and self.minerals >= 100:
                    r_task -= 0.005
                if self.minerals > 900 and self.supply_used < 185:
                    r_task -= 0.004
                r_task = float(np.clip(r_task, -0.05, 0.05))

            self.ep_reward_task += r_task
            self.ep_reward_shaping += r_shaping
            return float(r_task + r_shaping), float(r_task), float(r_shaping)

        async def on_step(self, iteration: int):
            self.ep_step_count += 1
            if self.ep_step_count % 10 == 1:
                self._touch_heartbeat()

            wall_elapsed = time.monotonic() - self.match_start_wall
            hit_step_limit = max_game_steps > 0 and iteration >= max_game_steps
            hit_wall_limit = wall_time_budget > 0.0 and wall_elapsed >= wall_time_budget
            if hit_step_limit or hit_wall_limit:
                if not self.left_early:
                    self.left_early = True
                    self.reached_step_limit = True
                    self.reached_wall_limit = bool(hit_wall_limit)
                    if collect_rl or evaluate:
                        final_map, final_vec, _, _, self.terrain_cache = extract_state_and_masks(
                            self, tracker=self.tracker, terrain_cache=self.terrain_cache
                        )
                        self.final_map_obs = final_map[0]
                        self.final_vec_obs = final_vec[0]
                        if self.buf_map and len(self.buf_rew) < len(self.buf_map):
                            r_step, _, _ = self._compute_step_reward(terminal=False)
                            self.buf_rew.append(r_step)
                        elif evaluate and self.ep_step_count > 1:
                            self._compute_step_reward(terminal=False)
                    await self.client.leave()
                return

            map_obs, vec_obs, m_mask, mi_mask, self.terrain_cache = extract_state_and_masks(
                self, tracker=self.tracker, terrain_cache=self.terrain_cache
            )

            if collect_teacher:
                m_id, m_xy, mi_id, mi_xy = choose_terran_teacher_actions(self, m_mask, mi_mask, self.rng)
                lp_m = lp_mi = lp_sm = lp_smi = 0.0
                bcode = 0
                pver = ""
            else:
                self.total_inference_steps += 1
                t0 = time.perf_counter()
                res = await asyncio.to_thread(self.policy_client.request_logits, map_obs, vec_obs)
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                if res is None:
                    self.failed_inference_steps += 1
                    self.last_macro_name = "MACRO_NO_OP"
                    self.last_micro_name = "MICRO_NO_OP"
                    return

                m_log, mi_log, sp_log, npu_ms, bcode = res
                pver = getattr(self.policy_client, "policy_version", "") or ("0" * 16)
                if collect_rl:
                    if strict_backend and self.expected_backend_code in (1, 3) and bcode != self.expected_backend_code:
                        self.mismatched_backend_steps += 1
                        if self.mismatched_backend_steps <= 3:
                            print(
                                f"[Aviso C4] Backend inesperado ({bcode} != {self.expected_backend_code}); "
                                "paso ejecutado como NO_OP sin grabar."
                            )
                        return
                    if self.episode_policy_version is None:
                        self.episode_policy_version = pver
                    elif pver != self.episode_policy_version:
                        self.mismatched_backend_steps += 1
                        return

                self.last_rtt_ms = rtt_ms
                self.last_npu_ms = npu_ms
                self.infer_ms_sum += npu_ms
                self.rtt_ms_sum += rtt_ms
                self.infer_ok_count += 1

                # Calcular recompensa del paso previo solo tras inferencia válida (mantiene prev_phi sincronizado)
                if collect_rl and self.buf_map:
                    r_step, _, _ = self._compute_step_reward(terminal=False)
                    self.buf_rew.append(r_step)
                elif evaluate and self.ep_step_count > 1:
                    self._compute_step_reward(terminal=False)

                if evaluate:
                    eff_temp = 0.0 if (greedy or temperature <= 1e-4) else temperature
                    use_greedy = greedy or eff_temp <= 1e-4
                elif collect_rl:
                    eff_temp = 1.0
                    use_greedy = False
                else:
                    eff_temp = 0.0 if greedy else (temperature if collect_dagger else 0.25)
                    use_greedy = greedy or eff_temp <= 0.05

                m_id, lp_m = _masked_softmax_sample(m_log, m_mask, self.rng, temperature=eff_temp, greedy=use_greedy)
                mi_id, lp_mi = _masked_softmax_sample(mi_log, mi_mask, self.rng, temperature=eff_temp, greedy=use_greedy)

                # C9 + P0: Seleccionar canal espacial y aplicar máscara de construcción terrestre en {4, 7..13}
                m_ch = SPATIAL_MACRO_CHANNEL.get(m_id, 0)
                mi_ch = SPATIAL_MICRO_CHANNEL.get(mi_id, len(SPATIAL_MACRO_LIST))
                m_sp_mask = None
                if m_id in SPATIAL_BUILD_MASKED_MACRO_IDS:
                    valid_sp = ((map_obs[0, 14] > 0.0) & (map_obs[0, 15] >= 0.5)).reshape(-1)
                    if np.any(valid_sp):
                        m_sp_mask = valid_sp
                m_xy, lp_sm = _masked_softmax_sample(
                    sp_log[m_ch].reshape(-1), m_sp_mask, self.rng, temperature=eff_temp, greedy=use_greedy
                )
                mi_xy, lp_smi = _masked_softmax_sample(
                    sp_log[mi_ch].reshape(-1), None, self.rng, temperature=eff_temp, greedy=use_greedy
                )

                if collect_dagger:
                    t_mid, t_mxy, t_miid, t_mixy = choose_terran_teacher_actions(self, m_mask, mi_mask, self.rng)
                    # Grabar siempre etiqueta del profesor; ejecutar mezcla beta
                    rec_mid, rec_mxy, rec_miid, rec_mixy = t_mid, t_mxy, t_miid, t_mixy
                    if self.rng.random() < float(dagger_beta):
                        m_id, m_xy, mi_id, mi_xy = t_mid, t_mxy, t_miid, t_mixy
                else:
                    rec_mid, rec_mxy, rec_miid, rec_mixy = m_id, m_xy, mi_id, mi_xy

            if collect_teacher:
                rec_mid, rec_mxy, rec_miid, rec_mixy = m_id, m_xy, mi_id, mi_xy
            elif collect_rl and self.tracker.prev_phi is None:
                # Inicializar prev_phi en el primer paso válido
                self._compute_step_reward(terminal=False)

            mgx, mgy = m_xy % GRID_W, m_xy // GRID_W
            migx, migy = mi_xy % GRID_W, mi_xy // GRID_W
            self.last_macro_name = ID_TO_MACRO.get(m_id, "MACRO_NO_OP")
            self.last_micro_name = ID_TO_MICRO.get(mi_id, "MICRO_NO_OP")

            if collect_rl or collect_teacher or collect_dagger:
                self.buf_map.append(map_obs[0])
                self.buf_vec.append(vec_obs[0])
                self.buf_mmask.append(m_mask)
                self.buf_mimask.append(mi_mask)
                self.buf_mid.append(rec_mid)
                self.buf_miid.append(rec_miid)
                self.buf_mxy.append(rec_mxy)
                self.buf_mixy.append(rec_mixy)
                self.buf_lpm.append(lp_m)
                self.buf_lpmi.append(lp_mi)
                self.buf_lpsm.append(lp_sm if rec_mid in SPATIAL_MACRO_IDS else 0.0)
                self.buf_lpsmi.append(lp_smi if rec_miid in SPATIAL_MICRO_IDS else 0.0)
                self.buf_bcode.append(bcode)
                self.buf_pver.append(pver)

            try:
                await self.executor.execute_step(self, m_id, mgx, mgy, mi_id, migx, migy)
            except Exception as exc:
                print(f"[Aviso V2] Error ejecutando ({self.last_macro_name}, {self.last_micro_name}): {exc}")

            self.tracker.update_action(m_id, mi_id)

            if not human_vs_ai and not collect_rl and not collect_teacher and not collect_dagger and not evaluate:
                hud = (
                    f"Hailo-8 V2 (K=1 Dual) | NPU: {self.last_npu_ms:.2f}ms | RTT: {self.last_rtt_ms:.1f}ms\n"
                    f"Macro: {self.last_macro_name} ({mgx},{mgy}) | Micro: {self.last_micro_name} ({migx},{migy})\n"
                    f"Min: {self.minerals} | Gas: {self.vespene} | Sup: {self.supply_used}/{self.supply_cap}"
                )
                self.client.debug_text_screen(hud, pos=(0.01, 0.02), size=14)

            if iteration % 80 == 0:
                print(
                    f"[SC2 V2 t={self.time_formatted}] Infer={self.last_npu_ms:.2f}ms | "
                    f"Sup={self.supply_used}/{self.supply_cap} | Mac={self.last_macro_name} | Mic={self.last_micro_name}"
                )

        async def on_end(self, game_result):
            won = 1 if game_result == Result.Victory else 0
            is_truncated = bool(self.reached_step_limit and not won)
            result_tag = (
                "Result.WallTimeout"
                if (self.reached_wall_limit and not won)
                else ("Result.Timeout" if is_truncated else str(game_result))
            )
            fail_count = self.failed_inference_steps + self.mismatched_backend_steps
            fail_ratio = fail_count / max(1, self.total_inference_steps)
            print(
                f"[SC2 V2 Fin] Resultado: {result_tag} | Tiempo: {self.time_formatted} | "
                f"R_task={self.ep_reward_task:+.3f} | R_shaping={self.ep_reward_shaping:+.3f}"
            )

            if collect_rl:
                if fail_ratio > 0.02:
                    print(
                        f"[Descartado C4] Episodio descartado por fallos/desajuste de backend: "
                        f"{fail_count}/{self.total_inference_steps} ({100.0 * fail_ratio:.1f}% > 2.0%)."
                    )
                    summary["discarded"] = True
                elif self.buf_map:
                    while len(self.buf_rew) < len(self.buf_map):
                        r_step, _, _ = self._compute_step_reward(terminal=not is_truncated)
                        self.buf_rew.append(r_step)

                    # Fase 1.3: Sin penalización artificial en truncación; terminación real ±4.0
                    term = 4.0 if won else (0.0 if is_truncated else -4.0)
                    self.buf_rew[-1] += term
                    self.ep_reward_task += term

                    n_steps = len(self.buf_map)
                    dones = np.zeros(n_steps, dtype=bool)
                    trunc_arr = np.zeros(n_steps, dtype=bool)
                    if is_truncated:
                        trunc_arr[-1] = True
                        if self.final_map_obs is not None and self.final_vec_obs is not None:
                            t_map = np.expand_dims(self.final_map_obs, axis=0).astype(np.float32)
                            t_vec = np.expand_dims(self.final_vec_obs, axis=0).astype(np.float32)
                        else:
                            t_map = np.expand_dims(self.buf_map[-1], axis=0).astype(np.float32)
                            t_vec = np.expand_dims(self.buf_vec[-1], axis=0).astype(np.float32)
                    else:
                        dones[-1] = True
                        t_map = np.zeros((0, MAP_CHANNELS, GRID_H, GRID_W), dtype=np.float32)
                        t_vec = np.zeros((0, GLOBAL_DIM, 1, 1), dtype=np.float32)

                    ep_data = {
                        "map_obs": np.stack(self.buf_map, axis=0).astype(np.float32),
                        "vec_obs": np.stack(self.buf_vec, axis=0).astype(np.float32),
                        "macro_mask": np.stack(self.buf_mmask, axis=0).astype(bool),
                        "micro_mask": np.stack(self.buf_mimask, axis=0).astype(bool),
                        "macro_id": np.array(self.buf_mid, dtype=np.int64),
                        "micro_id": np.array(self.buf_miid, dtype=np.int64),
                        "macro_xy": np.array(self.buf_mxy, dtype=np.int64),
                        "micro_xy": np.array(self.buf_mixy, dtype=np.int64),
                        "behav_lp_macro": np.array(self.buf_lpm, dtype=np.float32),
                        "behav_lp_micro": np.array(self.buf_lpmi, dtype=np.float32),
                        "behav_lp_s_macro": np.array(self.buf_lpsm, dtype=np.float32),
                        "behav_lp_s_micro": np.array(self.buf_lpsmi, dtype=np.float32),
                        "rewards": np.array(self.buf_rew, dtype=np.float32),
                        "dones": dones,
                        "truncated": trunc_arr,
                        "backend_code": np.array(self.buf_bcode, dtype=np.int32),
                        "policy_version": np.array(self.buf_pver, dtype="U16"),
                        "trunc_final_map": t_map,
                        "trunc_final_vec": t_vec,
                    }
                    self._touch_heartbeat()
                    total_buf = append_v2_rollouts(
                        ep_data, ep_won=won, rollout_path=rollout_path, max_steps=max_buffer_steps
                    )
                    summary["total_buffer"] = total_buf
                    summary["steps_recorded"] = n_steps

            elif collect_teacher and self.buf_map:
                summary["steps_recorded"] = len(self.buf_map)
                if won == 1 or keep_all_teacher:
                    ep_data = {
                        "map_obs": np.stack(self.buf_map, axis=0).astype(np.float32),
                        "vec_obs": np.stack(self.buf_vec, axis=0).astype(np.float32),
                        "macro_mask": np.stack(self.buf_mmask, axis=0).astype(bool),
                        "micro_mask": np.stack(self.buf_mimask, axis=0).astype(bool),
                        "macro_id": np.array(self.buf_mid, dtype=np.int64),
                        "micro_id": np.array(self.buf_miid, dtype=np.int64),
                        "macro_xy": np.array(self.buf_mxy, dtype=np.int64),
                        "micro_xy": np.array(self.buf_mixy, dtype=np.int64),
                    }
                    self._touch_heartbeat()
                    total_buf = append_bc_teacher_data(ep_data, dataset_path=bc_dataset_path)
                    summary["total_buffer"] = total_buf
                else:
                    print("[BC Teacher] Episodio descartado del dataset (won=0; usa --keep-all-teacher para conservarlo).")

            elif collect_dagger and self.buf_map and (won == 1 or len(self.buf_map) > 40):
                if fail_ratio > 0.05:
                    summary["discarded"] = True
                else:
                    ep_data = {
                        "map_obs": np.stack(self.buf_map, axis=0).astype(np.float32),
                        "vec_obs": np.stack(self.buf_vec, axis=0).astype(np.float32),
                        "macro_mask": np.stack(self.buf_mmask, axis=0).astype(bool),
                        "micro_mask": np.stack(self.buf_mimask, axis=0).astype(bool),
                        "macro_id": np.array(self.buf_mid, dtype=np.int64),
                        "micro_id": np.array(self.buf_miid, dtype=np.int64),
                        "macro_xy": np.array(self.buf_mxy, dtype=np.int64),
                        "micro_xy": np.array(self.buf_mixy, dtype=np.int64),
                    }
                    self._touch_heartbeat()
                    total_buf = append_bc_teacher_data(ep_data, dataset_path=bc_dataset_path)
                    summary["total_buffer"] = total_buf
                    summary["steps_recorded"] = len(self.buf_map)

            elif evaluate:
                term = 4.0 if won else (0.0 if is_truncated else -4.0)
                self.ep_reward_task += term
                summary["steps_recorded"] = self.ep_step_count

            exec_metrics = self.executor.get_metrics()
            summary["won"] = won
            summary["truncated"] = is_truncated
            summary["result_str"] = result_tag
            summary["reward_task"] = float(self.ep_reward_task)
            summary["reward_shaping"] = float(self.ep_reward_shaping)
            summary["avg_infer_ms"] = float(self.infer_ms_sum / max(1, self.infer_ok_count))
            summary["avg_rtt_ms"] = float(self.rtt_ms_sum / max(1, self.infer_ok_count))
            summary["failed_steps"] = int(fail_count)
            summary["total_infer_steps"] = int(self.total_inference_steps)
            summary["policy_version"] = self.episode_policy_version or getattr(self.policy_client, "policy_version", "")
            summary["build_fail_rate"] = float(exec_metrics["build_fail_rate"])
            summary["spatial_snap_dist_cells"] = float(exec_metrics["spatial_snap_dist_cells"])
            if self.policy_client is not None:
                self.policy_client.close()

    import sc2.main as sc2_main
    orig_proc = sc2_main.SC2Process
    cnt = {"n": 0}

    def patched_proc(*args, **kwargs):
        cnt["n"] += 1
        if human_vs_ai and cnt["n"] == 1:
            kwargs.setdefault("resolution", (1280, 720))
            kwargs.setdefault("placement", (40, 40))
        else:
            kwargs.setdefault("resolution", (window_w, window_h))
            kwargs.setdefault("placement", (window_x, window_y))
        return orig_proc(*args, **kwargs)

    sc2_main.SC2Process = patched_proc
    players = (
        [Human(race_map.get(enemy_race, Race.Zerg), name="Human"), Bot(Race.Terran, Hailo8TerranBotV2(), name="Hailo8_V2")]
        if human_vs_ai
        else [Bot(Race.Terran, Hailo8TerranBotV2(), name="Hailo8_V2"), Computer(race_map.get(enemy_race, Race.Terran), diff_map.get(difficulty, Difficulty.Easy))]
    )
    run_game(
        maps.get(map_name),
        players,
        realtime=True if human_vs_ai else realtime,
        random_seed=seed,
    )
    return summary


# ============================================================================
# Orquestador Multi-Worker (Windows/Linux SC2) con Supervisor Anti-Hang (C5)
# ============================================================================

def _cleanup_sc2(pid: Optional[int] = None):
    if os.name == "nt":
        cmd = ["taskkill", "/F", "/T", "/PID", str(pid)] if pid else ["taskkill", "/F", "/IM", "SC2_x64.exe", "/T"]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    elif pid:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    else:
        subprocess.run(["pkill", "-9", "-x", "SC2_x64"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def run_collection_loop(
    mode: str,
    rpi_ip: str,
    port: int,
    difficulty: str,
    episodes: int,
    workers: int,
    max_steps: int,
    temperature: float,
    rollout_path: str,
    bc_dataset_path: str,
    backend: str = "local",
    onnx_path: str = "models/sc2_v2_actor.onnx",
    dagger_beta: float = 0.3,
    max_buffer_steps: int = 0,
    keep_all_teacher: bool = False,
    episode_timeout: int = 0,
    hang_timeout: int = 60,
    seed: int = 42,
    greedy: bool = False,
    strict_backend: bool = True,
    eval_json: str = "",
) -> Dict[str, object]:
    import concurrent.futures
    import datetime
    import queue
    import threading

    cfg_v2 = V2Config()
    _cleanup_sc2()
    time.sleep(1.0)
    diff_ladder = ["Easy", "Medium", "Hard", "VeryHard"]
    diff_idx = [diff_ladder.index(difficulty) if difficulty in diff_ladder else 0]
    maps_pool = ["AbyssalReefLE", "BelShirVestigeLE", "CactusValleyLE"]
    enemies = ["Terran", "Zerg", "Protoss"]
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    live_log_file = os.path.join(project_root, cfg_v2.live_log_path)
    eval_hist_file = os.path.join(project_root, cfg_v2.eval_history_path)

    eff_ep_timeout = (
        int(episode_timeout)
        if episode_timeout > 0
        else (int(60 + 0.15 * max_steps) if max_steps > 0 else 600)
    )
    wall_budget = max(30.0, float(eff_ep_timeout) - 20.0)
    append_live_log(
        f"=== INICIO V2 ({mode.upper()} | backend={backend} | diff={difficulty} | "
        f"episodes={episodes} | workers={workers} | max_steps={max_steps}) ===",
        live_log_file,
    )

    ep_q = queue.Queue()
    for ep in range(1, episodes + 1):
        ep_q.put(ep)

    lock = threading.Lock()
    stats = {
        "done": 0,
        "wins": 0,
        "lost": 0,
        "discarded": 0,
        "truncated": 0,
        "steps_sum": 0,
        "rew_task_sum": 0.0,
        "rew_shp_sum": 0.0,
        "infer_ms_sum": 0.0,
        "rtt_ms_sum": 0.0,
        "build_fail_sum": 0.0,
        "snap_dist_sum": 0.0,
        "recent": [],
        "policy_versions": set(),
    }

    def worker_fn(wid: int):
        wx = 40 + (wid % 3) * 650
        wy = 40 + (wid // 3) * 500
        while not ep_q.empty():
            try:
                ep = ep_q.get_nowait()
            except queue.Empty:
                break
            with lock:
                c_diff = difficulty if mode == "eval" else diff_ladder[diff_idx[0]]
            c_map = maps_pool[(ep - 1) % len(maps_pool)]
            c_enemy = enemies[((ep - 1) // len(maps_pool) + (ep - 1)) % len(enemies)]
            ep_seed = int(seed + ep) if seed is not None else None

            fd, sjson = tempfile.mkstemp(prefix=f"sc2v2_w{wid}_", suffix=".json")
            os.close(fd)
            hfd, hb_file = tempfile.mkstemp(prefix=f"sc2v2_hb{wid}_", suffix=".txt")
            os.close(hfd)

            cmd = [
                sys.executable, "-u", "-m", "src.pc_sc2_client",
                "--single-ep", mode,
                "--backend", backend,
                "--onnx-path", onnx_path,
                "--rpi-ip", rpi_ip, "--port", str(port),
                "--map", c_map, "--enemy-race", c_enemy, "--difficulty", c_diff,
                "--max-steps", str(max_steps), "--temperature", str(temperature),
                "--dagger-beta", str(dagger_beta),
                "--wall-budget", f"{wall_budget:.1f}",
                "--heartbeat-file", hb_file,
                "--rollout-path", rollout_path,
                "--max-buffer-steps", str(max_buffer_steps),
                "--bc-dataset", bc_dataset_path,
                "--summary-json", sjson,
                "--window-x", str(wx), "--window-y", str(wy), "--window-w", "640", "--window-h", "480",
            ]
            if ep_seed is not None:
                cmd.extend(["--seed", str(ep_seed)])
            if greedy:
                cmd.append("--greedy")
            if keep_all_teacher:
                cmd.append("--keep-all-teacher")
            if not strict_backend:
                cmd.append("--allow-server-fallback")

            proc = subprocess.Popen(cmd, cwd=project_root, start_new_session=(os.name != "nt"))
            res = {}
            ep_start = time.monotonic()
            timed_out_reason = ""
            try:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    now_m = time.monotonic()
                    if (now_m - ep_start) > eff_ep_timeout:
                        timed_out_reason = f"episode_timeout>{eff_ep_timeout}s"
                        _cleanup_sc2(pid=proc.pid)
                        break
                    try:
                        hb_age = time.time() - os.path.getmtime(hb_file)
                    except OSError:
                        hb_age = 0.0
                    if hang_timeout > 0 and hb_age > hang_timeout:
                        timed_out_reason = f"hang_timeout>{hang_timeout}s"
                        _cleanup_sc2(pid=proc.pid)
                        break
                    time.sleep(2.0)

                if not timed_out_reason and os.path.exists(sjson) and os.path.getsize(sjson) > 0:
                    with open(sjson, "r", encoding="utf-8") as f:
                        res = json.load(f)
            finally:
                for p in (sjson, hb_file):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                _cleanup_sc2(pid=proc.pid)

            with lock:
                if res.get("discarded", False):
                    stats["discarded"] += 1
                    d_msg = f"[W{wid} Ep {ep:02d}/{episodes:02d}] Descartado por fallos de inferencia/backend."
                    print(d_msg)
                    append_live_log(d_msg, live_log_file)
                elif res.get("steps_recorded", 0) > 0:
                    stats["done"] += 1
                    w = int(res.get("won", 0))
                    stats["wins"] += w
                    if res.get("truncated", False):
                        stats["truncated"] += 1
                    stats["steps_sum"] += int(res.get("steps_recorded", 0))
                    stats["rew_task_sum"] += float(res.get("reward_task", 0.0))
                    stats["rew_shp_sum"] += float(res.get("reward_shaping", 0.0))
                    stats["infer_ms_sum"] += float(res.get("avg_infer_ms", 0.0))
                    stats["rtt_ms_sum"] += float(res.get("avg_rtt_ms", 0.0))
                    stats["build_fail_sum"] += float(res.get("build_fail_rate", 0.0))
                    stats["snap_dist_sum"] += float(res.get("spatial_snap_dist_cells", 0.0))
                    if res.get("policy_version"):
                        stats["policy_versions"].add(str(res["policy_version"]))
                    stats["recent"].append(w)
                    if len(stats["recent"]) > 10:
                        stats["recent"].pop(0)
                    r_wr = 100.0 * sum(stats["recent"]) / len(stats["recent"])
                    ep_msg = (
                        f"[W{wid} Ep {ep:02d}/{episodes:02d}] {c_map} vs {c_enemy} ({c_diff}) | "
                        f"Win={w} | Steps={res.get('steps_recorded', 0)} | "
                        f"R_task={float(res.get('reward_task', 0.0)):+.2f} | "
                        f"R_shp={float(res.get('reward_shaping', 0.0)):+.2f} | "
                        f"BuildFail={100.0 * float(res.get('build_fail_rate', 0.0)):.1f}% | "
                        f"Snap={float(res.get('spatial_snap_dist_cells', 0.0)):.2f}c | "
                        f"WR Reciente={r_wr:.1f}% | Muestras={res.get('total_buffer', 0)}"
                    )
                    print(ep_msg)
                    append_live_log(ep_msg, live_log_file)
                    if mode == "rl" and len(stats["recent"]) >= 6 and r_wr >= 60.0 and diff_idx[0] < len(diff_ladder) - 1:
                        diff_idx[0] += 1
                        stats["recent"].clear()
                        cur_msg = f"[Curriculum V2] Subiendo dificultad a: {diff_ladder[diff_idx[0]]}"
                        print(cur_msg)
                        append_live_log(cur_msg, live_log_file)
                else:
                    stats["lost"] += 1
                    l_msg = (
                        f"[W{wid} Ep {ep:02d}/{episodes:02d}] Episodio perdido sin datos "
                        f"({timed_out_reason or 'crash/salida inesperada'})."
                    )
                    print(l_msg)
                    append_live_log(l_msg, live_log_file)
            ep_q.task_done()

    eff_w = max(1, min(workers, episodes))
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_w) as ex:
        futs = [ex.submit(worker_fn, i) for i in range(eff_w)]
        concurrent.futures.wait(futs)

    n_done = max(1, stats["done"])
    wr_total = 100.0 * stats["wins"] / n_done if stats["done"] > 0 else 0.0
    report = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": mode,
        "backend": backend,
        "difficulty": difficulty,
        "episodes_requested": episodes,
        "episodes_completed": stats["done"],
        "episodes_lost": stats["lost"],
        "episodes_discarded": stats["discarded"],
        "episodes_truncated": stats["truncated"],
        "wins": stats["wins"],
        "win_rate": round(wr_total, 2),
        "avg_steps": round(stats["steps_sum"] / n_done, 1) if stats["done"] > 0 else 0.0,
        "avg_reward_task": round(stats["rew_task_sum"] / n_done, 4) if stats["done"] > 0 else 0.0,
        "avg_reward_shaping": round(stats["rew_shp_sum"] / n_done, 4) if stats["done"] > 0 else 0.0,
        "avg_infer_ms": round(stats["infer_ms_sum"] / n_done, 2) if stats["done"] > 0 else 0.0,
        "avg_rtt_ms": round(stats["rtt_ms_sum"] / n_done, 2) if stats["done"] > 0 else 0.0,
        "build_fail_rate": round(stats["build_fail_sum"] / n_done, 4) if stats["done"] > 0 else 0.0,
        "spatial_snap_dist_cells": round(stats["snap_dist_sum"] / n_done, 3) if stats["done"] > 0 else 0.0,
        "policy_versions": sorted(stats["policy_versions"]),
    }
    sum_msg = (
        f"[Resumen V2 ({mode}/{backend})] Completados={report['episodes_completed']}/{episodes} | "
        f"Perdidos={report['episodes_lost']} | Descartados={report['episodes_discarded']} | "
        f"Truncados={report['episodes_truncated']} | WinRate={report['win_rate']:.1f}% | "
        f"AvgSteps={report['avg_steps']} | R_task={report['avg_reward_task']:+.3f} | "
        f"R_shp={report['avg_reward_shaping']:+.3f} | BuildFail={100.0 * report['build_fail_rate']:.1f}% | "
        f"Snap={report['spatial_snap_dist_cells']:.2f}c | Infer={report['avg_infer_ms']:.2f}ms | RTT={report['avg_rtt_ms']:.2f}ms"
    )
    print("\n" + sum_msg)
    append_live_log(sum_msg, live_log_file)
    if mode == "eval" and eval_hist_file:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(eval_hist_file)), exist_ok=True)
            with open(eval_hist_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(report) + "\n")
        except Exception:
            pass
    if eval_json:
        os.makedirs(os.path.dirname(os.path.abspath(eval_json)), exist_ok=True)
        with open(eval_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Evaluación V2] Reporte guardado en: {eval_json}")
    return report


def run_lan_benchmark(rpi_ip: str, port: int, steps: int = 10):
    client = SC2V2LANClient(rpi_ip=rpi_ip, port=port)
    rng = np.random.default_rng(42)
    for i in range(steps):
        m = rng.uniform(0.0, 1.0, size=(1, MAP_CHANNELS, GRID_H, GRID_W)).astype(np.float32)
        v = rng.uniform(0.0, 1.0, size=(1, GLOBAL_DIM, 1, 1)).astype(np.float32)
        t0 = time.perf_counter()
        res = client.request_logits(m, v)
        rtt = (time.perf_counter() - t0) * 1000.0
        if res is None:
            print(f"[Bench {i+1:02d}] FALLO DE RED (RTT={rtt:.2f}ms)")
            continue
        ml, mil, spl, npu_ms, bcode = res
        print(
            f"[Bench {i+1:02d}] RTT={rtt:.2f}ms | NPU={npu_ms:.2f}ms | Backend={bcode} | "
            f"Ver={client.policy_version} | Macro={ID_TO_MACRO[int(np.argmax(ml))]} | "
            f"Micro={ID_TO_MICRO[int(np.argmax(mil))]}"
        )
    client.close()


if __name__ == "__main__":
    cfg = V2Config()
    parser = argparse.ArgumentParser(description="Cliente SC2 V2 Terran (Windows SC2 <-> Local ONNX / RPi5)")
    parser.add_argument("--rpi-ip", default=os.environ.get("RPI_IP", "192.168.50.7"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("RPI_PORT", str(cfg.lan_port))))
    parser.add_argument("--backend", default="auto", choices=["auto", "hailo", "local"])
    parser.add_argument("--onnx-path", default=cfg.onnx_path)
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--human", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--collect-rl", action="store_true")
    parser.add_argument("--collect-teacher", action="store_true")
    parser.add_argument("--collect-dagger", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--keep-all-teacher", action="store_true", help="Guardar derrotas/truncados del Teacher en BC")
    parser.add_argument("--dagger-beta", type=float, default=0.3)
    parser.add_argument("--single-ep", default="", choices=["", "rl", "teacher", "dagger", "eval"])
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--eval-json", default="")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--max-buffer-steps", type=int, default=0, help="Tope de pasos en buffer (0 = sin recorte)")
    parser.add_argument("--episode-timeout", type=int, default=0, help="Timeout total s (0 = 60 + 0.15*max_steps)")
    parser.add_argument("--hang-timeout", type=int, default=60, help="Timeout sin progreso s")
    parser.add_argument("--wall-budget", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--heartbeat-file", default="", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--map", default="AbyssalReefLE")
    parser.add_argument("--enemy-race", default="Terran", choices=["Terran", "Protoss", "Zerg", "Random"])
    parser.add_argument("--difficulty", default="Easy", choices=["VeryEasy", "Easy", "Medium", "Hard", "VeryHard"])
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--rollout-path", default=cfg.rollout_path)
    parser.add_argument("--bc-dataset", default=cfg.bc_dataset_path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--allow-server-fallback", action="store_true")
    parser.add_argument("--window-x", type=int, default=50)
    parser.add_argument("--window-y", type=int, default=50)
    parser.add_argument("--window-w", type=int, default=960)
    parser.add_argument("--window-h", type=int, default=720)
    args = parser.parse_args()

    # C6: Prohibir temperatura != 1.0 en recolección PPO
    if (args.collect_rl or args.single_ep == "rl") and abs(args.temperature - 1.0) > 1e-6:
        parser.error("En modo --collect-rl la temperatura debe ser exactamente 1.0 (C6).")

    eff_backend = args.backend
    if eff_backend == "auto":
        eff_backend = "local" if (
            args.collect_rl or args.collect_dagger or args.evaluate or args.single_ep in ("rl", "dagger", "eval")
        ) else "hailo"

    if args.single_ep:
        res = launch_live_sc2_match(
            rpi_ip=args.rpi_ip,
            port=args.port,
            map_name=args.map,
            enemy_race=args.enemy_race,
            difficulty=args.difficulty,
            realtime=False,
            max_game_steps=args.max_steps,
            collect_rl=(args.single_ep == "rl"),
            collect_teacher=(args.single_ep == "teacher"),
            collect_dagger=(args.single_ep == "dagger"),
            evaluate=(args.single_ep == "eval"),
            keep_all_teacher=args.keep_all_teacher,
            dagger_beta=args.dagger_beta,
            backend=eff_backend,
            onnx_path=args.onnx_path,
            strict_backend=not args.allow_server_fallback,
            temperature=args.temperature,
            greedy=args.greedy,
            rollout_path=args.rollout_path,
            max_buffer_steps=args.max_buffer_steps,
            bc_dataset_path=args.bc_dataset,
            wall_time_budget=args.wall_budget,
            heartbeat_file=args.heartbeat_file,
            seed=args.seed,
            window_x=args.window_x,
            window_y=args.window_y,
            window_w=args.window_w,
            window_h=args.window_h,
        )
        if args.summary_json:
            with open(args.summary_json, "w", encoding="utf-8") as f:
                json.dump(res, f)
    elif args.collect_rl or args.collect_teacher or args.collect_dagger or args.evaluate:
        if args.collect_rl:
            run_mode = "rl"
        elif args.collect_teacher:
            run_mode = "teacher"
        elif args.collect_dagger:
            run_mode = "dagger"
        else:
            run_mode = "eval"

        eval_temp = 0.25 if (run_mode == "eval" and not args.greedy and abs(args.temperature - 1.0) < 1e-6) else args.temperature
        run_collection_loop(
            mode=run_mode,
            rpi_ip=args.rpi_ip,
            port=args.port,
            difficulty=args.difficulty,
            episodes=args.episodes,
            workers=args.workers,
            max_steps=args.max_steps,
            temperature=eval_temp,
            rollout_path=args.rollout_path,
            bc_dataset_path=args.bc_dataset,
            backend=eff_backend,
            onnx_path=args.onnx_path,
            dagger_beta=args.dagger_beta,
            max_buffer_steps=args.max_buffer_steps,
            keep_all_teacher=args.keep_all_teacher,
            episode_timeout=args.episode_timeout,
            hang_timeout=args.hang_timeout,
            seed=args.seed,
            greedy=(args.greedy or (run_mode == "eval" and eval_temp <= 1e-4)),
            strict_backend=not args.allow_server_fallback,
            eval_json=args.eval_json,
        )
    elif args.play:
        launch_live_sc2_match(
            rpi_ip=args.rpi_ip,
            port=args.port,
            map_name=args.map,
            enemy_race=args.enemy_race,
            difficulty=args.difficulty,
            realtime=args.realtime,
            max_game_steps=0,
            human_vs_ai=args.human,
            backend=eff_backend,
            onnx_path=args.onnx_path,
            greedy=args.greedy,
            temperature=args.temperature,
            seed=args.seed if args.seed != 42 else None,
        )
    else:
        run_lan_benchmark(args.rpi_ip, args.port, steps=args.steps)
