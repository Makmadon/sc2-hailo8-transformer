"""
Suite de verificación local V2 (sin necesidad de StarCraft II ni NPU Hailo-8).
Se adapta automáticamente al entorno:
  - En Windows SC2 (burnysc2 + numpy, sin torch/onnx): valida módulos cliente, masking NumPy,
    coherencia temperatura/log-prob (C6), fallo LAN -> None (C4), truncación/lock rollouts (C3/C5),
    parser offline, proyecciones 32x32 y protocolo TCP binario v3 multihilo (C3/C9).
  - En WSL/Linux/Colab (torch + onnx + onnxruntime): además valida SC2HailoV2Actor/Critic,
    canales espaciales condicionados (C9), GAE con truncación (C5), old_lp FP32 + eval() en PPO (C1/C2),
    filtrado on-policy y archivado (C3), LocalONNXPolicy (C8) y servidor con motor ORT.
"""

import argparse
import importlib.util
import os
import socket
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np

from .config import (
    GLOBAL_DIM,
    GRID_H,
    GRID_W,
    MAP_BYTES,
    MAP_CHANNELS,
    NUM_MACRO,
    NUM_MICRO,
    NUM_SPATIAL_CHANNELS,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    REQ_BYTES,
    REQ_HEADER_BYTES,
    REQ_HEADER_FMT,
    RESP_HEADER_BYTES,
    RESP_HEADER_FMT,
    RESP_TOTAL_BYTES,
    SPATIAL_CELLS,
    SPATIAL_BUILD_MASKED_MACRO_IDS,
    SPATIAL_MACRO_CHANNEL,
    SPATIAL_MACRO_IDS,
    SPATIAL_MICRO_IDS,
    V2Config,
    compute_file_sha1,
)
from .features import EpisodeTrackerV2, grid_to_world, world_to_grid
from .pc_sc2_client import SC2V2LANClient, _masked_softmax_sample, append_v2_rollouts
from .replay_dataset import parse_sc2_dynamics_terran_v2


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def test_core_sc2_client_and_parser(tmpdir: str):
    print("[Core 1/3] Verificando config v3, masking/temperatura (C6), rollouts C3/C5 y parser...")
    assert PROTOCOL_VERSION == 3
    assert NUM_SPATIAL_CHANNELS == 23
    assert REQ_BYTES == MAP_BYTES + GLOBAL_DIM * 4
    assert RESP_TOTAL_BYTES == RESP_HEADER_BYTES + (NUM_MACRO + NUM_MICRO + NUM_SPATIAL_CHANNELS * SPATIAL_CELLS) * 4

    bounds = (10.0, 12.0, 128.0, 128.0)
    wx, wy = grid_to_world(16, 8, bounds)
    gx, gy = world_to_grid(SimpleNamespace(x=wx, y=wy), bounds)
    assert (gx, gy) == (16, 8), f"Idempotencia fallida: {(gx, gy)}"

    tracker = EpisodeTrackerV2()
    tracker.update_action(macro_id=3, micro_id=4)
    assert tracker.steps_since_attack == 0 and tracker.ema_econ > 0.0 and tracker.ema_combat > 0.0
    tracker.update_action(macro_id=0, micro_id=0)
    assert tracker.steps_since_attack == 1

    # C6: Verificar que _masked_softmax_sample retorna el log_prob bajo la temperatura real de muestreo
    rng = np.random.default_rng(7)
    logits = np.array([1.0, 2.0, 1e6, -3.0], dtype=np.float32)
    mask = np.array([True, True, False, False], dtype=bool)
    temp = 2.0
    masked_expected = np.array([1.0, 2.0, -1e9, -1e9], dtype=np.float64) / temp
    shifted = masked_expected - np.max(masked_expected)
    expected_lps = shifted - np.log(np.sum(np.exp(shifted)))
    for _ in range(25):
        act, lp = _masked_softmax_sample(logits, mask, rng, temperature=temp, greedy=False)
        assert act in (0, 1), f"Acción inválida seleccionada a pesar de máscara: {act}"
        assert abs(lp - float(expected_lps[act])) < 1e-6, f"Mismatch temperatura/log_prob: {lp} vs {expected_lps[act]}"

    g_act, g_lp = _masked_softmax_sample(logits, mask, rng, temperature=2.0, greedy=True)
    assert g_act == 1 and g_lp < 0.0

    # Fase 1.2 + C3 + C5: append_v2_rollouts sin recorte (max_steps=0) y recorte exacto en fronteras
    rollout_file = os.path.join(tmpdir, "rollouts.npz")
    ep1 = {
        "map_obs": np.full((4, MAP_CHANNELS, GRID_H, GRID_W), 0.1, dtype=np.float32),
        "vec_obs": np.zeros((4, GLOBAL_DIM, 1, 1), dtype=np.float32),
        "macro_mask": np.ones((4, NUM_MACRO), dtype=bool),
        "micro_mask": np.ones((4, NUM_MICRO), dtype=bool),
        "macro_id": np.zeros(4, dtype=np.int64),
        "micro_id": np.zeros(4, dtype=np.int64),
        "macro_xy": np.zeros(4, dtype=np.int64),
        "micro_xy": np.zeros(4, dtype=np.int64),
        "behav_lp_macro": np.full(4, -1.0, dtype=np.float32),
        "behav_lp_micro": np.full(4, -1.0, dtype=np.float32),
        "behav_lp_s_macro": np.full(4, -6.9, dtype=np.float32),
        "behav_lp_s_micro": np.full(4, -6.9, dtype=np.float32),
        "rewards": np.ones(4, dtype=np.float32),
        "dones": np.array([False, False, False, False], dtype=bool),
        "truncated": np.array([False, False, False, True], dtype=bool),
        "backend_code": np.full(4, 3, dtype=np.int32),
        "policy_version": np.full(4, "ver_ep1", dtype="U16"),
        "trunc_final_map": np.full((1, MAP_CHANNELS, GRID_H, GRID_W), 0.5, dtype=np.float32),
        "trunc_final_vec": np.full((1, GLOBAL_DIM, 1, 1), 0.5, dtype=np.float32),
    }
    ep2 = {**ep1, "trunc_final_map": np.full((1, MAP_CHANNELS, GRID_H, GRID_W), 0.9, dtype=np.float32)}
    n_total = append_v2_rollouts(ep1, ep_won=0, rollout_path=rollout_file, max_steps=0)
    assert n_total == 4
    n_total = append_v2_rollouts(ep2, ep_won=1, rollout_path=rollout_file, max_steps=0)
    assert n_total == 8
    with np.load(rollout_file) as saved:
        assert int(saved["truncated"].sum()) == len(saved["trunc_final_map"]) == 2
        assert len(saved["ep_wins"]) == 2 and saved["ep_wins"].tolist() == [0, 1]
        assert np.allclose(saved["trunc_final_map"][0], 0.5)
        assert np.allclose(saved["trunc_final_map"][1], 0.9)

    ep3 = {**ep1, "trunc_final_map": np.full((1, MAP_CHANNELS, GRID_H, GRID_W), 0.7, dtype=np.float32)}
    n_total = append_v2_rollouts(ep3, ep_won=0, rollout_path=rollout_file, max_steps=8)
    assert n_total == 8, f"Se esperaba recorte en frontera completa (8 pasos), obtenido {n_total}"
    with np.load(rollout_file) as saved:
        assert int(saved["truncated"].sum()) == len(saved["trunc_final_map"]) == 2
        assert len(saved["ep_wins"]) == 2 and saved["ep_wins"].tolist() == [1, 0]
        assert np.allclose(saved["trunc_final_map"][0], 0.9)
        assert np.allclose(saved["trunc_final_map"][1], 0.7)

    # Fase 2.2: Instrumentación ligera de TerranActionExecutorV2
    import asyncio
    from .actions import TerranActionExecutorV2

    exec_v2 = TerranActionExecutorV2()

    class _MockBuildBot:
        def __init__(self):
            self.calls = 0

        async def build(self, unit_type, **kwargs):
            self.calls += 1
            return self.calls == 1

    mb = _MockBuildBot()
    assert asyncio.run(exec_v2._attempt_build(mb, "BARRACKS", near=(10, 10))) is True
    assert asyncio.run(exec_v2._attempt_build(mb, "SUPPLYDEPOT", near=(10, 10))) is False
    wx_snap, wy_snap = grid_to_world(20, 12, bounds)
    snap_d = exec_v2.record_snap(16, 12, SimpleNamespace(x=wx_snap, y=wy_snap), bounds)
    assert abs(snap_d - 4.0) < 1e-4
    exec_m = exec_v2.get_metrics()
    assert abs(exec_m["build_fail_rate"] - 0.5) < 1e-6
    assert abs(exec_m["spatial_snap_dist_cells"] - 4.0) < 1e-4

    # Verificar parser Terran offline
    sample = (
        "#### Current Observation:\n"
        "Race: Terran | Enemy Race: Zerg | Time: 03:15\n"
        "Minerals: 250 (+420/min) | Gas: 100 (+180/min)\n"
        "Supply: 32/46 (Army: 12, Workers: 20)\n"
        "Own Units: SCV(20), Marine(8), Marauder(2), CommandCenter(2), Barracks(2), SupplyDepot(3)\n"
        "Enemy Units: Zergling(10) at (40, 42)\n"
        "#### Action Sequence:\n"
        "Build Barracks at (18, 22)\n"
    )
    parsed = parse_sc2_dynamics_terran_v2(sample)
    assert parsed is not None
    assert parsed["map_obs"].shape == (MAP_CHANNELS, GRID_H, GRID_W)
    assert parsed["vec_obs"].shape == (GLOBAL_DIM, 1, 1)
    assert bool(parsed["macro_mask"][parsed["macro_id"]]) is True
    assert bool(parsed["micro_mask"][parsed["micro_id"]]) is True
    print("  OK | Config v3, temperatura/log_prob C6, lock/truncación C3/C5 y parser verificados.")


def test_wire_protocol_mock_tcp():
    print("[Core 2/3] Verificando protocolo TCP binario v3 y fallo LAN -> None (C4)...")
    from .rpi_hailo_server import _recv_exact

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    mock_hash_u64 = 0xCAFEBABE12345678

    def _mock_worker(conn: socket.socket):
        with conn:
            while True:
                raw = _recv_exact(conn, REQ_HEADER_BYTES + REQ_BYTES)
                if not raw:
                    break
                magic, proto_ver = struct.unpack(REQ_HEADER_FMT, raw[:REQ_HEADER_BYTES])
                assert magic == PROTOCOL_MAGIC and proto_ver == PROTOCOL_VERSION
                m = np.frombuffer(
                    raw, dtype=np.float32, count=MAP_CHANNELS * GRID_H * GRID_W, offset=REQ_HEADER_BYTES
                )
                v = np.frombuffer(
                    raw, dtype=np.float32, count=GLOBAL_DIM, offset=REQ_HEADER_BYTES + MAP_BYTES
                )
                macro_l = np.full(NUM_MACRO, float(v[0]), dtype=np.float32)
                micro_l = np.full(NUM_MICRO, float(v[1]), dtype=np.float32)
                spatial_l = np.full((NUM_SPATIAL_CHANNELS, GRID_H, GRID_W), float(m[0]), dtype=np.float32)
                header = struct.pack(RESP_HEADER_FMT, PROTOCOL_MAGIC, PROTOCOL_VERSION, 99, 0.25, mock_hash_u64)
                conn.sendall(header + macro_l.tobytes() + micro_l.tobytes() + spatial_l.tobytes())

    def _accept_loop():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=_mock_worker, args=(conn,), daemon=True).start()

    threading.Thread(target=_accept_loop, daemon=True).start()
    try:
        map_in = np.full((1, MAP_CHANNELS, GRID_H, GRID_W), 0.375, dtype=np.float32)
        vec_in = np.zeros((1, GLOBAL_DIM, 1, 1), dtype=np.float32)
        vec_in[0, 0, 0, 0] = 1.25
        vec_in[0, 1, 0, 0] = -0.5

        c1 = SC2V2LANClient("127.0.0.1", port=port, timeout=5.0)
        c2 = SC2V2LANClient("127.0.0.1", port=port, timeout=5.0)
        try:
            res1 = c1.request_logits(map_in, vec_in)
            res2 = c2.request_logits(map_in, vec_in)
            assert res1 is not None and res2 is not None
            ml, mil, spl, npu_ms, bcode = res1
            ml2, mil2, spl2, _, bcode2 = res2
            assert c1.policy_version == f"{mock_hash_u64:016x}"
            assert spl.shape == (NUM_SPATIAL_CHANNELS, GRID_H, GRID_W)
            assert bcode == 99 and bcode2 == 99 and abs(npu_ms - 0.25) < 1e-4
            assert np.allclose(ml, 1.25) and np.allclose(mil, -0.5) and np.allclose(spl, 0.375)
            assert np.allclose(ml2, 1.25) and np.allclose(mil2, -0.5) and np.allclose(spl2, 0.375)
        finally:
            c2.close()

        # C4: Cerrar servidor y verificar que request_logits retorna None en lugar de logits en cero
        srv.close()
        time.sleep(0.05)
        c1.close()
        try:
            # Reconexión fallida controlada sobre un socket desconectado en un servidor que corta
            drop_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            drop_srv.bind(("127.0.0.1", 0))
            drop_srv.listen(4)
            dport = drop_srv.getsockname()[1]

            def _drop_loop():
                while True:
                    try:
                        dconn, _ = drop_srv.accept()
                        dconn.close()
                    except OSError:
                        break

            threading.Thread(target=_drop_loop, daemon=True).start()
            cdrop = SC2V2LANClient("127.0.0.1", port=dport, timeout=1.0)
            drop_res = cdrop.request_logits(map_in, vec_in)
            assert drop_res is None, f"Se esperaba None ante corte de servidor, obtenido: {drop_res}"
            cdrop.close()
            drop_srv.close()
        finally:
            pass
        print("  OK | Protocolo TCP binario v3 (65,800B -> 94,392B) y C4 (fallo LAN -> None) verificados.")
    finally:
        try:
            srv.close()
        except OSError:
            pass
        time.sleep(0.05)


def test_compile_script_import():
    print("[Core 3/3] Verificando importación de compilador HEF y rutas V2...")
    from .compile_hef import get_default_paths

    paths = get_default_paths()
    assert paths["onnx"].endswith("sc2_v2_actor.onnx")
    assert paths["hef"].endswith("sc2_v2_agent.hef")
    assert paths["calib"].endswith("sc2_v2_calib.npz")
    assert V2Config().gamma == 0.995
    print("  OK | compile_hef.get_default_paths() y gamma=0.995 (C10) verificados.")


def _make_synthetic_transitions(n: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    map_obs = rng.uniform(0.0, 1.0, size=(n, MAP_CHANNELS, GRID_H, GRID_W)).astype(np.float32)
    vec_obs = rng.uniform(0.0, 1.0, size=(n, GLOBAL_DIM, 1, 1)).astype(np.float32)
    macro_mask = np.zeros((n, NUM_MACRO), dtype=bool)
    micro_mask = np.zeros((n, NUM_MICRO), dtype=bool)
    macro_mask[:, 0] = True
    micro_mask[:, 0] = True

    sp_macro_list = sorted(SPATIAL_MACRO_IDS)
    sp_micro_list = sorted(SPATIAL_MICRO_IDS)

    macro_id = np.zeros(n, dtype=np.int64)
    micro_id = np.zeros(n, dtype=np.int64)
    for i in range(n):
        m_choice = int(rng.choice([0, 1, 2, sp_macro_list[0], sp_macro_list[1]]))
        mi_choice = int(rng.choice([0, 7, sp_micro_list[0], sp_micro_list[1]]))
        macro_id[i] = m_choice
        micro_id[i] = mi_choice
        macro_mask[i, m_choice] = True
        micro_mask[i, mi_choice] = True

    macro_xy = rng.integers(0, SPATIAL_CELLS, size=n, dtype=np.int64)
    micro_xy = rng.integers(0, SPATIAL_CELLS, size=n, dtype=np.int64)
    return map_obs, vec_obs, macro_mask, micro_mask, macro_id, micro_id, macro_xy, micro_xy


def test_torch_training_and_onnx(tmpdir: str, run_onnx: bool):
    import torch
    from .model import (
        SC2HailoV2Actor,
        SC2HailoV2Critic,
        apply_action_mask,
        build_spatial_channel_luts,
        compute_spatial_build_mask_np,
        compute_spatial_build_mask_torch,
        count_parameters,
        export_v2_to_onnx,
        masked_categorical_stats,
        masked_kl_divergence,
        select_spatial_channels,
    )
    from .train_bc import train_bc
    from .train_rl import compute_gae_returns, train_ppo_rl

    print("[Torch 1/3] Verificando Actor (23 canales C9), Critic, Masking y GAE truncado (C5)...")
    cfg = V2Config()
    actor = SC2HailoV2Actor(
        stem_channels=cfg.stem_channels,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        mlp_ratio=cfg.mlp_ratio,
        dropout=0.05,
    ).eval()
    critic = SC2HailoV2Critic().eval()

    n_params = count_parameters(actor)
    assert n_params < 600_000, f"Actor demasiado pesado: {n_params}"

    rng = np.random.default_rng(123)
    map_np = rng.normal(size=(2, MAP_CHANNELS, GRID_H, GRID_W)).astype(np.float32)
    vec_np = rng.normal(size=(2, GLOBAL_DIM, 1, 1)).astype(np.float32)

    with torch.no_grad():
        m_pt1, mi_pt1, sp_pt1 = actor(torch.from_numpy(map_np), torch.from_numpy(vec_np))
        m_pt2, mi_pt2, sp_pt2 = actor(torch.from_numpy(map_np), torch.from_numpy(vec_np))
        v_pt = critic(torch.from_numpy(map_np), torch.from_numpy(vec_np))

    assert m_pt1.shape == (2, NUM_MACRO, 1, 1)
    assert mi_pt1.shape == (2, NUM_MICRO, 1, 1)
    assert sp_pt1.shape == (2, NUM_SPATIAL_CHANNELS, GRID_H, GRID_W)
    assert v_pt.shape == (2,)
    # C2: Determinismo en eval() incluso con dropout=0.05
    assert torch.allclose(m_pt1, m_pt2) and torch.allclose(sp_pt1, sp_pt2)

    # C9: Verificar que select_spatial_channels selecciona estrictamente el canal de la acción
    m_lut, mi_lut = build_spatial_channel_luts(torch.device("cpu"))
    sp_test = torch.zeros(1, NUM_SPATIAL_CHANNELS, GRID_H, GRID_W)
    target_act = sorted(SPATIAL_MACRO_IDS)[2]
    target_ch = SPATIAL_MACRO_CHANNEL[target_act]
    other_ch = (target_ch + 1) % len(SPATIAL_MACRO_IDS)
    sp_test[0, target_ch, 3, 4] = 5.0
    sm_a, _ = select_spatial_channels(sp_test, torch.tensor([target_act]), torch.tensor([0]), m_lut, mi_lut)
    sp_test_other = sp_test.clone()
    sp_test_other[0, other_ch, 3, 4] = -9.0
    sm_b, _ = select_spatial_channels(sp_test_other, torch.tensor([target_act]), torch.tensor([0]), m_lut, mi_lut)
    assert torch.allclose(sm_a, sm_b), "El canal no seleccionado afectó al heatmap condicionado!"

    logits = torch.tensor([[1.0, 2.0, 1e5, 0.5]])
    ref_logits = torch.tensor([[0.5, 1.5, -1e5, 0.5]])
    mask = torch.tensor([[True, True, False, True]])
    assert apply_action_mask(logits, mask)[0, 2].item() < -1e8
    lp, ent = masked_categorical_stats(logits, torch.tensor([1]), mask)
    kl = masked_kl_divergence(logits, ref_logits, mask)
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all() and kl.item() < 1.0

    # Fase 2.1: kl_spatial no produce gradientes en canales no seleccionados ni en pasos MACRO_NO_OP
    sp_theta = torch.randn(2, NUM_SPATIAL_CHANNELS, GRID_H, GRID_W, requires_grad=True)
    sp_ref = torch.randn(2, NUM_SPATIAL_CHANNELS, GRID_H, GRID_W)
    sm_noop, _ = select_spatial_channels(sp_theta, torch.tensor([0, 0]), torch.tensor([0, 0]), m_lut, mi_lut)
    rsm_noop, _ = select_spatial_channels(sp_ref, torch.tensor([0, 0]), torch.tensor([0, 0]), m_lut, mi_lut)
    masked_kl_divergence(sm_noop, rsm_noop, sample_weights=torch.zeros(2)).backward()
    assert float(sp_theta.grad.abs().max().item()) == 0.0, "kl_spatial generó gradientes en MACRO_NO_OP!"

    sp_theta2 = torch.randn(1, NUM_SPATIAL_CHANNELS, GRID_H, GRID_W, requires_grad=True)
    sp_act_id = sorted(SPATIAL_MACRO_IDS)[0]
    sp_ch = SPATIAL_MACRO_CHANNEL[sp_act_id]
    sm_sel, _ = select_spatial_channels(sp_theta2, torch.tensor([sp_act_id]), torch.tensor([0]), m_lut, mi_lut)
    rsm_sel, _ = select_spatial_channels(sp_ref[:1], torch.tensor([sp_act_id]), torch.tensor([0]), m_lut, mi_lut)
    masked_kl_divergence(sm_sel, rsm_sel, sample_weights=torch.ones(1)).backward()
    grad_other = torch.cat([sp_theta2.grad[:, :sp_ch], sp_theta2.grad[:, sp_ch + 1:]], dim=1)
    assert float(grad_other.abs().max().item()) == 0.0, "kl_spatial filtró gradientes a canales no seleccionados!"

    # C5: GAE terminado vs truncado con bootstrapping V(s_T)
    rewards = np.array([0.0, 1.0, 0.0, 0.5], dtype=np.float32)
    dones = np.array([False, True, False, False], dtype=bool)
    truncated = np.array([False, False, False, True], dtype=bool)
    values = np.zeros(4, dtype=np.float32)
    trunc_v = np.array([10.0], dtype=np.float32)
    adv, ret = compute_gae_returns(
        rewards, dones, values, gamma=0.99, gae_lambda=0.95, truncated=truncated, trunc_next_values=trunc_v
    )
    assert np.isfinite(adv).all()
    assert abs(ret[3] - (0.5 + 0.99 * 10.0)) < 1e-4, f"GAE truncado no hizo bootstrapping: {ret[3]}"
    assert abs(ret[1] - 1.0) < 1e-4, f"GAE de episodio terminado contaminado por el siguiente: {ret[1]}"
    print(f"  OK | Actor={n_params:,} params | 23ch C9 + Masking + eval() C2 + GAE truncado C5 verificados.")

    print("[Torch 2/3] Verificando BC -> C1 (ratio=1.0 con behav_lp perturbado) -> C3 (versionado/archivado)...")
    tmp_cfg = V2Config(
        calib_samples=16,
        actor_weights=os.path.join(tmpdir, "sc2_v2_actor.pth"),
        bc_anchor_weights=os.path.join(tmpdir, "sc2_v2_bc_anchor.pth"),
        critic_weights=os.path.join(tmpdir, "sc2_v2_critic.pth"),
        onnx_path=os.path.join(tmpdir, "sc2_v2_actor.onnx"),
        calib_path=os.path.join(tmpdir, "sc2_v2_calib.npz"),
        rollout_path=os.path.join(tmpdir, "sc2_v2_rollouts.npz"),
        bc_dataset_path=os.path.join(tmpdir, "sc2_v2_bc_dataset.npz"),
        policy_version_path=os.path.join(tmpdir, "sc2_v2_policy_version.json"),
        rollouts_archive_dir=os.path.join(tmpdir, "rollouts_archive"),
        rl_history_path=os.path.join(tmpdir, "rl_history.jsonl"),
        eval_history_path=os.path.join(tmpdir, "eval_history.jsonl"),
        live_log_path=os.path.join(tmpdir, "rl_live_progress.log"),
    )

    m_obs, v_obs, mm, mim, mid, miid, mxy, mixy = _make_synthetic_transitions(48, seed=11)
    np.savez_compressed(
        tmp_cfg.bc_dataset_path,
        map_obs=m_obs, vec_obs=v_obs, macro_mask=mm, micro_mask=mim,
        macro_id=mid, micro_id=miid, macro_xy=mxy, micro_xy=mixy,
    )
    train_bc(
        dataset_path=tmp_cfg.bc_dataset_path, epochs=2, batch_size=16, lr=5e-4,
        device_arg="cpu", cpu_threads=2, num_workers=0, export_onnx=run_onnx, cfg=tmp_cfg,
    )
    assert os.path.exists(tmp_cfg.actor_weights) and os.path.exists(tmp_cfg.bc_anchor_weights)
    with open(tmp_cfg.bc_anchor_weights, "rb") as f:
        anchor_before = f.read()

    _, cur_onnx_ver = compute_file_sha1(tmp_cfg.onnx_path)
    rm_obs, rv_obs, rmm, rmim, rmid, rmiid, rmxy, rmixy = _make_synthetic_transitions(32, seed=29)
    dones_rl = np.zeros(32, dtype=bool)
    dones_rl[15] = True
    trunc_rl = np.zeros(32, dtype=bool)
    trunc_rl[31] = True
    pver_arr = np.array(["stale_ver_000001"] * 8 + [cur_onnx_ver] * 24, dtype="U16")
    bcode_arr = np.full(32, 3 if run_onnx else 1, dtype=np.int32)

    np.savez_compressed(
        tmp_cfg.rollout_path,
        map_obs=rm_obs, vec_obs=rv_obs, macro_mask=rmm, micro_mask=rmim,
        macro_id=rmid, micro_id=rmiid, macro_xy=rmxy, micro_xy=rmixy,
        behav_lp_macro=np.full(32, -2.5, dtype=np.float32),  # C1: perturbado respecto a FP32
        behav_lp_micro=np.full(32, -2.0, dtype=np.float32),
        behav_lp_s_macro=np.full(32, -7.5, dtype=np.float32),
        behav_lp_s_micro=np.full(32, -7.5, dtype=np.float32),
        rewards=np.linspace(-0.05, 0.25, 32, dtype=np.float32),
        dones=dones_rl,
        truncated=trunc_rl,
        trunc_final_map=rm_obs[-1:],
        trunc_final_vec=rv_obs[-1:],
        backend_code=bcode_arr,
        policy_version=pver_arr,
        ep_wins=np.array([1, 0], dtype=np.int64),
    )

    # C1 + C2: Con ppo_epochs=1 y actor_lr=0.0, ratio debe ser exactamente 1.0 y clip_fraction == 0
    from dataclasses import replace
    import shutil
    zero_pv_path = os.path.join(tmpdir, "policy_ver_zero.json")
    if os.path.exists(tmp_cfg.policy_version_path):
        shutil.copy2(tmp_cfg.policy_version_path, zero_pv_path)
    tmp_cfg_zero = replace(
        tmp_cfg,
        policy_version_path=zero_pv_path,
        rl_history_path=os.path.join(tmpdir, "rl_history_zero.jsonl"),
    )
    res_zero_lr = train_ppo_rl(
        rollout_path=tmp_cfg.rollout_path, ppo_epochs=1, critic_epochs=1, batch_size=24,
        actor_lr=0.0, critic_lr=5e-4, device_arg="cpu", cpu_threads=2,
        export_onnx=False, archive_rollouts=False, cfg=tmp_cfg_zero,
    )
    assert res_zero_lr["samples"] == 24, f"C3 no filtró las 8 muestras antiguas: {res_zero_lr['samples']}"
    assert res_zero_lr["critic_reset"] is True
    assert res_zero_lr["critic_epochs_ran"] >= 16
    assert np.isfinite(res_zero_lr["ev_before"]) and np.isfinite(res_zero_lr["ev_after"]) and np.isfinite(res_zero_lr["v_mc_bias"])
    assert abs(res_zero_lr["first_batch_ratio_mean"] - 1.0) < 1e-5, (
        f"Ratio inicial != 1.0 con lr=0: {res_zero_lr['first_batch_ratio_mean']}"
    )
    assert "ev_mc" in res_zero_lr and np.isfinite(res_zero_lr["ev_mc"])

    # P0: Verificar GroupNorm exclusivo en Critic, BatchNorm2d intacto en Actor y paridad de máscara espacial
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in actor.modules())
    critic_chk = SC2HailoV2Critic()
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in critic_chk.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in critic_chk.modules())
    sp_m_ids_t = torch.tensor(sorted(SPATIAL_BUILD_MASKED_MACRO_IDS), dtype=torch.long)
    test_map_np = np.zeros((1, MAP_CHANNELS, GRID_H, GRID_W), dtype=np.float32)
    test_map_np[0, 14, 5, 5] = 0.8
    test_map_np[0, 15, 5, 5] = 1.0
    np_mask = compute_spatial_build_mask_np(test_map_np)
    t_mask_build = compute_spatial_build_mask_torch(
        torch.from_numpy(test_map_np), torch.tensor([4], dtype=torch.long), sp_m_ids_t
    )
    t_mask_other = compute_spatial_build_mask_torch(
        torch.from_numpy(test_map_np), torch.tensor([0], dtype=torch.long), sp_m_ids_t
    )
    assert np.array_equal(np_mask, t_mask_build[0].numpy())
    assert int(np_mask.sum()) == 1 and bool(t_mask_other.all())
    assert res_zero_lr["first_batch_clip_fraction"] == 0.0, (
        f"clip_fraction != 0 con lr=0: {res_zero_lr['first_batch_clip_fraction']}"
    )
    for h_name, h_ratio in res_zero_lr["first_batch_ratios"].items():
        assert abs(h_ratio - 1.0) < 1e-5, f"Ratio inicial != 1.0 en cabeza {h_name}: {h_ratio}"
    for h_name, h_clip in res_zero_lr["first_batch_clips"].items():
        assert h_clip == 0.0, f"Clip != 0 en cabeza {h_name} con lr=0: {h_clip}"

    # Paso real de entrenamiento PPO + archivado C3
    res_real = train_ppo_rl(
        rollout_path=tmp_cfg.rollout_path, ppo_epochs=2, critic_epochs=2, batch_size=16,
        actor_lr=1e-4, critic_lr=5e-4, device_arg="cpu", cpu_threads=2,
        export_onnx=run_onnx, archive_rollouts=True, cfg=tmp_cfg,
    )
    assert res_real["samples"] == 24
    assert not os.path.exists(tmp_cfg.rollout_path), "C3: El buffer consumido no fue archivado!"
    assert len(os.listdir(tmp_cfg.rollouts_archive_dir)) >= 1
    assert os.path.exists(tmp_cfg.critic_weights)
    with open(tmp_cfg.bc_anchor_weights, "rb") as f:
        assert f.read() == anchor_before, "El entrenamiento RL modificó el ancla BC!"

    # Fase 1.1: Verificar conservación de crítico con mismo esquema y auto-reset al cambiar REWARD_SCHEMA_VERSION
    _, cur_onnx_ver2 = compute_file_sha1(tmp_cfg.onnx_path)
    pver_keep = np.full(32, cur_onnx_ver2 if cur_onnx_ver2 != "0" * 16 else "ver_keep", dtype="U16")
    np.savez_compressed(
        tmp_cfg.rollout_path,
        map_obs=rm_obs, vec_obs=rv_obs, macro_mask=rmm, micro_mask=rmim,
        macro_id=rmid, micro_id=rmiid, macro_xy=rmxy, micro_xy=rmixy,
        behav_lp_macro=np.full(32, -2.5, dtype=np.float32),
        behav_lp_micro=np.full(32, -2.0, dtype=np.float32),
        behav_lp_s_macro=np.full(32, -7.5, dtype=np.float32),
        behav_lp_s_micro=np.full(32, -7.5, dtype=np.float32),
        rewards=np.linspace(-0.05, 0.25, 32, dtype=np.float32),
        dones=dones_rl,
        truncated=trunc_rl,
        trunc_final_map=rm_obs[-1:],
        trunc_final_vec=rv_obs[-1:],
        backend_code=bcode_arr,
        policy_version=pver_keep,
        ep_wins=np.array([1, 0], dtype=np.int64),
    )
    res_keep = train_ppo_rl(
        rollout_path=tmp_cfg.rollout_path, ppo_epochs=1, critic_epochs=2, batch_size=32,
        actor_lr=0.0, critic_lr=5e-4, device_arg="cpu", cpu_threads=2,
        export_onnx=False, archive_rollouts=False, cfg=tmp_cfg,
    )
    assert res_keep["critic_reset"] is False, "El crítico se reseteó sin cambio de reward_schema_version!"

    tmp_cfg_schema = replace(tmp_cfg, reward_schema_version=tmp_cfg.reward_schema_version + 1)
    # Limpiar trained_versions del meta para re-usar el mismo buffer sintético al probar cambio de esquema
    from .config import load_policy_version_meta, save_policy_version_meta
    m_meta = load_policy_version_meta(tmp_cfg.policy_version_path)
    m_meta["trained_versions"] = []
    save_policy_version_meta(tmp_cfg.policy_version_path, m_meta)
    res_schema_reset = train_ppo_rl(
        rollout_path=tmp_cfg.rollout_path, ppo_epochs=1, critic_epochs=2, batch_size=32,
        actor_lr=0.0, critic_lr=5e-4, device_arg="cpu", cpu_threads=2,
        export_onnx=False, archive_rollouts=True, cfg=tmp_cfg_schema,
    )
    assert res_schema_reset["critic_reset"] is True, "Cambio de REWARD_SCHEMA_VERSION no disparó auto-reset del crítico!"

    # C3: Ejecutar train_rl por segunda vez sin recolectar debe fallar claramente
    failed_empty = False
    try:
        train_ppo_rl(rollout_path=tmp_cfg.rollout_path, cfg=tmp_cfg)
    except FileNotFoundError:
        failed_empty = True
    assert failed_empty, "C3: La segunda ejecución sin recolectar debería fallar!"
    print("  OK | C1 (ratio=1.0), C2 (eval()), C3 (filtro versión + archivo) y ancla KL verificados.")

    if run_onnx:
        import onnx
        import onnxruntime as ort
        from .local_policy import LocalONNXPolicy
        from .rpi_hailo_server import Hailo8V2InferenceEngine, handle_client

        print("[Torch/ONNX 3/3] Verificando exportación ONNX, LocalONNXPolicy (C8) y servidor TCP v3...")
        onnx_path = tmp_cfg.onnx_path
        export_v2_to_onnx(actor, onnx_path=onnx_path, opset_version=cfg.onnx_opset)
        onnx.checker.check_model(onnx.load(onnx_path))

        local_pol = LocalONNXPolicy(onnx_path=onnx_path, intra_threads=1)
        lres = local_pol.request_logits(map_np[:1], vec_np[:1])
        assert lres is not None
        m_loc, mi_loc, sp_loc, loc_ms, loc_bcode = lres
        assert loc_bcode == 3 and loc_ms >= 0.0
        assert local_pol.policy_version == compute_file_sha1(onnx_path)[1]

        with torch.no_grad():
            m_ref, mi_ref, sp_ref = actor(torch.from_numpy(map_np[:1]), torch.from_numpy(vec_np[:1]))
        max_diff = max(
            float(np.max(np.abs(m_ref.numpy().reshape(-1) - m_loc))),
            float(np.max(np.abs(mi_ref.numpy().reshape(-1) - mi_loc))),
            float(np.max(np.abs(sp_ref.numpy().reshape(NUM_SPATIAL_CHANNELS, GRID_H, GRID_W) - sp_loc))),
        )
        assert max_diff < 1e-4, f"Divergencia PyTorch vs LocalONNXPolicy: {max_diff}"

        engine = Hailo8V2InferenceEngine(hef_path=os.path.join(tmpdir, "missing.hef"), onnx_path=onnx_path)
        assert engine.backend == "onnxruntime"
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]

        def _accept_loop():
            while True:
                try:
                    conn, addr = srv.accept()
                except OSError:
                    break
                threading.Thread(target=handle_client, args=(conn, addr, engine), daemon=True).start()

        threading.Thread(target=_accept_loop, daemon=True).start()
        try:
            ref_m, ref_mi, ref_sp = engine.infer_raw_logits(map_np[:1], vec_np[:1])
            c = SC2V2LANClient("127.0.0.1", port=port, timeout=5.0)
            try:
                cres = c.request_logits(map_np[:1], vec_np[:1])
                assert cres is not None
                ml, mil, spl, npu_ms, bcode = cres
            finally:
                c.close()
            assert bcode == 2 and npu_ms >= 0.0
            assert c.policy_version == engine.policy_version
            assert max(np.max(np.abs(ml - ref_m)), np.max(np.abs(mil - ref_mi)), np.max(np.abs(spl - ref_sp))) < 1e-5
            print(f"  OK | Paridad LocalONNX={max_diff:.2e} y TCP Hailo8V2InferenceEngine (ORT)={npu_ms:.2f}ms.")
        finally:
            srv.close()
            time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description="Verificación local SC2-Hailo8 V2")
    parser.add_argument("--require-all", action="store_true", help="Falla si faltan torch/onnx/onnxruntime")
    args = parser.parse_args()

    has_torch = _has_pkg("torch")
    has_onnx = _has_pkg("onnx") and _has_pkg("onnxruntime")

    with tempfile.TemporaryDirectory() as tmpdir:
        test_core_sc2_client_and_parser(tmpdir)
        test_wire_protocol_mock_tcp()
        test_compile_script_import()

        if has_torch:
            test_torch_training_and_onnx(tmpdir, run_onnx=has_onnx)
            if not has_onnx:
                msg = "[SKIPPED] Faltan 'onnx'/'onnxruntime': checks ONNX/ORT omitidos."
                print(msg)
                if args.require_all:
                    sys.exit(2)
        else:
            msg = "[SKIPPED] No hay 'torch' en este intérprete: checks Actor/Critic, BC, PPO y ONNX omitidos."
            print(msg)
            if args.require_all:
                sys.exit(2)

    print("\n✅ Verificación completada en este entorno.")


if __name__ == "__main__":
    main()
