"""
Política local FP32 en CPU mediante ONNX Runtime (C8).
Expone exactamente la misma interfaz que `SC2V2LANClient` para recolectar
rollouts PPO y evaluar en el PC Windows sin depender de la Raspberry Pi 5 / Hailo-8.
"""

import os
import time
from typing import Optional, Tuple

import numpy as np

from .config import (
    GLOBAL_DIM,
    GRID_H,
    GRID_W,
    MAP_CHANNELS,
    NUM_MACRO,
    NUM_MICRO,
    NUM_SPATIAL_CHANNELS,
    compute_file_sha1,
)


class LocalONNXPolicy:
    """Ejecutor local FP32 con ONNX Runtime (backend_code=3)."""

    def __init__(self, onnx_path: str = "models/sc2_v2_actor.onnx", intra_threads: int = 1):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(
                f"No existe el modelo ONNX '{onnx_path}' para el backend local. "
                "Entrena o exporta el modelo primero (train_bc / export_onnx)."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "Falta 'onnxruntime' en este entorno Python para usar '--backend local'. "
                "Instálalo con: pip install onnxruntime"
            ) from exc

        self.onnx_path = onnx_path
        self.backend_code = 3
        self.policy_hash_u64, self.policy_version = compute_file_sha1(onnx_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(intra_threads))
        sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        print(f"[PC V2 Local] ONNX Runtime cargado: {onnx_path} (ver={self.policy_version})")

    def request_logits(
        self,
        map_obs: np.ndarray,
        vec_obs: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]]:
        assert map_obs.shape == (1, MAP_CHANNELS, GRID_H, GRID_W)
        assert vec_obs.shape == (1, GLOBAL_DIM, 1, 1)

        t0 = time.perf_counter()
        outputs = self.session.run(
            ["macro_logits", "micro_logits", "spatial_logits"],
            {
                "map_tensor": np.ascontiguousarray(map_obs, dtype=np.float32),
                "global_vec": np.ascontiguousarray(vec_obs, dtype=np.float32),
            },
        )
        infer_ms = float((time.perf_counter() - t0) * 1000.0)
        macro_l = np.asarray(outputs[0], dtype=np.float32).reshape(NUM_MACRO).copy()
        micro_l = np.asarray(outputs[1], dtype=np.float32).reshape(NUM_MICRO).copy()
        spatial_l = np.asarray(outputs[2], dtype=np.float32).reshape(NUM_SPATIAL_CHANNELS, GRID_H, GRID_W).copy()
        return macro_l, micro_l, spatial_l, infer_ms, self.backend_code

    def close(self):
        pass
