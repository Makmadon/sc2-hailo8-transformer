@echo off
title SC2 Hailo-8 V2 RL Local FP32 Collector (2 Workers - C8)
cd /d "%~dp0"
echo ============================================================================
echo   Recoleccion RL PPO V2 en Paralelo - Actor Local FP32 (ONNX Runtime)
echo   Guardando rollouts en: models\sc2_v2_rollouts.npz
echo ============================================================================
py -3.12 -u -m src.pc_sc2_client --collect-rl --backend local --episodes 40 --workers 2 --difficulty Easy --temperature 1.0 --max-steps 2400
pause
