@echo off
title SC2 Hailo-8 V2 RL Parallel Collector (2 Workers)
cd /d "%~dp0"
if exist ".env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do set "%%A=%%B"
)
if not defined RPI_IP set "RPI_IP=192.168.50.7"
if not defined RPI_PORT set "RPI_PORT=5555"
echo ============================================================================
echo   Recoleccion RL PPO V2 en Paralelo (2 Partidas simultaneas) - Hailo-8 NPU (%RPI_IP%:%RPI_PORT%)
echo   Guardando rollouts en: models\sc2_v2_rollouts.npz
echo ============================================================================
py -3.12 -u -m src.pc_sc2_client --collect-rl --episodes 60 --workers 2 --difficulty Easy --temperature 1.0 --rpi-ip %RPI_IP% --port %RPI_PORT%
pause
