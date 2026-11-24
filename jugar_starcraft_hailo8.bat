@echo off
title SC2 Hailo-8 V2 Terran Bot (Raspberry Pi)
cd /d "%~dp0"
if exist ".env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do set "%%A=%%B"
)
if not defined RPI_IP set "RPI_IP=192.168.50.7"
if not defined RPI_PORT set "RPI_PORT=5555"
echo ============================================================================
echo   Iniciando StarCraft II Terran Bot V2 conectado a Raspberry Pi 5 (%RPI_IP%:%RPI_PORT%)
echo ============================================================================
py -3.12 -m src.pc_sc2_client --play --rpi-ip %RPI_IP% --port %RPI_PORT% --map AbyssalReefLE --enemy-race Terran --difficulty Medium --realtime
pause
