@echo off
title Subir modelo V2 Hailo-8 a Raspberry Pi 5
cd /d "%~dp0"
if exist ".env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do set "%%A=%%B"
)
if not defined RPI_IP set "RPI_IP=192.168.50.7"
if not defined RPI_USER set "RPI_USER=rp5"
echo ============================================================================
echo   Transfiriendo binario sc2_v2_agent.hef y servidor V2 a Raspberry Pi 5
echo   Destino: %RPI_USER%@%RPI_IP%:~/sc2-hailo8-transformer/
echo ============================================================================
echo Ingresa la contrasena de %RPI_USER% si se te solicita:
echo.
ssh %RPI_USER%@%RPI_IP% "mkdir -p ~/sc2-hailo8-transformer/models ~/sc2-hailo8-transformer/src"
if exist "models\sc2_v2_agent.hef" (
    scp "models\sc2_v2_agent.hef" %RPI_USER%@%RPI_IP%:~/sc2-hailo8-transformer/models/sc2_v2_agent.hef
) else (
    echo [Aviso] models\sc2_v2_agent.hef no encontrado aun; omitiendo .hef.
)
if exist "models\sc2_v2_actor.onnx" (
    scp "models\sc2_v2_actor.onnx" %RPI_USER%@%RPI_IP%:~/sc2-hailo8-transformer/models/sc2_v2_actor.onnx
)
scp "src\__init__.py" %RPI_USER%@%RPI_IP%:~/sc2-hailo8-transformer/src/__init__.py
scp "src\config.py" %RPI_USER%@%RPI_IP%:~/sc2-hailo8-transformer/src/config.py
scp "src\rpi_hailo_server.py" %RPI_USER%@%RPI_IP%:~/sc2-hailo8-transformer/src/rpi_hailo_server.py
echo.
echo ============================================================================
echo   Transferencia V2 finalizada.
echo   Inicia en RPi5 con: python3 -m src.rpi_hailo_server --port 5555
echo ============================================================================
pause
