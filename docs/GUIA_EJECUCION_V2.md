# Guía de Ejecución V2 — Pipeline Híbrido (Windows + Colab + CachyOS + RPi 5)

> [!IMPORTANT]
> **Dependencias por entorno (PC Windows vs WSL):**
> * Todos los cambios `C1–C11` de [PROPUESTA_CAMBIOS_V2_PPO.md](PROPUESTA_CAMBIOS_V2_PPO.md) ya están implementados.
> * Para `--backend local` (`src/local_policy.py`) en Windows Python 3.12 necesitas `onnxruntime`:
>   ```powershell
>   py -3.12 -m pip install onnxruntime
>   ```
> * Para ejecutar `src/train_rl.py` (o la suite completa `src.verify_v2 --require-all`), necesitas `torch` y `onnx`: puedes usar el entorno WSL ya existente (`~/hailo_dfc_venv/bin/python`) sobre este mismo directorio o instalar `torch onnx` en Python 3.12 de Windows.
> * **Recolección 100% Headless en WSL (sin ventanas de SC2):** está configurado un venv separado `~/sc2_wsl_venv` (`burnysc2` + `onnxruntime`) junto con `~/StarCraftII` (`SC2.4.10`, mapas enlazados desde Windows) para no interferir con las dependencias de `~/hailo_dfc_venv`.

---

## Mapa rápido de máquinas

| Máquina | Rol en el flujo |
| :--- | :--- |
| **PC Windows (i5-11400)** | Recolección SC2 (Teacher, RL, DAgger), entrenamiento PPO (Windows o WSL) y evaluación |
| **Google Colab (GPU)** | Preentrenamiento supervisado BC (`train_bc.py`) |
| **Laptop CachyOS (20 GB RAM)** | Compilación `ONNX -> HAR -> .hef` con Hailo DFC y subida a la RPi 5 |
| **Raspberry Pi 5 + Hailo-8** | Inferencia INT8 en tiempo real para benchmark FP32 vs INT8 y `--play` |

---

## Paso 0 — Verificación en entorno local (PC Windows / WSL)

1. Ejecutar la suite de pruebas:
   ```powershell
   # Checks Core + protocolo TCP v3 en Windows Python 3.12
   py -3.12 -m src.verify_v2
   ```
   ```bash
   # Suite completa (Core + Actor/Critic + BC + PPO + LocalONNXPolicy) en WSL Ubuntu-22.04
   wsl -d Ubuntu-22.04 -e bash -lc "cd /mnt/c/Users/Stalin/.gemini/antigravity/scratch/sc2-hailo8-transformer && ~/hailo_dfc_venv/bin/python -m src.verify_v2 --require-all"
   ```
2. Prueba de humo del ciclo RL local (requiere `onnxruntime` en Windows y un `models/sc2_v2_actor.onnx` válido; 2 partidas cortas → 1 época PPO):
   ```powershell
   py -3.12 -u -m src.pc_sc2_client --collect-rl --backend local --episodes 2 --workers 2 --max-steps 300 --temperature 1.0
   ```
   Luego entrenar 1 época (en WSL `~/hailo_dfc_venv/bin/python` o Windows si tienes `torch`):
   ```bash
   wsl -d Ubuntu-22.04 -e bash -lc "cd /mnt/c/Users/Stalin/.gemini/antigravity/scratch/sc2-hailo8-transformer && ~/hailo_dfc_venv/bin/python -u -m src.train_rl --epochs 1"
   ```
   **Qué comprobar en el log:** `[RL Diag C1]`, `Ratio: ~1.0000` y `Clip: 0.0%` si pruebas con `--lr 0`, archivo movido a `models/rollouts_archive/`, y `0` episodios descartados por timeout/backend.

---

## Paso 1 — Recolección de demostraciones Teacher para BC (PC Windows)

1. Ejecutar el recolector Teacher (2 workers en paralelo, dificultad `Medium`):
   ```powershell
   .\recolectar_teacher_bc.bat
   ```
   *(Equivalente directo:)*
   ```powershell
   py -3.12 -u -m src.pc_sc2_client --collect-teacher --episodes 20 --workers 2 --difficulty Medium --bc-dataset data/sc2_v2_bc_dataset.npz
   ```
2. *(Opcional)* Si tienes replays `.SC2Replay`, extraer muestras adicionales con `src/replay_dataset.py`.
3. **Archivo generado:** `data/sc2_v2_bc_dataset.npz`.

---

## Paso 2 — Preentrenamiento BC (Google Colab GPU)

1. Subir `data/sc2_v2_bc_dataset.npz` a tu carpeta de Google Drive / Colab.
2. En el cuaderno de Colab (con GPU activada), entrenar el actor BC:
   ```bash
   python -m src.train_bc --dataset data/sc2_v2_bc_dataset.npz --epochs 20 --batch-size 64 --device cuda
   ```
3. Descargar al **PC Windows** (en `models/`) los artefactos generados:
   - `models/sc2_v2_actor.pth`
   - `models/sc2_v2_bc_anchor.pth`
   - `models/sc2_v2_actor.onnx`
   - `models/sc2_v2_calib.npz`

---

## Paso 3 — Validación de BC y DAgger opcional (PC Windows)

1. Evaluar el modelo BC puro en FP32 local (sin RPi 5):
   ```powershell
   py -3.12 -u -m src.pc_sc2_client --evaluate --backend local --episodes 10 --difficulty Easy
   py -3.12 -u -m src.pc_sc2_client --evaluate --backend local --episodes 10 --difficulty Medium
   ```
2. *(Opcional — **C11 DAgger**, solo si BC se atasca en estados no vistos por el profesor)*:
   - Recolectar estados visitados por el actor con etiquetas del profesor (`--dagger-beta 0.3` por defecto):
     ```powershell
     py -3.12 -u -m src.pc_sc2_client --collect-dagger --backend local --episodes 15 --workers 2 --difficulty Medium --bc-dataset data/sc2_v2_bc_dataset.npz
     ```
   - Reentrenar BC en **Colab** (repetir Paso 2) y volver a validar.

---

## Paso 4 — Bucle iterativo de RL / PPO en FP32 local (PC Windows / WSL)

Repetir este ciclo corto **N iteraciones** hasta alcanzar el win-rate objetivo (sin compilar `.hef` en cada ronda):

1. **Recolectar rollouts** en FP32 local (ajustar `--difficulty` según currículo: `Easy` → `Medium` → `Hard`):
   * **Opción recomendada (WSL Headless, cero ventanas en pantalla):**
     ```bash
     wsl -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Stalin/.gemini/antigravity/scratch/sc2-hailo8-transformer && SC2PF=Linux SC2PATH=/home/stalin/StarCraftII /home/stalin/sc2_wsl_venv/bin/python -u -m src.pc_sc2_client --collect-rl --backend local --episodes 40 --workers 2 --difficulty Easy --temperature 1.0 --max-steps 2400 --episode-timeout 700"
     ```
     *(También sirve cambiando `--collect-rl` por `--evaluate --episodes 20 --seed 42` o `--collect-dagger`.)*
   * **Opción en Windows (con ventanas SC2 visibles, o `.\entrenar_rl_local.bat`):**
     ```powershell
     py -3.12 -u -m src.pc_sc2_client --collect-rl --backend local --episodes 40 --workers 2 --difficulty Easy --temperature 1.0 --max-steps 2400
     ```
2. **Entrenar PPO** en CPU (actualiza `sc2_v2_actor.pth`, `sc2_v2_critic.pth`, reexporta `sc2_v2_actor.onnx`, actualiza `sc2_v2_calib.npz`, registra `models/rl_training_history.jsonl` y archiva el rollout usado):
   ```powershell
   # En Windows (si tienes torch+onnx) o en WSL con ~/hailo_dfc_venv/bin/python:
   py -3.12 -u -m src.train_rl --epochs 6 --critic-epochs 8 --batch-size 64 --device cpu
   ```
   ```bash
   wsl -d Ubuntu-22.04 -e bash -lc "cd /mnt/c/Users/Stalin/.gemini/antigravity/scratch/sc2-hailo8-transformer && ~/hailo_dfc_venv/bin/python -u -m src.train_rl --epochs 6 --critic-epochs 8 --batch-size 64 --device cpu"
   ```
3. **Evaluar progreso en FP32** (puedes fijar `--seed` y `--eval-json` para registro en tesis):
   ```powershell
   py -3.12 -u -m src.pc_sc2_client --evaluate --backend local --episodes 20 --difficulty Easy --seed 42
   ```
   - Si el win-rate supera el umbral (p. ej. $\ge 60\%$), subir `--difficulty` en la siguiente iteración.

---

## Paso 5 — Compilación `.hef` (Laptop CachyOS — 20 GB RAM)

Ejecutar cada 3–5 iteraciones de RL (checkpoint de hardware) o al finalizar el entrenamiento:

1. Copiar desde el PC Windows a la laptop (en `models/` del repo):
   - `models/sc2_v2_actor.onnx`
   - `models/sc2_v2_calib.npz`
2. Activar el entorno virtual de Hailo DFC v3.34.0 y compilar (usando `--opt-level 0` para pruebas rápidas o `1`–`2` para mayor precisión INT8):
   ```bash
   source ~/hailo_dfc_venv/bin/activate
   python3 src/compile_hef.py --force-quant --opt-level 1
   ```
   *(También puedes usar `./compilar_hef_wsl.sh --force-quant --opt-level 1` si tu venv está en `~/hailo_dfc_venv`).*
3. **Archivos generados:** `models/sc2_v2_quantized.har` y `models/sc2_v2_agent.hef`.
4. Subir el binario y scripts a la Raspberry Pi 5 desde la laptop:
   ```bash
   ./subir_a_raspberry_wsl.sh
   ```

---

## Paso 6 — Benchmark de paridad FP32 vs INT8 (RPi 5 + PC Windows)

1. **En la Raspberry Pi 5:** iniciar el servidor TCP de inferencia Hailo-8:
   ```bash
   cd ~/sc2-hailo8-transformer
   python3 -m src.rpi_hailo_server --port 5555
   ```
2. **En el PC Windows:** verificar conectividad y latencia LAN (el modo benchmark es el predeterminado cuando no se pasa `--play`, `--collect-*` ni `--evaluate`):
   ```powershell
   py -3.12 -u -m src.pc_sc2_client --rpi-ip 192.168.50.7 --port 5555 --steps 20
   ```
3. **En el PC Windows:** correr evaluación pareada ($\ge 20$ partidas) comparando FP32 vs INT8:
   ```powershell
   py -3.12 -u -m src.pc_sc2_client --evaluate --backend local --episodes 20 --difficulty Medium --seed 42
   py -3.12 -u -m src.pc_sc2_client --evaluate --backend hailo --rpi-ip 192.168.50.7 --port 5555 --episodes 20 --difficulty Medium --seed 42
   ```
   **Qué anotar para la tesis:** win-rate FP32 vs INT8, `npu_ms`, `RTT_ms`, episodios descartados (`>2%` fallos) y divergencia `|old_lp_fp32 - behav_lp|`.

---

## Paso 7 — Despliegue y juego en vivo (RPi 5 + PC Windows)

Con el servidor corriendo en la Raspberry Pi 5:

* **Ver jugar al agente contra la IA:**
  ```powershell
  py -3.12 -u -m src.pc_sc2_client --play --rpi-ip 192.168.50.7 --port 5555 --difficulty Medium --enemy-race Terran
  ```
* **Jugar tú contra el agente (`--human`):**
  ```powershell
  py -3.12 -u -m src.pc_sc2_client --play --human --rpi-ip 192.168.50.7 --port 5555
  ```
