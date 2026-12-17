# Guía de Ejecución en Ubuntu / Linux (SC2-Hailo8-Transformer V2)

Esta guía describe cómo descargar, configurar y ejecutar el proyecto **SC2-Hailo8-Transformer (rama `V2`)** en un equipo con **Ubuntu / Linux**, tanto en modo local (CPU/ONNX FP32) como conectado a una **Raspberry Pi 5 + Hailo-8 NPU**.

---

## 1. Requisitos previos del sistema

Instala las herramientas básicas de sistema:

```bash
sudo apt update && sudo apt install -y git unzip python3-venv python3-pip
```

> **Nota sobre Python:** El entorno principal (PyTorch, ONNX Runtime, `burnysc2`) funciona con **Python 3.10–3.12**. Si además vas a compilar modelos `.hef` con **Hailo Dataflow Compiler (v3.34.0)** en el mismo equipo, necesitarás un entorno virtual separado con **Python 3.10** en `~/hailo_dfc_venv`.

---

## 2. Descargar el proyecto

Puedes obtener el proyecto de dos maneras:

### Opción A — Desde el respaldo completo en Google Drive (incluye `data/`, `models/` completos y `.git/`)
1. Descarga el archivo ZIP del respaldo desde Google Drive (`sc2-hailo8-transformer_backups`).
2. Descomprímelo en tu carpeta de trabajo y da permisos de ejecución a los scripts `.sh`:

```bash
cd ~
unzip sc2-hailo8-transformer_backup_2026-12-16.zip
cd sc2-hailo8-transformer
chmod +x *.sh
```

### Opción B — Clonar desde GitHub (solo código y artefactos versionados)
```bash
cd ~
git clone -b V2 https://github.com/Makmadon/sc2-hailo8-transformer.git
cd sc2-hailo8-transformer
chmod +x *.sh
```

*(Si usas la Opción B, recuerda copiar manualmente `data/sc2_v2_bc_dataset.npz`, `models/sc2_v2_calib.npz` y demás archivos ignorados por `.gitignore` si los necesitas.)*

---

## 3. Crear entorno virtual y verificar instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Ejecuta la suite de verificación completa para confirmar que PyTorch, ONNX Runtime, paridad numérica y protocolo TCP v3 funcionan correctamente:

```bash
python3 -m src.verify_v2 --require-all
```

---

## 4. Instalar StarCraft II Headless para Linux

En Ubuntu no se utiliza el ejecutable `.exe` de Windows, sino el paquete **headless** oficial de Blizzard para Linux. El cliente (`src/pc_sc2_client.py`) detecta Linux automáticamente (`SC2PF=Linux`) y busca el juego por defecto en `~/StarCraftII` (o en la ruta definida en `SC2PATH` dentro de `.env`).

1. Descarga el paquete Linux de StarCraft II (por ejemplo `SC2.4.10.zip` desde el repositorio oficial `Blizzard/s2client-proto` en GitHub).
2. Descomprímelo en `~/StarCraftII` (la contraseña estándar del archivo oficial de Blizzard es `iagreetotheeula`):
   ```bash
   unzip -P iagreetotheeula SC2.4.10.zip -d ~
   ```
3. Coloca los mapas dentro de `~/StarCraftII/Maps/` (por ejemplo `Ladder2017Season1` / `Melee`).
4. *(Opcional)* Configura `.env` a partir de `.env.example` si quieres personalizar `SC2PATH`, `RPI_IP` o `RPI_USER`:
   ```bash
   cp .env.example .env
   nano .env
   ```

---

## 5. Comandos de ejecución en Ubuntu (con `.venv` activo)

En Linux no se utilizan los scripts `.bat` de Windows; ejecuta los módulos directamente con `python3 -m`:

### Evaluar el agente actual en local (CPU/ONNX FP32, headless)
```bash
python3 -m src.pc_sc2_client --evaluate --backend local --episodes 20 --difficulty Medium --seed 42
```

### Recolectar rollouts de RL en local (multi-worker headless)
```bash
python3 -m src.pc_sc2_client --collect-rl --backend local --episodes 24 --workers 2
```

### Entrenar PPO con los rollouts recolectados
```bash
python3 -m src.train_rl --rollouts models/sc2_v2_rollouts.npz --epochs 3 --critic-epochs 8 --batch-size 256 --device cpu --threads 6
```

### Entrenar / re-entrenar Behavior Cloning (BC)
```bash
python3 -m src.train_bc --dataset data/sc2_v2_bc_dataset.npz --epochs 20 --batch-size 64 --device cpu --threads 6
```

---

## 6. Compilar `.hef` y ejecutar en Raspberry Pi 5 + Hailo-8 NPU

1. **Compilar el modelo `.hef` en Ubuntu** (requiere **Hailo Dataflow Compiler v3.34.0** instalado en `~/hailo_dfc_venv` o en el entorno activo):
   ```bash
   ./compilar_hef_wsl.sh
   ```
   Verifica en la salida que la compilación se mantenga en **1 contexto INT8** para evitar cambio de contexto en la Hailo-8.

2. **Subir el modelo y código a la Raspberry Pi 5** (configura `RPI_IP` y `RPI_USER` en `.env`):
   ```bash
   ./subir_a_raspberry_wsl.sh
   ```

3. **En la Raspberry Pi 5**, iniciar el servidor TCP de inferencia:
   ```bash
   cd ~/sc2-hailo8-transformer && python3 -m src.rpi_hailo_server --port 5555
   ```

4. **En Ubuntu**, evaluar o jugar contra la IA usando la NPU real (`--backend hailo`):
   ```bash
   python3 -m src.pc_sc2_client --evaluate --backend hailo --episodes 20 --difficulty Medium --seed 42
   ```
