# Plan de Correcciones y Evolución V2 (Post-Iteración 4)

**Rama objetivo:** `V2` (cambios `C1–C11` locales sobre commit `fcc1ff3`)  
**Estado:** Pendiente de ejecución. **Ejecutar al finalizar la recolección/iteración 4 en curso.**  
**Origen:** Auditoría técnica del documento externo `plan_de_correcciones_y_consideraciones_v2.md`, contrastada línea por línea contra el código vigente de `src/`, el dataset BC (`data/sc2_v2_bc_dataset.npz`), los logs (`models/rl_live_progress.log`, `models/rl_training_history.jsonl`, `models/eval_history.jsonl`) y los rollouts reales (`models/rollouts_archive/sc2_v2_rollouts_iter003_20261118_202115.npz`).

> [!IMPORTANT]
> **Instrucciones estrictas para el modelo ejecutor**
> 1. **Momento de inicio:** Espera a que termine la recolección de la iteración/ronda 4 en curso (y su entrenamiento PPO de iteración 4 si ya fue lanzado, o bien lanza el entrenamiento antes de editar código). **No mates procesos `SC2_x64.exe` activos.**
> 2. **Verificar antes de editar:** Contrasta cada diagnóstico y número de línea contra el estado actual de los archivos antes de modificar nada.
> 3. **Restricciones hardware Hailo-8 (no romper):** El actor (`SC2HailoV2Actor`) debe mantenerse como grafo 4D `NCHW` estático con `batch=1`, operadores nativos de Hailo DFC v3.34.0 (`Conv2d`, `BatchNorm2d`, `ReLU`, `MatMul`, `Softmax`, `Reshape`/`Permute`, `Add`, `ConvTranspose2d`), `< 600,000` parámetros y compilable en **1 solo contexto INT8**. `SC2HailoV2Critic` nunca se exporta a Hailo-8 y no tiene estas restricciones.
> 4. **Orden obligatorio:** Ejecuta en orden de fases (`Fase 0 -> Fase 1 -> Fase 2 -> Fase 3`, con `Fase 4` ejecutable tras `Fase 0` y `Fase 5` al final). **No pases a Fase 3 ni a benchmarks finales hasta que el agente gane partidas de forma consistente en FP32 sobre mapas de ladder.**
> 5. **Verificación y registro:** Añade tests unitarios en `src/verify_v2.py` para cada cambio de lógica en Fases 1–2, confirma que `python -m src.verify_v2` (y `--require-all` en WSL) pasa en verde, y al terminar completa la sección **Registro de Implementación** al final de este documento.

---

## 1. Síntesis de Auditoría del Plan Externo — Qué se Acepta y Qué se Rechaza

El documento externo `plan_de_correcciones_y_consideraciones_v2.md` revisó una foto desfasada de la rama `V2` (cuando `C1–C11` aún no estaban commiteados y `README.md` seguía describiendo la versión inicial de 2 canales espaciales). Por ello, varias de sus propuestas ya están resueltas o parten de premisas incorrectas.

### 1.1 Qué NO debe hacer el modelo ejecutor (Rechazado / Obsoleto / Errores Factuales)

| Punto del doc externo | Veredicto | Evidencia en código y qué hacer / NO hacer |
| :--- | :--- | :--- |
| **Tabla `V1` vs `V2`: "Cross-Attention sustituyó Self-Attention"** | **Error factual** | En `src/model.py` (L55–L163), `HailoDualAttentionBlock` **mantiene** `Spatial Self-Attention` `16x16` (`256x256`, L146–L148) además de dos `Cross-Attention` `256 <-> 4` (L150–L158). El ahorro de coste frente a `1024x1024` vino del downsampling `32x32 -> 16x16`. **Corregir en documentación, no en el modelo.** |
| **Tabla `V1` vs `V2` y §2.1: "`spatial_logits` tiene 2 canales y no tiene máscara ni condicionamiento"** | **Obsoleto (ya implementado)** | `C9` ya implementó `spatial_logits [B, 23, 32, 32]` (`14` macro + `9` micro en `src/config.py` L88–L101 y `src/model.py` L265) y máscaras binarias `is_sm`/`is_smi` en `src/train_rl.py` (L496–L518) y `src/train_bc.py` (L73–L77). **NO implementar condicionamiento autorregresivo por embedding** sobre `spatial_head`: rompería la inferencia en una sola pasada 4D NCHW compatible con Hailo-8. |
| **§2.2: Chequeos manuales de FP32 y verificación de `.hef` viejo en RPi5 durante RL** | **Obsoleto (ya automatizado)** | RL ya corre con `LocalONNXPolicy` (`backend_code=3`, `src/local_policy.py`), `strict_backend=True`, versionado SHA-1 en protocolo `v3` y paridad medida `lp_diff_mean = 7.15e-7` (`ratio = 1.0000` en minibatch 1). **NO añadir scripts redundantes para chequear esto en RL.** |
| **§2.3: EMAs de enemigos en `global_vec` + fórmula $M_t = \max(E_t, \gamma M_{t-1})$** | **Error factual + fórmula defectuosa** | En `src/features.py` (L65–L85), `ema_econ/prod/combat/scout` son de **acciones propias**; y `bot.enemy_structures` (canal `11`) ya persiste en niebla de guerra en `python-sc2` (señal presente en `61.0%` de frames en `iter003`). Además, $\max(E_t, \gamma M_{t-1})$ deja enemigos fantasma en celdas donde ya recuperaste visión y no hay nadie. **NO usar esa fórmula.** Si se añade canal de memoria espacial (decisión opcional en Fase 1.5), limpiar las celdas visibles (`vis == 1.0`). |
| **§2.4: Comprimir payload TCP a `float16`/`uint8` y reescribir servidor con `AsyncInferJob`** | **Rechazado (YAGNI / sobreingeniería)** | `TCP_NODELAY` ya está activo en `src/pc_sc2_client.py` (L78) y `src/rpi_hailo_server.py` (L259). Nota factual: en protocolo `v3` la petición es `65,800 B` (`8 + 65,792`) y la respuesta `94,392 B`. En LAN Gigabit con 2–3 workers y ~5 ms por inferencia NPU, el transporte no es cuello de botella. **NO tocar el protocolo ni migrar a `AsyncInferJob` salvo que un perfilado real en Fase 3 demuestre `RTT_ms - npu_ms > 5 ms`.** |
| **§2.5: "Normalización móvil de retornos" sin desnormalización** | **Rechazado tal como está escrito** | Escalar `returns` a media 0 / varianza 1 altera la escala del Crítico respecto a `rewards + gamma * V(s_{t+1})` en GAE y rompe el bootstrapping, salvo que se use desnormalización explícita tipo PopArt. |
| **§3: Versionar todos los `.pth`/`.onnx`/`.hef` por Git LFS** | **Aceptado con matiz** | `.gitattributes` actual no configura `filter=lfs`. Subir checkpoints pesados cada iteración agotaría la cuota de LFS. Limpiar binarios V1 y usar `.gitignore` para artefactos iterativos; reservar LFS o GitHub Releases solo para pesos finales de release. |

### 1.2 Qué SÍ se rescata e integra del documento externo

1. **Cuantización INT8 (§2.2):** medir $D_{\text{KL}}(\pi_{\text{INT8}} \parallel \pi_{\text{FP32}})$ sobre estados reales al compilar `.hef` en CachyOS, y solo si degrada tras `--opt-level 1/2`, probar `a16_w8` selectivo verificando **1 solo contexto**.
2. **Explained Variance (`EV`) del Crítico (§2.5):** medir `EV` en `src/train_rl.py` (ampliado a `EV_before`, `EV_after` y sesgo Monte-Carlo para detectar el problema real descrito en §2.B).
3. **Instrumentación del ejecutor (§2.1):** registrar métricas ligeras en `src/actions.py` (`build_fail_rate` y distancia de *snapping* espacial).
4. **Memoria espacial corregida (§2.3):** evaluada como punto de decisión explícito antes de regenerar BC (Fase 1.5).
5. **Higiene y portabilidad (§3) + Benchmarks finales (§4):** integrados en Fase 4 y Fase 5.

---

## 2. Evidencia Empírica de Bloqueos Reales (Iteración 3 e Inicio Iteración 4)

El análisis directo sobre `models/rollouts_archive/sc2_v2_rollouts_iter003_20261118_202115.npz` (`30,000` pasos, 13 episodios completos truncados), `data/sc2_v2_bc_dataset.npz` (`14,072` muestras), `models/sc2_v2_critic.pth` y `models/rl_live_progress.log` revela los verdaderos motivos del **`0%` de victorias en mapas de ladder**:

1. **Patología de política + BC Teacher (`0%` WR, `dones = 0`, `100%` truncación):**
   - En `iter003` (18 partidas en `AbyssalReefLE`, `BelShirVestigeLE`, `CactusValleyLE`) y en los 6 primeros episodios de `iter004` (`2,800` pasos), **ninguna partida terminó por victoria o derrota (`dones = 0`)**. PPO nunca recibe la recompensa terminal `±2.0`.
   - **Autosabotaje en Micro:** `MOVE_ARMY` representa el **31.0%** (`9,308` ticks) frente a **16.0%** de `ATTACK_MOVE_ARMY` (`4,810` ticks), y apunta con distancia mediana **`0.00` celdas** (media `1.63`) sobre su propio Command Center (`29.8` celdas lejos del enemigo), cancelando continuamente los ataques aunque tenga `76–101` de supply militar. `SCOUT_WITH_SCV_OR_REAPER` se ejecuta el **30.9%** de los ticks (frente a `0.6%` en BC).
   - **Colapso Macro (80 obreros en 1 base):** `cc_all` promedio = **`1.04`** (máximo 2), `workers` promedio = **`41.2`** (`p90 = 63`, máx. **`80`**), `minerals` promedio = **`57.8`** (`p90 = 110`). `TRAIN_SCV` se elige el **49.3%** de las veces que está disponible y `TRAIN_REAPER` 345 veces, drenando los minerales de 50 en 50: `BUILD_COMMAND_CENTER` solo estuvo desbloqueado el **0.1%** de los ticks (`33/30,000`) y se eligió **1 vez**; `TRAIN_SIEGE_TANK` **0 veces**.
   - **Causa raíz en `choose_terran_teacher_actions` (`src/pc_sc2_client.py` L307–L476) y guardado BC (L896):**
     - L389: `TRAIN_MARINE` con `bot.minerals < 200` tiene prioridad **antes** que `BUILD_COMMAND_CENTER` (L391) y `BUILD_FACTORY` (L394), impidiendo ahorrar 400 minerales.
     - L453–L460: cuando el Teacher limpia `enemy_spawn` y quedan edificios ocultos, repite `ATTACK_MOVE_ARMY` sobre el spawn vacío hasta el timeout.
     - L467–L469: si el ejército baja de `24` de supply sin hostiles visibles, `MOVE_ARMY` lo jala a `nat_pos`.
     - L896: `won == 1 or len(self.buf_map) > 40` grabó en `data/sc2_v2_bc_dataset.npz` episodios truncados/no ganados del Teacher (en `rl_live_progress.log` L33–L38 el Teacher solo ganó 3/6 en `Medium` y truncó todas las de ladder largo).
   - **Causa raíz en PBRS (`src/pc_sc2_client.py` L628–L665):** `+0.008 * min(66.0, workers)` premia cada SCV extra sin tope por número de bases (60 SCVs en 1 base dan `+0.48` vs `+0.12` por una 2ª base), y `R_shaping` acumula **`+3.3` a `+6.5`** por truncación, eclipsando el `+2.0` de ganar.

2. **Crítico envenenado por sesgo de bootstrapping (oculto por `EV_after`):**
   - Retorno descontado Monte-Carlo real sobre `iter003` ($\gamma = 0.995$, sin bootstrap): **`mean = +0.2312`** (positivo en los tres tercios de partida: `+0.407`, `+1.167`, `+1.106`).
   - Predicción de `models/sc2_v2_critic.pth`: **`mean = -0.1541`** (`ret` de GAE: **`mean = -0.1204`**) — **signo invertido** heredado del shaping negativo (`-205` / `-243`) de `iter001–002`, porque en `iter003` no se reseteó el Crítico.
   - Con `dones = 0`, $\gamma = 0.995$ y $\lambda = 0.95$, TD($\lambda$) solo corrige $(1 - \gamma)/(1 - \gamma\lambda) \approx \mathbf{9.1\%}$ de un sesgo constante por iteración. Sin embargo, `critic_huber = 5.5e-5` y `EV_after = 0.8736` lucen engañosamente sanos porque el crítico ajusta su propio target sesgado.

3. **Recorte destructivo del buffer (`max_steps = 30000`):**
   - `append_v2_rollouts` (`src/pc_sc2_client.py` L226–L284) trunca a `30,000` pasos. En `iter003` (`18 x 2400 = 43,200`) descartó `13,200` pasos (~5.5 partidas); en `iter004` (`18 x 2800 = 50,400`) descartará `20,400` pasos (>7 partidas = ~40% del cómputo), dejando además `ep_wins` desalineado respecto a los pasos retenidos.

4. **Ratio PPO acoplado en 4 cabezas + `kl_spatial` asimétrico (`src/train_rl.py` L499–L517):**
   - `new_lp` suma `macro + micro + is_sm * spatial_macro + is_smi * spatial_micro` en un único `ratio`. Como `spatial_micro` (1,024 celdas) está activo en el **78.7%** de los pasos, su varianza dispara `clip_fraction` (`27.6%`) y recorta también a `macro_head`.
   - `kl_spatial` aplica KL sobre **los 23 canales completos en 100% de los pasos** contra un `bc_anchor` imperfecto, mientras los 14 canales `spatial_macro` solo reciben señal PPO en el **2.7%** de los pasos.

---

## 3. Plan de Ejecución por Fases

### Fase 0 — Congelar Línea Base y Validar Compilación `1 Contexto` en Hailo-8
*Objetivo: versionar lo ya construido y validar factibilidad hardware del modelo de 23 canales antes de reentrenar.*

1. **Commit en rama `V2`:** hacer commit de los cambios locales `C1–C11` pendientes sobre `fcc1ff3` antes de iniciar nuevas ediciones.
2. **Prueba de compilación Hailo DFC v3.34.0 (CachyOS 20 GB RAM):**
   - Copiar `models/sc2_v2_actor.onnx` y `models/sc2_v2_calib.npz` a la laptop CachyOS y ejecutar:
     ```bash
     python3 src/compile_hef.py --force-quant --opt-level 0
     ```
   - **Criterio de aceptación:** verificar en el log de DFC que el actor con `23` canales espaciales (`477,247` params) compila en **1 solo contexto INT8** (`single-context`). Si requiriera 2 contextos, reducir canales intermedios de `spatial_head` antes de continuar con Fase 1.

---

### Fase 1 — Destrabar el Aprendizaje y Lograr Victorias en Ladder (Prioridad Crítica)
*Objetivo: pasar de `0%` WR / `100%` truncación a `>= 60%` WR en `Easy` (y validar en `Medium`) sobre los 3 mapas de ladder.*

#### 1.1 Crítico limpio y diagnósticos (`src/config.py`, `src/train_rl.py`)
* **Archivos:** `src/config.py`, `src/train_rl.py`
* **Cambios:**
  1. En `src/config.py`, definir `REWARD_SCHEMA_VERSION: int = 2` (o dentro de `V2Config`) y persistirlo en `models/sc2_v2_policy_version.json`.
  2. En `src/train_rl.py`:
     - Añadir flag CLI `--reset-critic` y auto-resetear `critic` (no cargar `cfg.critic_weights`) si `meta.get("reward_schema_version") != cfg.reward_schema_version`.
     - Calcular el retorno descontado Monte-Carlo real por episodio (`compute_mc_returns(rewards, dones, truncated, gamma)`), y calcular antes y después de entrenar el Crítico:
       - `ev_before = 1 - Var(returns_gae - old_values) / Var(returns_gae)`
       - `ev_after = 1 - Var(returns_gae - new_values) / Var(returns_gae)`
       - `v_mc_bias = float(new_values.mean() - mc_returns.mean())` (cuando exista al menos un episodio completo o como referencia de deriva de bootstrapping).
     - Registrar `ev_before`, `ev_after` y `v_mc_bias` en consola, `models/rl_live_progress.log` y `models/rl_training_history.jsonl`.
     - Si el crítico fue reseteado o `ev_before < 0.5`, aumentar automáticamente las épocas del crítico en esa iteración (p. ej. `max(critic_epochs, 16)`); además, si el crítico fue reseteado y el buffer no tiene terminaciones reales (`dones.sum() == 0`), inicializar los targets del crítico con `mc_returns` (o mezcla con GAE usando `old_values = 0`) para evitar heredar ceros/ruido de bootstrap.
     - **No** aplicar normalización ciega de retornos sin desnormalización.

#### 1.2 Buffer de rollouts sin pérdida de episodios (`src/pc_sc2_client.py`)
* **Archivo:** `src/pc_sc2_client.py` (`append_v2_rollouts` y CLI `--max-buffer-steps`)
* **Cambios:**
  - Exponer `--max-buffer-steps` (default `0` = sin recorte durante el ciclo `C3`, ya que `train_rl.py` archiva el archivo completo tras cada actualización).
  - Si `max_steps > 0`, recortar únicamente en **fronteras completas de episodio** (donde `dones[t] or truncated[t]`), manteniendo `ep_wins` y `trunc_final_map`/`trunc_final_vec` estrictamente sincronizados con los episodios retenidos.

#### 1.3 Alinear PBRS con la victoria real (`src/pc_sc2_client.py`, `src/config.py`)
* **Archivo:** `src/pc_sc2_client.py` (`_compute_pbrs_potential` L628–L643, `_compute_step_reward` L645–L664, `on_end` L851)
* **Cambios:**
  1. Acotar el potencial de trabajadores a la capacidad útil de bases actuales:
     ```python
     useful_workers = min(float(self.supply_workers), 22.0 * max(1, int(self.townhalls.amount)))
     ```
     y ajustar su peso para que construir una 2ª base (`+0.12` o equivalente reescalado) siempre supere amontonar SCVs en 1 base.
  2. Reescalar $\Phi(s)$ (aprox. `÷ 3` respecto a la escala actual) y subir la recompensa terminal en `on_end` (y en `--evaluate`) de `±2.0` a **`±4.0`** (`4.0 if won else (0.0 if is_truncated else -4.0)`), asegurando que una victoria valga claramente más que el shaping acumulado por *turtling* hasta el timeout.
  3. Incrementar `REWARD_SCHEMA_VERSION` en `src/config.py` para disparar el auto-reset del Crítico en el siguiente `train_rl`.

#### 1.4 Corrección del BC Teacher, filtrado estricto de victorias y regeneración de BC (`src/pc_sc2_client.py`)
* **Archivo:** `src/pc_sc2_client.py` (`choose_terran_teacher_actions` L307–L476 y `on_end` L896)
* **Cambios en `choose_terran_teacher_actions`:**
  1. Mover `BUILD_COMMAND_CENTER` (para 2ª base temprana, p. ej. cuando `n_bases < 2` y `bot.supply_workers >= 16`) y `BUILD_FACTORY` **por encima** de la rama `TRAIN_MARINE` con `bot.minerals < 200` (L389), de modo que el Teacher ahorre para expandir y techar a Factory/Tank/Medivac.
  2. Añadir un umbral de ahorro de minerales o prioridad clara cuando falte gas/fábrica, y limitar trabajadores en el Teacher a `min(66, n_bases * 22)`.
  3. En Micro del Teacher:
     - Si `bot.supply_army >= 24` y no hay unidades ni estructuras enemigas visibles, **rotar el objetivo de `ATTACK_MOVE_ARMY` entre las `bot.expansion_locations_list`** (usando `int(bot.time // 20)` o índice persistente en el bot/executor) en lugar de clavar `enemy_spawn` vacío.
     - Evitar `MOVE_ARMY` de retroceso constante hacia `nat_pos` (L467–L469) salvo cuando el ejército esté disperso al inicio (`bot.supply_army < 10` y sin amenazas).
* **Cambios en guardado BC (`on_end` L896):**
  - En `--collect-teacher`, guardar por defecto **solo episodios ganados (`won == 1`)**; añadir flag opcional `--keep-all-teacher` para quien quiera depurar derrotas. (En `--collect-dagger`, mantener guardado por `len > 40` salvo que falle red).
* **Validación y reentrenamiento BC:**
  1. Correr Teacher en los 3 mapas de ladder (`--collect-teacher --episodes 18 --workers 2 --difficulty Medium`) y exigir **`>= 85%` de victorias** del Teacher antes de aceptar el dataset.
  2. Reentrenar `train_bc.py` en Google Colab (generando nuevos `sc2_v2_actor.pth`, `sc2_v2_bc_anchor.pth`, `sc2_v2_actor.onnx`, `sc2_v2_calib.npz`).
  3. Evaluar BC puro en PC Windows (`--evaluate --backend local --episodes 12 --difficulty Easy --seed 42`) y confirmar que ya logra victorias en ladder **antes** de relanzar el ciclo PPO.

#### 1.5 Punto de Decisión Opcional (Solo antes de regenerar BC)
* **Decisión:** mantener **`MAP_CHANNELS = 16`** (recomendado por defecto para iterar rápido) **o** añadir un **canal 17** (`idx 16`) de memoria espacial para enemigos móviles bajo niebla de guerra.
* **Si se decide añadir el canal 17:**
  - Usar actualización con limpieza estricta en celdas actualmente visibles (`vis == 1.0`, canal `15`):
    $$M_t(y, x) = \begin{cases} E_t(y, x) & \text{si } \text{vis}_t(y, x) \ge 0.99 \\ \gamma \cdot M_{t-1}(y, x) & \text{si } \text{vis}_t(y, x) < 0.99 \end{cases}, \quad \gamma = 0.97$$
    donde $E_t = \text{clip}(\sum_{c \in \{8, 9, 10\}} \text{map}_t[c], 0, 1)$.
  - Almacenar `enemy_memory` dentro de `EpisodeTrackerV2` (`src/features.py`), actualizar `MAP_CHANNELS = 17` en `src/config.py`, rellenar el canal `16` en `src/replay_dataset.py`, actualizar `src/verify_v2.py` (test de borrado al recuperar visión) y **revalidar 1-contexto en CachyOS** antes de entrenar BC.

---

### Fase 2 — Estabilidad de PPO Multi-Cabeza e Instrumentación del Ejecutor (Prioridad Alta)

#### 2.1 Desacople de clipping, métricas por cabeza y `kl_spatial` en `src/train_rl.py`
* **Archivo:** `src/train_rl.py` (L491–L550 y CLI)
* **Cambios:**
  1. Calcular y registrar `approx_kl` y `clip_fraction` desglosados por cabeza: `macro`, `micro`, `spatial_macro` (sobre pasos con `is_sm == 1`) y `spatial_micro` (sobre pasos con `is_smi == 1`).
  2. Sustituir el ratio conjunto único por un **surrogate PPO factorizado por cabeza**:
     - `ratio_m = exp(nlp_m - olpm)`, `ratio_mi = exp(nlp_mi - olpmi)`
     - `ratio_sm = exp(nlp_sm - olpsm)`, `ratio_smi = exp(nlp_smi - olpsmi)`
     - Calcular el término clipped de cada cabeza de forma independiente (multiplicando las espaciales por `is_sm` / `is_smi`) para que la alta varianza del mapa de 1,024 celdas de `spatial_micro` no recorte ni bloquee los gradientes de `macro_head` y `micro_head`. Ponderar adecuadamente (p. ej. `1.0` macro + `1.0` micro + `0.5` spatial_macro + `0.5` spatial_micro) manteniendo `rho` (C1) aplicado a `badv`.
  3. Restringir `kl_spatial` únicamente a los canales activos `(macro_id, micro_id)` seleccionados mediante `select_spatial_channels(...)` y enmascarados por `is_sm` / `is_smi` (evitando anclar ciegamente los 14 canales espaciales macro al `bc_anchor` en pasos `MACRO_NO_OP`), y exponer `--kl-beta` en CLI (default `cfg.kl_beta`) para poder reducir la fuerza del ancla una vez el agente supere al BC.

#### 2.2 Instrumentación ligera en `src/actions.py` y `src/pc_sc2_client.py`
* **Archivos:** `src/actions.py`, `src/pc_sc2_client.py`
* **Cambios:**
  - Añadir contadores por episodio en `TerranActionExecutorV2`:
    - `build_attempts` y `build_failures` (`bot.build(...)` fallido o sin constructor disponible -> `build_fail_rate`).
    - `spatial_snap_dist_sum` y `spatial_snap_count` (distancia en celdas de grid entre la celda `(gx, gy)` predicha por la red y la entidad finalmente elegida por `closest_to(target_pt)` en acciones como `BUILD_REFINERY`, `BUILD_COMMAND_CENTER`, `UPGRADE_ORBITAL_COMMAND`, `BUILD_ADDON_*`, `CALLDOWN_MULE`, `FOCUS_FIRE_AREA`, `REPAIR_WITH_SCV` -> `spatial_snap_dist_cells`).
  - No añadir nuevas heurísticas ni fallbacks; solo medir y reportar en el resumen de episodio y `eval_history.jsonl`.

---

### Fase 3 — Auditoría de Cuantización INT8 y Despliegue Hailo-8 (Prioridad Media)
*Precondición: ejecutar solo cuando el agente ya supere `>= 60%` de win-rate en `--backend local` (FP32) sobre `Easy`/`Medium`.*

1. **Auditoría numérica FP32 vs INT8 (`src/eval_quant_parity.py` o extensión en `src/compile_hef.py`):**
   - Evaluar `256–512` observaciones reales de `models/sc2_v2_calib.npz` / rollouts en ONNX Runtime (FP32) vs Hailo HAR emulado o servidor RPi5 (`.hef` INT8).
   - Medir por separado para `macro`, `micro` y los canales activos de `spatial_logits`:
     - $D_{\text{KL}}(\pi_{\text{INT8}} \parallel \pi_{\text{FP32}})$ media y p95.
     - *Top-1 agreement* (%).
2. **Escalado de precisión en Hailo DFC si hay caída de desempeño:**
   - Probar primero `--opt-level 1` o `2` en `src/compile_hef.py`.
   - Si la divergencia en `spatial_logits` sigue afectando el win-rate en partida, añadir reglas `quantization_param(..., precision_mode=a16_w8)` selectivas en las convoluciones finales de salida, **verificando siempre que conserva 1 solo contexto**.
3. **Perfilado real de red y `infer_lock` en RPi5:**
   - Medir `npu_ms` y `RTT_ms` con `1`, `2` y `3` workers concurrentes contra `src/rpi_hailo_server.py`.
   - Mantener protocolo `v3` (`float32`) e `InferVStreams` mientras `RTT_ms - npu_ms <= 5 ms`. Solo implementar envío en `float16` o `InferModel`/`AsyncInferJob` si el perfilado muestra saturación real.

---

### Fase 4 — Higiene del Repositorio y Documentación
*Independiente del ciclo RL; ejecutable en cualquier momento después de Fase 0.*

1. **Sincronizar documentación y descripción:**
   - Actualizar `README.md`: reflejar `spatial_logits [1, 23, 32, 32]` (`NUM_SPATIAL_CHANNELS = 23`), protocolo `v3` (`65,800 B` req / `94,392 B` resp), `LocalONNXPolicy` (`--backend local`), flujo WSL/CachyOS y `verify_v2.py`.
   - Corregir docstring de `src/model.py` (L9: cambiar `[B, 2, 32, 32]` por `[B, 23, 32, 32]`; actualizar comentarios de formas `[B, 96, ...]` si `d_model=64`).
   - Recordatorio manual al usuario: quitar *"with Action-Chunking"* de la descripción *About* en GitHub.
2. **Licencia y código muerto:**
   - Crear `LICENSE` en la raíz (MIT o Apache-2.0; confirmar preferencia del usuario o usar MIT).
   - Eliminar el módulo muerto roto `src/dataset.py` (importa símbolos V1 inexistentes).
   - Limpiar `or True` redundante en `src/features.py` (L590).
3. **Limpieza de artefactos y `.gitignore`:**
   - Remover artefactos V1 obsoletos de `models/` (`sc2_hailo8_*`, `sc2_calib_data.npy`, `sc2_rl_rollouts.npz`, `sc2_value_critic.pth`, >55 MB) o moverlos fuera del repo si se quieren archivar.
   - Actualizar `.gitignore` para excluir `models/rollouts_archive/`, `.install_logs/`, logs de DFC (`hailo_sdk.client.log`, `acceleras.log`) y checkpoints intermedios si no se desea subir binarios en cada commit; reservar GitHub Releases o Git LFS selectivo solo para pesos finales versionados.
4. **Portabilidad de scripts:**
   - Externalizar `RPI_IP`, `RPI_PORT`, `RPI_USER`, `DRIVE_DIR` y `SC2PATH` mediante variables de entorno (con archivo `.env.example` y `.env` en `.gitignore`) en los `.bat` (`.env` opcional cargado en batch o defaults con `%VAR%`) y en `src/pc_sc2_client.py` (L27–L29 y L512).

---

### Fase 5 — Validación Empírica Final (Soporte para Tesis)
*Ejecutar únicamente cuando el agente V2 gane de forma estable en `Easy` y `Medium` sobre los 3 mapas de ladder.*

1. **Eficiencia física (Edge vs CPU):** latencia `npu_ms` y `RTT_ms`, FPS sostenidos con `1–3` workers y consumo energético estimado comparando Hailo-8 (`.hef`) frente a ONNX Runtime en CPU.
2. **Paridad de cuantización:** comparativa pareada (`>= 20` partidas, mismas semillas, mapas y razas) entre ONNX FP32 (`--backend local`) y Hailo-8 INT8 (`--backend hailo`), reportando win-rate, `reward_task`, `build_fail_rate` y $D_{\text{KL}}(\pi_{\text{INT8}} \parallel \pi_{\text{FP32}})$.
3. **Ablaciones:**
   - `BC puro` vs `BC + PPO` en mapas de ladder.
   - `V1` (`K=4`, `16x16`) vs `V2` (`K=1`, Dual-Branch `32x32`, `23` canales) en tasa de acciones inválidas, `reward_task` y win-rate.

---

## 4. Pruebas de Verificación (`src/verify_v2.py`) y Criterios Globales de Aceptación

Al implementar las Fases 1 y 2, añadir pruebas unitarias en `src/verify_v2.py` para cubrir:
1. **Auto-reset y diagnósticos del Crítico:** cambio simulado de `REWARD_SCHEMA_VERSION` fuerza reset de pesos del crítico; `ev_before`, `ev_after` y `v_mc_bias` son finitos y coherentes en datos sintéticos.
2. **Buffer sin pérdida de episodios:** `append_v2_rollouts(..., max_steps=0)` conserva todos los pasos; con `max_steps > 0`, el recorte ocurre en fronteras completas de episodio y `len(ep_wins)` y `trunc_final_*` coinciden exactamente con los episodios conservados.
3. **PPO factorizado por cabeza (`src/train_rl.py`):** con `actor_lr=0.0` y `ppo_epochs=1`, el ratio inicial de cada cabeza es `1.0 (±1e-5)` y `clip_fraction == 0.0` en todas las cabezas; `kl_spatial` no produce gradientes en canales no seleccionados en pasos `MACRO_NO_OP`.
4. **Instrumentación de ejecutor (`src/actions.py`):** `TerranActionExecutorV2` contabiliza correctamente `build_fail_rate` y `spatial_snap_dist_cells`.
5. **Prueba de humo post-cambios:**
   - `python -m src.verify_v2` en Windows y `--require-all` en WSL en verde.
   - Recolección Teacher (`--collect-teacher --episodes 6 --workers 2 --difficulty Medium`) con `>= 85%` WR y dataset generado solo con partidas ganadas.
   - Tras BC en Colab + `--collect-rl --backend local --episodes 2 --max-steps 300`: `train_rl --epochs 1` muestra `ev_before`/`ev_after` válidos, `0` episodios perdidos y `Ratio=1.0000 / Clip=0.0%` cuando `--lr 0`.

---

## 5. Registro de Implementación (Completar al Ejecutar)

**Estado:** Implementación local en PC completada y verificada (`2026-11-24`); pasos dependientes de CachyOS (DFC), Colab GPU (reentrenamiento BC) y Raspberry Pi 5 / Hailo-8 marcados como `Pendiente (máquina externa)`.

| Fase / Ítem | Estado | Fecha / Commit | Evidencia / Métricas / Notas |
| :--- | :--- | :--- | :--- |
| **Fase 0** (Commit `C1–C11` + prueba `1 contexto` DFC) | Implementado y verificado | 2026-11-24 (rama `V2`) | Reemplazado `Cross-Attention 2x2` (bloqueaba el alocador DFC) por fusión global `16x16` (`nearest` + `Concat` + `Conv1x1`) + 3 bloques `HailoConvNeXtBlock2D` (`245,439` params, `23` canales espaciales). Compilado en WSL (`hailo_dfc_venv`, `--force-quant --opt-level 0`) en **1 solo contexto INT8** (`Context:0/0`, `10s`, `Control=43%`, `Compute=26.8%`, `Memory=16.6%`, `0.0 Mbps` DDR/inter-ctx): `models/sc2_v2_agent.hef` (`1524.3 KB`, `hef_sha1=6364e89046cc0f04`). `src.verify_v2 --require-all` pasó (`exit code 0`, `LocalONNX=1.94e-07`, `TCP=1.52ms`). |
| **Fase 1.1** (Auto-reset Crítico + `EV_before/after` + `v_mc_bias`) | Implementado y verificado | 2026-11-24 (sin commit; sin `git` en PATH) | `REWARD_SCHEMA_VERSION = 2` en `src/config.py`; auto-reset por mismatch (`schema_meta` vs `cfg`) y `--reset-critic`, `compute_mc_returns`, `_explained_variance`, `EV_before->EV_after` y `v_mc_bias` en `src/train_rl.py`. Verificado en `src.verify_v2 --require-all` (`exit code 0`). |
| **Fase 1.2** (Buffer sin recorte destructivo en fronteras) | Implementado y verificado | 2026-11-24 | `append_v2_rollouts` en `src/pc_sc2_client.py` usa `max_steps=0` por defecto, `--max-buffer-steps` CLI y recorte únicamente en fronteras `dones \| truncated` preservando `ep_wins` y `trunc_final_*`. Verificado en `src.verify_v2 --require-all`. |
| **Fase 1.3** (PBRS acotado por bases + terminal `±4.0`) | Implementado | 2026-11-24 | `_compute_pbrs_potential` en `src/pc_sc2_client.py` acotado por `useful_workers = min(supply_workers, 22.0 * max(1, townhalls))` y recompensa terminal `±4.0`. |
| **Fase 1.4** (Fix BC Teacher + filtro `won==1` + nuevo BC) | Parcial (Teacher y filtro verificados; falta BC en Colab) | 2026-11-24 | Fix máscara `USE_STIMPACK` (`not u.has_buff(BuffId.STIMPACK)`) en `src/features.py`; fix `choose_terran_teacher_actions` (`save_for_cc`, `tanks_to_siege`/`tanks_to_unsiege` sin sombrear `ATTACK_MOVE_ARMY`, umbral `20`, barrido `50s`) y filtro por defecto `won == 1` (`--keep-all-teacher` para desactivar) en `src/pc_sc2_client.py`. Smoke test WSL `Medium` (6 eps, `data/test_teacher_smoke.npz` eliminado tras validar): `6/6` completados, `0` perdidos, `2` truncados, `WinRate=66.7%` (`4/6`), `0` derrotas reales, `AvgSteps=1974.3`, `BuildFail=0.3%`, `Snap=1.62c`, `7,046` muestras guardadas (`1532+2358+1749+1407`). Falta recolectar dataset BC completo y reentrenar BC en Colab GPU. |
| **Fase 1.5** (Decisión canal 17 memoria espacial) | Implementado (decisión tomada) | 2026-11-24 | Mantenido `MAP_CHANNELS = 16` (`23` canales totales en actor); no se añade canal 17. |
| **Fase 2.1** (PPO factorizado por cabeza + `kl_spatial` enmascarado) | Implementado y verificado | 2026-11-24 | `masked_kl_divergence` con `sample_weights` en `src/model.py`; PPO factorizado con 4 cabezas (`approx_kl` y `clip_fraction` desglosados `M/Mi/SM/SMi`), `kl_spatial` solo en canales espaciales activos y `--kl-beta` en `src/train_rl.py`. Verificado en `src.verify_v2 --require-all` (`exit code 0`). |
| **Fase 2.2** (Instrumentación `actions.py`) | Implementado y verificado | 2026-11-24 | `TerranActionExecutorV2` (`_attempt_build`, `record_snap`, `get_metrics`) reportando `build_fail_rate` y `spatial_snap_dist_cells` sin añadir heurísticas; registrado en resúmenes, logs y `eval_history.jsonl`. Verificado en `src.verify_v2 --require-all`. |
| **Fase 3** (Auditoría $D_{\text{KL}}$ INT8 + perfilado RPi5) | Pendiente (máquina externa) | — | Requiere `.hef` compilado en CachyOS y medición directa en Raspberry Pi 5 + Hailo-8 (`hailo_platform`). |
| **Fase 4** (Higiene repo, `README`, `LICENSE`, `.env`) | Implementado | 2026-11-24 | Eliminados `src/dataset.py` y artefactos V1 en `models/`; añadidos `LICENSE` (MIT) y `.env.example`; actualizados `README.md`, `.gitignore`, 5 scripts `.bat` con carga de `.env`, `RPI_IP`/`RPI_PORT`/`SC2PATH`/`SC2PF` en `src/pc_sc2_client.py`, docstrings de `src/model.py` y removido `or True` en `TRAIN_THOR_OR_CYCLONE` en `src/features.py`. |
| **Fase 5** (Benchmarks finales para tesis) | Pendiente (máquina externa) | — | Requiere completar reentrenamiento BC (Colab), compilación `.hef` (CachyOS) y evaluación en RPi5. |
