# Propuesta de cambios V2: corrección del pipeline PPO y del ciclo de entrenamiento

**Rama objetivo:** `V2` (HEAD `fcc1ff3`)
**Estado:** propuesta para que otro modelo/revisor **evalúe, critique y luego implemente**. Nada de esto está implementado todavía.
**Origen:** revisión estática de `main` (V1) vs `V2`. No se ejecutó código: no había Python ni `git` disponibles en el entorno de revisión.

> [!IMPORTANT]
> **Instrucciones para el modelo que recibe este documento**
> 1. Antes de modificar nada, verifica cada diagnóstico contra el código actual: los números de línea pueden haber cambiado. Si un diagnóstico es incorrecto, márcalo como **RECHAZADO** con la justificación y no lo implementes.
> 2. Respeta las restricciones de hardware de la sección 1, sobre todo que el actor debe seguir siendo compilable por Hailo DFC v3.34.0 en un solo contexto.
> 3. Implementa por prioridad (P0 → P1 → P2). Cada cambio tiene criterios de aceptación; añade o actualiza tests en `src/verify_v2.py`.
> 4. No cambies hiperparámetros que no se mencionen aquí sin justificarlo.
> 5. Al terminar, añade al final de este archivo una sección "Registro de implementación" que diga qué se aceptó, qué se rechazó y qué se modificó respecto a la propuesta.

---

## 1. Contexto y restricciones

- **Objetivo del proyecto:** un agente Terran de SC2. La política (actor) se ejecuta en INT8 en un Hailo-8 (Raspberry Pi 5) y recibe/devuelve tensores por TCP binario desde un PC Windows que corre SC2 (`python-sc2`).
- **Hardware de entrenamiento:** i5-11400 sin GPU, WSL2 con unos 7–9 GB de RAM. Hailo DFC avisa que pide 16 GB (ver `hailo_sdk.client.log`). Esto hace que compilar el `.hef` sea lento y arriesgado.
- **Cuello de botella real:** la simulación de SC2 (un solo núcleo por partida) y la recolección (unas 2 partidas en paralelo). La NPU tarda unos 5 ms por inferencia y no es el cuello de botella.
- **Restricciones del actor (no romper):** grafo 4D NCHW estático con batch 1, operadores nativos de Hailo (Conv2d, BatchNorm2d, ReLU, MatMul, Softmax, Reshape/Permute, Add, ConvTranspose2d), menos de ~600K parámetros, y que compile en un solo contexto. El crítico (`SC2HailoV2Critic`) nunca se exporta y no tiene esas restricciones.
- **Archivos implicados:** `src/pc_sc2_client.py`, `src/train_rl.py`, `src/train_bc.py`, `src/model.py`, `src/config.py`, `src/rpi_hailo_server.py`, `src/compile_hef.py`, `src/verify_v2.py`, `*.bat`, `*.sh`.
- **Estado actual:** V2 nunca se ha entrenado ni compilado (no existen `models/sc2_v2_*.pth`, `.hef` ni `data/`). **No hay que mantener compatibilidad con rollouts V2 anteriores**, así que se puede cambiar el formato de `sc2_v2_rollouts.npz`.

---

## 2. Resumen de cambios

| ID | Prioridad | Cambio | Archivos |
|---|---|---|---|
| C1 | P0 | Recalcular `old_lp` con el actor FP32 (θ_old) en lugar de usar los log-probs INT8 del Hailo | `train_rl.py` |
| C2 | P0 | Pasada de PPO con BatchNorm/Dropout en modo `eval()` (ratio coherente) | `train_rl.py` |
| C3 | P0 | Buffer on-policy: versionar la política y descartar o archivar los datos viejos | `pc_sc2_client.py`, `train_rl.py` |
| C4 | P0 | No grabar pasos cuando la LAN falla (ahora se graban como acciones aleatorias) | `pc_sc2_client.py` |
| C5 | P0 | Evitar perder episodios largos por el timeout de 240 s, y tratar el timeout como *truncation* | `pc_sc2_client.py`, `train_rl.py` |
| C6 | P1 | Coherencia entre temperatura y log-prob | `pc_sc2_client.py` |
| C7 | P1 | Recompensa PBRS correcta: γΦ(s')−Φ(s), Φ(terminal)=0, sin recorte del término de potencial | `pc_sc2_client.py` |
| C8 | P1 | Modo de recolección con actor FP32 local (ONNX Runtime en el PC); Hailo solo para evaluar y desplegar | `pc_sc2_client.py`, nuevo `src/local_policy.py`, `.bat` |
| C9 | P2 | Heatmaps espaciales condicionados por acción (un canal por acción espacial) | `model.py`, `config.py`, protocolo, server, client, BC, RL, verify |
| C10 | P2 | Horizonte de crédito: frecuencia de decisión macro y/o γ | `config.py`, `pc_sc2_client.py` |
| C11 | P2 | (Opcional) DAgger con el profesor Terran | `pc_sc2_client.py`, `train_bc.py` |

---

## 3. Cambios P0 (bloqueantes: sin ellos los gradientes de PPO no son válidos)

### C1. `old_lp` viene del modelo INT8 y `new_lp` del FP32

**Diagnóstico.** En la recolección, `old_lp_*` se calcula con los logits que devuelve el Hailo (INT8 cuantizado), en `pc_sc2_client.py`, `on_step`, alrededor de las líneas 523–526:

```python
m_id, lp_m = _masked_softmax_sample(m_log, m_mask, ...)   # m_log viene del Hailo INT8
```

En `train_rl.py` (alrededor de las líneas 213–216) el ratio se calcula contra el actor PyTorch FP32:

```python
new_lp = nlp_m + nlp_mi + is_sm * nlp_sm + is_smi * nlp_smi
old_lp = olpm + olpmi + is_sm * olpsm + is_smi * olpsmi
ratio = torch.exp((new_lp - old_lp).clamp(-8.0, 8.0))
```

Por el error de cuantización, `ratio ≠ 1` ya en la primera iteración, antes de cualquier actualización. El clipping `[0.8, 1.2]` recorta muestras por ruido de cuantización y no por cambio de política. Además, si el servidor cae al fallback ONNX (`backend_code=2`), la política de comportamiento cambia sin que quede registrado.

**Cambio propuesto.**
1. Seguir guardando los log-probs del Hailo, pero renombrarlos a `behav_lp_*` (política de comportamiento μ). Guardar también `backend_code` por paso.
2. En `train_rl.py`, **antes de la primera época PPO**, recorrer todo el buffer con el actor cargado (θ_old, en `eval()`, `torch.no_grad()`) y calcular `old_lp_*` en FP32 con las mismas máscaras y las mismas acciones. Usar ese `old_lp` en el ratio.
3. Opcional, recomendado: corregir la diferencia μ (INT8) vs θ_old (FP32) con un peso de importancia truncado aplicado a la ventaja:
   `rho = clamp(exp(old_lp_fp32 - behav_lp), max=1.0)` → `badv_eff = rho * badv`.
4. Registrar un diagnóstico por iteración: media y percentil 95 de `|old_lp_fp32 - behav_lp|`, y la fracción de muestras con `rho < 0.8`. Esto mide de forma directa cuánto se degrada la política por la cuantización.

**Criterios de aceptación.**
- En la primera época, con `ppo_epochs=1` y lr=0, el ratio medio es exactamente 1.0 (±1e-5) y `clip_fraction = 0`.
- Test en `verify_v2.py`: generar rollouts sintéticos con logits perturbados (simulando INT8) y comprobar que `old_lp` recalculado coincide con el del actor FP32.

### C2. BatchNorm y Dropout en modo `train()` durante PPO

**Diagnóstico.** `train_rl.py` llama a `actor.train()` en cada época. El actor tiene muchas `BatchNorm2d` y `Dropout(0.05)`. En modo train:
- BN usa las estadísticas del minibatch y no las de inferencia, así que la política optimizada **no es la que se despliega**.
- Dropout añade ruido al log-prob.

Ambos efectos hacen que `ratio ≠ 1` aunque no cambien los pesos, y las running stats de BN se desvían de la distribución de inferencia.

**Cambio propuesto.** Durante PPO, poner el actor en `eval()` (BN con estadísticas fijas, sin dropout) y aun así calcular gradientes. Si se quiere actualizar BN, hacerlo en una pasada aparte sin gradientes. El ancla `ref_actor` ya está en `eval()`. Revisar si la imitación también debería terminar con unas épocas en `eval()` o con la recalibración de BN; documentar la decisión.

**Criterios de aceptación.** Con lr=0, dos pasadas consecutivas sobre el mismo batch producen log-probs idénticos.

### C3. El buffer acumula datos de políticas antiguas

**Diagnóstico.** `append_v2_rollouts` (`pc_sc2_client.py`, alrededor de las líneas 195–219) concatena siempre y conserva los últimos 30.000 pasos. Ningún script vacía `models/sc2_v2_rollouts.npz` después de `train_rl`. PPO es on-policy: mezclar datos de varias versiones de la política sesga el gradiente. El AWR de V1 era más tolerante a esto; PPO no lo es.

**Cambio propuesto.**
1. Añadir un identificador de versión de la política, por ejemplo un hash SHA1 corto del `.hef` u `.onnx` cargado, o un contador `policy_iter` guardado en `models/sc2_v2_policy_version.json`. Guardarlo por paso (`policy_version`) en el rollout.
   - Problema: el cliente no conoce el hash del `.hef` del servidor. Opciones: (a) que el servidor lo devuelva en la cabecera de respuesta (cambia el protocolo), o (b) pasarlo por CLI o archivo. Evaluar y elegir; (a) es más robusto.
2. En `train_rl.py`, entrenar **solo** con muestras cuya `policy_version` coincida con la versión actual (o permitir como máximo 1 versión de antigüedad con la corrección de importancia de C1).
3. Después de entrenar, mover el buffer usado a `models/rollouts_archive/sc2_v2_rollouts_iter{N}.npz` y empezar uno vacío.

**Criterios de aceptación.** Si se ejecuta `train_rl` dos veces seguidas sin recolectar, la segunda falla con un mensaje claro o no hace nada. Ninguna muestra de una versión ajena entra en el loss.

### C4. Si falla la LAN, se graban acciones aleatorias como si fueran de la política

**Diagnóstico.** Tras 2 reintentos fallidos, `SC2V2LANClient.request_logits` (alrededor de las líneas 111–117) devuelve logits en cero. El bot muestrea de una distribución uniforme sobre las acciones válidas y **graba ese paso como decisión de la política** con log-prob uniforme.

**Cambio propuesto.**
- `request_logits` devuelve `None` (o lanza una excepción propia) cuando falla.
- En `on_step`: si no hay logits, ejecutar NO_OP y **no grabar** el paso. Se acumula la recompensa del intervalo en el siguiente paso grabado, o se corta la trayectoria con `truncated=True`; elegir una opción y documentarla.
- Contar los fallos por episodio. Si superan un umbral (por ejemplo 2 % de los pasos), descartar el episodio entero y avisar en el log.
- Descartar o marcar también los pasos con `backend_code` distinto del esperado (ver C1).

**Criterios de aceptación.** Test con un servidor mock que corta la conexión: el rollout resultante no contiene pasos de ese intervalo.

### C5. Timeout de 240 s y tratamiento de la truncación

**Diagnóstico.**
- `run_collection_loop` mata el subproceso con `proc.wait(timeout=240)`. Los datos solo se escriben en `on_end`, así que **todo episodio que dure más de 240 s de reloj se pierde**. Con `--max-steps 2400`, un viaje de ida y vuelta LAN por paso y 2 workers, es probable que pase. El efecto es un sesgo de supervivencia hacia partidas cortas.
- Al alcanzar `max_game_steps` se aplica `done=True` con recompensa terminal de −0.3. Es una **truncación**, no una terminación: GAE debería continuar desde V(s_T) en lugar de asumir valor 0.

**Cambio propuesto.**
1. Hacer el timeout configurable (`--episode-timeout`, por defecto proporcional a `max_steps`, por ejemplo `60 + 0.15 * max_steps` s) y separar el timeout por "cuelgue" (sin progreso de `iteration` durante X s) del timeout total.
2. Dentro del bot, añadir un presupuesto de reloj: si se acerca al límite, poner `reached_step_limit=True` y llamar a `leave()` para que `on_end` se ejecute y se guarde lo recolectado.
3. Añadir el campo `truncated` (bool por paso) al rollout. En `compute_gae_returns`:
   - `dones[t]` (terminación real: victoria o derrota) → `next_v = 0`.
   - `truncated[t]` → `next_v = V(s_{t+1})`. Para ello hay que guardar la observación final (`final_map_obs`, `final_vec_obs` por episodio) o, como aproximación, usar `V(s_t)`.
   - Ambos cortan la acumulación de GAE entre episodios.
4. Quitar la recompensa terminal artificial de −0.3 por timeout. Si se mantiene, justificarla.

**Criterios de aceptación.** Test unitario de `compute_gae_returns` con un episodio terminado y otro truncado: el truncado usa la estimación de valor de continuación. En una recolección real, el log informa de cuántos episodios se perdieron (objetivo: 0).

---

## 4. Cambios P1

### C6. Temperatura vs log-prob

**Diagnóstico.** `_masked_softmax_sample` muestrea con temperatura T pero devuelve el log-prob con T=1. El comentario "para que PPO sea insesgado" es incorrecto: la política de comportamiento es la templada, así que el ratio debe usar el log-prob de lo que realmente se muestreó. Con T=1, el valor por defecto en `--collect-rl`, no tiene efecto, pero es una trampa latente.

**Cambio propuesto.** Opción A (recomendada): en modo `collect_rl`, prohibir T≠1 (validarlo en argparse). Opción B: devolver el log-prob templado y tratarlo como μ (encaja con la corrección de importancia de C1). Corregir el comentario en cualquier caso.

### C7. Recompensa PBRS

**Diagnóstico** (`_compute_step_reward`, alrededor de las líneas 467–494):
- Se usa `r = Φ(s') − Φ(s)` en lugar de `γΦ(s') − Φ(s)`.
- El potencial final no se anula en el estado terminal. La suma telescópica deja `Φ(s_T) − Φ(s_0)`, lo que premia terminar con mucho potencial: por ejemplo, un timeout con ejército grande.
- `np.clip(r, -1.5, 1.5)` recorta el término de potencial, y con eso se pierde la garantía de invariancia de la política óptima (Ng et al., 1999).
- Las escalas mezclan magnitudes muy distintas (por ejemplo, `killed_value/400` puede dar +10 en un combate frente a una recompensa terminal de ±2). Los términos de shaping dominan sobre ganar o perder.

**Cambio propuesto.**
- `r_shaping = γ·Φ(s') − Φ(s)` usando `cfg.gamma`; en el último paso, `Φ(s_terminal) := 0` (solo en terminación real; en truncación, ver C5).
- No recortar el término de potencial. Si hace falta estabilidad, normalizar las recompensas con un running std en `train_rl` o recortar solo las penalizaciones no potenciales.
- Reescalar Φ para que sus variaciones típicas por episodio sean comparables o menores que la recompensa terminal. Proponer valores y justificarlos con estadísticas de un rollout si es posible.
- Mantener separadas en el código la "recompensa de tarea" (terminal y penalizaciones) y el "shaping", y registrar ambas por episodio.

### C8. Recolección con actor FP32 local

**Motivación.** Cada iteración de RL exige ahora ONNX → cuantización → `.hef` (DFC con RAM insuficiente en WSL) → subir a la RPi. La NPU no es el cuello de botella. Un actor de menos de 600K parámetros corre en pocos ms en el i5-11400 con ONNX Runtime CPU.

**Cambio propuesto.**
1. Crear `src/local_policy.py` con una clase `LocalONNXPolicy` que exponga **la misma interfaz** que `SC2V2LANClient.request_logits(map_obs, vec_obs) -> (macro, micro, spatial, ms, backend_code)`, con `backend_code=3` por ejemplo. Usar `onnxruntime` con `intra_op_num_threads=1` por worker.
2. Añadir el flag `--backend {hailo,local}` en `pc_sc2_client.py` (por defecto `hailo` para `--play` y `local` para `--collect-rl`). Añadir `--onnx-path`.
3. Crear `entrenar_rl_local.bat`, que recolecta con `--backend local`.
4. Ciclo recomendado:
   - Iterar recolección local → `train_rl` → reexportar ONNX, sin compilar `.hef`.
   - Cada N iteraciones: compilar `.hef`, desplegar y ejecutar un **benchmark de evaluación** con win-rate FP32 vs INT8 sobre las mismas semillas, mapas y dificultad.
5. Con `--backend local` se cumple de forma natural que `behav_lp == old_lp` (C1), salvo por diferencias numéricas entre ONNX Runtime y PyTorch. Verificar paridad en `verify_v2.py`.

**Criterios de aceptación.**
- Paridad ONNX Runtime vs PyTorch: |Δlogits| < 1e-4.
- La recolección con `--backend local` no necesita la RPi encendida.
- Hay un script o modo `--evaluate` que da el win-rate de N partidas con temperatura greedy o baja, para ambos backends.

---

## 5. Cambios P2 (mejoras de diseño; evaluar coste/beneficio)

### C9. Heatmap espacial condicionado por acción

**Diagnóstico.** `spatial_logits` tiene forma `[1, 2, 32, 32]`: **un solo** heatmap macro para las 14 acciones espaciales (depósito, CC, refinería, MULE, add-ons…) y uno micro para las 9 acciones espaciales micro. El lugar no depende de qué acción se eligió. Los ejecutores lo compensan en parte (el CC se ajusta a la expansión libre, la refinería al géiser más cercano), pero el heatmap tiene que servir de compromiso entre objetivos incompatibles.

**Cambio propuesto.** Sacar un canal por acción espacial: `spatial_logits [1, 14 + 9, 32, 32]`. Así se condiciona por acción sin decodificación autoregresiva (que en Hailo exigiría una segunda inferencia). En el PC, tras muestrear `macro_id`, se muestrea la posición del canal correspondiente.
- Mapeo `macro_id → canal` y `micro_id → canal` en `config.py` (`SPATIAL_MACRO_CHANNEL`, `SPATIAL_MICRO_CHANNEL`).
- Cambiar la última capa de `spatial_head`: `Conv2d(64, 23, 1)`. El coste en MACs es marginal; **verificar que sigue cabiendo en un solo contexto** con DFC.
- La respuesta pasa de 8,364 a unos 94,232 bytes (12 de cabecera + (28+12+23·1024)·4). Subir `PROTOCOL_VERSION` a 3 y actualizar el servidor, el cliente, `RESP_*`, `train_bc`, `train_rl`, `verify_v2` y los nombres de salida en `compile_hef`.
- Opcional: usar como máscara espacial las celdas transitables/construibles (canal 14) para reducir posiciones imposibles.

**Criterios de aceptación.** Compila en un solo contexto. El test de protocolo mock pasa con v3. BC y PPO usan el canal correcto (test con acciones sintéticas).

### C10. Horizonte de crédito

**Diagnóstico.** Una decisión cada 8 game loops con γ=0.99 da un horizonte efectivo de unos 100 pasos, alrededor de 35 s de juego. Es corto para decisiones macro, como expandirse, cuyo efecto tarda minutos.

**Opciones a evaluar (elegir una o combinar):**
- γ=0.995–0.997 con λ=0.95.
- Decisión macro cada M ticks (por ejemplo M=3) manteniendo micro en cada tick. En los ticks sin decisión macro se fuerza NO_OP y su log-prob no entra en el ratio. Hay que acumular la recompensa correctamente (SMDP).
- Subir `game_step` en recolección a 12–16 si la micro no se resiente.

### C11. DAgger (opcional)

La imitación pura con el profesor heurístico sufre errores acumulados: la política visita estados que el profesor nunca vio. Propuesta: modo `--collect-dagger`, donde actúa la política (local FP32) y se graba la etiqueta del profesor (`choose_terran_teacher_actions`) en cada estado visitado. Se agrega a `data/sc2_v2_bc_dataset.npz` y se reentrena la imitación. Mezcla β_i decreciente entre profesor y política.

---

## 6. Orden de implementación sugerido

```mermaid
flowchart TD
    A["C2 BN/Dropout eval en PPO"] --> B["C1 old_lp FP32 + IS truncado"]
    B --> C["C3 buffer versionado on-policy"]
    C --> D["C4 descartar pasos con fallo LAN"]
    D --> E["C5 timeout + truncation en GAE"]
    E --> F["C6 temperatura"]
    F --> G["C7 PBRS correcto"]
    G --> H["C8 backend local FP32 + evaluate"]
    H --> I["Entrenar BC -> validar Easy/Medium en FP32"]
    I --> J["Compilar HEF + comparar FP32 vs INT8"]
    J --> K["C9/C10/C11 según resultados"]
```

## 7. Validación global esperada

1. `python -m src.verify_v2` pasa, con tests nuevos para C1, C2, C4, C5, C6 y, si se implementa, C9.
2. Prueba de humo: 2 partidas `--collect-rl --backend local --max-steps 300` → `train_rl --epochs 1` → el log muestra ratio inicial de 1.0, `clip_fraction` en 0 en el primer minibatch y 0 episodios perdidos.
3. Informe de degradación por cuantización: |Δlog-prob| INT8 vs FP32 y win-rate FP32 vs INT8 sobre ≥ 20 partidas idénticas.

---

## 8. Hoja de ruta de implementación y flujo de trabajo híbrido

Distribución recomendada de hardware según el cuello de botella de cada etapa:
- **PC Windows (i5-11400, 6c/12h):** Motor StarCraft II (`pc_sc2_client.py` en recolección Teacher/RL y evaluación) + entrenamiento PPO (`train_rl.py`).
- **Google Colab (GPU):** Preentrenamiento supervisado BC (`train_bc.py`).
- **Laptop Linux (i5-1135G7, 20 GB RAM, CachyOS):** Compilación ONNX → HAR → `.hef` con Hailo DFC v3.34.0 (`compile_hef.py`, evitando el límite de ~7 GB de WSL2) y transferencia a la RPi 5.
- **Raspberry Pi 5 + Hailo-8:** Inferencia INT8 en tiempo real (`rpi_hailo_server.py`) para evaluación de paridad y despliegue final.

### Paso 1 — Correcciones bloqueantes P0 (código en PC Windows)
1. **C2 (`train_rl.py`):** Poner `actor.eval()` durante las épocas PPO manteniendo el cálculo de gradientes (opcional: pasada sin gradientes para recalibrar *running stats* de `BatchNorm2d` antes de exportar).
2. **C1 (`pc_sc2_client.py`, `train_rl.py`):** Renombrar log-probs recolectados a `behav_lp_*`, guardar `backend_code`, recalcular `old_lp_*` en FP32 con $\theta_{\text{old}}$ en `eval()` antes de la primera época PPO y aplicar IS truncado $\rho = \min(1, \exp(\text{old\_lp}_{\text{FP32}} - \text{behav\_lp}))$ si se recolecta en INT8.
3. **C3 (`pc_sc2_client.py`, `train_rl.py`):** Añadir `policy_version` por paso/rollout, rechazar datos de versiones ajenas en PPO y archivar el `.npz` consumido en `models/rollouts_archive/`.
4. **C4 (`pc_sc2_client.py`):** En `request_logits`, devolver `None` (o lanzar excepción) si falla la LAN; ejecutar `NO_OP` sin grabar el paso y descartar episodios con $>2\%$ de fallos.
5. **C5 (`pc_sc2_client.py`, `train_rl.py`):** Hacer `--episode-timeout` proporcional a `--max-steps`, separar timeout por cuelgue, añadir campo `truncated` (distinto de `dones`), hacer bootstrapping con $V(s_T)$ en `compute_gae_returns` y eliminar la penalización artificial de `-0.3`.
6. **Verificación P0:** Añadir tests unitarios en `src/verify_v2.py` y confirmar `python -m src.verify_v2` en verde.

### Paso 2 — Mejoras de estabilidad y flujo local P1 (código en PC Windows)
1. **C6 (`pc_sc2_client.py`):** Prohibir `temperature != 1.0` en `--collect-rl` (o registrar `behav_lp` templado).
2. **C7 (`pc_sc2_client.py`):** Corregir PBRS a $r_{\text{shaping}} = \gamma \Phi(s') - \Phi(s)$ con $\Phi(s_{\text{terminal}}) = 0$, quitar `np.clip` sobre el potencial y reescalar $\Phi$ para que no eclipse la recompensa terminal ($\pm 2.0$). Separar en logs `reward_task` y `reward_shaping`.
3. **C8 (`src/local_policy.py`, `pc_sc2_client.py`, `sincronizar_desde_drive.bat`):** Implementar `LocalONNXPolicy` (ONNX Runtime CPU con `intra_op_num_threads=1`), añadir `--backend {hailo,local}` (por defecto `local` en `--collect-rl`), modo `--evaluate` para win-rate reproducible, y actualizar `sincronizar_desde_drive.bat` a los nombres `sc2_v2_*`.
4. **Prueba de humo:** 2 partidas `--collect-rl --backend local --max-steps 300` → `train_rl --epochs 1` → verificar `ratio_mean ≈ 1.0`, `clip_fraction = 0` en época 1 minibatch 1, y `0` episodios perdidos.

### Paso 3 — Preentrenamiento BC (Windows → Colab → Windows)
1. **PC Windows:** Recolectar demostraciones Teacher (`recolectar_teacher_bc.bat` → `data/sc2_v2_bc_dataset.npz`).
2. **Colab (GPU):** Ejecutar `train_bc.py` → genera `models/sc2_v2_actor.pth`, `models/sc2_v2_bc_anchor.pth`, `models/sc2_v2_actor.onnx` y `models/sc2_v2_calib.npz`.
3. **PC Windows:** Validar el agente BC con `--evaluate --backend local` frente a `Easy` y `Medium` antes de iniciar RL.

### Paso 4 — Bucle RL + Compilación periódica en CachyOS
1. **PC Windows:** Ejecutar el bucle iterativo RL en FP32 local (ver sección 9).
2. **Laptop CachyOS (20 GB RAM):** Compilar `.onnx` + `sc2_v2_calib.npz` → `models/sc2_v2_agent.hef` con `compile_hef.py` y subirlo a la RPi 5.
3. **RPi 5 + Windows:** Correr benchmark de evaluación comparando `--backend local` (FP32) vs `--backend hailo` (INT8) sobre $\ge 20$ partidas con las mismas semillas/mapas.

### Paso 5 — Mejoras P2 (según resultados de Step 4)
* Evaluar e implementar en orden de necesidad: **C10** (subir $\gamma$ a `0.995–0.997`), **C9** (heatmaps espaciales por acción `[1, 23, 32, 32]`, verificando compilación single-context en DFC) y **C11** (DAgger si el agente BC/RL diverge del profesor).

---

## 9. Nota sobre el proceso iterativo

> [!NOTE]
> **Ciclo iterativo recomendado (desacoplado de la NPU durante el entrenamiento):**
> 1. **Iteración de entrenamiento (solo PC Windows):**
>    - Recolectar $N$ partidas (p. ej. 40–60 episodios) con `--collect-rl --backend local` usando el `sc2_v2_actor.onnx` vigente.
>    - Ejecutar `train_rl.py` (actualiza `sc2_v2_actor.pth`, `sc2_v2_critic.pth`, reexporta `sc2_v2_actor.onnx`, actualiza `sc2_v2_calib.npz` y archiva el rollout usado).
>    - Evaluar win-rate rápido en FP32 (`--evaluate --backend local`). Si supera el umbral del currículo (p. ej. $\ge 60\%$), subir dificultad (`Easy → Medium → Hard`).
> 2. **Checkpoint de hardware (cada 3–5 iteraciones o al cambiar arquitectura):**
>    - Transferir `sc2_v2_actor.onnx` y `sc2_v2_calib.npz` a la laptop con **CachyOS (20 GB RAM)** y compilar `sc2_v2_agent.hef`.
>    - Desplegar en la **Raspberry Pi 5** y ejecutar el benchmark pareado **FP32 vs INT8** ($\ge 20$ partidas idénticas) para medir si la cuantización INT8 mantiene el win-rate y cuánto diverge `|old_lp_fp32 - behav_lp_int8|`.

---

## 10. Qué documentar para análisis futuros y publicación de tesis de ingeniería

Para que el proyecto sea defendible y reproducible en una tesis de ingeniería, registrar de forma sistemática por cada experimento/iteración (en CSV/JSON o bitácora en `docs/`):

1. **Trazabilidad y reproducibilidad:**
   - Commit de Git (`HEAD`), versión de `SC2`, mapas, razas enemigas, semillas fijas de evaluación, y `policy_version` (hash del `.onnx`/`.hef`).
   - Hiperparámetros exactos (`gamma`, `gae_lambda`, `ppo_clip`, `kl_beta`, `entropy_coef`, `lr`, `batch_size`, `game_step`, `max_steps`).
2. **Diagnósticos de validez de PPO (evidencia de que las correcciones P0/P1 funcionan):**
   - Ratio inicial medio y `clip_fraction` en la época 1 (antes y después de C1/C2).
   - Evolución por iteración de: `policy_loss`, `kl_loss` contra `bc_anchor`, `entropy`, `critic_huber_loss`, episodios perdidos por timeout (objetivo: `0`) y pasos descartados por red.
   - Desglose de recompensa por episodio: `reward_task` (victoria/derrota) vs `reward_shaping` (PBRS), y longitud media de episodio (para demostrar eliminación del sesgo de supervivencia de C5).
3. **Impacto de la cuantización INT8 (contribución clave en Edge AI / Hailo-8):**
   - Comparativa pareada **FP32 (ONNX Runtime) vs INT8 (Hailo-8)** sobre $\ge 20$ partidas idénticas: win-rate (%), duración media, minerales/ejército acumulado.
   - Divergencia numérica de política: media y percentil 95 de `|old_lp_fp32 - behav_lp_int8|` y fracción de muestras con $\rho < 0.8$.
   - Resultados de compilación en Hailo DFC: tamaño del modelo (parámetros, MACs), uso de contextos (1 contexto vs multi-contexto), pico de RAM durante compilación (justificando la migración de WSL2 7 GB a Linux nativo 20 GB).
4. **Rendimiento de sistema y tiempo real (Edge + LAN):**
   - Latencia de inferencia pura en NPU (`npu_ms`, ~5 ms) vs latencia total de red (`RTT_ms`) vs presupuesto del `game_step` en SC2.
   - Throughput de recolección (partidas/hora y pasos/segundo en Windows con $W$ workers) y tiempo de entrenamiento por época en CPU vs GPU (Colab).
5. **Estudios de ablación recomendados para la tesis:**
   - BC puro vs BC + PPO.
   - FP32 vs INT8 (degradación por cuantización).
   - Opcional si se implementa C9/C10: heatmap compartido (2 canales) vs condicionado por acción (23 canales), y $\gamma = 0.99$ vs $\gamma = 0.995$.

---

## Registro de revisión e implementación

**Estado de revisión:** Todos los diagnósticos fueron contrastados contra el código (`src/train_rl.py`, `src/pc_sc2_client.py`, `src/model.py`, `src/config.py`, `hailo_sdk.client.log`) y **implementados** junto con su suite de verificación (`src/verify_v2.py`).

| ID | Prioridad | Estado de revisión | Estado de código | Notas / Matices / Archivos |
|---|---|---|---|---|
| **C1** | P0 | **ACEPTADO** | **IMPLEMENTADO** | Recalcula `old_lp_fp32` en `src/train_rl.py`, aplica truncated IS `rho` y registra diagnósticos `\|old_lp_fp32 - behav_lp\|`; `src/verify_v2.py` valida `Ratio: 1.0000` y `Clip: 0.0%` con `actor_lr=0`. |
| **C2** | P0 | **ACEPTADO (con matiz)** | **IMPLEMENTADO** | `actor.eval()` durante todas las épocas PPO en `src/train_rl.py`; recalibración de *running stats* BN disponible como *opt-in* vía `--recalibrate-bn` (`False` por defecto) para no corromper *stats* en buffers pequeños. |
| **C3** | P0 | **ACEPTADO** | **IMPLEMENTADO** | `policy_version` (`sha1[:16]` del ONNX, protocol `v3`), lock + filtro estricto on-policy, registro `trained_versions` en `models/sc2_v2_policy_version.json` y archivado tras entrenar (`src/config.py`, `src/train_bc.py`, `src/train_rl.py`, `src/compile_hef.py`, `src/pc_sc2_client.py`, `src/rpi_hailo_server.py`). |
| **C4** | P0 | **ACEPTADO** | **IMPLEMENTADO** | `SC2V2LANClient.request_logits()` retorna `None` si falla LAN tras reintentos; `launch_live_sc2_match()` aborta y descarta si falla >2% de pasos (`src/pc_sc2_client.py`). |
| **C5** | P0 | **ACEPTADO** | **IMPLEMENTADO** | Guarda `truncated` y `trunc_next_values`, limpia timeouts SC2 en Windows y POSIX, incorpora heartbeat/timeouts configurables (`--episode-timeout`, `--hang-timeout`) y bootstrap GAE en episodios truncados (`src/pc_sc2_client.py`, `src/train_rl.py`). |
| **C6** | P1 | **ACEPTADO** | **IMPLEMENTADO** | `_masked_softmax_sample(..., temperature=T)` divide logits por `T` antes de softmax/log-prob y bloquea `--collect-rl` si `temperature != 1.0` (`src/pc_sc2_client.py`). |
| **C7** | P1 | **ACEPTADO** | **IMPLEMENTADO** | Recompensa PBRS con `gamma`, potencial sin `np.clip`, terminal separado y métricas `reward_task`/`reward_shaping` diferenciadas (`src/pc_sc2_client.py`). |
| **C8** | P1 | **ACEPTADO** | **IMPLEMENTADO** | Nuevo cliente `LocalONNXPolicy` en `src/local_policy.py` con `--backend`, `--onnx-path`, `--evaluate`, `--seed`, `--eval-json` en `src/pc_sc2_client.py`; scripts `entrenar_rl_local.bat` y `sincronizar_desde_drive.bat` actualizados a V2. |
| **C9** | P2 | **ACEPTADO (con matiz)** | **IMPLEMENTADO** | `spatial_head` emite 23 canales (`14` macro + `9` micro) en `src/model.py` (`477,247` params), protocolo binario `v3` (`94,392` B) en `src/config.py` / `src/rpi_hailo_server.py` / `src/pc_sc2_client.py`, sin máscara espacial de canal 14 (`path_grid`) para preservar habilidades válidas fuera de pathing; falta validar compilación 1-contexto en Hailo DFC sobre hardware/CachyOS. |
| **C10** | P2 | **ACEPTADO** | **IMPLEMENTADO** | `V2Config.gamma = 0.995` en `src/config.py` (sin complejidad SMDP en esta fase). |
| **C11** | P2 | **ACEPTADO (opcional)** | **IMPLEMENTADO** | Soporte `--collect-dagger` y `--dagger-beta` (`0.3` por defecto) en `src/pc_sc2_client.py`. |
