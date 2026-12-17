# Plan Técnico de Evolución: SC2-Hailo8-Transformer V2.1

> **Rama:** `V2.1` (divergida de `V2` tras estabilizar PPO en `9f7bfd1`).  
> **Principio rector:** `V2` permanece limpia, funcional e independiente; todo cambio que rompa compatibilidad con `PROTOCOL_VERSION=3`, `MAP_CHANNELS=16`, dataset BC o checkpoints de `V2` se desarrolla exclusivamente en `V2.1`.

---

## 1. Prerrequisitos de entrada (Compuertas de `V2`)

Antes de iniciar la implementación en `V2.1`, validar sobre `V2`:
- `build_fail_rate <= 0.02` en evaluación (`n >= 20`, `--seed 42`).
- `approx_kl_s_macro <= 0.05`.
- Win-rate estable `>= 66.7%` en `Medium` (`n >= 20`) tanto en `--backend local` (FP32) como en `--backend hailo` (INT8), verificando paridad $D_{\text{KL}}(\text{INT8} \parallel \text{FP32})$.
- Limpieza BC (`P1`) ejecutada: cobertura de los 7 canales vacíos, target gaussiano 2D, peso único `NO_OP`, split por `episode_id` y `sc2_v2_calib.npz` estratificado.

---

## 2. Alcance Técnico de V2.1

### A. Memoria Espacial POMDP en `EpisodeTrackerV2` (Niebla de Guerra)
Actualmente `EpisodeTrackerV2` solo mantiene 7 escalares (`gv[57..63]`), mientras que los canales enemigos `8..10` y `12` caen a `0.0` al perder visión.

- **Expansión de canales de mapa (`16 -> 17–18` canales):**
  1. **Memoria de última posición enemiga con decaimiento temporal:** indexado por **`bot.time`** (independiente de `game_step` o frecuencia de ticks) para recordar ejércitos móviles y expansiones ocultas.
  2. **Borrado estricto por visibilidad:** limpiar explícitamente la memoria espacial en toda celda con `vis >= 0.99` para evitar "enemigos fantasma".
  3. **Canal de *staleness* de exploración:** registrar tiempo transcurrido desde la última observación de cada celda `32x32`.
- **Validación:** ejecutar ablación aislada `16` vs `17–18` canales midiendo win-rate en mapas grandes (`BelShirVestigeLE`) y partidas largas.

### B. Horizonte Temporal Largo (`gamma` / SMDP)
- Evaluar incremento de `gamma=0.995 -> 0.997` o esquema **SMDP macro** para mejorar la asignación de crédito en decisiones macro tempranas dentro de partidas de `2,800–7,156` pasos.
- **Auditoría obligatoria de Reward Shaping:** antes de cambiar `gamma`, auditar y corregir `r_shaping = phi - prev_phi` en `src/pc_sc2_client.py` para garantizar invariancia de Potential-Based Reward Shaping (Ng et al., $F = \gamma \Phi(s') - \Phi(s)$).

### C. Protocolo TCP, Dataset y Compilación Hailo-8 (1 Contexto)
- **Protocolo binario:** incrementar `PROTOCOL_VERSION = 3 -> 4` (actualizando `REQ_BYTES` entre `pc_sc2_client.py` y `rpi_hailo_server.py`).
- **Pipeline de datos:** actualizar `parse_sc2_dynamics_terran_v2` en `src/replay_dataset.py`, re-recolectar `data/sc2_v2_bc_dataset.npz`, re-entrenar BC desde cero y regenerar `sc2_v2_calib.npz` estratificado.
- **Restricción crítica en Hailo-8 (`cluster_6`):** en `V2`, `cluster_6` ya opera al **`100%` de Control Utilization** (`IBs=67.2%`, 1 contexto INT8). Al añadir canales de entrada, es obligatorio compilar con Hailo DFC v3.34.0 (`--opt-level >= 1`) y verificar que `SC2HailoV2Actor` **siga cabiendo en 1 solo contexto INT8** sin cambio de contexto en la Raspberry Pi 5.

---

## 3. Lista de Verificación para Implementar V2.1
- [ ] Actualizar `MAP_CHANNELS` y `PROTOCOL_VERSION=4` en `src/config.py`.
- [ ] Implementar memoria espacial por `bot.time`, limpieza `vis >= 0.99` y canal de *staleness* en `src/features.py`.
- [ ] Auditar invariancia de `r_shaping` (Ng et al.) antes de ajustar `gamma` en `src/pc_sc2_client.py`.
- [ ] Actualizar `src/replay_dataset.py`, `src/verify_v2.py` y `src/rpi_hailo_server.py`.
- [ ] Re-recolectar BC, entrenar BC + calibración INT8 y compilar `.hef` validando **1 contexto** en Hailo-8.
- [ ] Correr PPO y comparar en `--backend local` y `--backend hailo` (`n >= 20`, `--seed 42`).
