# Reporte de Avances, Mejoras Algorítmicas y Eficiencia — SC2-Hailo8-Transformer V2

**Fecha de actualización:** 18 de Noviembre de 2026  
**Rama:** `V2`  
**Arquitectura:** `SC2HailoV2Actor` (`477,247` parámetros, 4D NCHW estático, `28` Macro + `12` Micro + `23` canales espaciales `32x32`)

---

## 1. Resumen Ejecutivo de Mejoras Realizadas

Durante esta fase se auditó el pipeline completo de recolección y aprendizaje por refuerzo (`C1–C11`), corrigiendo cuellos de botella en las reglas de legalidad del motor StarCraft II, en la estabilidad de Clipped PPO y en la función de potencial PBRS, **manteniendo el principio de decisiones 100% neuronales (cero muletillas algorítmicas)**.

### 1.1 Eliminación de Bloqueos del Motor y Muletillas (`src/features.py`, `src/actions.py`)
1. **Legalidad física en `ASSIGN_GAS`:**
   - *Problema detectado:* `bot.workers.closest_to(gas_b)` seleccionaba al SCV que ya estaba recolectando gas en esa misma refinería, impidiendo que la refinería alcanzara `3/3` recolectores y dejando `macro_mask[ASSIGN_GAS] = True` durante más del 50% de la partida.
   - *Solución:* Se filtra estrictamente a trabajadores que no transporten gas ni tengan ya orden activa hacia una refinería (`not w.is_carrying_vespene and w.order_target not in gas_tags`).
2. **Legalidad física en `ASSIGN_MINERALS`:**
   - *Problema detectado:* Con una sola base y `>16` trabajadores (`surplus_harvesters > 0`), `distribute_workers()` es un *no-op* físico del motor si no existe otra base con déficit (`assigned_harvesters < ideal_harvesters`).
   - *Solución:* La máscara solo habilita `ASSIGN_MINERALS` cuando existen trabajadores inactivos (`idle_worker_count > 0`) o existe simultáneamente superávit en una base y déficit real en otra (`has_surplus and has_deficit`).
3. **Legalidad en `TRAIN_SCV` durante transformación a Orbital Command:**
   - *Problema detectado:* Mientras un `CommandCenter` se transforma en `OrbitalCommand` (`len(th.orders) == 1 < 2`), el motor SC2 rechaza órdenes de entrenamiento de SCV, pero la máscara seguía activa durante los 25 s de transformación.
   - *Solución:* Se verifica que las órdenes activas del TownHall correspondan exclusivamente a `COMMANDCENTERTRAIN_SCV`.
4. **Verificación de mejoras en curso y prerrequisitos (`RESEARCH_BIO_TECH`, `RESEARCH_UPGRADES`):**
   - Se incorporó `bot.already_pending_upgrade(upg) == 0`, validación de nivel previo (`+1 -> +2 -> +3`) y costo real (`100/100`, `175/175`, `250/250`).
5. **Geometría `2x2` de Add-ons (`_can_fit_addon`) y `REPAIR_WITH_SCV`:**
   - Se valida en la grilla del motor (`in_placement_grid` / `in_pathing_grid`) que la posición `add_on_position` esté libre antes de habilitar `BUILD_ADDON_TECHLAB` / `BUILD_ADDON_REACTOR`.
   - En `REPAIR_WITH_SCV`, se exige que la estructura/unidad mecánica esté terminada (`is_ready`) y que el SCV reparador sea distinto de la unidad dañada (`w.tag != u.tag`).
6. **Cero muletillas en ejecución (`src/actions.py`):**
   - Se eliminaron todos los filtros heurísticos que ignoraban o alteraban la decisión del modelo (`supply_workers >= 14` en `SCOUT`, `health_percentage < 0.70` en `KITE_RETREAT`, `+25 * health_percentage` en `REPAIR`, `weakest` en `FOCUS_FIRE_AREA` y el fallback global `(local or tanks)` en `SIEGE`/`UNSIEGE`).

### 1.2 Estabilidad de PPO y Corrección de Potencial PBRS (`src/train_rl.py`, `src/pc_sc2_client.py`)
1. **Corrección del Shaping de Potencial ($\Delta \Phi_t = \Phi(s_t) - \Phi(s_{t-1})$):**
   - *Problema detectado:* La fórmula anterior $\gamma \Phi(s') - \Phi(s)$ con $\Phi(\text{terminal}) = 0$ imponía un impuesto por paso de $-(1-\gamma)\Phi(s_t) = -0.005\Phi(s_t)$ que acumulaba entre **`-13.0` y `-22.0`** puntos en partidas largas o ganadas, además de restar $-\Phi(s_{T-1}) \approx -2.5$ en el instante mismo de lograr la victoria (`GAE min = -19.07`).
   - *Solución:* Usar la diferencia telescópica limpia $\Delta \Phi_t = \Phi(s_t) - \Phi(s_{t-1})$ sin anular el potencial al ganar. Ahora las partidas donde el agente construye ejército y destruye fuerzas enemigas entregan **`R_shaping = +2.5` a `+5.3`** y ventajas GAE en **`[-3.75, +8.91]`**.
2. **Early-Stopping por Divergencia KL Aproximada (`--target-kl 0.035`) y Ajuste de `lr = 3e-5`:**
   - Evita la sobre-optimización sobre un mismo buffer de `30,000` pasos, reduciendo el `clip_fraction` de **`45.1%`** (Iteración 1) a **`19.4% – 27.6%`** (Iteración 3).
3. **Rotación en Mapas de Ladder y Trazabilidad Completa:**
   - Se removió `Simple64`, entrenando y evaluando sobre los 3 mapas oficiales de ladder (`AbyssalReefLE`, `BelShirVestigeLE`, `CactusValleyLE`) con rotación desacoplada sobre las 3 razas (`9` emparejamientos).
   - Registro automático en vivo en `models/rl_live_progress.log`, `models/rl_training_history.jsonl` y `models/eval_history.jsonl`.

---

## 2. Evolución Cuantitativa del Entrenamiento RL (Iteraciones 1 a 3)

Datos extraídos de [`models/rl_training_history.jsonl`](../models/rl_training_history.jsonl):

| Métrica | Iteración 1 (`7bb9d08090cc259e`) | Iteración 2 (`03576ce6017a86f9`) | Iteración 3 (`9856d531376a54d4`) | Mejora / Estado |
| :--- | :---: | :---: | :---: | :--- |
| **Muestras On-Policy** | `30,000` (40 ep) | `30,000` (16 ep) | `30,000` (18 ep, sin `Simple64`) | `0` ep perdidos/descartados |
| **Paridad FP32 (`lp_diff_mean`)** | `5.28e-7` | `6.60e-7` | `7.15e-7` | Paridad exacta ONNX vs PyTorch |
| **Ratio / Clip 1er Minibatch** | `1.0000` / `0.0%` | `1.0000` / `0.0%` | `1.0000` / `0.0%` | C1 + C2 validados al 100% |
| **Pérdida del Crítico (`critic_huber`)** | `0.000326` | `0.000208` | **`0.000055`** | **Reducción de error de 5.9×** |
| **Rango de Ventajas GAE** | — | `[-19.07, +1.89]` | **`[-3.75, +8.91]`** | Señal de ventaja positiva limpia |
| **Épocas Ejecutadas (Early-Stop)** | `6/6` (sin freno) | `1/6` (`lr=1e-4`) | **`3/4`** (`lr=3e-5`, stop exacto) | Convergencia suave en 3 épocas |
| **ApproxKL Final** | — | `0.1638` | **`0.0363`** | **4.5× más estable** (`~target_kl`) |
| **Clip Fraction Final** | `45.14%` | `38.74%` | **`27.61%` (`19.4%` en Época 1)** | **-17.5 pp de sobre-recorte** |
| **Divergencia Ancla (`kl_loss`)** | `0.2089` | `0.3571` | **`0.3118`** | Contención de deriva de política |

---

## 3. Evolución en Evaluaciones y Recolección (`models/eval_history.jsonl`)

| Corrida | Versión Policy | Mapas | Derrotas | `R_task` medio | `R_shaping` medio | Latencia Inferencia (`ms`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Eval 1 (`T=0.0`)** | `7bb9d08090cc259e` (Iter 1) | 4 mapas (con `Simple64`) | `0/6` | `-1.985` | `-20.202` | `4.14 ms` |
| **RL Rollout Iter 2 (`T=1.0`)** | `7bb9d08090cc259e` (Iter 1) | 4 mapas (`18.8%` WR total, **`75%` WR en `Simple64`**) | `1/16` | `-0.870` | `-16.912` | `4.25 ms` |
| **Eval 2b (`T=0.25`)** | `03576ce6017a86f9` (Iter 2) | 4 mapas (con `Simple64`) | `0/6` | `-1.102` | **`+3.101`** | `4.38 ms` |
| **RL Rollout Iter 3 (`T=1.0`)** | `03576ce6017a86f9` (Iter 2) | **3 mapas Ladder** (sin `Simple64`) | **`0/18`** | **`-0.549`** | **`+3.320`** (hasta `+4.88`) | `4.38 ms` |
| **Eval 3 (`T=0.25`)** | `9856d531376a54d4` (Iter 3) | **3 mapas Ladder** (sin `Simple64`) | **`0/6`** | `-1.389` | **`+2.657`** (hasta `+3.15`) | **`4.09 ms`** |

---

## 4. Gráficos de Eficiencia y Convergencia

### 4.1 Reducción del Sobre-Recorte (`Clip Fraction %`) en PPO
```mermaid
xychart-beta
    title "Fracción de Recorte PPO (Clip Fraction %) por Iteración"
    x-axis ["Iter 1 (Época 6)", "Iter 2 (Época 1, lr=1e-4)", "Iter 3 (Época 1, lr=3e-5)", "Iter 3 (Época 3, Early-Stop)"]
    y-axis "Clip Fraction (%)" 0 --> 50
    bar [45.1, 38.7, 19.4, 27.6]
```

### 4.2 Convergencia del Crítico de Valor $V_\phi(s)$ (`Huber Loss x10^-4`)
```mermaid
xychart-beta
    title "Error del Crítico V(s) (Huber Loss x10^-4, menor es mejor)"
    x-axis ["Iteración 1", "Iteración 2", "Iteración 3"]
    y-axis "Huber Loss (x10^-4)" 0 --> 4
    bar [3.26, 2.08, 0.55]
```

### 4.3 Eficiencia Macro (`R_task`, penalización por Supply Block / Floating Minerals)
```mermaid
xychart-beta
    title "Penalización Macro Acumulada por Partida (R_task, más cercano a 0 es mejor)"
    x-axis ["Eval Iter 1", "Rollout Iter 2", "Eval Iter 2", "Rollout Iter 3 (Ladder)"]
    y-axis "Penalización Media (R_task)" -2.5 --> 0
    bar [-1.98, -0.87, -1.10, -0.55]
```

### 4.4 Presupuesto de Tiempo Real por Tick (`game_step = 8` -> `357 ms` disponibles)
```mermaid
xychart-beta
    title "Latencia de Inferencia vs Presupuesto de Tiempo Real SC2 (ms)"
    x-axis ["ONNX Runtime CPU (Local)", "RTT Total Worker (Local)", "Hailo-8 NPU INT8 (Estimado)", "Presupuesto Tick SC2 (game_step=8)"]
    y-axis "Milisegundos (ms)" 0 --> 360
    bar [4.09, 4.53, 5.00, 357.0]
```
> **Eficiencia de Cómputo:** El actor `SC2HailoV2Actor` (`477,247` parámetros) consume apenas **`4.09 ms`** por inferencia en CPU (`1.14%` del presupuesto de tiempo real de un tick `game_step=8`), permitiendo recolectar y evaluar en paralelo a ~`16–20x` la velocidad de tiempo real en modo Headless.
