# Resultados Experimento 2D Fuerte (`N_MESH = 95`, Comparación Justa)

Experimento de Poisson 2D en $\Omega = (-1, 1)^2$ con solución exacta $u^*(x, y) = \sin(\pi x)\sin(\pi y)$, formulación fuerte (S1), cut-off $(1-x^2)(1-y^2)$, cuadratura Monte Carlo estratificada $P_0$ con **`N_MESH = 95` ($9025$ puntos) en todas las fases y todas las PINN**, optimizador híbrido LS/Adam y clave independiente `keys[n_hidden + 2]` para `b_in`.

- **Rama:** `fix/strong-2d-mesh95` (commit `1701c84`, sin push)
- **CSVs:** `results/strong_2d_mesh95/csv_data/`
- **Checkpoints:** `results/strong_2d_mesh95/checkpoints/`
- **Log completo:** `results/strong_2d_mesh95/run.log`
- **Figuras regeneradas:** `results/strong_2d_mesh95/figures/` (`fig10`–`fig13`, `.png` y `.pdf`)

---

## 1. Tabla comparativa por época (2000, 4000 y 6000)

*Nota:* El historial registra el error $H^2$ cada 10 épocas (`0, 10, ..., 5990`) y la varianza empírica cada 50 épocas (`0, 50, ..., 5950`), antes del paso LS final de cada red. Las medianas se calculan sobre la ventana de las últimas 500 épocas previas a cada hito (`[1500, 2000)`, `[3500, 4000)`, `[5500, 6000)`).

| Época | Modelo | Error $H^2$ (último) | Error $H^2$ (mediana últ. 500) | Varianza (última) | Varianza (mediana últ. 500) | Parámetros (sin $\kappa$) | Tiempo acumulado |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2000** | **RUNNs** ($u^0$) | `0.636242%` | `0.705947%` | `7.6890e-02` | `9.8315e-02` | 2,772 | `299.48 s` |
| **2000** | **PINN pequeña** | `0.636242%` | `0.705947%` | `7.6890e-02` | `9.8315e-02` | 2,772 | — *(total 6000 ep: `1033.23 s`)* |
| **2000** | **PINN grande** | `0.420004%` | `0.480644%` | `3.6282e-02` | `4.3517e-02` | 8,382 | — *(total 6000 ep: `5183.59 s`)* |
| **4000** | **RUNNs** ($u^0+\delta^0$) | `0.204955%` | `0.211290%` | `2.7769e-04` | `3.0564e-04` | 5,544 | `767.11 s` |
| **4000** | **PINN pequeña** | `0.365007%` | `0.392166%` | `1.8794e-02` | `2.2406e-02` | 2,772 | — |
| **4000** | **PINN grande** | `0.205512%` | `0.225805%` | `6.9269e-03` | `8.9950e-03` | 8,382 | — |
| **6000** | **RUNNs** ($u^0+\delta^0+\delta^1$) | **`0.087815%`** | **`0.092175%`** | **`8.9696e-05`** | **`8.7901e-05`** | **8,316** | **`1280.22 s`** |
| **6000** | **PINN pequeña** | `0.225008%` | `0.268684%` | `9.1074e-03` | `7.3292e-03` | 2,772 | `1033.23 s` |
| **6000** | **PINN grande** | `0.159173%` | `0.184411%` | `4.4040e-03` | `3.6550e-03` | 8,382 | `5183.59 s` |

---

## 2. Error $H^2$ final tras el último paso LS (post-LS)

| Modelo | Error $H^2$ final post-LS | Error puntual máx. en dominio | Tiempo total |
| :--- | :---: | :---: | :---: |
| **PINN pequeña** (`neurons=20`) | `0.333922%` | `3.910532e-03` | `1033.23 s` |
| **PINN grande** (`neurons=42`) | `0.139235%` | `3.331831e-04` | `5183.59 s` |
| **RUNNs** — Fase 0 ($u^0$) | `0.632883%` | — | `299.48 s` |
| **RUNNs** — Fase 1 ($u^0+\delta^0$) | `0.202595%` | — | `767.11 s` *(+467.63 s)* |
| **RUNNs** — Final ($u^0+\delta^0+\delta^1$) | **`0.086794%`** | **`2.203937e-04`** | **`1280.22 s`** *(+513.11 s)* |

---

## 3. Factor de mejora de RUNNs frente a cada PINN (época 6000)

| Comparación | Ratio Error $H^2$ (último registro) | Ratio Error $H^2$ (mediana últ. 500) | Ratio Error $H^2$ (final post-LS) | Ratio Varianza (mediana últ. 500) | Ratio Tiempo (PINN / RUNNs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RUNNs vs. PINN pequeña** | **2.56× menor** | **2.91× menor** | **3.85× menor** | **83.4× menor** | 0.81× |
| **RUNNs vs. PINN grande** | **1.81× menor** | **2.00× menor** | **1.60× menor** | **41.6× menor** | **4.05× más rápido** |

---

## 4. Comparación con los resultados antiguos (`55 / 75 / 95`)

*Advertencia:* Los resultados antiguos (CSVs en `/Users/pherrera/RUNNs/`) usaban `Nx=Ny=55` para PINN y $u^0$, `mesh_sizes=[75, 95]` para $\delta^0, \delta^1$, **y además** tenían el bug de clave compartida (`keys[1]` para `log_mags` y `b_in`), que en la nueva corrida se corrigió a `keys[self.n_hidden + 2]`.

| Época | Modelo | Error $H^2$ antiguo (`55/75/95`, `b_in=keys[1]`) | Error $H^2$ nuevo (`95/95/95`, `b_in` indep.) | Varianza antigua | Varianza nueva |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **2000** | RUNNs ($u^0$) | `0.605950%` (med `0.685940%`) | `0.636242%` (med `0.705947%`) | `2.9552e-01` | `7.6890e-02` |
| **2000** | PINN pequeña | `0.605950%` (med `0.685940%`) | `0.636242%` (med `0.705947%`) | `2.9552e-01` | `7.6890e-02` |
| **4000** | RUNNs | `0.161987%` (med `0.168663%`) | `0.204955%` (med `0.211290%`) | `5.5147e-04` | `2.7769e-04` |
| **4000** | PINN pequeña | `0.299453%` (med `0.339236%`) | `0.365007%` (med `0.392166%`) | `6.0481e-02` | `1.8794e-02` |
| **6000** | RUNNs | `0.115751%` (med `0.119466%`) | **`0.087815%`** (med **`0.092175%`**) | `1.5608e-04` | **`8.9696e-05`** |
| **6000** | PINN pequeña | `0.184111%` (med `0.235792%`) | `0.225008%` (med `0.268684%`) | `8.8144e-02` | `9.1074e-03` |

---

## 5. Comprobaciones (a)–(e) (extraídas de `results/strong_2d_mesh95/run.log`)

- **(a) Puntos de integración por fase:** `95 × 95 = 9025` puntos (`P=0`) en **todas** las fases ($u^0, \delta^0, \delta^1$) y en ambas PINN (pequeña y grande).
- **(b) Parámetros entrenables (sin contar `kappas`):**
  - Red pequeña (`neurons=20`): **`2,772`**
  - RUNNs total (3 redes pequeñas): **`8,316`**
  - PINN grande (`neurons=42`): **`8,382`**
- **(c) Coincidencia exacta PINN pequeña vs. $u^0$ (primeras 2000 épocas):**
  - `max |err diff| = 0.000e+00`, `max |var diff| = 0.000e+00`.
- **(d) Error puntual en el borde y en todo el dominio (malla $50\times 50$):**
  - **PINN pequeña:** `max |err|` borde = **`1.224e-16`**, `max |err|` dominio = **`3.910532e-03`**.
  - **PINN grande:** `max |err|` borde = **`1.224e-16`**, `max |err|` dominio = **`3.331831e-04`**.
  - **RUNNs:** `max |err|` borde = **`1.224e-16`**, `max |err|` dominio = **`2.203937e-04`**.
  - *(Se confirma que el error en el borde es cero máquina $\sim 10^{-16}$, descartando el artefacto de $\pm 2\text{--}3$ en las esquinas de la Fig. 13 antigua.)*
- **(e) Percentiles NCPSD y bandas $[\kappa_{\min}, \kappa_{\max}]$:**
  - **$\delta^0$:** `N=128`, `N_pad=None`, `s=0`, percentiles `[0.05, 0.75]` → **`kappa in [25.7038, 40.6342]`**.
  - **$\delta^1$:** `N=256`, `N_pad=1024`, `s=0`, percentiles `[0.01, 0.75]` → **`kappa in [4.2130, 112.0126]`**.

---

## 6. Figuras regeneradas

- **Fig. 10:** `results/strong_2d_mesh95/figures/fig10_error_and_variance.{png,pdf}`
- **Fig. 11:** `results/strong_2d_mesh95/figures/fig11_error_vs_correction.{png,pdf}`
- **Fig. 12:** `results/strong_2d_mesh95/figures/fig12_residuals.{png,pdf}`
- **Fig. 13:** `results/strong_2d_mesh95/figures/fig13_final_pointwise_error.{png,pdf}`
