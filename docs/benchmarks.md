# STITCH CNF Benchmarks & Ablation Summary (November 2026)

All experiments below were pre-registered before evaluation, tuned strictly on calibration/training folds, kept strictly blind to target-star flux, and verified for Gaia RP anchor preservation.

## 1. Ecliptic Pole Development Benchmark

Held-out splits:
- **Calibration:** `14,456` qualified pairs (`2,311` stars) / `27,262` all pairs (`2,370` stars)
- **Confirmation:** `14,398` qualified pairs (`2,256` stars) / `26,147` all pairs (`2,296` stars)
- **Test:** `28,840` qualified pairs (`4,576` stars) / `53,944` all pairs (`4,662` stars)

| Model | Cal Qual Step | Conf Qual Step | Test Qual Step | Test All Step | Test Qual Med CV | Test Qual Mean CV (`ddof=0/1`) | Test Anchor Bias / SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw PDCSAP | — | — | `1.042%` | `1.010%` | `1.335%` | `1.503% / —` | — |
| Production (`CNF102 × flat`) | — | — | `0.521%` | `0.511%` | `0.579%` | `0.740% / —` | — |
| `X9` (previous best) | `0.3338%` | `0.3304%` | `0.3246%` | `0.3209%` | `0.3498%` | `0.4583% / 0.5025%` | `-0.014% / 0.841%` |
| `SCNN3_SCENE` (3-seed Huber control) | `0.2939%` | `0.2875%` | `0.2820%` | `0.2754%` | `0.3023%` | `0.4050% / 0.4440%` | `-0.009% / 0.787%` |
| **`STITCH CNF` (3-seed 2D Scene 1D NSF)** | **`0.2862%`** | **`0.2877%`** | **`0.2788%`** | **`0.2723%`** | **`0.3003%`** | **`0.4011% / 0.4396%`** | **`-0.001% / 0.802%`** |

- **Beats Huber twin (`SCNN3_SCENE`):** `-0.0078 [-0.0127, -0.0035] pp` on cal and **`-0.0032 [-0.0064, -0.0002] pp`** on test qualified.
- **Beats `X9`:** `-0.0458 [-0.0512, -0.0410] pp` (`>18σ`), eliminating `92.8%` of raw robust step variance (`87.9%` trimmed MSE).
- **Native non-Gaussian posterior (zero post-hoc uncertainty fitting):**
  - Single-visit Gaia-anchor coverage (test qual): `63.2%` within `[q16, q84]`, `92.6%` within `[q025, q975]`
  - Heavy-tailed non-Gaussianity: median `(q975 - q025) / (q84 - q16) = 2.186` (Gaussian = `1.960`), median `|skew| = 0.038`
  - Consecutive-step error ranking: **`Spearman r = 0.3408`** (test), `0.3487` (conf), `0.3379` (cal)

### Test Qualified Regime Breakdown (2D Scene Calibration)
- **Bright isolated (`T < 11, CROWDSAP > 0.99`, `1,318` pairs):** `0.177%`
- **Faint (`T ≥ 12`, `9,572` pairs):** `0.352%`
- **Crowded (`CROWDSAP < 0.90`, `4,595` pairs):** `0.418%`

## 2. Normal-Field Sky (`12,664` stars; `10,074` screened / `10,176` all-visit pairs)

| Model | Screened Step | All-Visit Step | Screened Med CV | Screened Mean CV (`ddof=0/1`) | Pairs `< 0.2%` |
|---|---:|---:|---:|---:|---:|
| Raw PDCSAP | — | — | `0.9075%` | `1.0924% / —` | — |
| Old Neural Net (`S`) | `0.4739%` | `0.4768%` | `0.3117%` | `0.4261% / 0.5535%` | `22.7%` |
| Standing Package (`pkg_old`) | `0.4306%` | `0.4351%` | `0.2860%` | `0.3933% / 0.5102%` | `25.5%` |
| **`STITCH CNF` (10-model All-Sky NSF)** | **`0.3714%`** | **`0.3745%`** | **`0.2435%`** | **`0.3455% / 0.4476%`** | **`29.0%`** |

- **`STITCH CNF` vs. Standing Package:** `-0.0592 [-0.0705, -0.0492] pp` (`>11σ`, screened) / `-0.0606 [-0.0715, -0.0496] pp` (all visits).
- **Native normal-field posterior:** `64.3%` (1σ) / `92.7%` (2σ) coverage, heavy-tail ratio `2.211`, **step-ranking `Spearman r = 0.3853` (screened) / `0.3913` (all visits)**.

## 3. Independent Validation & Pre-Gaia DR4 Freeze (100% Pure STITCH CNF)

- **Never-used pole stars (`2,303` stars, `10,714` pairs):** `0.6516%` (Prod) → `0.4294%` (`C14`) → `0.4158%` (`X9`) → **`0.3710%`** (`29.9%` `< 0.2%`; `-0.0449 [-0.0554, -0.0339] pp` vs. `X9`, `>8σ`!).
- **Detached Eclipsing Binaries (`21` DEBCat primary / `20` std-120s):** **`BETTER` vs. all four baselines:**
  - vs. PDCSAP: `-34.97% [-46.49, -20.76]` (`21/21 = 100%` improved); `bias_sd: 1.345% → 0.353%` (`-70.2%`, `21/21`)
  - vs. Production: `-8.04% [-12.28, -3.91]` (`21/21 = 100%` improved); std-120s `-10.42% [-19.10, -1.34]` (`1.060%` median RMSE)
  - vs. `C14`: `-1.09% [-8.11, -0.03]` (`71.4%`); vs. Standing Package: `-1.17% [-4.34, -0.20]` (`76.2%`)
- **Stable Pulsators (`23` unmodulated / `30` usable, `299` joins):** **`BETTER` vs. Prod, Package, and PDCSAP:**
  - Pulsation amplitude `CV(A1)`: `2.138%` (raw) → `1.568%` (Prod) → `1.432%` (Pkg) → **`1.358%`** (`82.6%` beat Prod)
  - Mean level `CV(c0)`: `1.268%` (raw) → `0.653%` (Prod) → `0.481%` (Pkg) → **`0.359%`** (`95.7%` beat Prod; `-0.0322 [-0.0822, -0.0120]` vs. Pkg)
  - Consecutive boundary joins (`299` pairs): `0.957%` (raw) → `0.589%` (Prod) → `0.455%` (Pkg) → **`0.362%`**
- **Pre-Gaia DR4 Slow-Variable Freeze (`846` stars, `1,481` visits, `635` pairs, locked 30 Nov 2026 before Dec 2):**
  - Pure 10-model All-Sky `STITCH CNF` (median + native `q025/q16/q50/q84/q975` quantiles): `sha256: 95b9684dba9c91ad68c7b4e98904dda44a87db2a456ce82c5c48d09f57e22f3a`

## 4. Clean Nulls (Tested & Closed)

- Smooth sector-level additive sky residual (`SKY_RES1`): `-0.0005 pp` (already absorbed by the neural sky head).
- Cross-star DeepSets attention over `K=36` training neighbor residuals (`DEEPSETS1`): `-0.0004 pp [-0.0014, +0.0004]`.
- Static `BT4` sky map subtracted from neural predictions: degraded normal-field accuracy (`0.380% → 0.389%`).
- Aggressive feature pruning (`P160`) and heavier pairwise weights (`λ ∈ {5, 10, 20}`): degraded accuracy or Gaia RP anchor SD.
