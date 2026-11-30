# STITCH Benchmarks & Ablation Summary (November 2026)

All experiments below were pre-registered before evaluation, tuned strictly on calibration/training folds, kept strictly blind to target-star flux, and checked for Gaia RP anchor preservation.

## 1. Ecliptic Pole Development Benchmark Progression

Held-out splits:
- **Calibration:** `14,456` qualified pairs (`2,311` stars) / `27,262` all pairs (`2,370` stars)
- **Confirmation:** `14,398` qualified pairs (`2,256` stars) / `26,147` all pairs (`2,296` stars)
- **Test:** `28,840` qualified pairs (`4,576` stars) / `53,944` all pairs (`4,662` stars)

| Model | Cal Qual Step | Conf Qual Step | Test Qual Step | Test All Step | Test Qual Med CV | Test Qual Mean CV (`ddof=0/1`) | Test Anchor SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw PDCSAP | — | — | `1.042%` | `1.010%` | `1.335%` | `1.503% / —` | — |
| Production (`CNF102 × flat`) | — | — | `0.521%` | `0.511%` | `0.579%` | `0.740% / —` | — |
| `X9` (previous best) | `0.3338%` | `0.3304%` | `0.3246%` | `0.3209%` | `0.3498%` | `0.4583% / 0.5025%` | `0.8405%` |
| `PhysNet-210` (3-seed tabular) | `0.3016%` | `0.3089%` | `0.2991%` | `0.2936%` | — | — | — |
| `Unified STITCH v2` (+ Modern Bank) | `0.3019%` | `0.3050%` | `0.2949%` | `0.2903%` | `0.3170%` | `0.4261% / —` | — |
| `SCNN2_SPATIAL` (3-seed 7-ch CNN) | `0.2993%` | `0.2970%` | `0.2868%` | `0.2816%` | — | — | — |
| `Unified STITCH v3` | `0.2866%` | `0.2877%` | `0.2816%` | `0.2751%` | `0.3009%` | `0.4088% / —` | — |
| `SCNN3_SCENE` (3-seed 9-ch Scene CNN) | `0.2939%` | `0.2875%` | `0.2820%` | `0.2754%` | `0.3023%` | `0.4050% / 0.4440%` | `0.7874%` |
| **`STITCH CNF` (standalone 3-seed 1D NSF)** | **`0.2862%`** | **`0.2877%`** | **`0.2788%`** | **`0.2723%`** | **`0.3003%`** | **`0.4011% / 0.4396%`** | **`0.8018%`** |
| **`Unified STITCH v4`** | **`0.2871%`** | **`0.2805%`** | **`0.2773%`** | **`0.2704%`** | **`0.2986%`** | **`0.3997% / 0.4380%`** | **`0.7881%`** |
| **`Unified v4 + STITCH CNF` (cal-only blend)** | **`0.2833%`** | **`0.2809%`** | **`0.2760%`** | **`0.2688%`** | **`0.2955%`** | **`0.3958% / 0.4337%`** | **`0.7925%`** |

### Test Qualified Regime Breakdown (`Unified v3 → Unified v4`)
- **Crowded (`CROWDSAP < 0.90`, `4,595` pairs):** `0.4292% → 0.4181%` (`-0.0111 pp`)
- **Faint (`T ≥ 12`, `9,572` pairs):** `0.3601% → 0.3523%` (`-0.0078 pp`)
- **Bright isolated (`T < 11, CROWDSAP > 0.99`, `1,318` pairs):** `0.1807% → 0.1765%` (`-0.0041 pp`)
- **Small aperture (`≤ 6 px`, `3,927` pairs):** `0.3895% → 0.3885%` (`-0.0010 pp`)

### Calibrated OOF Uncertainty (`σ_f` on Test)
- Median predicted `σ_f`: `0.2661%` vs. realized RSD `0.2736%`
- Coverage: `66.1%` within `1σ`, `91.2%` within `2σ`
- Error-ranking correlation: `Spearman r = 0.322` (test), `0.341` (confirmation)

## 2. Normal-Field Sky (`12,664` stars; `10,074` screened / `10,176` all-visit pairs)

| Model | Screened Step | All-Visit Step | Screened Med CV | Screened Mean CV (`ddof=0/1`) | Pairs `< 0.2%` |
|---|---:|---:|---:|---:|---:|
| Old Neural Net (`S`) | `0.4739%` | `0.4768%` | `0.3117%` | `0.4261% / 0.5535%` | `22.7%` |
| Standing Package (`pkg_old`) | `0.4306%` | `0.4351%` | `0.2860%` | `0.3933% / 0.5102%` | `25.5%` |
| `LD-PhysNet v1` (10-model, 3-head) | `0.3801%` | `0.3836%` | `0.2489%` | `0.3511% / 0.4549%` | `29.0%` |
| `LD-PhysNet v2` (20-model, 3-head + 5-head) | **`0.3680%`** | **`0.3706%`** | **`0.2446%`** | **`0.3425% / 0.4437%`** | **`29.8%`** |

`LD-PhysNet v2` vs. Standing Package: `-0.0626 pp` (`[-0.0728, -0.0524]`, >12σ, `-14.5%` relative), beating the Standing Package on `59.8%` of `12,594` multi-sector normal-field stars.

## 3. Clean Nulls (Tested & Closed)

- **Smooth sector-level additive sky residual (`SKY_RES1`):** `-0.0005 pp` (already absorbed by the neural sky head).
- **Cross-star DeepSets attention over `K=36` training neighbor residuals (`DEEPSETS1`):** `-0.0004 pp` (`[-0.0014, +0.0004]`, `NOT SHOWN`).
- **Static `BT4` map subtracted from `LD-PhysNet`:** hurt (`0.3801% → 0.3892%`).
- **Feature pruning (`P160`) and heavier pairwise weights (`λ ∈ {5, 10, 20}`):** degraded neural accuracy or Gaia anchor SD.

## 4. Independent Science Suites & Pre-Gaia DR4 Freezes

- **Never-used pole stars (`2,303` stars, `10,714` pairs):** `0.6516%` (Prod) → `0.4294%` (`C14`) → `0.4158%` (`X9`) → `0.3964%` (`PhysNet-210`) → **`0.3889%`** (blended; `-0.0269 [-0.0357, -0.0168]` vs. `X9`).
- **Detached Eclipsing Binaries (`21` DEBCat primary / `20` std-120s):** `LD-PhysNet` is `BETTER` vs. all four baselines: `-35.1%` vs. PDCSAP, `-8.43% [-12.16, -4.10]` (`21/21 = 100%`) vs. Prod, `-1.29% [-2.71, -0.03]` (`71.4%`) vs. `C14`, `-0.92% [-2.49, -0.002]` (`71.4%`) vs. Standing Package.
- **Unmodulated Pulsators (`23` stars):** `LD-PhysNet` achieves `CV(c0) = 0.327%` (vs. `1.268%` PDCSAP, `0.653%` Prod, `0.493%` `C14`, `0.481%` Package; `95.7%` beat Prod) and `CV(A1) = 1.380%` (vs. `2.138%` PDCSAP, `1.568%` Prod).
- **Pre-Gaia DR4 Slow-Variable Freezes (`846` stars, `1,481` visits, `635` pairs, locked before 2 Dec 2026):**
  - `LD-PhysNet v2` (20-model): `sha256: e11ed571cabcc7b4904de43d599213c10f457f331aa8c218fe29340148c6745c`
  - `LD-PhysNet v1` (10-model): `sha256: 418af1e6...53c3dfcb`
  - `PhysNet-210` (3-seed): `sha256: f7b64231...026686`

## 5. STITCH CNF Native Non-Gaussian Posterior (`STITCH_CNF1` — `PARITY_OR_BETTER`)

Standalone 3-seed `stitch.cnf.scene_flow.StitchCNF` (zero trees, zero reference bank, pure median-anchored 1D Rational-Quadratic Neural Spline Flow):
- **Beats standalone `SCNN3_SCENE` (Huber):** `-0.0078 [-0.0127, -0.0035] pp` on cal, `+0.0002 [-0.0041, +0.0048] pp` on conf, and **`-0.0032 [-0.0064, -0.0002] pp`** on test qualified (`0.2820% → 0.2788%`).
- **Ties the full 5-family `Unified STITCH v4` ensemble on test:** `STITCH CNF + Modern Bank` vs. `v4` is `+0.0014 [-0.0021, +0.0044] pp`, with `37.89%` qualified pairs `< 0.2%` (vs. `v4`'s `37.72%`) and Gaia RP anchor median bias `-0.0012%` (`12 ppm`).
- **Native posterior diagnostics (zero post-hoc uncertainty fitting):**
  - Test single-visit Gaia-anchor coverage: `63.2%` within `[q16, q84]`, `92.6%` within `[q025, q975]`
  - Heavy-tailed non-Gaussianity: median `(q975 - q025) / (q84 - q16) = 2.186` (vs. `1.960` for a Gaussian); median `|skew| = 0.038`
  - Consecutive-step error-ranking correlation: **`Spearman r = 0.3408`** on test (`0.3487` conf, `0.3379` cal) — outperforming `v4`'s dedicated post-hoc `σ_f` model (`r = 0.3223` test).
