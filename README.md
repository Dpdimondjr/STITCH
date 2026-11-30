# STITCH

**Blind-to-target-flux, Gaia-RP-anchored multi-sector photometric calibration for TESS.**

TESS-SPOC PDCSAP light curves commonly suffer `~1–5%` multiplicative flux jumps between observing sectors due to aperture re-definition, PRF variation across camera/CCD position, crowding/dilution changes, CCD straps, and background-subtraction systematics. **STITCH** predicts per-sector multiplicative flux corrections and calibrated per-sector uncertainties **solely from detector geometry, 2D telescope-scene cutouts, Gaia neighbor catalogs, and TESS PRF models** — never reading the target star's flux, and preserving the absolute **Gaia RP** flux anchor across sectors.

![STITCH Per-Star Multi-Sector CV Progression](figures/cv_progression_overlays.png)

---

## Headline Performance (November 2026)

### Ecliptic Pole Development Benchmark
Held-out test set: `4,667` stars (`28,840` individually TARS-qualified pairs across `4,576` stars / `53,944` all-sector pairs across `4,662` stars; development benchmark, not a pristine holdout).

| Model | Test Qual Step | Test All Step | Test Qual Median CV | Test Qual Mean CV (`ddof=0 / 1`) | Pairs `< 0.2%` (Qual) | Gaia Anchor SD (Qual) |
|---|---:|---:|---:|---:|---:|---:|
| Raw PDCSAP | `1.042%` | `1.010%` | `1.335%` | `1.503% / —` | `10.7%` | — |
| Production (`CNF102 × flat`) | `0.521%` | `0.511%` | `0.579%` | `0.740% / —` | `21.4%` | — |
| Previous Best (`X9`) | `0.3246%` | `0.3209%` | `0.3498%` | `0.4583% / 0.5025%` | `32.3%` | `0.8405%` |
| **STITCH CNF (standalone 3-seed 1D NSF)** | **`0.2788%`** | **`0.2723%`** | **`0.3003%`** | **`0.4011% / 0.4396%`** | **`37.9%`** | **`0.8018%`** |
| **Unified STITCH v4 (5-family ensemble)** | **`0.2773%`** | **`0.2704%`** | **`0.2986%`** | **`0.3997% / 0.4380%`** | **`37.7%`** | **`0.7881%`** |
| **Unified v4 + STITCH CNF blend** | **`0.2760%`** | **`0.2688%`** | **`0.2955%`** | **`0.3958% / 0.4337%`** | **`38.0%`** | **`0.7925%`** |

- **Standalone 3-seed STITCH CNF** (zero trees, zero reference bank, one single Conditional Normalizing Flow architecture) **statistically beats** its Huber-regression counterpart (`SCNN3_SCENE`: `0.2820%`, `-0.0032 [-0.0064, -0.0002] pp`), ties the full 5-family `Unified STITCH v4` within `0.0014 pp` (`[-0.0021, +0.0044]`), holds a **`-0.0012%` (12 ppm)** Gaia RP median bias, and natively outputs non-Gaussian heavy-tailed posteriors (`95%/68%` width ratio `2.186` vs. `1.960` Gaussian; `63.2% / 92.6%` anchor coverage; **step-ranking `Spearman r = 0.341`**, beating the post-hoc `σ_f` model's `0.322`!).
- **`v4` vs. `X9`:** `-0.0472 pp` (`[-0.0522, -0.0424]`, >18σ paired), beating `X9` on **74.5%** of all test stars (**78.7%** on stars with `≥ 5` sectors) and beating Production on **91.7%** qualified (**94.1%** all-sector).

### Normal-Field Sky (`~90%` of TESS Sky)
`12,664` normal-field stars (`10,074` screened pairs / `10,176` all-visit pairs; 5-fold cross-validated):

| Model | Screened Step | All-Visit Step | Screened Median CV | Screened Mean CV (`ddof=0 / 1`) | Pairs `< 0.2%` |
|---|---:|---:|---:|---:|---:|
| Raw PDCSAP | — | — | `0.908%` | `1.092% / —` | — |
| Old Neural Net (`S`) | `0.4739%` | `0.4768%` | `0.3117%` | `0.4261% / 0.5535%` | `22.7%` |
| Standing Package (`pkg_old`) | `0.4306%` | `0.4351%` | `0.2860%` | `0.3933% / 0.5102%` | `25.5%` |
| **LD-PhysNet v2 (20-model)** | **`0.3680%`** | **`0.3706%`** | **`0.2446%`** | **`0.3425% / 0.4437%`** | **`29.8%`** |

### Independent Variable-Star & Unseen-Star Validation
- **Never-used pole stars (`2,303` stars, `10,714` pairs):** `0.652%` (Prod) → `0.416%` (`X9`) → **`0.389%`** (`>5σ` over `X9`).
- **Detached eclipsing binaries (`21` DEBCat primary):** `LD-PhysNet` beats **all four baselines simultaneously** — `-35.1%` RMSE vs. PDCSAP, **`-8.43%` (`21/21 = 100%` improved)** vs. Production, `-1.29%` (`71.4%`) vs. `C14`, and `-0.92%` (`71.4%`) vs. Standing Package.
- **Unmodulated pulsators (`23` stars):** Mean-level `CV(c0)` drops from `1.268%` (PDCSAP) and `0.653%` (Prod) to **`0.327%`** (`95.7%` beat Prod), while pulsation amplitude `CV(A1)` drops from `2.138%` → `1.568%` → **`1.380%`**.

See [docs/benchmarks.md](docs/benchmarks.md) for full regime breakdowns, ablation nulls, and pre-Gaia DR4 freeze hashes.

---

## Architecture Highlights (`v0.2.0`)

- **`stitch.cnf.scene_flow.StitchCNF`** — **STITCH Conditional Normalizing Flow**: feeds an orientation-preserving **9-channel `11×11` 2D Physical Telescope Scene CNN** (aperture/background/collateral masks, high-pass flat, CCD straps, exact sub-pixel 2D TESS PRF, 2D Gaia neighbor flux map, sub-pixel CoordConv) + learned detector/sector embeddings and physics shift head into a median-anchored 1D Rational-Quadratic Neural Spline Flow (`zuko.flows.NSF`), providing exact conditional log-densities, exact conditional medians, non-Gaussian quantiles, and posterior sampling.
- **`stitch.physnet.model.PhysNet` & `SceneStampNet`** — Physics-structured 3-head and 5-head residual architectures (`Unified STITCH v4` and `LD-PhysNet v2`) trained jointly with Gaia-anchored loss and within-star pairwise consistency.
- **`stitch.hgb` & `stitch.cnf` (legacy `v0.1` verified bundles)** — Preserved intact with full CLI, source-safe reference banks, bounded light-curve collector, and cadence dashboard.

---

## Install & Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[cnf,test]'
stitch --help
pytest
```

Python 3.9+ is required. Model weight bundles are distributed separately from the source tree via verified SHA-256 manifests ([models/manifest.json](models/manifest.json)); no training dataset or bulk FITS cache is committed to Git.

---

## Scientific Conventions & Open Validation

- **Gaia RP flux anchor:** Every model targets Gaia RP via a training-only color/passband transfer; per-star centering is never allowed to erase the absolute flux anchor.
- **Qualification & attrition:** All-sector and individually TARS-qualified (`systematic_score > 0.95`) metrics are always reported separately with exact pair/star attrition and missing-anchor counts.
- **No premature floor claims:** Quiet-star residuals and short-timescale scatter do not establish a photometric noise floor or prove slow multi-sector variability preservation. Frozen slow-variable predictions (`846` stars, `1,481` visits, SHA-256 locked) await external epoch validation with **Gaia DR4 (2 Dec 2026)**.

See [docs/model_status.md](docs/model_status.md), [docs/usage.md](docs/usage.md), and [docs/validation.md](docs/validation.md) for complete documentation.

MIT licensed; see [LICENSE](LICENSE).
