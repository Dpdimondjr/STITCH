# STITCH

**Blind-to-target-flux, Gaia-RP-anchored Conditional Normalizing Flow calibration for TESS.**

TESS-SPOC PDCSAP light curves commonly suffer `~1–5%` multiplicative flux jumps between observing sectors due to aperture re-definition, PRF variation across camera/CCD position, crowding/dilution changes, CCD straps, and background-subtraction systematics. **STITCH** predicts per-sector multiplicative flux corrections and **full non-Gaussian posteriors** $p(f \mid \text{scene})$ using a median-anchored **1D Rational-Quadratic Neural Spline Flow** (`zuko.flows.NSF`) conditioned solely on detector geometry, 2D physical telescope-scene cutouts, Gaia neighbor catalogs, and TESS PRF models — never reading the target star's flux, and preserving the absolute **Gaia RP** flux anchor across sectors.

![STITCH CNF Per-Star Multi-Sector CV Progression](figures/cv_progression_overlays.png)

---

## Headline Performance — 100% Pure STITCH CNF (November 2026)

### 1. Ecliptic Pole Development Benchmark
Held-out test set: `4,667` stars (`28,840` individually TARS-qualified pairs across `4,576` stars / `53,944` all-sector pairs across `4,662` stars; development benchmark, not a pristine holdout).

| Model | Test Qual Step | Test All Step | Test Qual Median CV | Test Qual Mean CV (`ddof=0 / 1`) | Pairs `< 0.2%` (Qual) | Gaia Anchor Bias / SD |
|---|---:|---:|---:|---:|---:|---:|
| Raw PDCSAP | `1.042%` | `1.010%` | `1.335%` | `1.503% / —` | `10.7%` | — |
| Production (`CNF102 × flat`) | `0.521%` | `0.511%` | `0.579%` | `0.740% / —` | `21.4%` | — |
| Previous Best (`X9`) | `0.3246%` | `0.3209%` | `0.3498%` | `0.4583% / 0.5025%` | `32.3%` | `-0.014% / 0.841%` |
| **STITCH CNF (3-seed 2D Scene NSF)** | **`0.2788%`** | **`0.2723%`** | **`0.3003%`** | **`0.4011% / 0.4396%`** | **`37.9%`** | **`-0.001% / 0.802%`** |

- **Eliminates `92.8%` of raw robust step variance (`87.9%` trimmed MSE)** — cutting `26.2%` of `X9`’s remaining variance (`-0.0458 [-0.0512, -0.0410] pp`, `>18σ`) with virtually zero Gaia RP bias (`-0.0012% = 12 ppm`).
- **Native non-Gaussian posteriors (zero post-hoc uncertainty fitting):** `63.2%` (1σ) / `92.6%` (2σ) single-visit anchor coverage, heavy non-Gaussian tails (`95%/68%` ratio `2.186` vs. `1.960` Gaussian), and step-error ranking **`Spearman r = 0.341`**.

### 2. Normal-Field Sky (`~90%` of TESS Sky)
`12,664` normal-field stars (`10,074` screened pairs / `10,176` all-visit pairs; 5-fold cross-validated):

| Model | Screened Step | All-Visit Step | Screened Median CV | Screened Mean CV (`ddof=0 / 1`) | Pairs `< 0.2%` | Native Step Rank `r` |
|---|---:|---:|---:|---:|---:|---:|
| Raw PDCSAP | — | — | `0.908%` | `1.092% / —` | — | — |
| Old Neural Net (`S`) | `0.4739%` | `0.4768%` | `0.3117%` | `0.4261% / 0.5535%` | `22.7%` | — |
| Standing Package (`pkg_old`) | `0.4306%` | `0.4351%` | `0.2860%` | `0.3933% / 0.5102%` | `25.5%` | — |
| **STITCH CNF (10-model All-Sky NSF)** | **`0.3714%`** | **`0.3745%`** | **`0.2435%`** | **`0.3455% / 0.4476%`** | **`29.0%`** | **`0.385`** |

- **`-0.0592 [-0.0705, -0.0492] pp`** vs. Standing Package (`>11σ`), native anchor coverage **`64.3% / 92.7%`**, heavy tails `2.211×`, and step-error ranking **`Spearman r = 0.385` (screened) / `0.391` (all visits)**.

### 3. Independent Variable-Star & Never-Used Star Validation (Pure STITCH CNF)
- **Never-used pole stars (`2,303` stars, `10,714` pairs):** `0.6516%` (Prod) → `0.4294%` (`C14`) → `0.4158%` (`X9`) → **`0.3710%`** (**`-0.0449 [-0.0554, -0.0339] pp` vs. `X9`, `>8σ`!**).
- **Detached eclipsing binaries (`21` DEBCat primary + `20` std-120s):** **`BETTER` vs. all four baselines simultaneously** — `-35.0%` RMSE (`21/21 = 100%`) vs. PDCSAP, **`-8.04%` (`21/21 = 100%`)** vs. Production, `-1.09%` (`71.4%`) vs. `C14`, `-1.17%` (`76.2%`) vs. Standing Package, and **`-10.42%`** (`1.060%` median RMSE) on standard-120s controls.
- **Stable pulsators (`23` unmodulated, `299` joins):** Pulsation amplitude **`CV(A1) = 1.358%`** (down from `2.138%` raw / `1.568%` Prod / `1.432%` Pkg; `82.6%` beat Prod), mean-level **`CV(c0) = 0.359%`** (`1.268% → 0.653% → 0.359%`, `95.7%` beat Prod), and boundary joins **`0.362%`**.

See [docs/benchmarks.md](docs/benchmarks.md) for regime breakdowns, clean nulls, and pre-Gaia DR4 SHA-256 freeze hashes.

---

## Architecture (`src/stitch/cnf/`)

- **`stitch.cnf.StitchCNF`** — 9-channel `11×11` 2D Physical Telescope Scene CNN (`[aperture, background, collateral, hp_flat, strap, 2D sub-pixel target TESS PRF, 2D Gaia neighbor flux map, sub-pixel CoordConv]`) + learned detector/sector embeddings + multi-scale Fourier encodings + 5-term physical shift head $\mu_{\text{phys}}(x)$ conditioning a **median-anchored 1D Rational-Quadratic Neural Spline Flow** (`zuko.flows.NSF`):
  $$y = \mu_{\text{phys}}(x) + s_0 \cdot \big(T_{c(x)}^{-1}(z) - T_{c(x)}^{-1}(0)\big), \quad z \sim \mathcal{N}(0, 1)$$
- **`stitch.cnf.StitchCNFTabular`** — All-sky tabular variant using the identical median-anchored 1D NSF head when 2D cutouts are not supplied.
- **CLI & Core Workflows (`stitch`):** Bounded light-curve collector (`collect`), physical feature builder (`features`), source-safe reference preparation (`prepare`), CNF training & inference (`train-cnf`, `predict-cnf`), bundle verification (`verify-model`), and interactive cadence dashboard (`dashboard`).

---

## Install & Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[cnf,test]'
stitch --help
pytest
```

Python 3.9+ is required. Model weight bundles are distributed separately from the source tree; no training dataset or bulk FITS cache is committed to Git. Previous `v0.1` legacy HGB code is preserved at tag `v0.1.1-legacy`.

---

## Scientific Conventions & Gaia DR4 (2 Dec 2026)

- **Gaia RP flux anchor:** Every model targets Gaia RP via a training-only color/passband transfer; per-star centering never removes the absolute flux anchor.
- **Qualification & attrition:** All-sector and individually TARS-qualified (`systematic_score > 0.95`) metrics are always reported separately with exact counts and missing-anchor reporting.
- **No premature floor claims:** Quiet-star residuals do not establish a photometric floor or prove slow multi-sector variability recovery. Pure **STITCH CNF** slow-variable predictions (`846` stars, `1,481` visits, median + native quantiles) are **SHA-256 frozen** (`95b9684d...e22f3a`) ahead of external epoch validation with **Gaia DR4 (2 Dec 2026)**.

MIT licensed; see [LICENSE](LICENSE).
