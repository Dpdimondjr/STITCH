# Model status

This release provides reproducible calibration workflows, frozen `v0.1` bundles, and the `v0.2` physics-structured 2D-scene and Conditional Normalizing Flow (`StitchCNF`, `PhysNet`, `SceneStampNet`) architectures. It does not certify long-baseline slow-variability recovery prior to external Gaia DR4 epoch validation.

| Model | Target, Architecture & Status |
| --- | --- |
| `Unified STITCH v4` (pole benchmark best) | Gaia RP anchor; 9-channel `11×11` 2D Physical Telescope Scene CNN (`SCNN3_SCENE`, `58.8%` weight) + spatial stamp CNNs + `PhysNet-210` + `C14` trees + Modern OOF Bank + calibrated OOF `σ_f`. Test qualified step `0.2773%` (`0.2704%` all-sector), median CV `0.2986%`, Gaia anchor SD `0.7881%`. |
| `LD-PhysNet v2` (normal-field best) | Gaia RP anchor; 20-model (5 folds × 2 seeds × 3-head + 5-head) physics-structured tabular ensemble on rebuilt OOF kNN references. Normal-field screened step `0.3680%` (`0.3706%` all-visit), median CV `0.2446%`. Confirmed `BETTER` on DEBCat eclipsing binaries (`21/21` vs. Prod) and unmodulated pulsators (`CV(c0) = 0.327%`). SHA-256 frozen for Gaia DR4. |
| `StitchCNF` (`stitch.cnf.scene_flow`) | Gaia RP anchor; 9-channel 2D Physical Telescope Scene + physics trunk conditioning a median-anchored 1D Rational-Quadratic Neural Spline Flow (`zuko.flows.NSF`) for full non-Gaussian posteriors, exact quantiles, and sampling. Standalone 3-seed verdict `PARITY_OR_BETTER`: test qualified step `0.2788%` (`0.2723%` all-sector; beats `SCNN3_SCENE` Huber `0.2820%` and statistically ties 5-family `Unified v4`), Gaia bias `-0.0012%`, native step-ranking `Spearman r = 0.341`. |
| Frozen physical HGB & Matched Gaia CNF (`v0.1`) | Legacy verified bundles (`457,123` training rows, `120` predictors, Gaia RP anchor) preserved intact for reproducibility. |

## Scientific Guardrails

- **Slow variability remains open until Gaia DR4 (2 Dec 2026):** Lower quiet-star scatter and improved periodic eclipse/pulsation alignment do not by themselves prove unbiased slow multi-sector trend recovery. Frozen slow-variable predictions (`846` stars, `1,481` visits) are SHA-256 locked ahead of Gaia DR4.
- **Development benchmark:** Repeatedly examined pole test stars are a development benchmark, not a pristine holdout. New validation uses never-used pole stars, cross-validated normal-field stars, variable-star truth suites, and external Gaia DR4 epochs.
- **Qualification & attrition:** Report all-sector and individually TARS-qualified (`systematic_score > 0.95`) views separately, with lost rows and missing-anchor counts.
- **Uncertainty & noise floor:** Sampling precision, extraction/calibration uncertainty, and intrinsic stellar variability are distinct. Neither model residuals nor short-timescale scatter establish a photometric noise floor.
- **Extraction domain:** Models are trained on TESS-SPOC PDCSAP; transfer to SAP or other extractions requires separate validation.
