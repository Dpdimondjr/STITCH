# Model status

This release provides reproducible **STITCH Conditional Normalizing Flow (`StitchCNF` & `StitchCNFTabular`)** calibration workflows, bounded light-curve collection, source-safe reference preparation, and cadence dashboards. Legacy `v0.1` HGB code is preserved in Git history at tag `v0.1.1-legacy`.

| Model | Target, Architecture & Verified Status |
| --- | --- |
| `STITCH CNF` (2D Scene, `stitch.cnf.StitchCNF`) | Gaia RP anchor; 9-channel `11×11` 2D Physical Telescope Scene CNN + physics trunk conditioning a median-anchored 1D Rational-Quadratic Neural Spline Flow (`zuko.flows.NSF`). Pole test qualified step `0.2788%` (`0.2723%` all-sector), median CV `0.3003%`, Gaia anchor bias `-0.0012%` (SD `0.8018%`), native step-ranking `Spearman r = 0.341`. |
| `STITCH CNF` (All-Sky Tabular, `stitch.cnf.StitchCNFTabular`) | Gaia RP anchor; 10-model (5-fold × 2-seed) tabular physics+Fourier encoder conditioning the identical median-anchored 1D NSF. Normal-field screened step `0.3714%` (`0.3745%` all-visit), median CV `0.2435%`, native step-ranking `Spearman r = 0.385`. Confirmed `BETTER` on DEBCat eclipsing binaries (`21/21` vs. Prod & PDCSAP), `BETTER` on pulsators (`CV(A1) = 1.358%`, `CV(c0) = 0.359%`), and `>8σ` better than `X9` on `2,303` never-used pole stars (`0.3710%`). SHA-256 frozen for Gaia DR4 (`95b9684d...e22f3a`). |

## Scientific Guardrails

- **Slow variability remains open until Gaia DR4 (2 Dec 2026):** Lower quiet-star scatter and improved periodic eclipse/pulsation alignment do not by themselves prove unbiased slow multi-sector trend recovery. Pure `STITCH CNF` slow-variable predictions (`846` stars, `1,481` visits, median + native quantiles) are SHA-256 locked ahead of Gaia DR4.
- **Development benchmark:** Repeatedly examined pole test stars are a development benchmark, not a pristine holdout. Independent validation uses never-used pole stars, cross-validated normal-field stars, variable-star truth suites, and external Gaia DR4 epochs.
- **Qualification & attrition:** Report all-sector and individually TARS-qualified (`systematic_score > 0.95`) views separately, with lost rows and missing-anchor counts.
- **Uncertainty & noise floor:** Sampling precision, calibration uncertainty, and intrinsic stellar variability are distinct. Neither model residuals nor short-timescale scatter establish a photometric noise floor.
- **Extraction domain:** Models are trained on TESS-SPOC PDCSAP; transfer to SAP or other extractions requires separate validation.
