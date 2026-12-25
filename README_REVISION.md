# heartloc – analyses added in revision (Scientific Reports, 2026)

**Repository layout.** This folder set (`kod/revision/`, `veri/`, `sonuclar/revision/`) is added to the existing
heartloc repository (https://github.com/kahramanalias/heartloc). The main analysis script from release v1.0, which
retrieves all source data (CDC, USDA, USGS, PLACES), runs the leakage audit and the original analysis, stays in the
repository root; running it produces its outputs, including the audit table. The revision scripts read
`veri/analiz_tablosu_setB.csv` (included here), the county analysis table produced by that script.

Run every script from the repository root, e.g. `python kod/revision/a1_arms.py`.
Python 3, scikit-learn, pandas, numpy, scipy, matplotlib. Long runs are checkpointed
(re-running a script continues where it stopped). `N_REP` sets the number of repetitions.

| Script | Purpose | Manuscript |
|---|---|---|
| `common.py` | data loading, rotated equal-count blocks, randomised state folds, environmental blocks | all |
| `a1_arms.py` | predictor sets A/B (± coordinates), four location-only baselines, nonsense arm × 3 regimes × 10 seeds | Tables 1–2, S3, S7 |
| `b9_gb_ridge.py` | gradient boosting and ridge (Table 1); `SONUC=yas_std TAG=_w_std` for WONDER | Table 1, S11 |
| `b3_tuned.py` | nested tuning of kNN / GP / thin-plate spline baselines, grid and oracle results | Table 2, S4 |
| `a2_wonder.py` | unsmoothed WONDER replication (`SONUC=yas_std TAG=w_std` or `SONUC=ham_hiz TAG=w_ham`) | Table 4, S11 |
| `b5_buffer.py` | buffered CV 0–500 km with matched random-removal controls, 5 seeds | Table 3, S8 |
| `b1_variogram.py` | correlograms, variograms, block extents | S1–S2 figure/table |
| `b4_aoa.py` | dissimilarity index, area of applicability, per-block table (block numbers as in Figure 2), local Moran | Fig. 4b, S9, Fig. S4 |
| `b6_env.py` | environmental (k-means feature-space) blocking | S10 |
| `b7_smooth.py` | smoothing simulation with an independent known signal | S12 |
| `b8_weighted.py` | population-weighted fitting / evaluation | S13 |
| `b10_reduced.py` | set A without the three state-level inputs (24 predictors) | Table 1, S3 |
| `c1_summary.py`, `c2_moran.py`, `c3_more.py`, `e1_tables.py` | summaries, confidence intervals, block bootstrap, table contents | Tables, S5, S14 |
| `b11_blocksize.py` | sensitivity to block size (5, 10, 20 blocks) | Fig. S3 |
| `b12_purenoise.py` | pure-noise smoothing scenario | Table S12b |
| `b13_importance.py` | permutation importance on held-out blocks, sets A and B | Table S6, Fig. S6 |
| `b14_foldwise.py` | fold-wise versus pooled R² | Fig. S5 |
| `b15_review3.py` | second revision: Table 4 with common fixed baseline settings, residual correlation within and across held-out blocks, squared-error decomposition under blocking, prediction-difference example; archived outputs only, no refit | Table 4, S2b, S9c |
| `b16_tps_ext.py` | second revision, post hoc: thin-plate spline with an extended penalty grid (0.00001–1 × training size), nested tuning and fixed penalties, 10 seeds × 3 regimes (about 45 min on two cores) | Table S15 |
| `d1_figs.py` | Figures 2–4 and Supplementary Figures S1, S2 and S4 (600 dpi; file names follow the Supplementary Information numbering) | figures |

**Repetitions used in the paper.** 10 for `a1`, `a2`, `b3`, `b9`, `b10`, `b11`, `b16`; 5 for `b5`, `b6`, `b8`; 3 for `b7`, `b12`. `b6_env.py` reads `N_REP` and defaults to 10, so
set `N_REP=5` to reproduce Table S10. **Order.** Run the `a*` and `b1`–`b14` scripts first, then `c1_summary.py`, `c2_moran.py`, `c3_more.py`,
`e1_tables.py` (which rewrites `T1.csv` with the reduced random forest and therefore must follow `c1_summary.py`), `b15_review3.py`, `b16_tps_ext.py` and `d1_figs.py`.

## Data added in revision (`veri/`)
* `wonder_ilce.csv` – CDC WONDER, Underlying Cause of Death 2018–2024 Single Race; years 2018–2022;
  ICD-10 113 cause list "#Diseases of heart (I00-I09,I11,I13,I20-I51)"; ages 35-44 … 85+; grouped by county.
  Columns: `olum` deaths 2018–2022, `nufus_35arti` population aged 35+ (mean of 1 July 2020–2022),
  `beklenen` expected deaths from national age-specific rates, `SMR`, `ham_hiz` crude rate,
  `yas_std` indirectly age-standardised rate (per 100,000 per year). The 22 suppressed counties are not included,
  in line with the CDC WONDER data use restrictions. Oglala Lakota (WONDER code 46113) is stored as 46102.
* `nufus_duzeltilmis.csv` – Census Bureau county population estimates, Vintage 2024 (cc-est2024-agesex-all),
  five-year age groups 35+, mean of YEAR codes 2–4 (1 July 2020, 2021, 2022).
* National age-specific heart disease death rates 2018–2022 (NCHS, Health, United States; data.cdc.gov 7aq9-prdf)
  are hard-coded in `kod/revision/prep_wonder.py`, which builds both files above from the raw exports: 35–44: 27.42; 45–54: 80.60; 55–64: 200.66; 65–74: 405.54;
  75–84: 1015.50; 85+: 3875.94 per 100,000 (means of the annual values).

All tables and figures of the revised manuscript and Supplementary Information, except Figure 1 (outcome map), are produced by the scripts above. The main script (`kalp_ve_loc.py`) builds the county analysis table and writes the audit table `cizelge0_sizinti_denetimi`.

`sonuclar/revision/` holds all checkpoint files, out-of-fold predictions of the first repetition, table contents and figures.

Software used for the revision analyses: Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1 (`requirements.txt`).

**Table 4.** The current Table 4 is `sonuclar/revision/tab/T4_fixed.csv` (`b15_review3.py`, common fixed settings). The entry `T4_legacy` in `tables.json` is the table of the first revision and is not used.

**Library versions.** `GroupKFold` in scikit-learn 1.9.1 orders groups of equal size with a stable sort; version 1.6.1 does not. States with the same number of
counties can therefore fall into different inner folds, which changes the setting selected for the tuned baselines under state hold-out (`b3_tuned.py`, `b16_tps_ext.py`).
With 1.6.1 the mean tuned R² under state hold-out is 0.261 (kNN), 0.315 (GP) and 0.289 (thin-plate spline) instead of 0.261, 0.312 and 0.275. Random and spatial results and all fixed-setting results are not affected.

**Independent re-run.** The author re-ran the analyses in Google Colab on 24–25 December 2026. The results agreed to the reported precision, apart from differences of 0.001 in
seven entries of Supplementary Table S12a (random forests in the smoothing simulation). Unsmoothed-outcome random forests differ by up to 0.0003 in R² in single repetitions.
