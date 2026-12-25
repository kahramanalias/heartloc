# heartloc

Code and derived data for:

**Assessing the transferability of US county heart disease mortality models with spatial cross-validation and location-only baselines**
Abdulgani Kahraman, Department of Computer Engineering, Balıkesir University (Scientific Reports, revision 2026).

Archived at Zenodo; the concept DOI [10.5281/zenodo.24511944](https://doi.org/10.5281/zenodo.24511944) groups all versions, and each release has its own version DOI.

## Contents

| Path | Content |
|---|---|
| `kalp_ve_loc.py` | Main data script (single Google Colab cell). Retrieves the CDC, USDA, USGS and PLACES data, joins them on county FIPS codes, runs the leakage audit (table `cizelge0_sizinti_denetimi`) and writes the county analysis table (`analiz_tablosu.csv`; the copy used by the revision scripts is `veri/analiz_tablosu_setB.csv`). |
| `kod/revision/` | Scripts that produce every table and figure of the revised manuscript and Supplementary Information (see `README_REVISION.md` for the script-to-table map). |
| `veri/` | County analysis table (`analiz_tablosu_setB.csv`), unsmoothed CDC WONDER county rates for unsuppressed counties (`wonder_ilce.csv`), Census population denominators (`nufus_duzeltilmis.csv`) and the 2019 USGS county pesticide totals as retrieved from ScienceBase for the analysis (`usgs_pestisit_2019_ilce.csv`). |
| `sonuclar/revision/` | Checkpoint files, out-of-fold predictions of the first repetition, table contents (`tab/`) and Figures 2–4 and Supplementary Figures S1–S6 (`fig/`, 600 dpi). |

## Running

1. Data table: open `kalp_ve_loc.py` in Google Colab and run it as one cell; outputs are written to `/content/sonuclar`.
   ScienceBase may refuse automated requests (HTTP 403). The script then uses `veri/usgs_pestisit_2019_ilce.csv` (or downloads it from this repository), so the rebuilt table matches `veri/analiz_tablosu_setB.csv`. A full rebuild in Colab on 28 November 2026, during which ScienceBase refused access, reproduced every other column of the archived table exactly; a full rebuild on 6 September 2026, when ScienceBase was reachable, matches all 47 columns.
   The script also runs the analysis pipeline of the original submission (outputs in `/content/sonuclar`); those numbers use a different predictor set and model settings and are not reported in the revised paper.
2. Revision analyses: from the repository root, run e.g. `python kod/revision/a1_arms.py`. Scripts are checkpointed and continue where they stopped.

Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2 (`pip install -r requirements.txt`). Use these versions: see the note on library versions in `README_REVISION.md`.

CDC WONDER extracts are subject to the CDC WONDER data use restrictions; county rates are distributed only for counties with unsuppressed counts.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
