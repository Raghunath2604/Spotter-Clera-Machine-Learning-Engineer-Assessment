# Freight Rate Prediction Challenge — Spotter / Clera ML Assessment

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-064A56.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-064A56.svg)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-064A56.svg)](https://lightgbm.readthedocs.io/)

End-to-end exploratory analysis, data-quality remediation, chronological out-of-time validation, hybrid residual modeling, and executive reporting for the **Spotter / Clera Machine Learning Engineer Assessment**.

- **Loom Walkthrough:** https://www.loom.com/share/f32a8603841942b0a5cbc9355a723872
- **Technical Report:** [`reports/Spotter_ML_Assessment_Report.pdf`](reports/Spotter_ML_Assessment_Report.pdf) / [`.docx`](reports/Spotter_ML_Assessment_Report.docx)
- **Final Predictions:** [`validation_predictions.csv`](validation_predictions.csv) (`12,000` loads verified by `score.py`)

---

## Executive Validation Results (`Sep–Oct 2025` Temporal Holdout)

Trained strictly on `2025-01-01` to `2025-08-31` (`37,945` clean loads) and evaluated out-of-time on `2025-09-01` to `2025-10-31` (`9,379` clean / `9,523` total loads), then refit on all `47,324` clean development loads to predict `12,000` unlabeled November–December 2025 loads (`validation_predictions.csv`) and the 31-day December benchmark (`data/december_chart_inputs.csv`).

| Model / Holdout Slice | Rows | MAE ($/load) | RMSE ($/load) | MAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| `Ridge` `log(RPM)` Linear Base (Clean Holdout) | 9,379 | \$42.65 | \$62.25 | 1.83% |
| `Ridge` + 3-Seed L1 `LGBMRegressor` (Clean Holdout) | 9,379 | \$34.62 | \$50.10 | 1.46% |
| `Ridge` + 2-Seed L1 `HistGradientBoostingRegressor` (Clean Holdout) | 9,379 | \$34.73 | \$50.27 | 1.47% |
| **Final Blended Ensemble (Clean Holdout)** | **9,379** | **\$34.63** | **\$50.12** | **1.47%** |
| **Final Blended Ensemble (Full Holdout incl. Outliers)** | **9,523** | **\$90.76** | **\$629.90** | **3.99%** |

---

## Key EDA Findings & Data-Quality Engineering

![Exploratory Diagnostics](reports/eda_diagnostics.png)

- **Severe `quote_signal` Concept Drift (Excluded):** Monthly Pearson correlation with rate-per-mile flips between `+0.447..+0.486` (months 1–3, 6, 9) and `-0.472..-0.434` (months 4–5, 7, 10), collapses into uncorrelated noise in August (`r = -0.014`, `mean = 2.052`, `std = 0.223`) and across November–December `validation.csv`, and is omitted from `december_chart_inputs.csv`. Dropped from all features.
- **Sign-Flipped & Missing Weights:** Fixed `292` training and `145` validation negative weights (down to `-47,500` lb) via `abs(weight)` + `weight_was_negative` indicator; imputed `300` train / `165` validation missing weights using the training median + `weight_was_missing` indicator.
- **Missing & December `market_index`:** Imputed `374` train / `249` validation missing rows using same-date daily mean `market_index` (fallback to training median) + `market_index_was_missing` flag; enriched `december_chart_inputs.csv` dates directly from same-date daily means in `validation.csv`.
- **Target Outliers (`posted_rate / distance`):** Excluded `676` training outliers (`336` `< $1.25/mi`, `340` `> $4.00/mi`, ranging from `$0.33/mi` to `$14.13/mi`) during model fitting while retaining all `9,523` holdout rows in full-slice reporting and training residual trees under L1 loss.
- **8 Cold-Start Cities in Validation:** Excluded raw city names (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) in favor of continuous coordinates, Haversine miles, `route_circuity`, directional deltas, midpoint coordinates, and sine/cosine route bearing.
- **Multiplicative Target & Smooth Extrapolation:** Modeled `log(posted_rate / distance)` (inverted via `exp(pred) * distance`) using a `Ridge` base (`1/distance`, `log(distance)`, equipment-distance interactions, linear 2025 drift, quarter-end ramps) plus an L1 GBDT residual ensemble restricted to cyclical calendar encodings (`sin_doy`, `cos_doy`, `sin_dow`, `cos_dow`, `is_weekend`, US federal holiday proximity) so tree splits never clip at out-of-range dates.

---

## December 2025 Fixed-Lane Benchmark (`score.py` Output)

![December 2025 Predicted Load Rate](scorer_results/candidate_december.png)

On the fixed `Lexington -> Fort Wayne` (`360` miles, `Dry Van`, `32,000` lb) lane, predicted load rates rise smoothly from **`$834.00` (Dec 1)** to **`$884.24` (Christmas Day)** and **`$888.78` (Dec 31)**, averaging **`$859.46`** and reflecting both weekly `market_index` cycles and late-December holiday/Q4-end tightening.

---

## Repository Structure

```text
├── data/
│   ├── train_test.csv                      # 48,000 labeled development loads (Jan–Oct 2025)
│   ├── validation.csv                      # 12,000 unlabeled evaluation loads (Nov–Dec 2025)
│   ├── validation_predictions_template.csv # Required ID template (TE-000001..TE-012000)
│   ├── december_chart_inputs_raw.csv       # Unmodified 31-row December input template
│   └── december_chart_inputs.csv           # Completed December predictions (verified by score.py)
├── src/
│   ├── eda.py                              # Data-quality & monthly quote_signal drift diagnostics
│   ├── modeling.py                         # Feature engineering & Ridge + L1 GBDT residual ensemble
│   ├── run_assessment.py                   # Temporal validation, full refit & CSV export
│   └── generate_report.py                  # EDA chart, PDF/DOCX executive reports & Loom script
├── tests/
│   └── test_pipeline.py                    # Unit tests for preprocessing, masking & scorer checks
├── reports/
│   ├── Spotter_ML_Assessment_Report.pdf    # 3-page technical report (PDF submission)
│   ├── Spotter_ML_Assessment_Report.docx   # 3-page technical report (DOCX submission)
│   ├── assessment_metrics.json             # Measured EDA, holdout & December summary JSON
│   └── eda_diagnostics.png                 # 2-panel EDA drift & distance scaling figure
├── scorer_results/
│   └── candidate_december.png              # Generated by score.py
├── score.py                                # Official validation & December plotting script
├── validation_predictions.csv              # Final 12,000 validation predictions
├── LOOM_SCRIPT.md                          # 2.5-minute walkthrough script
├── requirements.txt                        # Exact runtime & report dependencies
└── README.md
```

---

## Setup & Reproduction (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the full pipeline, official scorer verification, unit tests, and report generation:

```powershell
python src\run_assessment.py
python score.py --predictions validation_predictions.csv --december-predictions data\december_chart_inputs.csv
python src\generate_report.py
python -m unittest discover -s tests -v
```
