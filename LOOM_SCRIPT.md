# Loom Walkthrough Script

**Target duration:** about 2 minutes 30 seconds

**Delivery:** Camera on; speak naturally while walking through each screen cue below.

### 0:00-0:35 | 1. Key Findings from Exploring the Data
**On screen:** Show `reports/Spotter_ML_Assessment_Report.pdf` (EDA & drift plot).

Hi, I'm presenting my freight-rate prediction solution. The development set contains 48,000 loads from 2025-01-01 to 2025-10-31, and validation has 12,000 loads across November-December 2025. Exploration uncovered three key findings: nonlinear distance scaling where rate per mile falls on long hauls, quarter-end tightening plus gradual 2025 drift, and severe `quote_signal` drift. Its correlation flipped between +0.49 and -0.47, collapsed to noise in August and Nov-Dec, and is absent from December inputs, so I dropped it.

### 0:35-1:05 | 2. Data-Quality Issues & Cleaning
**On screen:** Show `src/eda.py` and `prepare_features` in `src/modeling.py`.

Checks found 292 negative and 300 missing training weights, plus 145 negative and 165 missing validation weights. I applied `abs(weight)` with a sign-flip indicator and imputed missing weights via training median plus a flag. Missing `market_index` values (374 train, 249 val) use same-date daily means with a training-median fallback, and December inputs pull daily means from `validation.csv`. I excluded 676 outliers outside $1.25-$4.00 per mile from fitting, and replaced city names with continuous coordinates, Haversine, circuity, and bearing for eight unseen cities.

### 1:05-1:35 | 3. Model Choice & Reasoning
**On screen:** Show `fit_ensemble` in `src/modeling.py`.

I modeled `log(posted_rate / distance)` because equipment premiums, market index, and geography act multiplicatively. A Ridge base captures `1/distance`, `log(distance)`, equipment interactions, linear 2025 drift, and quarter-end curves without tree leaf clipping. A five-model L1 residual ensemble—three LightGBM and two HistGradientBoosting models using cyclical calendar and spatial features—learns nonlinear patterns.

### 1:35-2:05 | 4. Training & Validation Strategy
**On screen:** Show `src/run_assessment.py` and `scorer_results/candidate_december.png`.

To mirror November-December forecasting, I split chronologically: Jan-Aug 2025 train and Sep-Oct holdout. Clean-holdout error dropped to $34.63 MAE, $50.12 RMSE, and 1.47% MAPE—and $90.76 MAE across all rows including outliers. I then refit on all 47,324 clean rows.

### 2:05-2:30 | 5. Code & Output Walkthrough
**On screen:** Show `score.py` output and `validation_predictions.csv`.

`src/eda.py` audits drift, `src/modeling.py` builds features and the ensemble, `src/run_assessment.py` writes `validation_predictions.csv` and `data/december_chart_inputs.csv`, and `score.py` validates 12,000 IDs and plots December rising from $834.00 to $888.78. Thank you.
