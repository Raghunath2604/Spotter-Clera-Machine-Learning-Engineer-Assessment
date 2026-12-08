# Loom Walkthrough Script

**Target duration:** about 2 minutes 35 seconds

**Delivery:** Camera on; speak naturally and use the screen cues to guide the walkthrough.

### 0:00–0:35 | 1. Data findings
**On screen:** Show the dataset summary or EDA results.

Hello, I’m presenting my freight-rate prediction approach. The development data contains 48,000 labeled loads from 2025-01-01 to 2025-10-31; the final file contains 12,000 loads from 2025-11-01 to 2025-12-31. The key finding was that quote signal’s relationship with rate per mile changed direction: it was positive in five training months, negative in four, and close to zero in August. I excluded it rather than rely on an unstable signal.

### 0:35–1:10 | 2. Data quality
**On screen:** Show the data-quality summary and feature list.

Checks found 292 negative and 300 missing training weights, plus 145 negative and 165 missing validation weights. I corrected negative signs and kept an indicator; missing weights use the training median and a missingness flag. Missing market indexes use same-date averages, falling back to the training median. I excluded 676 targets outside $1.25–$4.00 per mile. Eight city names are unseen, so I use coordinates and route geometry instead of memorized names.

### 1:10–1:40 | 3. Model choice
**On screen:** Show `src/modeling.py`.

The target is posted rate per mile; predictions are multiplied by distance to recover the load rate. I chose a three-seed LightGBM ensemble with L1 loss to reduce sensitivity to outliers. Features include distance, equipment, cleaned weight, market index, geography and route circuity, cyclical calendar signals, weekends, and US holiday proximity.

### 1:40–2:10 | 4. Validation strategy
**On screen:** Show the date split and holdout metrics.

I trained on January through August and held out September and October for out-of-time validation. This better represents November–December forecasting than a random split. Clean-holdout MAE is $70.14, RMSE $97.52, and MAPE 3.04%. Including flagged outliers, MAE is $125.80, RMSE $638.90, and MAPE 5.49%. Final labels are unavailable, so these holdout results are the local accuracy estimates.

### 2:10–2:35 | 5. Code and outputs
**On screen:** Briefly show `src/eda.py`, `src/run_assessment.py`, and the scorer output.

`src/eda.py` summarizes quality and signal drift. `src/modeling.py` cleans data, engineers features, and trains the ensemble. `src/run_assessment.py` validates, refits, and writes predictions. `score.py` verifies 12,000 IDs and 31 December rows, then creates the chart. The December curve is a model projection for one fixed lane, not observed market data; it appears in both reports. Thank you.
