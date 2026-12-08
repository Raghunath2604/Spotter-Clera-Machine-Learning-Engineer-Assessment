# Loom walkthrough script (about 2.5 minutes)

**[Camera on | 0:00–0:25 — Findings]**

I explored 48,000 labeled loads from 2025-01-01 to 2025-10-31 and 12,000 unlabeled loads from 2025-11-01 to 2025-12-31. Monthly quote_signal correlation with rate-per-mile was positive in 5 months, negative in 4, and weak (|r| <= 0.10) in 1. Its sign instability makes it unsafe for forward prediction; it is deliberately excluded. Training has 292 negative and 300 missing weights; validation has 145 negative and 165 missing weights. 676 training targets fall outside the selected rate-per-mile bounds.

**[0:25–0:55 — Data quality]**

I take the absolute value of negative weights and preserve a sign-flip indicator. Missing weights get the training-window median and a missingness flag. Missing market indices use same-date means, then the training median. I filter targets to 1.25–4.00 dollars per mile to reduce corrupted-rate influence. quote_signal is excluded. Unseen pickup cities: 8; unseen delivery cities: 8; distinct cold-start cities across either endpoint: 8 (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego). Continuous coordinates, Haversine distance, and route circuity support unseen cities without memorized names.

**[0:55–1:25 — Model]**

I predict posted rate per mile, then multiply by route miles. The three-seed LightGBM ensemble uses L1 loss. Inputs include distance, equipment, cleaned weight, market index, continuous geography, cyclical calendar encodings, weekend status, and US holiday proximity. Equipment is encoded categorically, while continuous spatial geometry supports unseen cities without city-name memorization.

**[1:25–1:55 — Validation]**

Validation is chronological: January–August trains; September–October is held out to simulate future data. This better reflects November–December forecasting than a random split. Clean-holdout MAE is $70.14, RMSE $97.52, and MAPE 3.04%. Full-holdout metrics including flagged outliers are $125.80 MAE, $638.90 RMSE, and 5.49% MAPE. Squared error is particularly sensitive to outliers; final validation labels are unavailable, so only holdout metrics can be measured locally.

**[1:55–2:30 — Code and outputs]**

src/modeling.py defines cleaning, features, and the ensemble; src/eda.py calculates quality and monthly signal diagnostics. src/run_assessment.py splits, scores, refits, and writes predictions. score.py checks all 12,000 IDs and 31 December rows and renders the chart. It is a date-dependent model projection for one lane, not observed market data. The PDF and DOCX include this chart.
