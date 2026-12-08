# Freight Rate Prediction Challenge

This repository contains the training, validation, and report workflow for the Spotter / Clera freight-rate assessment.

## Files

- `data/train_test.csv`: labeled development data.
- `data/validation.csv`: unlabeled final loads.
- `data/validation_predictions_template.csv`: required validation IDs and output shape.
- `data/december_chart_inputs_raw.csv`: unchanged December scorer inputs.
- `data/december_chart_inputs.csv`: December inputs completed with candidate predictions.
- `src/eda.py`: training/validation data-quality and signal diagnostics.
- `src/modeling.py`: feature construction, cleaning, metrics, and ensemble.
- `src/run_assessment.py`: temporal validation, refit, and output generation.
- `score.py`: validates both output files and creates the required December chart.
- `src/generate_report.py`: creates the PDF, DOCX, and Loom walkthrough script.

## Setup (Windows PowerShell)

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run end to end

```powershell
python src\run_assessment.py
python score.py --predictions validation_predictions.csv --december-predictions data\december_chart_inputs.csv
python src\generate_report.py
```

The training script writes `validation_predictions.csv`, fills `data/december_chart_inputs.csv`, and saves measured EDA and holdout metrics to `reports/assessment_metrics.json`. The scorer must report 12,000 final predictions, 31 fixed December predictions, and create `scorer_results/candidate_december.png`. The report generator embeds that chart in both `reports/Spotter_ML_Assessment_Report.pdf` and `.docx`; it also creates `LOOM_SCRIPT.md`.

## Validation and model

The evaluation is chronological: fit on January–August 2025 and evaluate on September–October 2025. Target values are expressed as `posted_rate / distance`, with training rows outside $1.25–$4.00 per mile excluded from fitting. Three LightGBM models trained with absolute-error loss are averaged. Quote-signal and raw city-name features are excluded; the model uses continuous spatial features, cleaned weight and market-index values, equipment, cyclical calendar features, and US holiday proximity. The report includes metrics on both the clean and full temporal holdouts.
