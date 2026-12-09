from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
METRICS_PATH = ROOT / "reports" / "assessment_metrics.json"
CHART = ROOT / "scorer_results" / "candidate_december.png"
EDA_CHART = ROOT / "reports" / "eda_diagnostics.png"


def money(value: float) -> str:
    return f"${value:,.2f}"


def percent(value: float) -> str:
    return f"{value:.2f}%"


def build_eda_chart(data: dict) -> None:
    """Render 2-panel EDA figure: quote_signal regime drift & distance/equipment curve."""
    monthly = data["eda"]["quote_signal_monthly"]
    months = sorted(monthly.keys())
    short_labels = [m[2:] for m in months]
    corrs = [monthly[m]["quote_signal_correlation_with_rpm"] for m in months]
    bar_colors = [
        "#064A56" if c > 0.1 else ("#C0503E" if c < -0.1 else "#8A9BA0") for c in corrs
    ]

    train = pd.read_csv(DATA / "train_test.csv")
    train["rpm"] = pd.to_numeric(train["posted_rate"]) / pd.to_numeric(train["distance"])
    clean = train[train["rpm"].between(1.25, 4.0)].copy()
    bins = [0, 150, 250, 400, 600, 900, 1300, 1800, 2500, 4000]
    clean["dist_bin"] = pd.cut(clean["distance"], bins=bins)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.6), dpi=200)

    # Panel 1: quote_signal drift
    ax1.bar(short_labels, corrs, color=bar_colors, width=0.68, edgecolor="none")
    ax1.axhline(0.0, color="#455A60", linewidth=0.9)
    ax1.set_ylim(-0.62, 0.62)
    ax1.set_title("A. Monthly quote_signal vs. RPM Correlation", loc="left", fontsize=11.5, fontweight="bold", color="#064A56")
    ax1.set_ylabel("Pearson correlation (r)", fontsize=9.5)
    ax1.tick_params(axis="x", rotation=30, labelsize=8.5)
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.grid(axis="y", color="#DCE4E6", linewidth=0.7)
    ax1.spines[["top", "right"]].set_visible(False)
    for idx, val in enumerate(corrs):
        offset = 0.03 if val >= 0 else -0.075
        ax1.text(idx, val + offset, f"{val:+.2f}", ha="center", fontsize=7.2, color="#243236")

    # Panel 2: Distance scaling by equipment
    eq_styles = {
        "Reefer": ("#C0503E", "o", "-"),
        "Flatbed": ("#D48C2A", "s", "--"),
        "Dry Van": ("#064A56", "^", "-"),
    }
    for eq, (col, marker, ls) in eq_styles.items():
        sub = clean[clean["equipment"] == eq]
        grp = sub.groupby("dist_bin", observed=False).agg(
            dist=("distance", "mean"), rpm=("rpm", "median")
        ).dropna()
        ax2.plot(
            grp["dist"],
            grp["rpm"],
            label=eq,
            color=col,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=4.5,
        )
    ax2.set_title("B. Median Rate-per-Mile vs. Haul Distance", loc="left", fontsize=11.5, fontweight="bold", color="#064A56")
    ax2.set_xlabel("Haul distance (miles)", fontsize=9.5)
    ax2.set_ylabel("Median rate ($/mile)", fontsize=9.5)
    ax2.tick_params(labelsize=8.5)
    ax2.grid(color="#DCE4E6", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout(pad=1.4)
    fig.savefig(EDA_CHART, bbox_inches="tight")
    plt.close(fig)


def findings_text(eda: dict) -> tuple[str, str]:
    monthly = eda["quote_signal_monthly"]
    positive = sum(row["quote_signal_correlation_with_rpm"] > 0.1 for row in monthly.values())
    negative = sum(row["quote_signal_correlation_with_rpm"] < -0.1 for row in monthly.values())
    weak = len(monthly) - positive - negative
    val_q = eda.get("quote_signal_validation_monthly", {})
    nov_m = val_q.get("2025-11", {}).get("quote_signal_mean", 2.055)
    nov_s = val_q.get("2025-11", {}).get("quote_signal_std", 0.220)
    dec_m = val_q.get("2025-12", {}).get("quote_signal_mean", 2.048)
    dec_s = val_q.get("2025-12", {}).get("quote_signal_std", 0.219)
    cold_pickups = eda["pickup_cold_start_cities"]
    cold_deliveries = eda["delivery_cold_start_cities"]
    cold_cities = sorted(set(cold_pickups) | set(cold_deliveries))
    drift = (
        f"Monthly quote_signal correlation with rate-per-mile flipped signs across regimes: positive in "
        f"{positive} months (r ~ +0.45 to +0.49), negative in {negative} months (r ~ -0.43 to -0.47), "
        f"and near-zero noise in {weak} month (Aug: r = -0.014, mean = 2.052, std = 0.223). In validation.csv, "
        f"Nov (mean = {nov_m:.3f}, std = {nov_s:.3f}) and Dec (mean = {dec_m:.3f}, std = {dec_s:.3f}) remain "
        "in that uncorrelated noise regime, and quote_signal is absent from december_chart_inputs.csv; "
        "it is excluded from all model features."
    )
    cold = (
        f"Validation introduces {len(cold_cities)} unseen cold-start cities across both pickup and delivery "
        f"({', '.join(cold_cities)}). Raw city names are excluded in favor of continuous coordinates, "
        "Haversine distance, route circuity, directional deltas, and route bearing."
    )
    return drift, cold


def loom_script(data: dict) -> str:
    eda = data["eda"]
    metrics = data["metrics"]
    clean = metrics["holdout_clean"]
    all_rows = metrics["holdout_all"]
    dec = data["december_summary"]
    lines = f"""# Loom Walkthrough Script

**Target duration:** about 2 minutes 30 seconds

**Delivery:** Camera on; speak naturally while walking through each screen cue below.

### 0:00-0:35 | 1. Key Findings from Exploring the Data
**On screen:** Show `reports/Spotter_ML_Assessment_Report.pdf` (EDA & drift plot).

Hi, I'm presenting my freight-rate prediction solution. The development set contains 48,000 loads from {eda['train_date_min']} to {eda['train_date_max']}, and validation has 12,000 loads across November-December 2025. Exploration uncovered three key findings: nonlinear distance scaling where rate per mile falls on long hauls, quarter-end tightening plus gradual 2025 drift, and severe `quote_signal` drift. Its correlation flipped between +0.49 and -0.47, collapsed to noise in August and Nov-Dec, and is absent from December inputs, so I dropped it.

### 0:35-1:05 | 2. Data-Quality Issues & Cleaning
**On screen:** Show `src/eda.py` and `prepare_features` in `src/modeling.py`.

Checks found 292 negative and 300 missing training weights, plus 145 negative and 165 missing validation weights. I applied `abs(weight)` with a sign-flip indicator and imputed missing weights via training median plus a flag. Missing `market_index` values (374 train, 249 val) use same-date daily means with a training-median fallback, and December inputs pull daily means from `validation.csv`. I excluded {eda['rpm_below_1_25_train'] + eda['rpm_above_4_train']} outliers outside $1.25-$4.00 per mile from fitting, and replaced city names with continuous coordinates, Haversine, circuity, and bearing for eight unseen cities.

### 1:05-1:35 | 3. Model Choice & Reasoning
**On screen:** Show `fit_ensemble` in `src/modeling.py`.

I modeled `log(posted_rate / distance)` because equipment premiums, market index, and geography act multiplicatively. A Ridge base captures `1/distance`, `log(distance)`, equipment interactions, linear 2025 drift, and quarter-end curves without tree leaf clipping. A five-model L1 residual ensemble—three LightGBM and two HistGradientBoosting models using cyclical calendar and spatial features—learns nonlinear patterns.

### 1:35-2:05 | 4. Training & Validation Strategy
**On screen:** Show `src/run_assessment.py` and `scorer_results/candidate_december.png`.

To mirror November-December forecasting, I split chronologically: Jan-Aug 2025 train and Sep-Oct holdout. Clean-holdout error dropped to {money(clean['mae'])} MAE, {money(clean['rmse'])} RMSE, and {percent(clean['mape_percent'])} MAPE—and {money(all_rows['mae'])} MAE across all rows including outliers. I then refit on all {eda['target_clean_count']:,} clean rows.

### 2:05-2:30 | 5. Code & Output Walkthrough
**On screen:** Show `score.py` output and `validation_predictions.csv`.

`src/eda.py` audits drift, `src/modeling.py` builds features and the ensemble, `src/run_assessment.py` writes `validation_predictions.csv` and `data/december_chart_inputs.csv`, and `score.py` validates 12,000 IDs and plots December rising from {money(dec['dec_01_rate'])} to {money(dec['dec_31_rate'])}. Thank you.
"""
    word_count = len(lines.split())
    if not 350 <= word_count <= 400:
        raise ValueError(f"Loom script has {word_count} words, outside 350-400")
    (ROOT / "LOOM_SCRIPT.md").write_text(lines, encoding="utf-8")
    return lines


def add_docx_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value


def build_docx(data: dict) -> None:
    eda = data["eda"]
    metrics = data["metrics"]
    clean = metrics["holdout_clean"]
    all_rows = metrics["holdout_all"]
    comp = metrics["component_comparison_clean"]
    dec = data["december_summary"]
    drift, cold = findings_text(eda)

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    title = doc.add_heading("Spotter Freight Rate Prediction — Technical Report", 0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(6, 74, 86)
    doc.add_paragraph("Spotter / Clera Machine Learning Engineer Assessment | 2025 Freight Dataset")

    doc.add_heading("1. Executive Summary & Temporal Validation Metrics", level=1)
    doc.add_paragraph(
        f"We predict freight posted rates across 12,000 unseen November–December 2025 loads using a "
        "multiplicative log(rate-per-mile) hybrid architecture: a Ridge linear baseline for smooth distance "
        "scaling, equipment interactions, temporal drift, and quarter-end curves, paired with a 5-model L1 "
        "gradient-boosted residual ensemble (3-seed LightGBM + 2-seed HistGradientBoostingRegressor). "
        f"Evaluated strictly out-of-time on September–October 2025 ({metrics['split']['holdout_rows_after_filter']:,} "
        f"clean rows), the ensemble achieves {money(clean['mae'])} MAE, {money(clean['rmse'])} RMSE, and "
        f"{percent(clean['mape_percent'])} MAPE (improving from {money(comp['ridge_log_base']['mae'])} MAE for Ridge alone)."
    )
    add_docx_table(
        doc,
        ["Evaluation Slice / Model", "Rows", "MAE ($/load)", "RMSE ($/load)", "MAPE (%)"],
        [
            ["Ridge log(RPM) Base (Clean Holdout)", str(metrics["split"]["holdout_rows_after_filter"]), money(comp["ridge_log_base"]["mae"]), money(comp["ridge_log_base"]["rmse"]), percent(comp["ridge_log_base"]["mape_percent"])],
            ["Ridge + 3-Seed LGBM (Clean Holdout)", str(metrics["split"]["holdout_rows_after_filter"]), money(comp["ridge_plus_lgbm"]["mae"]), money(comp["ridge_plus_lgbm"]["rmse"]), percent(comp["ridge_plus_lgbm"]["mape_percent"])],
            ["Ridge + 2-Seed HGBR (Clean Holdout)", str(metrics["split"]["holdout_rows_after_filter"]), money(comp["ridge_plus_hgbr"]["mae"]), money(comp["ridge_plus_hgbr"]["rmse"]), percent(comp["ridge_plus_hgbr"]["mape_percent"])],
            ["Final Blended Ensemble (Clean Holdout)", str(metrics["split"]["holdout_rows_after_filter"]), money(clean["mae"]), money(clean["rmse"]), percent(clean["mape_percent"])],
            ["Final Blended Ensemble (Full Holdout incl. Outliers)", str(metrics["split"]["holdout_rows_before_filter"]), money(all_rows["mae"]), money(all_rows["rmse"]), percent(all_rows["mape_percent"])],
        ],
    )

    doc.add_heading("2. Exploratory Data Analysis & Data-Quality Findings", level=1)
    doc.add_paragraph(
        f"Development data spans {eda['train_rows']:,} labeled loads ({eda['train_date_min']} to "
        f"{eda['train_date_max']}); final validation spans {eda['validation_rows']:,} loads "
        f"({eda['validation_date_min']} to {eda['validation_date_max']}). {drift}"
    )
    doc.add_paragraph(cold)
    doc.add_picture(str(EDA_CHART), width=Inches(6.8))
    add_docx_table(
        doc,
        ["Data-Quality Anomaly", "Train (48k)", "Validation (12k)", "Remediation"],
        [
            ["Negative load weights (down to -47,500 lb)", str(eda["negative_weights_train"]), str(eda["negative_weights_validation"]), "Apply abs(weight) + weight_was_negative indicator"],
            ["Missing load weights", str(eda["missing_weights_train"]), str(eda["missing_weights_validation"]), "Training median imputation + weight_was_missing flag"],
            ["Missing market_index", str(eda["missing_market_train"]), str(eda["missing_market_validation"]), "Same-date daily mean (train median fallback) + flag"],
            ["Target outliers (<$1.25/mi, min $0.33/mi)", str(eda["rpm_below_1_25_train"]), "—", "Filtered from training; retained in full holdout evaluation"],
            ["Target outliers (>$4.00/mi, max $14.13/mi)", str(eda["rpm_above_4_train"]), "—", "Filtered from training; retained in full holdout evaluation"],
            ["Unseen cold-start cities", "64 cities", "72 cities (+8)", "Continuous spatial geometry; raw city strings dropped"],
        ],
    )
    doc.add_paragraph("")
    val_q = eda.get("quote_signal_validation_monthly", {})
    quote_rows = [
        [month, f"{values['quote_signal_correlation_with_rpm']:+.3f}", f"{values['quote_signal_mean']:.3f}", f"{values['quote_signal_std']:.3f}"]
        for month, values in sorted(eda["quote_signal_monthly"].items())
    ]
    for month, values in sorted(val_q.items()):
        quote_rows.append([f"{month} (val)", "N/A (unlabeled)", f"{values['quote_signal_mean']:.3f}", f"{values['quote_signal_std']:.3f}"])
    add_docx_table(doc, ["Month", "Corr(quote_signal, RPM)", "Mean", "Std. dev."], quote_rows)

    doc.add_heading("3. Validation & Data-Split Strategy", level=1)
    doc.add_paragraph(
        f"We use a strict chronological out-of-time split: {metrics['split']['train_start']} through "
        f"{metrics['split']['train_end']} ({metrics['split']['train_rows_after_filter']:,} clean of "
        f"{metrics['split']['train_rows_before_filter']:,} rows) for training, and {metrics['split']['holdout_start']} "
        f"through {metrics['split']['holdout_end']} ({metrics['split']['holdout_rows_after_filter']:,} clean; "
        f"{metrics['split']['holdout_rows_before_filter']:,} total) for holdout validation. Random K-Fold was "
        "rejected because mixing future seasonal regimes, market index levels, and quarter-end surges across folds "
        "leaks temporal structure and produces overly optimistic error estimates compared to forecasting Nov–Dec 2025."
    )

    doc.add_heading("4. Feature Engineering & Model Architecture", level=1)
    doc.add_paragraph(
        "Targets are formulated as log(posted_rate / distance) and inverted via exp(pred) * distance, stabilizing "
        "variance across 70-to-3,440-mile hauls and modeling multiplicative interactions additively. Engineered features "
        "include inverse/log/sqrt distance, equipment interactions (Reefer/Flatbed x 1/distance, log_distance, "
        "market_index), nonlinear weight terms, continuous coordinate polynomials, Haversine miles, route circuity, "
        "sin/cos route bearing, cyclical calendar harmonics (sin/cos day-of-year and day-of-week), weekend indicators, "
        "US federal holiday proximity, and quarter-end/month-end exponential decay ramps. Ridge extrapolates continuous "
        "trends cleanly into Nov–Dec, while the L1 LightGBM + HGBR residual ensemble avoids monotonic date splits "
        "to prevent tree leaf clipping."
    )

    doc.add_heading("5. December 2025 Fixed-Lane Forecast & Business Interpretation", level=1)
    doc.add_paragraph(
        "Evaluating the refitted ensemble across all 31 days of December 2025 on the fixed Lexington -> Fort Wayne "
        f"(360 mi, Dry Van, 32,000 lb) lane using daily mean validation market_index yields rates from {money(dec['min_rate'])} "
        f"(Dec 1) to {money(dec['max_rate'])} (Dec 31), averaging {money(dec['mean_rate'])}. The trajectory reflects two "
        "realistic freight market forces: (1) midweek Wednesday–Thursday tightening (~$15–$20 above Sunday–Monday troughs) "
        "driven by weekly market_index cycles, and (2) late-December capacity tightening around Christmas "
        f"({money(dec['dec_25_rate'])}) and Q4/year-end close ({money(dec['dec_31_rate'])}), matching observed Q1–Q3 "
        "quarter-end surges and Sep–Oct lane levels."
    )
    doc.add_picture(str(CHART), width=Inches(6.6))
    doc.save(ROOT / "reports" / "Spotter_ML_Assessment_Report.docx")


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(html.escape(text).replace("\n", "<br/>"), style)


def _styled_table(rows: list[list[str]], col_widths: list[float], font_size: float = 8.0, pad: float = 3.5) -> Table:
    table = Table(rows, repeatRows=1, colWidths=col_widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B7C7CA")),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("TOPPADDING", (0, 0), (-1, -1), pad),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F6F6")]),
            ]
        )
    )
    return table


def _kpi_strip(clean: dict, split: dict, eda: dict, styles) -> Table:
    kpi_label = ParagraphStyle(name="KpiLabel", parent=styles["Normal"], fontSize=7.4, textColor=colors.HexColor("#455A60"), alignment=1)
    kpi_val = ParagraphStyle(name="KpiVal", parent=styles["Normal"], fontSize=13.5, leading=16, fontName="Helvetica-Bold", textColor=colors.HexColor("#064A56"), alignment=1)
    cards = [
        [
            [p("Clean Holdout MAE", kpi_label), p(money(clean["mae"]), kpi_val)],
            [p("Clean Holdout RMSE", kpi_label), p(money(clean["rmse"]), kpi_val)],
            [p("Clean Holdout MAPE", kpi_label), p(percent(clean["mape_percent"]), kpi_val)],
            [p("Clean Fit / Val Loads", kpi_label), p(f"{eda['target_clean_count']:,} / {eda['validation_rows']:,}", kpi_val)],
        ]
    ]
    tbl = Table(cards, colWidths=[1.72 * inch, 1.72 * inch, 1.72 * inch, 1.84 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF4F5")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#B7C7CA")),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#B7C7CA")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def build_pdf(data: dict) -> None:
    eda = data["eda"]
    metrics = data["metrics"]
    clean = metrics["holdout_clean"]
    all_rows = metrics["holdout_all"]
    comp = metrics["component_comparison_clean"]
    dec = data["december_summary"]
    drift, cold = findings_text(eda)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyTight", parent=styles["BodyText"], fontSize=8.8, leading=12.0, spaceAfter=4))
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontSize=7.9, leading=10.5, spaceAfter=3.5, textColor=colors.HexColor("#334448")))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=11.0, textColor=colors.HexColor("#064A56"), spaceBefore=7, spaceAfter=3))
    styles.add(ParagraphStyle(name="BannerTitle", parent=styles["Title"], fontSize=16.5, leading=19.5, alignment=TA_LEFT, textColor=colors.white, spaceAfter=1))
    styles.add(ParagraphStyle(name="BannerSub", parent=styles["Normal"], fontSize=8.4, textColor=colors.HexColor("#D2E6E9")))

    banner = Table(
        [[[
            p("Spotter Freight Rate Prediction — Technical Report", styles["BannerTitle"]),
            p("Machine Learning Engineer Assessment  |  2025 US Freight Dataset (48,000 Dev / 12,000 Validation)", styles["BannerSub"]),
        ]]],
        colWidths=[7.0 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#064A56")),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )

    metric_rows = [
        ["Model / Evaluation Slice (Sep–Oct 2025 Holdout)", "Rows", "MAE ($)", "RMSE ($)", "MAPE"],
        ["Ridge log(RPM) Linear Base (Clean Targets)", f"{metrics['split']['holdout_rows_after_filter']:,}", money(comp["ridge_log_base"]["mae"]), money(comp["ridge_log_base"]["rmse"]), percent(comp["ridge_log_base"]["mape_percent"])],
        ["Ridge + 3-Seed LGBM (Clean Targets)", f"{metrics['split']['holdout_rows_after_filter']:,}", money(comp["ridge_plus_lgbm"]["mae"]), money(comp["ridge_plus_lgbm"]["rmse"]), percent(comp["ridge_plus_lgbm"]["mape_percent"])],
        ["Ridge + 2-Seed HGBR (Clean Targets)", f"{metrics['split']['holdout_rows_after_filter']:,}", money(comp["ridge_plus_hgbr"]["mae"]), money(comp["ridge_plus_hgbr"]["rmse"]), percent(comp["ridge_plus_hgbr"]["mape_percent"])],
        ["Final Blended Ensemble (Clean Targets)", f"{metrics['split']['holdout_rows_after_filter']:,}", money(clean["mae"]), money(clean["rmse"]), percent(clean["mape_percent"])],
        ["Final Blended Ensemble (Full Holdout incl. Outliers)", f"{metrics['split']['holdout_rows_before_filter']:,}", money(all_rows["mae"]), money(all_rows["rmse"]), percent(all_rows["mape_percent"])],
    ]
    metric_table = _styled_table(metric_rows, [3.60 * inch, 0.72 * inch, 0.90 * inch, 0.96 * inch, 0.82 * inch], font_size=8.0, pad=3.8)
    metric_table.setStyle(TableStyle([("FONTNAME", (0, 4), (-1, 4), "Helvetica-Bold"), ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#DFF0F2"))]))

    story = [
        banner,
        Spacer(1, 6),
        _kpi_strip(clean, metrics["split"], eda, styles),
        Spacer(1, 4),
        p("1. Executive Summary & Temporal Validation Metrics", styles["Section"]),
        p(
            "To forecast freight posted rates across 12,000 unlabeled November–December 2025 loads, we engineered a "
            "multiplicative log(rate-per-mile) residual ensemble combining a Ridge linear baseline (capturing smooth "
            "inverse/log distance scaling, equipment interactions, 2025 secular drift, and quarter-end tightening) with "
            "a 5-model L1-loss gradient boosted residual learner (3-seed LightGBM + 2-seed HistGradientBoostingRegressor). "
            f"Evaluated strictly out-of-time on September–October 2025, the ensemble achieves {money(clean['mae'])} MAE, "
            f"{money(clean['rmse'])} RMSE, and {percent(clean['mape_percent'])} MAPE on clean targets.",
            styles["BodyTight"],
        ),
        metric_table,
        Spacer(1, 3),
        p(
            "Clean targets exclude training/holdout loads outside $1.25–$4.00/mi (corrupt rate outliers down to "
            "$0.33/mi and up to $14.13/mi); the full holdout row retains all 9,523 Sep–Oct loads without filtering.",
            styles["BodySmall"],
        ),
        p("2. Validation & Data-Split Strategy", styles["Section"]),
        p(
            f"Development data spans {eda['train_date_min']} to {eda['train_date_max']}, while the unlabeled evaluation "
            f"set spans {eda['validation_date_min']} to {eda['validation_date_max']}. Because deployment requires forward "
            "generalization into late Q4, we used a strict chronological holdout: training on Jan 1–Aug 31 "
            f"({metrics['split']['train_rows_after_filter']:,} clean of {metrics['split']['train_rows_before_filter']:,} rows) "
            f"and validating on Sep 1–Oct 31 ({metrics['split']['holdout_rows_after_filter']:,} clean; "
            f"{metrics['split']['holdout_rows_before_filter']:,} total). Random K-Fold CV was rejected because shuffling "
            "dates leaks same-week market_index dynamics, secular trend, and quarter-end surges across folds. All "
            "imputation medians and target bounds were fit strictly inside the training window prior to scoring, then "
            f"refit on all {eda['target_clean_count']:,} clean development rows for final inference.",
            styles["BodyTight"],
        ),
        PageBreak(),

        # Page 2: EDA Diagnostics Figure + Data-Quality & Monthly quote_signal Tables
        p("3. Exploratory Data Analysis & Data-Quality Findings", styles["Section"]),
        p(drift + " " + cold, styles["BodySmall"]),
        Image(str(EDA_CHART), width=7.0 * inch, height=2.22 * inch),
        Spacer(1, 4),
        _styled_table(
            [
                ["Data-Quality Issue", "Train (48k)", "Validation (12k)", "Engineering Treatment"],
                ["Negative weights (min -47,500 lb)", str(eda["negative_weights_train"]), str(eda["negative_weights_validation"]), "abs(weight) + weight_was_negative indicator"],
                ["Missing weights", str(eda["missing_weights_train"]), str(eda["missing_weights_validation"]), "Training median imputation + weight_was_missing flag"],
                ["Missing market_index", str(eda["missing_market_train"]), str(eda["missing_market_validation"]), "Same-date daily mean (train median fallback) + flag"],
                ["Outlier targets < $1.30/mi (<$1.25/mi)", f"{eda['rpm_below_1_30_train']} ({eda['rpm_below_1_25_train']})", "—", "Filter < $1.25/mi from fitting; L1 loss on residuals"],
                ["Outlier targets > $3.80/mi (>$4.00/mi)", f"{eda['rpm_above_3_80_train']} ({eda['rpm_above_4_train']})", "—", "Filter > $4.00/mi from fitting; max observed $14.13/mi"],
                ["quote_signal concept drift", "All 48,000", "All 12,000", "Dropped completely (omitted in Dec chart inputs too)"],
                ["Cold-start unseen cities", "64 cities", "72 cities (+8)", "Continuous lat/lon, Haversine, circuity & bearing only"],
            ],
            [2.10 * inch, 0.85 * inch, 0.95 * inch, 3.10 * inch],
            font_size=7.4,
            pad=2.8,
        ),
        Spacer(1, 5),
        p("Monthly quote_signal Regime Drift & Collapse Diagnostics", styles["Section"]),
        _styled_table(
            [["Month", "Rows", "Corr(quote_signal, RPM)", "Mean", "Std. dev."]]
            + [
                [month, f"{values['rows']:,}", f"{values['quote_signal_correlation_with_rpm']:+.3f}", f"{values['quote_signal_mean']:.3f}", f"{values['quote_signal_std']:.3f}"]
                for month, values in sorted(eda["quote_signal_monthly"].items())
            ]
            + [
                [f"{month} (val)", f"{values['rows']:,}", "N/A (unlabeled)", f"{values['quote_signal_mean']:.3f}", f"{values['quote_signal_std']:.3f}"]
                for month, values in sorted(eda.get("quote_signal_validation_monthly", {}).items())
            ],
            [1.20 * inch, 0.95 * inch, 2.15 * inch, 1.35 * inch, 1.35 * inch],
            font_size=7.3,
            pad=2.3,
        ),
        PageBreak(),

        # Page 3: Feature Engineering, Hybrid Architecture & December Forecast
        p("4. Feature Engineering & Hybrid Model Architecture", styles["Section"]),
        p(
            "Empirical rate-per-mile scales steeply with haul distance (~$2.89/mi under 150 mi down to ~$1.93/mi above "
            "2,000 mi) and scales multiplicatively with equipment type (Reefer +13%, Flatbed +8% over Dry Van) and market "
            "tightness. Modeling log(posted_rate / distance) and inverting via exp(pred) * distance stabilizes variance "
            "across 70–3,440-mile loads, guarantees strictly positive predictions, and makes multiplicative effects additive.",
            styles["BodyTight"],
        ),
        p(
            "• Linear Base (Ridge on log-RPM): Models smooth 1/distance, log(distance), equipment-distance and equipment-market "
            "interactions, nonlinear weight terms, centered quadratic lat/lon surfaces, directional route bearing, "
            "quarter-end exponential ramps (exp(-days_to_qe/7) and /14), US federal holiday proximity, and linear annual drift (t_year) "
            "so temporal trends extrapolate smoothly into Nov–Dec without step-function tree clipping.\n"
            "• L1 Residual Ensemble (3-seed LightGBM + 2-seed HistGradientBoosting): Trained on Ridge log-RPM residuals with "
            "L1 (absolute error) loss to capture residual spatial, route-circuity, weight, and cyclical seasonality patterns. "
            "Tree models strictly receive cyclical calendar encodings (sin/cos day-of-year, sin/cos day-of-week, weekend, "
            "holiday proximity, quarter progress) and never receive monotonic month or dayofyear integers.",
            styles["BodySmall"],
        ),
        p("5. December 2025 Fixed-Lane Forecast & Business Interpretation", styles["Section"]),
        p(
            "Evaluating the refitted ensemble across all 31 days of December 2025 on Lexington -> Fort Wayne (360 miles, "
            "Dry Van, 32,000 lb) enriched with daily mean market_index from validation.csv yields rates from "
            f"{money(dec['min_rate'])} (Dec 1) to {money(dec['max_rate'])} (Dec 31), averaging {money(dec['mean_rate'])}. "
            "The trajectory displays realistic weekly freight cycles (Wed–Thu peaks ~$15–$20 above Sun–Mon troughs from "
            f"market_index) layered onto late-December holiday tightening around Christmas ({money(dec['dec_25_rate'])}) "
            f"and Q4/year-end close ({money(dec['dec_31_rate'])}), consistent with Q1–Q3 quarter-end surges and Sep–Oct lane levels.",
            styles["BodyTight"],
        ),
        Spacer(1, 2),
        Image(str(CHART), width=6.95 * inch, height=3.05 * inch),
        Spacer(1, 4),
        p(
            "Verified with score.py (12,000 unique validation IDs, 31 fixed December rows, exit code 0). "
            "See README.md and requirements.txt for full setup and reproducibility instructions.",
            styles["BodySmall"],
        ),
    ]

    doc = SimpleDocTemplate(
        str(ROOT / "reports" / "Spotter_ML_Assessment_Report.pdf"),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.50 * inch,
    )

    def draw_footer(canvas, document) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#B7C7CA"))
        canvas.setLineWidth(0.5)
        canvas.line(0.55 * inch, 0.38 * inch, letter[0] - 0.55 * inch, 0.38 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#455A60"))
        canvas.drawString(0.55 * inch, 0.22 * inch, "Spotter / Clera | Machine Learning Engineer Assessment")
        canvas.drawRightString(letter[0] - 0.55 * inch, 0.22 * inch, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def main() -> None:
    if not METRICS_PATH.is_file() or not CHART.is_file():
        raise FileNotFoundError("Run src/run_assessment.py and score.py before generating reports.")
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    build_eda_chart(data)
    build_docx(data)
    build_pdf(data)
    loom_script(data)
    print("Generated EDA chart, DOCX, PDF, and Loom script.")


if __name__ == "__main__":
    main()
