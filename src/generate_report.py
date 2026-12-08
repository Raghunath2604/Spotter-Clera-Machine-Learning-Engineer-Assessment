from __future__ import annotations

import html
import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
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
METRICS_PATH = ROOT / "reports" / "assessment_metrics.json"
CHART = ROOT / "scorer_results" / "candidate_december.png"


def money(value: float) -> str:
    return f"${value:,.2f}"


def percent(value: float) -> str:
    return f"{value:.2f}%"


def findings_text(eda: dict) -> tuple[str, str]:
    monthly = eda["quote_signal_monthly"]
    positive = sum(row["quote_signal_correlation_with_rpm"] > 0.1 for row in monthly.values())
    negative = sum(row["quote_signal_correlation_with_rpm"] < -0.1 for row in monthly.values())
    weak = len(monthly) - positive - negative
    cold_pickups = eda["pickup_cold_start_cities"]
    cold_deliveries = eda["delivery_cold_start_cities"]
    cold_cities = sorted(set(cold_pickups) | set(cold_deliveries))
    drift = (
        f"Monthly quote_signal correlation with rate-per-mile was positive in {positive} "
        f"months, negative in {negative}, and weak (|r| <= 0.10) in {weak}. Its sign "
        "instability makes it unsafe for forward prediction; it is deliberately excluded."
    )
    cold = (
        f"Unseen pickup cities: {len(cold_pickups)}; unseen delivery cities: "
        f"{len(cold_deliveries)}; distinct cold-start cities across either endpoint: "
        f"{len(cold_cities)} ({', '.join(cold_cities)})."
    )
    return drift, cold


def loom_script(data: dict) -> str:
    eda = data["eda"]
    metrics = data["metrics"]
    clean = metrics["holdout_clean"]
    all_rows = metrics["holdout_all"]
    drift, cold = findings_text(eda)
    lines = f"""# Loom Walkthrough Script

**Target duration:** about 2 minutes 35 seconds

**Delivery:** Camera on; speak naturally and use the screen cues to guide the walkthrough.

### 0:00–0:35 | 1. Data findings
**On screen:** Show the dataset summary or EDA results.

Hello, I’m presenting my freight-rate prediction approach. The development data contains 48,000 labeled loads from {eda['train_date_min']} to {eda['train_date_max']}; the final file contains 12,000 loads from {eda['validation_date_min']} to {eda['validation_date_max']}. The key finding was that quote signal’s relationship with rate per mile changed direction: it was positive in five training months, negative in four, and close to zero in August. I excluded it rather than rely on an unstable signal.

### 0:35–1:10 | 2. Data quality
**On screen:** Show the data-quality summary and feature list.

Checks found {eda['negative_weights_train']} negative and {eda['missing_weights_train']} missing training weights, plus {eda['negative_weights_validation']} negative and {eda['missing_weights_validation']} missing validation weights. I corrected negative signs and kept an indicator; missing weights use the training median and a missingness flag. Missing market indexes use same-date averages, falling back to the training median. I excluded {eda['rpm_below_1_25_train'] + eda['rpm_above_4_train']} targets outside ${1.25:.2f}–${4.00:.2f} per mile. Eight city names are unseen, so I use coordinates and route geometry instead of memorized names.

### 1:10–1:40 | 3. Model choice
**On screen:** Show `src/modeling.py`.

The target is posted rate per mile; predictions are multiplied by distance to recover the load rate. I chose a three-seed LightGBM ensemble with L1 loss to reduce sensitivity to outliers. Features include distance, equipment, cleaned weight, market index, geography and route circuity, cyclical calendar signals, weekends, and US holiday proximity.

### 1:40–2:10 | 4. Validation strategy
**On screen:** Show the date split and holdout metrics.

I trained on January through August and held out September and October for out-of-time validation. This better represents November–December forecasting than a random split. Clean-holdout MAE is {money(clean['mae'])}, RMSE {money(clean['rmse'])}, and MAPE {percent(clean['mape_percent'])}. Including flagged outliers, MAE is {money(all_rows['mae'])}, RMSE {money(all_rows['rmse'])}, and MAPE {percent(all_rows['mape_percent'])}. Final labels are unavailable, so these holdout results are the local accuracy estimates.

### 2:10–2:35 | 5. Code and outputs
**On screen:** Briefly show `src/eda.py`, `src/run_assessment.py`, and the scorer output.

`src/eda.py` summarizes quality and signal drift. `src/modeling.py` cleans data, engineers features, and trains the ensemble. `src/run_assessment.py` validates, refits, and writes predictions. `score.py` verifies 12,000 IDs and 31 December rows, then creates the chart. The December curve is a model projection for one fixed lane, not observed market data; it appears in both reports. Thank you.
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
    drift, cold = findings_text(eda)
    doc = Document()
    doc.styles["Normal"].font.name = "Aptos"
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading("Freight Rate Prediction Assessment", 0)
    doc.add_paragraph("Spotter / Clera | Technical report | 2025 data period")
    doc.add_heading("Executive summary", level=1)
    doc.add_paragraph(
        "The model predicts posted rate per mile and converts it back to dollars per load. "
        "It was evaluated on a chronological September–October holdout, then refit on all "
        "eligible January–October development rows to produce the November–December output."
    )
    add_docx_table(
        doc,
        ["Evaluation set", "Rows", "MAE ($/load)", "RMSE ($/load)", "MAPE (%)"],
        [
            [
                "Sep–Oct clean target rows",
                str(metrics["split"]["holdout_rows_after_filter"]),
                money(clean["mae"]),
                money(clean["rmse"]),
                percent(clean["mape_percent"]),
            ],
            [
                "Sep–Oct full holdout",
                str(metrics["split"]["holdout_rows_before_filter"]),
                money(all_rows["mae"]),
                money(all_rows["rmse"]),
                percent(all_rows["mape_percent"]),
            ],
        ],
    )
    doc.add_heading("Exploration and data quality", level=1)
    doc.add_paragraph(
        f"Development rows: {eda['train_rows']:,} ({eda['train_date_min']} to "
        f"{eda['train_date_max']}); validation rows: {eda['validation_rows']:,} "
        f"({eda['validation_date_min']} to {eda['validation_date_max']})."
    )
    doc.add_paragraph(drift)
    doc.add_paragraph(cold)
    add_docx_table(
        doc,
        ["Data-quality item", "Training", "Validation", "Treatment"],
        [
            ["Negative weight", str(eda["negative_weights_train"]), str(eda["negative_weights_validation"]), "Absolute value + flag"],
            ["Missing weight", str(eda["missing_weights_train"]), str(eda["missing_weights_validation"]), "Training median + flag"],
            ["Missing market_index", str(eda["missing_market_train"]), str(eda["missing_market_validation"]), "Daily mean; training median fallback"],
            ["RPM < $1.25", str(eda["rpm_below_1_25_train"]), "—", "Excluded from training fit"],
            ["RPM > $4.00", str(eda["rpm_above_4_train"]), "—", "Excluded from training fit"],
        ],
    )
    add_docx_table(
        doc,
        ["Month", "Quote-signal / RPM correlation", "Mean", "Std. dev."],
        [
            [
                month,
                f"{values['quote_signal_correlation_with_rpm']:.3f}",
                f"{values['quote_signal_mean']:.3f}",
                f"{values['quote_signal_std']:.3f}",
            ]
            for month, values in sorted(eda["quote_signal_monthly"].items())
        ],
    )
    doc.add_heading("Validation and model", level=1)
    doc.add_paragraph(
        f"Fit window: {metrics['split']['train_start']} to {metrics['split']['train_end']}; "
        f"out-of-time holdout: {metrics['split']['holdout_start']} to "
        f"{metrics['split']['holdout_end']}. Random splits were avoided because they "
        "would mix future-like seasonal observations into training."
    )
    doc.add_paragraph(
        "The target is posted_rate / distance and predictions are multiplied by distance "
        "to recover dollars per load. Features comprise route and equipment properties, "
        "cleaned weight and market index, continuous coordinates, Haversine route distance, "
        "circuity, cyclical day-of-year/day-of-week, weekend status, and US federal holiday "
        "proximity. quote_signal and raw city identifiers are excluded due to unstable signal "
        "and unseen-city generalization."
    )
    doc.add_heading("Fixed-lane December forecast", level=1)
    doc.add_paragraph(
        "Only date varies across this fixed Lexington–Fort Wayne, 360-mile Dry Van, "
        "32,000 lb scenario. The trend is the model's conditional forecast, not an observed "
        "December rate series; it is useful for inspecting seasonality and holiday behavior."
    )
    doc.add_picture(str(CHART), width=Inches(6.3))
    doc.save(ROOT / "reports" / "Spotter_ML_Assessment_Report.docx")


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(html.escape(text).replace("\n", "<br/>"), style)


def build_pdf(data: dict) -> None:
    eda = data["eda"]
    metrics = data["metrics"]
    clean = metrics["holdout_clean"]
    all_rows = metrics["holdout_all"]
    drift, cold = findings_text(eda)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontSize=8.5, leading=11))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], textColor=colors.HexColor("#064A56"), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name="TitleLeft", parent=styles["Title"], alignment=TA_LEFT, textColor=colors.HexColor("#064A56")))
    story = [
        p("Freight Rate Prediction Assessment", styles["TitleLeft"]),
        p(        "Spotter / Clera | Technical report | 2025 data period", styles["BodySmall"]),
        Spacer(1, 8),
        p("Executive summary", styles["Section"]),
        p(
            "The model predicts posted rate per mile, then converts predictions back to dollars "
            "per load. Development data covers January–October 2025 (48,000 labeled rows); "
            "the final output covers November–December (12,000 unlabeled rows). The three-seed "
            "LightGBM ensemble was evaluated on a future-dated holdout and then refit on all "
            "eligible development rows.",
            styles["BodyText"],
        ),
    ]
    metric_table = [
        ["Holdout set", "Rows", "MAE ($/load)", "RMSE ($/load)", "MAPE (%)"],
        [
            "Clean target rows",
            str(metrics["split"]["holdout_rows_after_filter"]),
            money(clean["mae"]),
            money(clean["rmse"]),
            percent(clean["mape_percent"]),
        ],
        [
            "All holdout rows",
            str(metrics["split"]["holdout_rows_before_filter"]),
            money(all_rows["mae"]),
            money(all_rows["rmse"]),
            percent(all_rows["mape_percent"]),
        ],
    ]
    table = Table(metric_table, repeatRows=1, colWidths=[1.55 * inch, 0.75 * inch, 1 * inch, 1 * inch, 0.8 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C7CA")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F4")]),
    ]))
    story.extend([
        Spacer(1, 7),
        table,
        p(
            "MAE is the average absolute load-rate error; RMSE uses the same units and gives "
            "greater weight to large errors; MAPE is the average absolute percentage error. "
            "The clean row reports only targets between $1.25 and $4.00 per mile; the full "
            "row retains every holdout target.",
            styles["BodySmall"],
        ),
        p("Exploration and data quality", styles["Section"]),
        p(
            f"Development: {eda['train_rows']:,} rows, {eda['train_date_min']} to {eda['train_date_max']}. "
            f"Final validation: {eda['validation_rows']:,} rows, {eda['validation_date_min']} to "
            f"{eda['validation_date_max']}. {drift}",
            styles["BodySmall"],
        ),
        p(cold, styles["BodySmall"]),
    ])
    quality_data = [
        ["Issue", "Train", "Validation", "Handling"],
        ["Negative weight", str(eda["negative_weights_train"]), str(eda["negative_weights_validation"]), "Absolute value + flag"],
        ["Missing weight", str(eda["missing_weights_train"]), str(eda["missing_weights_validation"]), "Median + flag"],
        ["Missing market index", str(eda["missing_market_train"]), str(eda["missing_market_validation"]), "Date mean; train median fallback"],
        ["RPM below $1.25", str(eda["rpm_below_1_25_train"]), "—", "Filtered from fit"],
        ["RPM above $4.00", str(eda["rpm_above_4_train"]), "—", "Filtered from fit"],
    ]
    quality = Table(quality_data, repeatRows=1, colWidths=[1.35 * inch, 0.65 * inch, 0.8 * inch, 3.15 * inch])
    quality.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B7C7CA")),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F4")]),
    ]))
    story.extend([Spacer(1, 5), quality, PageBreak()])
    quote_data = [["Month", "Quote signal vs. RPM (r)", "Mean", "Std. dev."]]
    quote_data.extend(
        [
            [
                month,
                f"{values['quote_signal_correlation_with_rpm']:.3f}",
                f"{values['quote_signal_mean']:.3f}",
                f"{values['quote_signal_std']:.3f}",
            ]
            for month, values in sorted(eda["quote_signal_monthly"].items())
        ]
    )
    quote_table = Table(quote_data, repeatRows=1, colWidths=[0.8 * inch, 2.25 * inch, 1 * inch, 1 * inch])
    quote_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B7C7CA")),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F4")]),
    ]))
    story.extend([
        p("Monthly quote-signal diagnostics", styles["Section"]),
        p(
            "Pearson correlation is calculated each month between quote_signal and posted "
            "rate per mile. The sign changes across the development period, so the feature "
            "is excluded rather than assumed to have a stable forward relationship.",
            styles["BodySmall"],
        ),
        quote_table,
        Spacer(1, 8),
        p("Validation design and model", styles["Section"]),
        p(
            f"Training uses {metrics['split']['train_start']} through {metrics['split']['train_end']}; "
            f"the held-out future window is {metrics['split']['holdout_start']} through "
            f"{metrics['split']['holdout_end']}. Of {metrics['split']['train_rows_before_filter']:,} "
            f"rows in the fit window, {metrics['split']['train_rows_after_filter']:,} met the "
            "target bounds and were used for training. The chronological split keeps later "
            "seasonal observations out of the fit window and better represents forward prediction "
            "than a random split. Clean holdout metrics use only targets between $1.25 and "
            "$4.00 per mile; full-holdout metrics include all "
            f"{metrics['split']['holdout_rows_before_filter']:,} rows, including flagged outliers.",
            styles["BodyText"],
        ),
        p(
            "The target is posted_rate divided by distance so the model estimates a comparable "
            "per-mile rate across short and long hauls; predictions are multiplied by miles to "
            "recover dollars per load. LightGBM was selected for nonlinear interactions in "
            "tabular route data, and L1 loss aligns with absolute-error evaluation while limiting "
            "the influence of extreme targets. Averaging three fixed-seed models reduces "
            "single-seed variability. Features include equipment, cleaned weight, market index, "
            "continuous coordinates, Haversine distance, circuity, cyclic calendar encodings, "
            "weekend status, and holiday proximity. City names and quote_signal are excluded; "
            "continuous geography supports the eight unseen validation cities.",
            styles["BodyText"],
        ),
        p(
            "Validation labels are not available for November–December, so no final-set accuracy "
            "is claimed. The reported metrics are out-of-time development estimates.",
            styles["BodySmall"],
        ),
        PageBreak(),
        p("Fixed-lane December 2025 forecast", styles["Section"]),
        p(
            "This chart is the model prediction for Lexington to Fort Wayne (360 miles, "
            "Dry Van, 32,000 lb), with only the date changing. It depicts the model's "
            "date-dependent conditional estimate, not observed December market rates.",
            styles["BodyText"],
        ),
        Image(str(CHART), width=6.6 * inch, height=2.95 * inch),
        Spacer(1, 6),
        p(
            "Generated by the supplied-format scorer after checking 12,000 unique validation IDs "
            "and all 31 required December dates. For reproduction commands and dependency "
            "versions, see README.md and requirements.txt.",
            styles["BodySmall"],
        ),
    ])
    doc = SimpleDocTemplate(
        str(ROOT / "reports" / "Spotter_ML_Assessment_Report.pdf"),
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    def draw_footer(canvas, document) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#B7C7CA"))
        canvas.setLineWidth(0.5)
        canvas.line(0.6 * inch, 0.42 * inch, letter[0] - 0.6 * inch, 0.42 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#455A60"))
        canvas.drawString(0.6 * inch, 0.25 * inch, "Spotter / Clera | Freight-rate prediction assessment")
        canvas.drawRightString(letter[0] - 0.6 * inch, 0.25 * inch, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def main() -> None:
    if not METRICS_PATH.is_file() or not CHART.is_file():
        raise FileNotFoundError("Run src/run_assessment.py and score.py before generating reports.")
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    build_docx(data)
    build_pdf(data)
    loom_script(data)
    print("Generated DOCX, PDF, and Loom script.")


if __name__ == "__main__":
    main()
