"""The PDF report: the uploaded table, the recipe and the held-out scores."""
from datetime import datetime, timezone
from io import BytesIO

import numpy as np
from reportlab.lib.pagesizes import inch

from app.ml.values import BOOLEAN, NUMERIC, kind_of
from app.utils.describe import describe_step, format_number
from .pdf_report import PDFReport

MAX_REPORT_COLUMNS = 60
MAX_CHARTS = 6
METRIC_LABELS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "roc_auc": "ROC-AUC", "average_precision": "Avg. precision",
}


def _add_dataset(report: PDFReport, df, numeric: list):
    flags = [c for c in df.columns if kind_of(df[c]) == BOOLEAN]
    report.add_section(
        "Uploaded table",
        f"{len(df):,} rows and {len(df.columns):,} columns\nNumeric columns: {len(numeric):,}\n"
        f"True or false columns: {len(flags):,}\nText columns: {len(df.columns) - len(numeric) - len(flags):,}\n"
        f"Missing values: {int(df.isna().sum().sum()):,}")
    shown = list(df.columns[:MAX_REPORT_COLUMNS])
    rows = [["Column", "Type", "Missing", "Mean", "Median", "Min", "Max"]]
    for name in shown:
        series = df[name]
        missing = f"{int(series.isna().sum()):,}"
        if name in numeric:
            stats = [format_number(v) for v in (series.mean(), series.median(), series.min(), series.max())]
            rows.append([name, "Numeric", missing, *stats])
        else:
            rows.append([name, "True or false" if name in flags else "Text", missing, "-", "-", "-", "-"])
    report.add_table(rows, col_widths=[w * inch for w in (2.1, 0.8, 0.8, 0.9, 0.9, 0.9, 0.9)])
    if len(df.columns) > len(shown):
        report.add_note(f"The first {len(shown)} of {len(df.columns):,} columns are listed.")


def _add_charts(report: PDFReport, df, numeric: list, target):
    names = [c for c in numeric if c != target and df[c].nunique() > 2][:MAX_CHARTS]
    if names:
        report.add_section("Distributions")
        for name in names:
            values = df[name].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
            counts, edges = np.histogram(values, bins=10)
            report.add_histogram(name, counts.tolist(), [format_number(e) for e in edges[:-1]])


def _add_recipe(report: PDFReport, recipe):
    report.add_section(
        "Preparation recipe",
        "Each step learns from the training rows only and is then applied to the test rows and to new rows."
        if recipe.steps else "No preparation steps.")
    if recipe.steps:
        report.add_table(
            [["#", "Step", "Columns"]]
            + [[i, describe_step(s), ", ".join(getattr(s, "columns", [])) or "training rows"]
               for i, s in enumerate(recipe.steps, 1)],
            col_widths=[0.4 * inch, 3 * inch, 3.6 * inch])


def _add_results(report: PDFReport, payload, stale: bool):
    if not payload:
        report.add_section("Model evaluation", "No models have been trained.")
        return
    ev = payload["evaluation"]
    report.add_section(
        "Model evaluation",
        f"Target: {ev['target']}. Positive class: {ev['positive_class']}.\n"
        f"Test share {ev['test_size']}, seed {ev['seed']}.\n"
        f"Training rows: {ev['train_rows']:,} ({ev['train_positive']:,} positive). "
        f"Rows the models were fitted on: {ev['train_rows_used']:,}, of which {ev['synthetic_rows']:,} synthetic.\n"
        f"Test rows: {ev['test_rows']:,} ({ev['test_positive']:,} positive), none synthetic. "
        f"Not scored: {ev['test_rows_unscored']:,}.")
    if stale:
        report.add_note("The recipe has changed since these models were trained. The scores belong to the earlier one.")
    ok = [r for r in payload["results"] if r.get("metrics")]
    if ok:
        metrics = [m for m in METRIC_LABELS if any(m in r["metrics"] for r in ok)]
        rows = [["Model"] + [METRIC_LABELS[m] for m in metrics]]
        rows += [[r["model_name"]] + [f"{r['metrics'][m]:.4f}" for m in metrics] for r in ok]
        report.add_table(rows, col_widths=[1.9 * inch] + [5.1 * inch / len(metrics)] * len(metrics))
        report.add_note(
            "ROC-AUC and average precision use each model's score (probability, or decision value for the support "
            "vector machine). Precision, recall, F1 and accuracy use its default threshold. One split: small "
            "differences between models may be chance. Probabilities are not calibrated.")
    for r in payload["results"]:
        if r.get("error"):
            report.add_note(f"{r['model_name']} was not trained: {r['error']}")
    for r in ok:
        labels = [ev["negative_class"], ev["positive_class"]]
        table = [[""] + [f"Predicted {c}" for c in labels]]
        table += [[f"Actual {c}"] + [f"{n:,}" for n in row] for c, row in zip(labels, r["confusion_matrix"])]
        report.add_section(f"Confusion matrix: {r['model_name']}")
        report.add_table(table)


def generate_pdf(filename: str, df, recipe, payload, stale: bool, sections: dict) -> bytes:
    buffer = BytesIO()
    report = PDFReport(buffer, title="ModelStrata report")
    numeric = [c for c in df.columns if kind_of(df[c]) == NUMERIC]
    report.add_section("Session", "\n".join([
        f"File: {filename}", f"Target column: {recipe.target or 'not chosen'}",
        f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"]))
    if sections.get("datasetSummary", True):
        _add_dataset(report, df, numeric)
    if sections.get("edaCharts", True):
        _add_charts(report, df, numeric, recipe.target)
    if sections.get("recipe", True):
        _add_recipe(report, recipe)
    if sections.get("modelEvaluation", True):
        _add_results(report, payload, stale)
    report.build()
    return buffer.getvalue()
