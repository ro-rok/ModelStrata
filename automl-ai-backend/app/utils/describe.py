"""Recipe steps in words, for the report and the assistant."""
import pandas as pd

IMPUTE = {"mean": "the mean", "median": "the median", "mode": "the most common value", "constant": "a fixed value"}
ENCODE = {"onehot": "One-hot encode", "label": "Label encode", "ordinal": "Ordinal encode",
          "binary": "Binary encode (yes = 1)"}
SKEW = {"log": "Log", "sqrt": "Square root", "boxcox": "Box-Cox", "yeojohnson": "Yeo-Johnson"}
SCALE = {"standard": "Standard", "minmax": "Min-max", "robust": "Robust", "maxabs": "Max-abs"}
RESAMPLE = {"smote": "SMOTE", "random_oversample": "Random oversampling", "random_undersample": "Random undersampling"}


def format_number(value) -> str:
    """Thousands separators for large values, four significant digits for small ones."""
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.0f}" if 1000 <= abs(value) < 1e15 else f"{value:.4g}"


def describe_step(step) -> str:
    """What the step does, without its columns or any fill value."""
    if step.op == "drop_columns":
        return "Drop columns"
    if step.op == "drop_missing_rows":
        return "Drop rows with missing values"
    if step.op == "impute":
        return f"Fill missing values with {IMPUTE[step.method]}"
    if step.op == "fill_direction":
        return f"Copy the value {'above' if step.method == 'forward' else 'below'} into gaps"
    if step.op == "encode":
        return ENCODE[step.method]
    if step.op == "skew":
        return f"{SKEW[step.method]} skew correction"
    if step.op == "scale":
        return f"{SCALE[step.method]} scaling"
    return f"{RESAMPLE[step.method]} of the training rows"
