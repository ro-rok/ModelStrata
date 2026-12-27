# ML pipeline methodology

## Target and positive class

The target must have exactly two distinct non-missing values; anything else is refused with the reason. The positive
class is chosen in the recipe, or inferred (for example `1`, `yes`, `true`). Every metric and score refers to it.
Rows with no target value are left out and counted.

## Split first

A stratified split (test share 10 to 50%, default 20%, seed default 42) happens before anything is learned. Test rows
never influence a fill value, category list, scaler, skew parameter, balancing or model. A test changes the test rows
drastically and asserts that the scores of an unrelated probe table do not move.

## Steps

| Step | Learned from training rows | Order rule |
| --- | --- | --- |
| Drop columns | nothing | before anything that needs them |
| Drop rows with missing values | nothing | removed test rows are reported as unscored |
| Fill: mean, median, most common, fixed | the fill value | mean and median need numbers |
| Encode: one-hot, ordinal, label, binary | the category list | unseen categories get a documented fallback and a note |
| Reduce skew: log, square root, Box-Cox, Yeo-Johnson | the parameters | numbers only |
| Scale: standard, min-max, robust, max-abs | the scaler | numbers only |
| Balance: SMOTE, random over, random under | not applied to test or new rows | must be last |
| Fill forward or backward | refused for training | preview and download only |

**Why forward and backward fill cannot train:** the value depends on the neighbouring row. A random split and a new
file do not keep that order, so the step could not be repeated faithfully. The app says so and suggests another fill.

The target cannot be prepared. Identifier columns can be left out with "Drop columns"; the app does not do it silently.

## Preview and download

The inspector fits on the training rows, as training does. When the recipe cannot be split yet (for example, no valid
target), it fits on every row and labels the preview as such. The prepared-table download fits on training rows, marks
each row `train` or `test`, and does not include balancing rows.

## Metrics

ROC-AUC and average precision use `predict_proba` of the positive class, or `decision_function` for the support vector
machine. Accuracy, precision, recall and F1 use the model's own predicted class. No threshold is tuned. Probabilities
are not calibrated and are not presented as confidence.

## Reproducibility

The seed drives the split, balancing and every model with randomness; thread counts are 1 and LightGBM runs in
deterministic mode. Tests assert identical scores for two runs with the same seed, on one machine. Bit-identical
results across processors or library versions are not claimed.

## What the numbers do not tell you

One split, no cross-validation: differences of a few hundredths between models can be chance. With a rare class, read
average precision and recall, not accuracy. The sample files are for demonstration and support no medical or financial
conclusion.
