# The 99% Accuracy Illusion: stroke prediction and data leakage

A case study inside ModelStrata (`/case-studies/stroke-leakage`). It takes a
[student notebook](https://github.com/ro-rok/Brain-Stroke-Prediction) that trains eight classifiers to predict stroke, reproduces its result, shows
where the result comes from and runs the corrected version beside it.

**This is a lesson about measurement, not a medical tool.** Nothing here is clinically validated, and no model or
figure in it should inform a decision about anyone's health.

**About the title.** The notebook's "99" is a ROC-AUC of 0.99. Its random forest accuracy was 95.4%, and always
answering "no stroke" already scores 95.1% on this data.

## What went wrong

The notebook used SMOTE to create synthetic stroke cases until both classes were the same size, and only then split
the rows into training and test. On the reference seed (42):

- 5,110 real rows became 9,722 before the split.
- The test set had 972 stroke rows, of which 931 were synthetic.
- The test set was half stroke. The real rate is 4.87%.

So the models were measured on made-up rows, interpolated from rows they had trained on, at a class balance that does
not exist.

## The two pipelines

| Order | Incorrect (educational only) | Corrected |
| --- | --- | --- |
| 1 | drop `id` (all rows) | **split**, stratified, 80/20 |
| 2 | fill `bmi` with the median of all rows | drop `id` |
| 3 | one-hot encode five text columns on all rows | fill `bmi` with the training median |
| 4 | SMOTE on all rows | one-hot encode, categories from training rows |
| 5 | **split**, stratified, 80/20 | standardise, statistics from training rows |
| 6 | standardise | SMOTE on training rows only |

Recipes: [incorrect](../../../automl-ai-backend/app/case_studies/stroke/recipes/incorrect.recipe.json) ·
[corrected](../../../automl-ai-backend/app/case_studies/stroke/recipes/corrected.recipe.json). Both use the same eight
models, settings, seed and split size.

The incorrect recipe marks each early step with `"before_split": true`. The workbench draws it, names the leaking
steps and will not save or train it. **Apply the correction** turns it into exactly the corrected recipe. The faulty
order runs only in `app/case_studies/stroke/experiment.py`, which stores no model.

## Results

Three columns, because the first two answer different questions:

1. **Contaminated**: what the faulty order says about itself. Its test set contains synthetic rows.
2. **Faulty order, real unseen rows**: the faulty order given only the corrected pipeline's training rows, then scored
   on the corrected pipeline's test rows.
3. **Corrected**: trained and scored by the workbench's own training path.

Columns 1 and 3 are **not measured on the same population** and their difference is not a loss of model quality. Only
columns 2 and 3 are like for like.

Mean ± sample standard deviation over seeds 0 to 9.

### ROC-AUC

| Model | Contaminated, as reported | Faulty order, real unseen rows | Corrected |
| --- | --- | --- | --- |
| Logistic Regression | 0.852 ± 0.007 | 0.835 ± 0.024 | 0.835 ± 0.020 |
| Random Forest | 0.993 ± 0.002 | 0.792 ± 0.017 | 0.785 ± 0.012 |
| Decision Tree | 0.941 ± 0.009 | 0.771 ± 0.035 | 0.781 ± 0.021 |
| K-Nearest Neighbors | 0.974 ± 0.003 | 0.682 ± 0.032 | 0.646 ± 0.031 |
| Support Vector Machine | 0.980 ± 0.002 | 0.765 ± 0.021 | 0.755 ± 0.018 |
| XGBoost | 0.993 ± 0.001 | 0.789 ± 0.020 | 0.771 ± 0.016 |
| LightGBM | 0.993 ± 0.001 | 0.806 ± 0.016 | 0.792 ± 0.016 |
| Naive Bayes | 0.823 ± 0.007 | 0.778 ± 0.028 | 0.779 ± 0.028 |

### PR-AUC (average precision)

A model with no skill scores about the positive rate: 0.5 on the contaminated test set and about 0.05 on real rows.

| Model | Contaminated, as reported | Faulty order, real unseen rows | Corrected |
| --- | --- | --- | --- |
| Logistic Regression | 0.807 ± 0.009 | 0.214 ± 0.040 | 0.207 ± 0.036 |
| Random Forest | 0.994 ± 0.001 | 0.145 ± 0.025 | 0.132 ± 0.016 |
| Decision Tree | 0.929 ± 0.014 | 0.129 ± 0.023 | 0.141 ± 0.018 |
| K-Nearest Neighbors | 0.952 ± 0.005 | 0.090 ± 0.014 | 0.079 ± 0.012 |
| Support Vector Machine | 0.981 ± 0.001 | 0.136 ± 0.023 | 0.118 ± 0.019 |
| XGBoost | 0.994 ± 0.001 | 0.149 ± 0.019 | 0.118 ± 0.012 |
| LightGBM | 0.995 ± 0.001 | 0.166 ± 0.033 | 0.137 ± 0.014 |
| Naive Bayes | 0.764 ± 0.010 | 0.159 ± 0.037 | 0.159 ± 0.036 |

### Random Forest, every measure

| Measure | Contaminated, as reported | Faulty order, real unseen rows | Corrected |
| --- | --- | --- | --- |
| ROC-AUC | 0.993 ± 0.002 | 0.792 ± 0.017 | 0.785 ± 0.012 |
| PR-AUC (average precision) | 0.994 ± 0.001 | 0.145 ± 0.025 | 0.132 ± 0.016 |
| Precision | 0.991 ± 0.003 | 0.194 ± 0.120 | 0.143 ± 0.010 |
| Recall | 0.949 ± 0.004 | 0.042 ± 0.035 | 0.342 ± 0.027 |
| F1 | 0.970 ± 0.002 | 0.068 ± 0.052 | 0.201 ± 0.013 |
| Accuracy | 0.970 ± 0.001 | 0.945 ± 0.003 | 0.867 ± 0.007 |

| Random Forest, seed 42 | True negative | False positive | False negative | True positive |
| --- | --- | --- | --- | --- |
| Contaminated | 963 | 10 | 45 | 927 |
| Faulty order, real unseen rows | 969 | 3 | 44 | 6 |
| Corrected | 862 | 110 | 30 | 20 |

Precision, recall, F1 and every other model's confusion matrices are in the page and in
[benchmark.v1.json](../../../automl-ai-backend/app/case_studies/stroke/benchmark.v1.json); every seed is in
[runs.json](runs.json).

### Reading them

- **The leak broke the report, not the model.** On real unseen rows the faulty order ranks about as well as the
  corrected one (ROC-AUC 0.792 and 0.785 for the
  random forest). What was wrong is the 0.993 it promised.
- **The corrected model is weak at its default threshold.** The random forest finds
  34% of stroke rows, and 14% of
  its "stroke" answers are right. No threshold was tuned.
- **Accuracy hides this.** The faulty-order model scores 94.5% accuracy on
  real rows while finding 4% of strokes.

### Against the earlier observations

The figures quoted when this work began were 0.994 (leaked) and 0.788 (corrected, five splits). Measured here: 0.9942
on seed 42 and 0.993 over ten seeds (leaked);
0.785 over ten seeds (corrected).

## The notebook, reproduced and reviewed

The notebook's preparation and model settings, written out again and run on current libraries (commit
`a3b9118`, seed 42):

| Model | Printed accuracy / AUC | Re-run accuracy / AUC |
| --- | --- | --- |
| Logistic Regression | 0.8596 / 0.93 | 0.8596 / 0.935 |
| Random Forest | 0.9542 / 0.99 | 0.9548 / 0.991 |
| Decision Tree | 0.9306 / 0.93 | 0.9306 / 0.931 |
| K-Nearest Neighbors | 0.9229 / 0.94 | 0.9229 / 0.938 |
| Support Vector Machine | 0.8792 / 0.95 | 0.8792 / 0.950 |
| XGBoost | 0.9542 / 0.99 | 0.9542 / 0.992 |
| LightGBM | 0.9542 / 0.99 | 0.9517 / 0.990 |
| Naive Bayes | 0.6632 / 0.89 | 0.6632 / 0.886 |

Other problems found in it:

| Problem | Effect | Here |
| --- | --- | --- |
| SMOTE before the split | the headline result | fixed |
| `bmi` median from all rows | test rows help prepare training | fixed |
| Categories encoded on all rows | the same, smaller | fixed |
| `Unknown` smoking status (1,544 rows) rewritten to the most common value, `never smoked` | invents answers | kept as `Unknown` |
| The one `Other` gender rewritten to `Male` | invents an answer | kept as `Other` |
| SMOTE applied to 0/1 and unscaled columns | in-between values for yes/no columns | still plain SMOTE; see limits |
| K-Nearest Neighbors given unscaled values | distances dominated by glucose and age | scaled |
| One unstratified split | no idea of the spread | ten stratified seeds |
| Accuracy as the headline, no PR-AUC | hides the rare class | ROC-AUC, PR-AUC, precision, recall, F1 |
| Permutation importance on the contaminated test set | importance of the artefact | not reproduced |
| Suggests the models for further development toward use | not supported by the evidence | stated as not a medical tool |
| Hard-coded local file path, unpinned versions, dataset not cited | cannot be rerun as is | script, versions, checksum and credit recorded |

## The data

| | |
| --- | --- |
| Name | [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset), by fedesoriano |
| Rows, columns | 5,110, 12 |
| Stroke / no stroke | 249 / 4,861 |
| Missing `bmi` | 201 |
| Licence label | Data files © Original Authors |
| Terms | Use only for educational purposes. Credit the author. |
| Source | Confidential Source (the publisher does not name it) |
| SHA-256 | `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420` |

The file is the sample that was already in this repository; no data was added. It has no names or contact details.
Because the publisher does not name the original source, how it was collected cannot be checked. The notebook
repository is MIT licensed; its code was not copied in.

## Reproduce it

From `automl-ai-backend`, with the pinned requirements installed:

```bash
python -m experiments.stroke_case_study --check
```

re-runs seed 42 and compares it with the record.

```bash
python -m experiments.stroke_case_study
```

records everything again (ten seeds, eight classifiers; 137 seconds when last recorded). Recorded on
2026-12-27 with Python 3.11.18, scikit-learn 1.9.1, imbalanced-learn
0.14.2, XGBoost 3.2.0, LightGBM 4.7.0, NumPy 2.4.6, pandas
3.1.2, on Darwin arm64. Figures can differ a little on other hardware or versions.

## How it is built

- **No training on page load.** The page ships with `benchmark.v1.json` and shows it at once, labelled as recorded.
- **One optional live run.** `POST /case-studies/stroke-leakage/live` trains the random forest both ways for one seed,
  takes a training slot and stores nothing. Its result is labelled as live.
- **No new service or dependency.** Same FastAPI process, same frontend.
- **The audit is small.** `app/ml/audit.py` compares each step's position with the split. It reads no data.

## Limits

- The audit checks step order only. It cannot find a column recorded after the outcome, duplicate records, or rows that
  share a person or a period.
- Ten random splits of one file are not ten independent samples, and nothing was tested on data from elsewhere.
- Plain SMOTE interpolates 0/1 and encoded columns. SMOTE-NC would be the better tool and is not implemented.
- No tuning, calibration or threshold choice.
