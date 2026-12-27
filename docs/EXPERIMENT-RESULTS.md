# Experiment: earlier and corrected evaluation

```bash
cd automl-ai-backend && .venv/bin/python -m experiments.stroke_evaluation
```

Data: `stroke.csv`, 5,110 rows, 249 positive. Same steps and model settings in both workflows (drop id, median fill,
one-hot, standard scale, SMOTE). Seeds 0 to 9. Runtime 85 s on one arm64 machine. All values:
[summary.md](evidence/stroke/summary.md), [results.json](evidence/stroke/results.json).

Before either workflow, 20% of rows (1,022; 50 positive at seed 0) are set aside as **unseen**. Each workflow gets the
other 4,088. "Reported" is the workflow's own test score; "unseen" is the same model on the set-aside rows.

| Test set, seed 0 | Rows | Positive | Synthetic |
| --- | --- | --- | --- |
| Earlier order (prepare and SMOTE all rows, then split) | 1,556 | 778 | 742 |
| Corrected (split first) | 818 | 40 | 0 |

ROC-AUC from model scores, mean over 10 seeds (± standard deviation):

| Model | Earlier: reported | Earlier: unseen | Corrected: reported | Corrected: unseen |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.853 ± 0.009 | 0.827 | 0.829 ± 0.029 | 0.825 |
| Random Forest | 0.981 ± 0.003 | 0.789 | 0.791 ± 0.028 | 0.779 |
| Decision Tree | 0.895 ± 0.010 | 0.774 | 0.783 ± 0.039 | 0.771 |
| K-Nearest Neighbors | 0.965 ± 0.005 | 0.660 | 0.658 ± 0.036 | 0.638 |
| Support Vector Machine | 0.952 ± 0.007 | 0.766 | 0.772 ± 0.031 | 0.761 |
| XGBoost | 0.993 ± 0.001 | 0.770 | 0.776 ± 0.030 | 0.774 |
| LightGBM | 0.988 ± 0.002 | 0.795 | 0.803 ± 0.025 | 0.784 |
| Naive Bayes | 0.803 ± 0.009 | 0.785 | 0.775 ± 0.022 | 0.786 |

XGBoost on the positive class: average precision 0.994 reported by the earlier order, 0.129 on unseen rows; corrected
0.127 reported, 0.121 unseen. Recall 0.962 reported against 0.124 unseen; corrected 0.117 against 0.116.

## Reading it

- **The corrected workflow's reported scores are close to what the same models do on new rows. The earlier ones are
  not.** That is the finding.
- The corrected models are **not better**. On unseen rows the two are similar. What improved is the honesty of the
  report.
- The earlier and corrected test sets have different populations (half positive with synthetic rows, against about 5%
  positive and real). The gap between their reported scores therefore mixes several effects, and this design does not
  say how much each contributes (test-set synthesis, fitting before the split, class balance).
- Some metrics, such as precision, depend on class share, so they are not comparable across the two test sets.
- With 40 to 50 positive rows per test set, the spread between seeds is large; treat small differences as noise.
- "Earlier" is a reimplementation of the old order with the current engine, not the old code itself. The old notebook
  is not available, and no figure from it is used or confirmed.
