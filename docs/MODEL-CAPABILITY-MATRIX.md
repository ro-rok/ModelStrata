# Model capability matrix

Two-class targets only. Settings are preset.

| Model | Settings | Score shown | Missing values | Seed matters | Row limit |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | liblinear, 100 iterations | probability | refused | yes | 80,000 |
| Random Forest | 100 trees, depth 10 | probability | refused | yes | 80,000 |
| Decision Tree | depth 5 | probability | refused | yes | 80,000 |
| K-Nearest Neighbors | k = 5 | probability | refused | no | 80,000, at least 5 |
| Support Vector Machine | RBF, C = 1 | decision value | refused | no | 10,000 |
| XGBoost | library defaults, log loss | probability | handled | yes | 80,000 |
| LightGBM | 31 leaves, depth 7, rate 0.05 | probability | handled | yes | 80,000 |
| Naive Bayes | Gaussian | probability | refused | no | 80,000 |

Row limits are training rows after balancing, and are settings (`MAX_TRAIN_ROWS`, `MAX_SVM_ROWS`).

## What was tested, for each of the eight

| Behaviour | Test |
| --- | --- |
| Trains, and ROC-AUC equals scikit-learn on the model's scores | `test_ranking_metrics_use_the_models_scores` |
| Same seed, same scores | `test_same_seed_same_scores` |
| Scoring raw test rows reproduces the evaluation | `test_every_model_reproduces_its_evaluation_from_raw_rows` |
| Predicts through the API | `test_each_classifier_predicts` |
| Downloaded test rows, uploaded again, give the same scores | `test_holdout_roundtrip_reproduces_the_scores` |
| Refuses or accepts missing values as listed | `test_missing_values_are_refused_unless_the_model_reads_them` |

Row limits are tested with a lowered limit (`test_row_limits_refuse_only_what_they_cover`). These tests use small
synthetic tables: they show that each model works and is wired correctly, not that it is accurate on any data.
A failure of one model is reported on its row and does not stop the others.
