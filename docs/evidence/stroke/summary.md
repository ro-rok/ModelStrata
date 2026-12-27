# Stroke sample: earlier and corrected evaluation

Written by `python -m experiments.stroke_evaluation`. Every number is in `results.json`.

5,110 rows, 249 positive. 10 seeds; mean ± standard deviation over seeds.
Runtime 85 s on one machine (arm64).

Seed 0: 4,088 rows given to each workflow, 1,022 unseen (50 positive).
Earlier test set: 1,556 rows, 778 positive, of which 742 rows are synthetic.
Corrected test set: 818 rows, 40 positive, none synthetic.

## ROC-AUC from yes/no answers (what the earlier app showed)

| Model | Earlier: reported | Earlier: on unseen rows | Corrected: reported | Corrected: on unseen rows |
|---|---|---|---|---|
| Logistic Regression | 0.788 ± 0.014 | 0.756 ± 0.036 | 0.759 ± 0.037 | 0.757 ± 0.033 |
| Random Forest | 0.920 ± 0.007 | 0.638 ± 0.020 | 0.613 ± 0.045 | 0.602 ± 0.028 |
| Decision Tree | 0.825 ± 0.015 | 0.713 ± 0.033 | 0.706 ± 0.035 | 0.707 ± 0.031 |
| K-Nearest Neighbors | 0.912 ± 0.004 | 0.595 ± 0.032 | 0.597 ± 0.029 | 0.575 ± 0.020 |
| Support Vector Machine | 0.882 ± 0.009 | 0.659 ± 0.030 | 0.647 ± 0.048 | 0.628 ± 0.024 |
| XGBoost | 0.959 ± 0.003 | 0.539 ± 0.016 | 0.539 ± 0.025 | 0.539 ± 0.017 |
| LightGBM | 0.938 ± 0.006 | 0.613 ± 0.029 | 0.596 ± 0.046 | 0.592 ± 0.021 |
| Naive Bayes | 0.633 ± 0.018 | 0.630 ± 0.023 | 0.624 ± 0.012 | 0.624 ± 0.018 |

## ROC-AUC from model scores

| Model | Earlier: reported | Earlier: on unseen rows | Corrected: reported | Corrected: on unseen rows |
|---|---|---|---|---|
| Logistic Regression | 0.853 ± 0.009 | 0.827 ± 0.025 | 0.829 ± 0.029 | 0.825 ± 0.025 |
| Random Forest | 0.981 ± 0.003 | 0.789 ± 0.020 | 0.791 ± 0.028 | 0.779 ± 0.020 |
| Decision Tree | 0.895 ± 0.010 | 0.774 ± 0.022 | 0.783 ± 0.039 | 0.771 ± 0.041 |
| K-Nearest Neighbors | 0.965 ± 0.005 | 0.660 ± 0.029 | 0.658 ± 0.036 | 0.638 ± 0.035 |
| Support Vector Machine | 0.952 ± 0.007 | 0.766 ± 0.022 | 0.772 ± 0.031 | 0.761 ± 0.018 |
| XGBoost | 0.993 ± 0.001 | 0.770 ± 0.017 | 0.776 ± 0.030 | 0.774 ± 0.016 |
| LightGBM | 0.988 ± 0.002 | 0.795 ± 0.016 | 0.803 ± 0.025 | 0.784 ± 0.018 |
| Naive Bayes | 0.803 ± 0.009 | 0.785 ± 0.030 | 0.775 ± 0.022 | 0.786 ± 0.029 |

## Average precision

| Model | Earlier: reported | Earlier: on unseen rows | Corrected: reported | Corrected: on unseen rows |
|---|---|---|---|---|
| Logistic Regression | 0.797 ± 0.015 | 0.193 ± 0.027 | 0.200 ± 0.043 | 0.199 ± 0.032 |
| Random Forest | 0.982 ± 0.004 | 0.141 ± 0.027 | 0.136 ± 0.019 | 0.137 ± 0.020 |
| Decision Tree | 0.859 ± 0.019 | 0.130 ± 0.015 | 0.139 ± 0.029 | 0.130 ± 0.024 |
| K-Nearest Neighbors | 0.936 ± 0.009 | 0.079 ± 0.009 | 0.085 ± 0.015 | 0.075 ± 0.011 |
| Support Vector Machine | 0.938 ± 0.011 | 0.138 ± 0.023 | 0.135 ± 0.032 | 0.132 ± 0.022 |
| XGBoost | 0.994 ± 0.001 | 0.129 ± 0.015 | 0.127 ± 0.018 | 0.121 ± 0.009 |
| LightGBM | 0.989 ± 0.002 | 0.154 ± 0.025 | 0.151 ± 0.018 | 0.143 ± 0.015 |
| Naive Bayes | 0.741 ± 0.009 | 0.150 ± 0.024 | 0.160 ± 0.035 | 0.151 ± 0.022 |

## Recall

| Model | Earlier: reported | Earlier: on unseen rows | Corrected: reported | Corrected: on unseen rows |
|---|---|---|---|---|
| Logistic Regression | 0.839 ± 0.022 | 0.776 ± 0.072 | 0.780 ± 0.078 | 0.776 ± 0.069 |
| Random Forest | 0.956 ± 0.007 | 0.398 ± 0.041 | 0.328 ± 0.094 | 0.308 ± 0.066 |
| Decision Tree | 0.888 ± 0.028 | 0.668 ± 0.069 | 0.685 ± 0.105 | 0.686 ± 0.087 |
| K-Nearest Neighbors | 0.994 ± 0.002 | 0.362 ± 0.061 | 0.347 ± 0.057 | 0.302 ± 0.036 |
| Support Vector Machine | 0.953 ± 0.012 | 0.508 ± 0.064 | 0.463 ± 0.097 | 0.426 ± 0.052 |
| XGBoost | 0.962 ± 0.006 | 0.124 ± 0.034 | 0.117 ± 0.049 | 0.116 ± 0.035 |
| LightGBM | 0.956 ± 0.007 | 0.308 ± 0.063 | 0.263 ± 0.099 | 0.252 ± 0.046 |
| Naive Bayes | 0.993 ± 0.005 | 0.992 ± 0.014 | 0.973 ± 0.036 | 0.974 ± 0.037 |

## Precision

| Model | Earlier: reported | Earlier: on unseen rows | Corrected: reported | Corrected: on unseen rows |
|---|---|---|---|---|
| Logistic Regression | 0.761 ± 0.011 | 0.132 ± 0.012 | 0.133 ± 0.010 | 0.132 ± 0.011 |
| Random Forest | 0.893 ± 0.009 | 0.144 ± 0.015 | 0.141 ± 0.032 | 0.130 ± 0.016 |
| Decision Tree | 0.789 ± 0.021 | 0.125 ± 0.016 | 0.116 ± 0.016 | 0.117 ± 0.015 |
| K-Nearest Neighbors | 0.854 ± 0.006 | 0.098 ± 0.017 | 0.104 ± 0.017 | 0.094 ± 0.013 |
| Support Vector Machine | 0.835 ± 0.009 | 0.121 ± 0.013 | 0.124 ± 0.023 | 0.114 ± 0.012 |
| XGBoost | 0.957 ± 0.006 | 0.121 ± 0.030 | 0.132 ± 0.058 | 0.137 ± 0.034 |
| LightGBM | 0.923 ± 0.009 | 0.161 ± 0.024 | 0.158 ± 0.045 | 0.159 ± 0.018 |
| Naive Bayes | 0.578 ± 0.013 | 0.065 ± 0.004 | 0.065 ± 0.002 | 0.065 ± 0.003 |
