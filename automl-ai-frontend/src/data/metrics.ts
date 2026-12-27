import type { MetricName } from '../api/types';

export const METRICS: { key: MetricName; label: string; note: string }[] = [
  { key: 'roc_auc', label: 'ROC-AUC', note: 'How well the model’s scores rank positive rows above negative ones. 0.5 is chance.' },
  { key: 'average_precision', label: 'Avg. precision', note: 'Area under precision against recall. Compare it with the share of positive test rows.' },
  { key: 'recall', label: 'Recall', note: 'Share of the positive test rows the model found.' },
  { key: 'precision', label: 'Precision', note: 'Share of rows predicted positive that are positive.' },
  { key: 'f1', label: 'F1', note: 'Balance of precision and recall.' },
  { key: 'accuracy', label: 'Accuracy', note: 'Share of test rows predicted correctly. Misleading when one class is rare.' },
];

export const SCORE_MEANING = {
  probability:
    'Score: the model’s estimated probability of the positive class, from 0 to 1. It has not been calibrated, so do not read 0.8 as “right 8 times in 10”.',
  decision:
    'Score: the signed distance from the support vector machine’s boundary. Above 0 predicts the positive class. It is not a probability.',
} as const;
