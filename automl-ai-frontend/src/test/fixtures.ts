import type { FittedModel, Prediction, Recipe, RecipeView, Report, SchemaColumn } from '../api/types';
import { useSession } from '../state/session';

export const schema: SchemaColumn[] = [
  { column: 'age', dtype: 'float64', inferred_type: 'numerical', null_count: 3, unique_count: 40, sample_values: [61, 40] },
  { column: 'city', dtype: 'object', inferred_type: 'categorical', null_count: 0, unique_count: 3, sample_values: ['a', 'b'] },
  { column: 'label', dtype: 'object', inferred_type: 'categorical', null_count: 0, unique_count: 2, sample_values: ['no', 'yes'] },
];

export const recipe: Recipe = {
  recipe_version: 1,
  target: 'label',
  positive_class: 'yes',
  split: { test_size: 0.2, seed: 42 },
  steps: [
    { id: 's1', op: 'impute', method: 'median', columns: ['age'] },
    { id: 's2', op: 'encode', method: 'onehot', columns: ['city'] },
  ],
};

export const report: Report = {
  ok: true,
  errors: [],
  warnings: [],
  trainable: true,
  blockers: [],
  mode: 'train_fit',
  target: { name: 'label', positive_class: 'yes', negative_class: 'no' },
  output: {
    train_rows: 80,
    test_rows: 20,
    rows_removed: 0,
    columns: [{ name: 'age', kind: 'numeric', missing: 0 }],
    train_rows_after_balancing: null,
    synthetic_rows: 0,
  },
};

export const view = (patch: Partial<RecipeView> = {}): RecipeView => ({
  recipe,
  revision: 1,
  hash: 'h1',
  report,
  ...patch,
});

export const model: FittedModel = {
  model_id: 'm1',
  model_type: 'logistic',
  model_name: 'Logistic Regression',
  score_type: 'probability',
  target: 'label',
  positive_class: 'yes',
  negative_class: 'no',
  metrics: { accuracy: 0.8, precision: 0.7, recall: 0.6, f1: 0.65, roc_auc: 0.81, average_precision: 0.7 },
  inputs: [
    { name: 'age', kind: 'numeric' },
    { name: 'city', kind: 'text' },
  ],
  steps: [{ op: 'impute', method: 'median', columns: ['age'] }],
  recipe_hash: 'h1',
  created_at: new Date().toISOString(),
  expires_at: new Date(Date.now() + 40 * 60_000).toISOString(),
  seconds_left: 2400,
};

export const prediction: Prediction = {
  model_id: 'm1',
  model_name: 'Logistic Regression',
  score_type: 'probability',
  target: 'label',
  positive_class: 'yes',
  negative_class: 'no',
  id_columns: [],
  summary: { rows: 2, scored: 1, not_scored: 1, predicted_positive: 1, rows_with_notes: 0, ignored_columns: ['extra'] },
  rows: [
    { row: 1, status: 'scored', label: 'yes', positive: true, score: 0.9123, reason: null, notes: [], ids: [] },
    { row: 2, status: 'not_scored', label: null, positive: null, score: null, reason: 'age is missing.', notes: [], ids: [] },
  ],
  csv: 'row,label\n1,yes\n',
};

/** Puts the store in the state a freshly opened session would have. */
export function openSession() {
  useSession.setState({
    creds: { id: 'sid', token: 'tok' },
    status: 'ready',
    notice: '',
    error: '',
    data: {
      fileName: 'toy.csv',
      rows: 100,
      schema,
      expiresAt: new Date(Date.now() + 7 * 864e5).toISOString(),
      recoverable: true,
    },
    recipe,
    draft: recipe,
    revision: 1,
    hash: 'h1',
    report,
    history: [],
    results: null,
    models: null,
    job: null,
    jobId: null,
  });
}
