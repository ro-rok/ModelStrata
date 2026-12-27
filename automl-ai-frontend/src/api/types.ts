// The server's contract. Keep in step with automl-ai-backend/app/routes and app/ml.
export type Cell = string | number | boolean | null;
export type Kind = 'numeric' | 'boolean' | 'text';

export interface SchemaColumn {
  column: string;
  dtype: string;
  inferred_type: 'numerical' | 'categorical' | 'boolean' | 'datetime';
  null_count: number;
  unique_count: number;
  sample_values: Cell[];
}

export interface UploadResponse {
  session_id: string;
  session_token: string;
  filename: string;
  file_size: number;
  row_count: number;
  column_count: number;
  schema: SchemaColumn[];
  suggested_target: string;
  recoverable: boolean;
  expires_at: string;
}

export type Op =
  | 'drop_columns'
  | 'drop_missing_rows'
  | 'impute'
  | 'fill_direction'
  | 'encode'
  | 'skew'
  | 'scale'
  | 'resample';

export interface Step {
  id: string;
  op: Op;
  columns?: string[];
  method?: string;
  value?: string | number | boolean | null;
  drop_first?: boolean;
  /** Runs on the whole table, test rows included. Only a leaking pipeline has it; it can be drawn but never saved. */
  before_split?: boolean;
}

export interface Finding {
  step_id: string;
  step: number;
  op: Op;
  code: string;
  severity: 'critical' | 'moderate';
  title: string;
  detail: string;
  fix: string;
}

export interface Audit {
  passed: boolean;
  findings: Finding[];
  checks: { label: string; passed: boolean }[];
  scope: string;
  has_balancing: boolean;
}

export interface Recipe {
  recipe_version: 1;
  target: string | null;
  positive_class: string | null;
  split: { test_size: number; seed: number };
  steps: Step[];
}

export interface Problem {
  step_id: string | null;
  message: string;
  code?: string;
}

export interface Report {
  ok: boolean;
  errors: Problem[];
  /** Steps that run before the split, from the server's leakage audit. */
  leakage?: Finding[];
  warnings: Problem[];
  trainable: boolean;
  blockers: Problem[];
  missing_in_features?: string[];
  mode: 'train_fit' | 'all_rows' | null;
  target: { name: string; positive_class: string; negative_class: string } | null;
  output: {
    train_rows: number;
    test_rows: number;
    rows_removed: number;
    columns: { name: string; kind: Kind; missing: number }[];
    train_rows_after_balancing: number | null;
    synthetic_rows: number;
  } | null;
}

export interface RecipeView {
  recipe: Recipe;
  revision: number;
  hash: string;
  report: Report;
  models_removed?: number;
  models?: string[];
}

export interface SessionState {
  expires_at: string;
  recoverable: boolean;
  dataset: {
    filename: string;
    row_count: number;
    column_count: number;
    schema: SchemaColumn[];
    target_column: string | null;
  };
}

export interface Classes {
  positive: number;
  negative: number;
}

export interface Profile {
  kind: Kind;
  missing: number;
  count?: number;
  mean?: number | null;
  std?: number | null;
  min?: number | null;
  max?: number | null;
  distinct?: number;
  top?: { value: string; count: number }[];
}

export interface SampleRow {
  row: number | null;
  partition: 'train' | 'test' | 'all';
  status: 'kept' | 'changed' | 'removed' | 'synthetic' | 'duplicate';
  before: Record<string, Cell> | null;
  after: Record<string, Cell> | null;
  changed: string[];
  label?: string;
}

export interface Inspection {
  step_id: string;
  op: Op;
  mode: 'train_fit' | 'all_rows';
  offset: number;
  limit: number;
  warnings: Problem[];
  partitions: {
    name: 'train' | 'test' | 'all';
    rows_before: number;
    rows_after: number;
    columns_before: number;
    columns_after: number;
    missing_before: number;
    missing_after: number;
    classes_before: Classes | null;
    classes_after: Classes | null;
  }[];
  columns_added: string[];
  columns_removed: string[];
  rows_removed: number;
  rows_added: number;
  synthetic_rows?: number;
  duplicated_rows?: number;
  changed_cells: Record<string, number>;
  profiles: { column: string; before: Profile | null; after: Profile | null }[];
  sample_columns_before: string[];
  sample_columns_after: string[];
  sample: SampleRow[];
  sample_total: number;
}

export interface ModelKind {
  key: string;
  name: string;
  score_type: 'probability' | 'decision';
  allows_missing: boolean;
  seeded: boolean;
  note: string;
}
export interface Catalog {
  models: ModelKind[];
  limits: { train_rows: number; svm_rows: number; features: number };
}

export type MetricName = 'accuracy' | 'precision' | 'recall' | 'f1' | 'roc_auc' | 'average_precision';

export interface Result {
  model_id: string;
  model_name: string;
  model_type: string;
  score_type: 'probability' | 'decision';
  metrics?: Record<MetricName, number>;
  confusion_matrix?: number[][];
  warnings?: string[];
  test_rows?: number;
  test_positive?: number;
  test_rows_unscored?: number;
  error?: string;
  training_time: number;
  trained_at: string;
  fitted_model_id?: string;
  not_kept?: string;
  available_for_prediction?: boolean;
}

export interface Evaluation {
  target: string;
  positive_class: string;
  negative_class: string;
  test_size: number;
  seed: number;
  rows_uploaded: number;
  rows_without_target: number;
  train_rows: number;
  train_positive: number;
  train_rows_used: number;
  train_positive_used: number;
  synthetic_rows: number;
  duplicated_rows: number;
  undersampled_rows: number;
  test_rows: number;
  test_positive: number;
  test_rows_unscored: number;
  features: number;
}

export interface Results {
  results: Result[];
  evaluation: Evaluation;
  recipe_hash: string;
  trained_at: string;
  stale: boolean;
}

export interface Job {
  job_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress: number;
  current_model: string | null;
  current_iteration: number;
  total_iterations: number;
  error: { code: string; message: string; suggested_action: string } | null;
}

export interface FittedModel {
  model_id: string;
  model_type: string;
  model_name: string;
  score_type: 'probability' | 'decision';
  target: string;
  positive_class: string;
  negative_class: string;
  metrics: Record<MetricName, number>;
  inputs: { name: string; kind: Kind }[];
  steps: { op: Op; method: string | null; columns: string[] }[];
  recipe_hash: string;
  created_at: string;
  expires_at: string;
  seconds_left: number;
}
export interface FittedModels {
  models: FittedModel[];
  limits: { rows: number; bytes: number; model_ttl_seconds: number };
}

export interface PredictionRow {
  row: number;
  status: 'scored' | 'not_scored';
  label: string | null;
  positive: boolean | null;
  score: number | null;
  reason: string | null;
  notes: string[];
  ids: (string | null)[];
}
export interface Prediction {
  model_id: string;
  model_name: string;
  score_type: 'probability' | 'decision';
  target: string;
  positive_class: string;
  negative_class: string;
  id_columns: string[];
  summary: {
    rows: number;
    scored: number;
    not_scored: number;
    predicted_positive: number;
    rows_with_notes: number;
    ignored_columns: string[];
  };
  rows: PredictionRow[];
  csv: string;
}

export interface Summary {
  row_count: number;
  column_count: number;
  numerical_summary: Record<
    string,
    Record<'mean' | 'median' | 'std' | 'min' | 'max' | 'q25' | 'q75' | 'skewness', number | null>
  >;
  categorical_summary: Record<string, { unique_count: number; top_values: { value: string; count: number }[] }>;
  histograms: Record<string, { counts: number[]; edges: number[] } | null>;
  missing_values: Record<string, { count: number }>;
  correlation_columns: string[];
  correlations: (number | null)[][];
}

export interface RowPage {
  total: number;
  offset: number;
  columns: string[];
  rows: { row: number; values: Record<string, Cell> }[];
}

export interface AssistantContext {
  provider: string;
  model: string;
  configured: boolean;
  facts: string;
}
