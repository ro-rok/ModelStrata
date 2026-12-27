// The shape of a recorded benchmark (app/case_studies/*/benchmark.v1.json) and of one live run.
import type { Audit, Recipe, Step } from '../api/types';

export type Order = 'contaminated' | 'untouched' | 'corrected';
export type Measure = 'accuracy' | 'precision' | 'recall' | 'f1' | 'roc_auc' | 'average_precision';
export type Metrics = Record<Measure, number>;

export interface Outcome {
  metrics: Metrics;
  confusion_matrix: number[][];
}
export interface Spread {
  mean: Metrics;
  std: Metrics;
  reference: Outcome;
}
export interface Counts {
  positive: number;
  negative: number;
}
export interface TestCounts extends Counts {
  synthetic: number;
  synthetic_positive: number;
}

export interface RecipeFile {
  format: string;
  recipe_version: 1;
  target: string;
  positive_class: string;
  split: { test_size: number; seed: number };
  steps: Step[];
  required_columns: { name: string; kind: string }[];
  models: string[];
}

export interface Benchmark {
  benchmark_version: string;
  recorded_on: string;
  command: string;
  environment: Record<string, string>;
  data: {
    file: string;
    sha256: string;
    rows: number;
    columns: number;
    positive: number;
    negative: number;
    missing_bmi: number;
    name: string;
    author: string;
    url: string;
    licence: string;
    terms: string;
    origin: string;
  };
  config: { seeds: number[]; reference_seed: number; test_size: number; positive_prevalence: number };
  pipelines: Record<'incorrect' | 'corrected', { recipe: RecipeFile; audit: Audit }>;
  composition: {
    contaminated: { rows_before_balancing: number; rows_after_balancing: number; train: Counts; test: TestCounts };
    corrected: { train: Counts; train_balanced: Counts; test: TestCounts };
  };
  results: Record<string, { name: string } & Record<Order, Spread>>;
  notebook: {
    repository: string;
    commit: string;
    printed: Record<string, Partial<Metrics>>;
    rerun: Record<string, Outcome>;
  };
}

export interface LiveRun extends Record<Order, Outcome> {
  source: 'live';
  model: string;
  model_name: string;
  seed: number;
  test: { contaminated: TestCounts; corrected: TestCounts };
  seconds: number;
}

/** The pipeline inside a recipe file, as the workbench holds it. */
export const recipeOf = (file: RecipeFile): Recipe => ({
  recipe_version: 1,
  target: file.target,
  positive_class: file.positive_class,
  split: file.split,
  steps: file.steps,
});
