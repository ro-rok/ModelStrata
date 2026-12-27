export const PAGES = [
  { path: 'workspace', label: 'Workspace', needsData: false },
  { path: 'dataset', label: 'Dataset', needsData: true },
  { path: 'pipeline', label: 'Pipeline', needsData: true },
  { path: 'training', label: 'Training', needsData: true },
  { path: 'evaluation', label: 'Evaluation', needsData: true },
  { path: 'predict', label: 'Prediction Studio', needsData: true },
  { path: 'recipes', label: 'Recipes', needsData: true },
  { path: 'assistant', label: 'Assistant', needsData: true },
  { path: 'case-studies', label: 'Case Studies', needsData: false },
] as const;
export type PagePath = (typeof PAGES)[number]['path'];

/** Addresses the earlier app used. */
export const MOVED = {
  upload: 'workspace',
  eda: 'dataset',
  clean: 'pipeline',
  transform: 'pipeline',
  train: 'training',
  results: 'evaluation',
  export: 'recipes',
};
