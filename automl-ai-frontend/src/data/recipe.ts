// What the steps are, in words, and the small edits the pipeline screen makes to a recipe.
import type { Op, Recipe, SchemaColumn, Step } from '../api/types';

export interface OpInfo {
  op: Op;
  label: string;
  about: string;
  methods: { key: string; label: string }[];
  /** Which columns make sense to offer. The server has the final say. */
  columns: 'any' | 'numeric' | 'text' | 'gaps' | 'none';
}

export const OPS: OpInfo[] = [
  { op: 'drop_columns', label: 'Drop columns', about: 'Leave identifiers and unwanted columns out.', methods: [], columns: 'any' },
  { op: 'drop_missing_rows', label: 'Drop rows with gaps', about: 'Remove rows that miss a value in these columns.', methods: [], columns: 'gaps' },
  {
    op: 'impute',
    label: 'Fill missing values',
    about: 'The fill value is learned from the training rows.',
    methods: [
      { key: 'median', label: 'Median' },
      { key: 'mean', label: 'Mean' },
      { key: 'mode', label: 'Most common value' },
      { key: 'constant', label: 'A value you choose' },
    ],
    columns: 'gaps',
  },
  {
    op: 'encode',
    label: 'Encode text',
    about: 'Turn categories into numbers. Categories are learned from the training rows.',
    methods: [
      { key: 'onehot', label: 'One-hot' },
      { key: 'label', label: 'Label' },
      { key: 'ordinal', label: 'Ordinal' },
      { key: 'binary', label: 'Binary (yes = 1)' },
    ],
    columns: 'text',
  },
  {
    op: 'skew',
    label: 'Correct skew',
    about: 'Pull in long tails.',
    methods: [
      { key: 'log', label: 'Log (log1p)' },
      { key: 'sqrt', label: 'Square root' },
      { key: 'boxcox', label: 'Box-Cox' },
      { key: 'yeojohnson', label: 'Yeo-Johnson' },
    ],
    columns: 'numeric',
  },
  {
    op: 'scale',
    label: 'Scale',
    about: 'Put numbers on a common scale, using training-row statistics.',
    methods: [
      { key: 'standard', label: 'Standard' },
      { key: 'minmax', label: 'Min-max' },
      { key: 'robust', label: 'Robust' },
      { key: 'maxabs', label: 'Max-abs' },
    ],
    columns: 'numeric',
  },
  {
    op: 'resample',
    label: 'Balance classes',
    about: 'Add or remove training rows. Test rows are never touched. Always the last step.',
    methods: [
      { key: 'smote', label: 'SMOTE' },
      { key: 'random_oversample', label: 'Random oversampling' },
      { key: 'random_undersample', label: 'Random undersampling' },
    ],
    columns: 'none',
  },
  {
    op: 'fill_direction',
    label: 'Copy neighbouring rows',
    about: 'For preparing a download only. It depends on row order, so models cannot be trained after it.',
    methods: [
      { key: 'forward', label: 'Copy the row above' },
      { key: 'backward', label: 'Copy the row below' },
    ],
    columns: 'gaps',
  },
];

export const opInfo = (op: Op) => OPS.find((o) => o.op === op)!;
export const methodLabel = (op: Op, method: string | null | undefined) =>
  opInfo(op).methods.find((m) => m.key === method)?.label ?? method ?? '';

export function describeStep(step: { op: Op; method?: string | null; value?: unknown; drop_first?: boolean }) {
  const label = opInfo(step.op).label;
  if (!step.method) return label;
  const extra = step.method === 'constant' ? `“${String(step.value)}”` : methodLabel(step.op, step.method);
  return `${label}: ${extra}${step.drop_first ? ', first level left out' : ''}`;
}

export function newStepId(steps: Step[]) {
  let n = steps.length + 1;
  while (steps.some((s) => s.id === `s${n}`)) n++;
  return `s${n}`;
}

/** How many steps run before the split. Zero in every pipeline that can be trained. */
export const early = (steps: Step[]) => steps.filter((s) => s.before_split).length;

/** Where the balancing step that must stay last sits, or -1. A leaking one before the split does not count. */
export const balanceAt = (steps: Step[]) => steps.findIndex((s) => s.op === 'resample' && !s.before_split);

/** The split moved ahead of every step, and balancing moved to the end. Nothing else changes. */
export function correctOrder(steps: Step[]): Step[] {
  const after = steps.map((s) => {
    const step = { ...s };
    delete step.before_split;
    return step;
  });
  return [...after.filter((s) => s.op !== 'resample'), ...after.filter((s) => s.op === 'resample')];
}

export function move(steps: Step[], index: number, by: -1 | 1): Step[] {
  const to = index + by;
  if (to < 0 || to >= steps.length) return steps;
  const out = [...steps];
  [out[index], out[to]] = [out[to], out[index]];
  return out;
}

/** A new step goes where asked, or last, but always before the balancing step, which has to stay last. */
export function insert(steps: Step[], step: Step, wanted?: number): Step[] {
  if (step.op === 'resample') return [...steps.filter((s) => s.op !== 'resample'), step];
  const balance = balanceAt(steps);
  const last = balance < 0 ? steps.length : balance;
  const at = Math.max(early(steps), Math.min(wanted ?? last, last));
  return [...steps.slice(0, at), step, ...steps.slice(at)];
}

export const sameRecipe = (a: Recipe, b: Recipe) => JSON.stringify(a) === JSON.stringify(b);

/** Columns to offer in the step editor, from the table as it leaves the step before. */
export function candidates(
  info: OpInfo,
  columns: { name: string; kind: string; missing: number }[],
  target: string | null,
) {
  return columns.filter(
    (c) =>
      c.name !== target &&
      (info.columns === 'any' ||
        (info.columns === 'numeric' && c.kind !== 'text') ||
        (info.columns === 'text' && c.kind !== 'numeric') ||
        (info.columns === 'gaps' && c.missing > 0)),
  );
}

export const columnsFromSchema = (schema: SchemaColumn[]) =>
  schema.map((s) => ({
    name: s.column,
    kind: s.inferred_type === 'numerical' ? 'numeric' : s.inferred_type === 'boolean' ? 'boolean' : 'text',
    missing: s.null_count,
  }));
