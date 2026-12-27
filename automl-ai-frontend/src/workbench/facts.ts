// Small readings of what the server has already returned. Nothing here estimates or invents a value.
import { api } from '../api/client';
import type { Evaluation, Inspection, Recipe, Report, Step } from '../api/types';
import { useCreds, useLoad } from '../app/hooks';
import { useSession } from '../state/session';

/** What a step takes from the training rows, following fit_step in the server's engine. Null means it learns nothing. */
export function learns(step: Pick<Step, 'op' | 'method'>): string | null {
  const { op, method } = step;
  if (op === 'impute' && method !== 'constant')
    return `the ${method === 'mode' ? 'most common value' : method} of each column`;
  if (op === 'encode' && method !== 'binary') return 'the list of categories';
  if (op === 'skew' && (method === 'boxcox' || method === 'yeojohnson')) return 'one power per column';
  if (op === 'scale') return 'the scale of each column';
  return null;
}

/** Columns a model learns from: the table's columns without the one being predicted. */
export const inputs = (report: Report | null | undefined) =>
  report?.output ? report.output.columns.filter((c) => c.name !== report.target?.name).length : null;

export type Reach = 'train-fit' | 'both' | 'train-only' | 'download-only' | 'leak' | 'early';
export function reachOf(step: Step): Reach {
  // Before the split, only a step that takes something from the rows lets test rows in.
  if (step.before_split) return step.op === 'resample' || step.op === 'fill_direction' || learns(step) ? 'leak' : 'early';
  if (step.op === 'resample') return 'train-only';
  if (step.op === 'fill_direction') return 'download-only';
  return learns(step) ? 'train-fit' : 'both';
}

const seen = new Map<string, Inspection>();
/** The size of the table after every step, asked of the server one step at a time and remembered. */
export function useStepEffects(draft: Recipe, revision: number, enabled: boolean): (Inspection | undefined)[] {
  const creds = useCreds();
  const keyOf = (i: number) => `${creds.id}:${revision}:${JSON.stringify({ ...draft, steps: draft.steps.slice(0, i + 1) })}`;
  useLoad(
    async (signal) => {
      if (!enabled) return null;
      for (let i = 0; i < draft.steps.length && !signal.aborted; i++) {
        if (seen.has(keyOf(i))) continue;
        const recipe = { ...draft, steps: draft.steps.slice(0, i + 1) };
        seen.set(keyOf(i), await api.inspect(creds, { recipe, step_index: i, offset: 0, limit: 1, changed_only: true }, signal));
      }
      return null;
    },
    `${revision}:${enabled}:${JSON.stringify(draft)}`,
    300,
  );
  return draft.steps.map((_, i) => seen.get(keyOf(i)));
}
export const partition = (x: Inspection | undefined, name: 'train' | 'test') =>
  x?.partitions.find((p) => p.name === name) ?? x?.partitions.find((p) => p.name === 'all');

/** The accuracy of always giving the more common answer on the test rows. */
export const baseline = (e: Evaluation) => (e.test_rows ? Math.max(e.test_positive, e.test_rows - e.test_positive) / e.test_rows : 0);

export type StageState = 'done' | 'now' | 'warn' | 'todo';
/** How far the work has come, for progress strips. */
export function useStages() {
  const s = useSession();
  const ready = s.status === 'ready';
  const unsaved = !!s.draft && JSON.stringify(s.draft) !== JSON.stringify(s.recipe);
  const fresh = !!s.results && !s.results.stale;
  const state = (done: boolean, warn = false): StageState => (!ready ? 'todo' : warn ? 'warn' : done ? 'done' : 'todo');
  return {
    ready,
    unsaved,
    dataset: state(ready),
    target: state(!!s.report?.target),
    pipeline: state(!!s.report?.trainable && !unsaved, unsaved || (ready && !!s.report && !s.report.trainable)),
    training: s.jobId ? ('now' as const) : state(fresh, !!s.results?.stale),
    evaluation: state(fresh, !!s.results?.stale),
    predict: state(!!s.models?.models.length),
  };
}
