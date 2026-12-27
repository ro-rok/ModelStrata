// What each screen knows and does, without how it looks. The screens and the design previews share these hooks,
// so there is one implementation of every request, check and message.
import { useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { api, saveBlob, toApiError } from '../api/client';
import type { FittedModel, MetricName, Op, Prediction, Recipe, Result, Step } from '../api/types';
import { bytes, plural } from '../data/format';
import { METRICS } from '../data/metrics';
import { balanceAt, candidates, columnsFromSchema, insert, move, newStepId, opInfo, sameRecipe } from '../data/recipe';
import { problemWith } from '../data/upload';
import { useAssistant } from '../state/assistant';
import { useKeepAwake } from '../state/server';
import { useSession } from '../state/session';
import { announce } from '../ui/announce';
import { useCreds, useLoad } from './hooks';
import { PAGES, type PagePath } from './pages';

const POLL_EVERY = 1200;

/** Keeps the session open and the training progress current, whatever screen is showing. */
export function useShell() {
  const path = useLocation().pathname.replace(/^\/|\/$/g, '');
  const page = PAGES.find((p) => p.path === path || (p.path === 'case-studies' && path.startsWith(`${p.path}/`)));
  const ready = useSession((s) => s.status === 'ready');
  const creds = useSession((s) => s.creds);
  const jobId = useSession((s) => s.jobId);
  useKeepAwake();
  useEffect(() => void useSession.getState().open(), [creds]);
  useEffect(() => {
    if (!jobId || !ready) return;
    let timer = 0;
    let live = true;
    const tick = async () => {
      await useSession.getState().poll();
      if (live) timer = window.setTimeout(tick, POLL_EVERY);
    };
    timer = window.setTimeout(tick, POLL_EVERY);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [jobId, ready]);
  useEffect(() => {
    scrollTo(0, 0);
    document.title = `${page?.label ?? 'Not found'} · ModelStrata`;
  }, [path, page]);
  return { path, page, ready };
}

/** The short state shown beside each screen's name. */
export function useNotes(): Partial<Record<PagePath, string>> {
  const s = useSession();
  if (s.status !== 'ready') return {};
  const unsaved = s.draft && JSON.stringify(s.draft) !== JSON.stringify(s.recipe);
  const steps = s.recipe?.steps.length ?? 0;
  return {
    pipeline: unsaved ? 'unsaved' : steps ? `${steps} ${steps === 1 ? 'step' : 'steps'}` : '',
    training: s.jobId ? 'running' : '',
    evaluation: s.results ? (s.results.stale ? 'out of date' : `${s.results.results.length} models`) : '',
    predict: s.models?.models.length ? `${s.models.models.length} ready` : '',
  };
}

export function useUpload() {
  const upload = useSession((s) => s.upload);
  const go = useNavigate();
  const [percent, setPercent] = useState<number | null>(null);
  const [error, setError] = useState('');
  const [over, setOver] = useState(false);
  const control = useRef<AbortController | null>(null);
  const busy = percent !== null;

  const take = async (file: File) => {
    const problem = problemWith(file);
    setError(problem);
    if (problem) return;
    control.current = new AbortController();
    setPercent(0);
    try {
      await upload(file, setPercent, control.current.signal);
      useAssistant.getState().clear();
      go('/dataset');
    } catch (e) {
      if (!control.current.signal.aborted) setError(toApiError(e).message);
    } finally {
      setPercent(null);
    }
  };
  const sample = async (name: string) => {
    setError('');
    try {
      const res = await fetch(`${import.meta.env.BASE_URL}sample/${name}`);
      if (!res.ok) throw new Error();
      await take(new File([await res.blob()], name, { type: 'text/csv' }));
    } catch {
      setError('That sample could not be loaded.');
    }
  };
  /** For the label that receives a dropped file. */
  const drop = {
    onDragOver: (e: React.DragEvent) => (e.preventDefault(), setOver(true)),
    onDragLeave: () => setOver(false),
    onDrop: (e: React.DragEvent) => {
      e.preventDefault();
      setOver(false);
      const file = e.dataTransfer.files[0];
      if (file && !busy) void take(file);
    },
  };
  return { percent, busy, error, over, take, sample, drop, cancel: () => control.current?.abort() };
}

/** Extending and deleting the open dataset. */
export function useDatasetLife() {
  const s = useSession();
  const go = useNavigate();
  return {
    extend: () => void s.extend().catch((e) => s.say(s.fail(e))),
    remove: () => {
      useAssistant.getState().clear();
      void s.close().then(() => go('/workspace'));
    },
  };
}

export function useTarget() {
  const target = useSession((s) => s.report?.target?.name ?? s.recipe?.target ?? '');
  const info = useSession((s) => s.report?.target);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const choose = async (column: string) => {
    setError('');
    setBusy(true);
    try {
      await useSession.getState().setTarget(column);
    } catch (e) {
      setError(useSession.getState().fail(e));
    } finally {
      setBusy(false);
    }
  };
  return { target, info, error, busy, choose };
}

export function useRows(limit: number) {
  const creds = useCreds();
  const [offset, setOffset] = useState(0);
  const page = useLoad(() => api.rows(creds, offset, limit), `${creds.id}:${offset}`);
  return { ...page, offset, setOffset, limit };
}

export function useColumns() {
  const creds = useCreds();
  const data = useSession((s) => s.data)!;
  const summary = useLoad(() => api.summary(creds), creds.id);
  const [picked, setPicked] = useState(data.schema[0]?.column);
  const column = data.schema.find((c) => c.column === picked) ?? data.schema[0];
  return { schema: data.schema, summary, column, pick: setPicked };
}

export function usePipeline() {
  const creds = useCreds();
  const draft = useSession((s) => s.draft)!;
  const saved = useSession((s) => s.recipe)!;
  const savedReport = useSession((s) => s.report);
  const revision = useSession((s) => s.revision);
  const history = useSession((s) => s.history);
  const hasModels = useSession((s) => !!s.models?.models.length);
  const setDraft = useSession((s) => s.setDraft);
  const [picked, setPicked] = useState<string | null>(null);
  const [editing, setEditing] = useState<Step | 'new' | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const unsaved = !sameRecipe(draft, saved);
  const live = useLoad(
    (signal) => (unsaved ? api.validateRecipe(creds, draft, signal) : Promise.resolve(savedReport!)),
    `${revision}:${JSON.stringify(draft)}`,
    unsaved ? 250 : 0,
  );
  const report = unsaved ? live.data : savedReport;
  const checking = unsaved && live.loading;
  const found = draft.steps.findIndex((s) => s.id === picked);
  const change = (next: Recipe) => {
    setError('');
    setDraft(next);
  };
  const withSteps = (steps: Step[]) => change({ ...draft, steps });
  const save = async (recipe: Recipe, undo = false) => {
    setBusy(true);
    setError('');
    try {
      await useSession.getState().save(recipe, { undo });
      announce(undo ? 'Previous pipeline restored' : 'Pipeline saved');
    } catch (e) {
      setError(useSession.getState().fail(e));
    } finally {
      setBusy(false);
    }
  };

  return {
    draft,
    revision,
    report,
    checking,
    unsaved,
    hasModels,
    error,
    busy,
    change,
    editing,
    setEditing,
    /** The step being looked at: the one picked, or else the last. */
    index: found >= 0 ? found : draft.steps.length - 1,
    pick: setPicked,
    apply: (step: Step, at?: number) => {
      withSteps(editing === 'new' ? insert(draft.steps, step, at) : draft.steps.map((x) => (x.id === step.id ? step : x)));
      setPicked(step.id);
      setEditing(null);
    },
    remove: (step: Step) => {
      withSteps(draft.steps.filter((x) => x.id !== step.id));
      if (editing !== 'new' && editing?.id === step.id) setEditing(null);
    },
    shift: (i: number, by: -1 | 1) => withSteps(move(draft.steps, i, by)),
    canShift: (i: number, by: -1 | 1) => {
      const [step, other] = [draft.steps[i], draft.steps[i + by]];
      // Moving past the split is a different act from reordering: it is what the correction does.
      if (!other || !step.before_split !== !other.before_split) return false;
      if (step.before_split) return true;
      return (by < 0 ? step : other).op !== 'resample';
    },
    save: () => save(draft),
    discard: () => change(saved),
    undo: () => save(history[history.length - 1], true),
    canUndo: !!history.length && !unsaved && !busy,
    canSave: !checking && !!report?.ok,
    errorsOf: (step: Step) => (report?.errors ?? []).filter((p) => p.step_id === step.id),
    warningsOf: (step: Step) => (report?.warnings ?? []).filter((p) => p.step_id === step.id),
    /** Problems that belong to no step in the list. */
    general: (report?.errors ?? []).filter((e) => !e.step_id || !draft.steps.some((s) => s.id === e.step_id)),
  };
}
export type Pipeline = ReturnType<typeof usePipeline>;

/** Where a step of this kind would sit, so the columns offered are the ones that exist at that point. */
function positionFor(steps: Step[], op: Op, editing: Step | null, at?: number) {
  if (editing) return steps.findIndex((s) => s.id === editing.id);
  const balance = balanceAt(steps);
  const last = op === 'resample' || balance < 0 ? steps.length : balance;
  return op === 'resample' ? last : Math.min(at ?? last, last);
}

export function useStepForm(p: { draft: Recipe; editing: Step | null; at?: number; onApply: (step: Step) => void }) {
  const { draft, editing, at, onApply } = p;
  const creds = useCreds();
  const schema = useSession((s) => s.data!.schema);
  const [op, setOp] = useState<Op>(editing?.op ?? 'impute');
  const info = opInfo(op);
  const [method, setMethod] = useState(editing?.method ?? info.methods[0]?.key ?? '');
  const [value, setValue] = useState(editing?.value === null || editing?.value === undefined ? '' : String(editing.value));
  const [dropFirst, setDropFirst] = useState(editing?.drop_first ?? false);
  const [columns, setColumns] = useState<string[]>(editing?.columns ?? []);

  const before = { ...draft, steps: draft.steps.slice(0, positionFor(draft.steps, op, editing, at)) };
  const prefix = useLoad((signal) => api.validateRecipe(creds, before, signal), JSON.stringify(before));
  const available = prefix.data?.output?.columns ?? columnsFromSchema(schema);
  const offered = candidates(info, available, draft.target);
  const offeredNames = new Set(offered.map((c) => c.name));
  const chosen = columns.filter((c) => offeredNames.has(c));
  const needsColumns = info.columns !== 'none';
  const ready = (!needsColumns || chosen.length > 0) && (method !== 'constant' || value.trim() !== '');

  return {
    op,
    info,
    method,
    setMethod,
    value,
    setValue,
    dropFirst,
    setDropFirst,
    offered,
    chosen,
    needsColumns,
    ready,
    prefix,
    isOn: (name: string) => columns.includes(name),
    toggle: (name: string, on: boolean) => setColumns(on ? [...columns, name] : columns.filter((x) => x !== name)),
    toggleAll: () => setColumns(chosen.length === offered.length ? [] : offered.map((c) => c.name)),
    changeOp: (next: Op) => {
      setOp(next);
      setMethod(opInfo(next).methods[0]?.key ?? '');
      setColumns([]);
    },
    apply: () => {
      const step: Step = { id: editing?.id ?? newStepId(draft.steps), op };
      // Editing a step does not move it across the split.
      if (editing?.before_split) step.before_split = true;
      if (needsColumns) step.columns = chosen;
      if (info.methods.length) step.method = method;
      if (method === 'constant') {
        const numeric = chosen.every((c) => available.find((a) => a.name === c)?.kind === 'numeric');
        step.value = numeric && !Number.isNaN(Number(value)) ? Number(value) : value;
      }
      if (op === 'encode' && method === 'onehot') step.drop_first = dropFirst;
      onApply(step);
    },
  };
}

/** What one step does to the rows, from the server. */
export function useInspection(draft: Recipe, index: number, revision: number, limit = 12) {
  const creds = useCreds();
  const step = draft.steps[index];
  const [onlyChanged, setOnlyChanged] = useState(true);
  const [offset, setOffset] = useState(0);
  // Only the steps up to this one decide what it does, so later edits do not reload it.
  const upTo = { ...draft, steps: draft.steps.slice(0, index + 1) };
  const view = useLoad(
    (signal) => api.inspect(creds, { recipe: upTo, step_index: index, offset, limit, changed_only: onlyChanged }, signal),
    `${JSON.stringify(upTo)}:${revision}:${offset}:${onlyChanged}`,
  );
  return {
    step,
    error: view.error,
    loading: view.loading,
    data: view.data && view.data.step_id === step.id && !view.error ? view.data : null,
    offset,
    setOffset,
    limit,
    onlyChanged,
    setOnlyChanged: (on: boolean) => {
      setOnlyChanged(on);
      setOffset(0);
    },
  };
}

export function useTraining() {
  const catalog = useSession((s) => s.catalog);
  const catalogError = useSession((s) => s.error);
  const report = useSession((s) => s.report);
  const job = useSession((s) => s.job);
  const running = useSession((s) => !!s.jobId);
  const unsaved = useSession((s) => !!s.draft && !!s.recipe && !sameRecipe(s.draft, s.recipe));
  const [off, setOff] = useState<string[]>([]);
  const [error, setError] = useState('');
  const [starting, setStarting] = useState(false);
  useEffect(() => void useSession.getState().loadCatalog(), []);
  const chosen = (catalog?.models ?? []).filter((m) => !off.includes(m.key)).map((m) => m.key);
  return {
    catalog,
    catalogError,
    report,
    job,
    running,
    unsaved,
    error,
    chosen,
    busy: starting || running,
    canTrain: !!chosen.length && !!report?.trainable,
    label: running ? 'Training…' : `Train ${chosen.length} ${chosen.length === 1 ? 'model' : 'models'}`,
    isOn: (key: string) => !off.includes(key),
    toggle: (key: string, on: boolean) => setOff(on ? off.filter((k) => k !== key) : [...off, key]),
    allOn: !off.length,
    toggleAll: () => setOff(off.length ? [] : (catalog?.models ?? []).map((m) => m.key)),
    train: async () => {
      setError('');
      setStarting(true);
      try {
        await useSession.getState().train(chosen);
      } catch (e) {
        setError(useSession.getState().fail(e));
      } finally {
        setStarting(false);
      }
    },
  };
}

export type Scored = Result & Required<Pick<Result, 'metrics'>>;

export function useLeaderboard() {
  const results = useSession((s) => s.results);
  const [sort, setSort] = useState<MetricName>('roc_auc');
  const [picked, setPicked] = useState<string | null>(null);
  const scored = (results?.results ?? []).filter((r): r is Scored => !!r.metrics);
  const ordered = [...scored].sort((a, b) => b.metrics[sort] - a.metrics[sort]);
  return {
    results,
    sort,
    setSort,
    pick: setPicked,
    ordered,
    failed: (results?.results ?? []).filter((r) => r.error),
    best: Object.fromEntries(METRICS.map((m) => [m.key, Math.max(...scored.map((r) => r.metrics[m.key]))])) as Record<MetricName, number>,
    current: ordered.find((r) => r.model_id === picked) ?? ordered[0],
    reload: () => void useSession.getState().loadResults(),
  };
}

export const share = (a: number, b: number) => (b ? `${((100 * a) / b).toFixed(1)}%` : '–');
export const fitTime = (ms: number) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

export function useStudio() {
  const creds = useCreds();
  const models = useSession((s) => s.models);
  const [picked, setPicked] = useState<string | null>(null);
  useEffect(() => void useSession.getState().loadModels(), [creds.id]);
  return {
    models,
    model: models && (models.models.find((m) => m.model_id === picked) ?? models.models[0]),
    minutes: models ? Math.round(models.limits.model_ttl_seconds / 60) : 0,
    pick: setPicked,
    remove: async (id: string) => {
      try {
        await api.deleteModel(creds, id);
      } catch (e) {
        useSession.getState().say(useSession.getState().fail(e));
      }
      await useSession.getState().loadModels();
    },
  };
}

export function useCountdown(model: FittedModel) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const left = Math.max(0, Math.round((Date.parse(model.expires_at) - now) / 1000));
  useEffect(() => {
    if (left === 0) void useSession.getState().loadModels();
  }, [left]);
  return { left, text: left ? `in ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}` : 'expired' };
}

export function useScoring(model: FittedModel) {
  const creds = useCreds();
  const limits = useSession((s) => s.models!.limits);
  const [file, setFile] = useState<{ blob: Blob; name: string } | null>(null);
  const [idColumn, setIdColumn] = useState('');
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const fail = (e: unknown) => {
    const x = toApiError(e);
    if (x.kind === 'gone') void useSession.getState().loadModels();
    setError(useSession.getState().fail(x));
  };
  const run = async (input: { blob: Blob; name: string }, id: string) => {
    setBusy(true);
    setError('');
    setResult(null);
    try {
      setResult(await api.predict(creds, model.model_id, input.blob, input.name, id.trim() || undefined));
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };
  const holdout = async (then: (blob: Blob) => void) => {
    setError('');
    try {
      then(await api.holdout(creds, model.model_id));
    } catch (e) {
      fail(e);
    }
  };
  return {
    limits,
    file,
    idColumn,
    setIdColumn,
    result,
    error,
    busy,
    choose: (picked: File | undefined) => {
      setResult(null);
      setError(picked && picked.size > limits.bytes ? `That file is larger than ${bytes(limits.bytes)}.` : '');
      setFile(picked && picked.size <= limits.bytes ? { blob: picked, name: picked.name } : null);
    },
    predict: () => file && void run(file, idColumn),
    // The held-out rows bypass the form, so its file and identifier stay as the user left them.
    scoreHoldout: () => void holdout((blob) => void run({ blob, name: 'holdout.csv' }, 'source_row_id')),
    downloadHoldout: () => void holdout((blob) => saveBlob(blob, 'holdout.csv')),
  };
}

/** Which predicted rows are listed, and the page of them on screen. */
export function usePredictionRows(result: Prediction, limit = 25) {
  const [only, setOnly] = useState<'all' | 'not_scored' | 'notes'>('all');
  const [offset, setOffset] = useState(0);
  const rows = result.rows.filter((r) =>
    only === 'all' ? true : only === 'not_scored' ? r.status === 'not_scored' : r.notes.length > 0,
  );
  return {
    only,
    offset,
    limit,
    setOffset,
    total: rows.length,
    rows: rows.slice(offset, offset + limit),
    show: (next: string) => {
      setOnly(next as typeof only);
      setOffset(0);
    },
    download: () => saveBlob(new Blob([result.csv], { type: 'text/csv' }), 'predictions.csv'),
  };
}

const MAX_RECIPE_BYTES = 200_000;
export const REPORT_PARTS = [
  ['datasetSummary', 'Dataset summary'],
  ['edaCharts', 'Charts'],
  ['recipe', 'Pipeline steps'],
  ['modelEvaluation', 'Model results'],
] as const;

export function useRecipes() {
  const creds = useCreds();
  const recipe = useSession((s) => s.recipe)!;
  const results = useSession((s) => s.results);
  const [off, setOff] = useState<string[]>([]);
  const [parts, setParts] = useState<Record<string, boolean>>(Object.fromEntries(REPORT_PARTS.map(([k]) => [k, true])));
  const [busy, setBusy] = useState('');
  const [error, setError] = useState<{ at: string; text: string } | null>(null);
  const [imported, setImported] = useState('');
  const models = (results?.results ?? []).filter((r) => !r.error);

  const run = async (at: string, work: () => Promise<void>) => {
    setBusy(at);
    setError(null);
    try {
      await work();
    } catch (e) {
      setError({ at, text: useSession.getState().fail(toApiError(e)) });
    } finally {
      setBusy('');
    }
  };
  return {
    recipe,
    models,
    busy,
    imported,
    problem: (at: string) => (error?.at === at ? error.text : ''),
    named: (id: string) => !off.includes(id),
    toggle: (id: string, on: boolean) => setOff(on ? off.filter((k) => k !== id) : [...off, id]),
    parts,
    setPart: (key: string, on: boolean) => setParts({ ...parts, [key]: on }),
    anyPart: Object.values(parts).some(Boolean),
    exportRecipe: () =>
      void run('export', async () =>
        saveBlob(await api.exportRecipe(creds, models.map((m) => m.model_id).filter((k) => !off.includes(k))), 'recipe.json'),
      ),
    prepared: () => void run('data', async () => saveBlob(await api.preparedData(creds), 'prepared.csv')),
    report: () => void run('pdf', async () => saveBlob(await api.report(creds, parts), 'modelstrata-report.pdf')),
    importFile: (file: File) =>
      void run('import', async () => {
        setImported('');
        if (file.size > MAX_RECIPE_BYTES) {
          setError({ at: 'import', text: 'That file is too large to be a recipe.' });
          return;
        }
        let document: unknown;
        try {
          document = JSON.parse(await file.text());
        } catch {
          setError({ at: 'import', text: 'That file is not valid JSON.' });
          return;
        }
        const view = await api.importRecipe(creds, document);
        useSession.getState().applyView(view);
        useSession.setState({ history: [...useSession.getState().history, recipe] });
        setImported(
          `${plural(view.recipe.steps.length, 'step')} imported and saved.${
            view.models?.length ? ` The file suggests these models: ${view.models.join(', ')}.` : ''
          }`,
        );
      }),
  };
}

/** What would be sent to the assistant with a question. */
export function useFacts() {
  const creds = useCreds();
  const schema = useSession((s) => s.data?.schema);
  const hash = useSession((s) => s.hash);
  const [column, setColumn] = useState('');
  const context = useLoad(() => api.assistantContext(creds, 'assistant', column || undefined), `${creds.id}:${column}:${hash}`);
  return { schema, column, setColumn, context };
}

export const SUGGESTIONS = [
  'What should I check before training?',
  'Which columns need attention, and why?',
  'How should I read these scores?',
  'What does my pipeline do to the data?',
];

export function useChat(page: string, column?: string) {
  const creds = useCreds();
  const { sessionId, messages, busy, ask, stop, clear } = useAssistant();
  const [text, setText] = useState('');
  const end = useRef<HTMLDivElement>(null);
  const shown = sessionId === creds.id ? messages : [];
  useEffect(() => {
    // Braces matter: newer browsers return a promise here, which React would take for a cleanup function.
    end.current?.scrollIntoView?.({ block: 'nearest' });
  }, [shown.length, busy]);
  return {
    messages: shown,
    busy,
    stop,
    clear,
    text,
    setText,
    end,
    send: (question: string) => {
      void ask(creds, question, { currentStep: page, column });
      setText('');
    },
  };
}
