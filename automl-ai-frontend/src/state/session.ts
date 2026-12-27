// The open session. Only the id and token are kept in the browser; everything shown comes from the server.
import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { ApiError, api, toApiError, type Creds } from '../api/client';
import type {
  Catalog,
  FittedModels,
  Job,
  Recipe,
  RecipeView,
  Report,
  Results,
  SchemaColumn,
} from '../api/types';

export interface Dataset {
  fileName: string;
  rows: number;
  schema: SchemaColumn[];
  expiresAt: string;
  recoverable: boolean;
}

export type Status = 'none' | 'loading' | 'ready' | 'expired' | 'reupload' | 'unreachable';

interface State {
  creds: Creds | null;
  jobId: string | null;

  status: Status;
  error: string;
  notice: string;
  data: Dataset | null;
  recipe: Recipe | null;
  /** The pipeline being edited. It survives moving between screens until it is saved or discarded. */
  draft: Recipe | null;
  revision: number;
  hash: string;
  report: Report | null;
  /** Recipes saved earlier in this visit, newest last, for undo. */
  history: Recipe[];
  results: Results | null;
  models: FittedModels | null;
  catalog: Catalog | null;
  job: Job | null;

  setDraft: (draft: Recipe) => void;
  upload: (file: File, onProgress: (percent: number) => void, signal?: AbortSignal) => Promise<void>;
  open: () => Promise<void>;
  save: (recipe: Recipe, options?: { undo?: boolean }) => Promise<RecipeView>;
  applyView: (view: RecipeView) => void;
  setTarget: (column: string) => Promise<void>;
  train: (models: string[]) => Promise<void>;
  poll: () => Promise<void>;
  loadResults: () => Promise<void>;
  loadModels: () => Promise<void>;
  loadCatalog: () => Promise<void>;
  extend: () => Promise<void>;
  close: () => Promise<void>;
  say: (notice: string) => void;
  /** Turns a failed request into the matching state and returns a sentence for the screen. */
  fail: (error: unknown) => string;
}

const EMPTY = {
  jobId: null,
  data: null,
  recipe: null,
  draft: null,
  revision: 0,
  hash: '',
  report: null,
  history: [] as Recipe[],
  results: null,
  models: null,
  job: null,
  error: '',
};

const removedNote = (n: number | undefined) =>
  n ? `${n} trained ${n === 1 ? 'model was' : 'models were'} removed because the recipe changed. Train again.` : '';

export const useSession = create<State>()(
  persist(
    (set, get) => ({
      creds: null,
      status: 'none',
      notice: '',
      catalog: null,
      ...EMPTY,

      setDraft: (draft) => set({ draft }),

      async upload(file, onProgress, signal) {
        const res = await api.upload(file, onProgress, signal);
        const creds = { id: res.session_id, token: res.session_token };
        set({
          ...EMPTY,
          creds,
          status: 'loading',
          notice: '',
          data: {
            fileName: res.filename,
            rows: res.row_count,
            schema: res.schema,
            expiresAt: res.expires_at,
            recoverable: res.recoverable,
          },
        });
        get().applyView(await api.recipe(creds));
        set({ status: 'ready' });
      },

      async open() {
        const { creds, status } = get();
        if (!creds || status === 'loading' || status === 'ready') return;
        set({ status: 'loading', error: '' });
        try {
          const state = await api.state(creds);
          const view = await api.recipe(creds);
          set({
            data: {
              fileName: state.dataset.filename,
              rows: state.dataset.row_count,
              schema: state.dataset.schema,
              expiresAt: state.expires_at,
              recoverable: state.recoverable,
            },
          });
          get().applyView(view);
          set({ status: 'ready' });
          await Promise.all([get().loadResults(), get().loadModels()]);
          if (get().jobId) await get().poll();
        } catch (e) {
          get().fail(e);
        }
      },

      applyView(view) {
        set({
          recipe: view.recipe,
          draft: view.recipe,
          revision: view.revision,
          hash: view.hash,
          report: view.report,
          notice: removedNote(view.models_removed) || get().notice,
        });
        if (view.models_removed) {
          set((s) => ({
            models: s.models && { ...s.models, models: [] },
            results: s.results && { ...s.results, stale: s.results.recipe_hash !== view.hash },
          }));
        } else if (get().results) {
          set((s) => ({ results: s.results && { ...s.results, stale: s.results.recipe_hash !== view.hash } }));
        }
      },

      async save(recipe, options) {
        const { creds, recipe: previous, revision } = get();
        if (!creds) throw new ApiError('expired', 'No session is open.');
        try {
          const view = await api.saveRecipe(creds, recipe, revision);
          if (previous && !options?.undo) set((s) => ({ history: [...s.history, previous].slice(-20) }));
          if (options?.undo) set((s) => ({ history: s.history.slice(0, -1) }));
          set({ notice: '' });
          get().applyView(view);
          return view;
        } catch (e) {
          if (toApiError(e).code === 'STALE_REVISION') get().applyView(await api.recipe(creds));
          throw e;
        }
      },

      async setTarget(column) {
        const creds = get().creds!;
        const res = await api.setTarget(creds, column);
        set({ notice: removedNote(res.models_removed), history: [] });
        get().applyView(await api.recipe(creds));
        if (res.models_removed) set((s) => ({ models: s.models && { ...s.models, models: [] } }));
      },

      async train(models) {
        const creds = get().creds!;
        const { job_id } = await api.train(creds, models);
        set({
          jobId: job_id,
          notice: '',
          job: {
            job_id,
            status: 'pending',
            progress: 0,
            current_model: null,
            current_iteration: 0,
            total_iterations: models.length,
            error: null,
          },
        });
      },

      async poll() {
        const { creds, jobId } = get();
        if (!creds || !jobId) return;
        try {
          const job = await api.job(creds, jobId);
          set({ job });
          if (job.status === 'completed' || job.status === 'failed') {
            set({ jobId: null });
            await Promise.all([get().loadResults(), get().loadModels()]);
          }
        } catch (e) {
          const error = toApiError(e);
          if (error.code === 'JOB_NOT_FOUND') {
            // The server restarted while training.
            set({
              jobId: null,
              job: null,
              notice: 'The server restarted and the training run was lost. Start it again.',
            });
          } else if (error.kind !== 'offline' && error.kind !== 'busy') get().fail(error);
        }
      },

      async loadResults() {
        const creds = get().creds;
        if (!creds) return;
        try {
          set({ results: await api.results(creds) });
        } catch (e) {
          if (toApiError(e).code === 'NO_RESULTS') set({ results: null });
          else get().fail(e);
        }
      },

      async loadModels() {
        const creds = get().creds;
        if (!creds) return;
        try {
          set({ models: await api.models(creds) });
        } catch (e) {
          get().fail(e);
        }
      },

      async loadCatalog() {
        if (get().catalog) return;
        try {
          set({ catalog: await api.catalog() });
        } catch (e) {
          set({ error: toApiError(e).message });
        }
      },

      async extend() {
        const res = await api.extend(get().creds!);
        set((s) => ({ data: s.data && { ...s.data, expiresAt: res.expires_at } }));
      },

      async close() {
        const creds = get().creds;
        set({ creds: null, status: 'none', notice: '', ...EMPTY });
        if (creds) await api.clear(creds).catch(() => undefined);
      },

      say: (notice) => set({ notice }),

      fail(e) {
        const error = toApiError(e);
        if (error.kind === 'expired') set({ status: 'expired', creds: null, jobId: null });
        else if (error.kind === 'reupload') set({ status: 'reupload', error: error.message });
        else if (get().status === 'loading') set({ status: 'unreachable', error: error.message });
        return error.message;
      },
    }),
    {
      name: 'automl-session',
      partialize: (s) => ({ creds: s.creds, jobId: s.jobId }),
    },
  ),
);

// Earlier versions kept tables, settings and a copy of the uploaded file in the browser. Remove them.
try {
  localStorage.removeItem('automl-workspace');
  indexedDB.deleteDatabase('automatedml');
} catch {
  /* storage blocked */
}
