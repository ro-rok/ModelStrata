import axios, { type AxiosRequestConfig } from 'axios';
import type {
  AssistantContext,
  Audit,
  Catalog,
  FittedModels,
  Inspection,
  Job,
  Prediction,
  Recipe,
  RecipeView,
  Report,
  Results,
  RowPage,
  SessionState,
  Summary,
  UploadResponse,
} from './types';
import type { LiveRun } from '../cases/types';

export const BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_API_URL || 'http://localhost:8000';

export const http = axios.create({ baseURL: BASE_URL, timeout: 60_000 });

export interface Creds {
  id: string;
  token: string;
}

export type ErrorKind = 'expired' | 'reupload' | 'gone' | 'offline' | 'busy' | 'rejected' | 'server';

/** Every failed request becomes one of these, with a sentence that can be shown as it is. */
export class ApiError extends Error {
  kind: ErrorKind;
  status?: number;
  code: string;
  stepId: string | null;
  constructor(kind: ErrorKind, message: string, status?: number, code = '', stepId: string | null = null) {
    super(message);
    this.kind = kind;
    this.status = status;
    this.code = code;
    this.stepId = stepId;
  }
}

interface Detail {
  code: string;
  message: string;
  stepId: string | null;
}

export async function detailOf(data: unknown): Promise<Detail> {
  const none = { code: '', message: '', stepId: null };
  try {
    const body = data instanceof Blob ? JSON.parse(await data.text()) : data;
    const detail = (body as { detail?: unknown })?.detail;
    if (typeof detail === 'string') return { ...none, message: detail };
    if (Array.isArray(detail))
      return {
        ...none,
        message: detail
          .map((d) => d?.msg)
          .filter(Boolean)
          .join('. '),
      };
    if (detail && typeof detail === 'object') {
      const d = detail as { error?: string; message?: string; step_id?: string | null };
      return { code: d.error ?? '', message: d.message ?? '', stepId: d.step_id ?? null };
    }
  } catch {
    /* not JSON: fall through to the general message */
  }
  return none;
}

export function describeFailure(status: number | undefined, detail: Detail): ApiError {
  const { code, message, stepId } = detail;
  const make = (kind: ErrorKind, text: string) => new ApiError(kind, text, status, code, stepId);
  if (status === undefined)
    return make('offline', 'The server did not answer. It may be waking up, or you may be offline.');
  if (code === 'SESSION_NOT_FOUND') return make('expired', 'The server no longer has this session.');
  if (code === 'RAW_DATA_UNAVAILABLE') return make('reupload', message);
  if (code.startsWith('MODEL_')) return make('gone', message);
  if (status === 429) return make('busy', message || 'Too many requests. Wait a minute, then try again.');
  if (status === 408 || status === 504) return make('busy', message || 'The server took too long and stopped.');
  if (status >= 500 && !code) return make('server', 'The server could not finish this request.');
  return make('rejected', message || 'The server did not accept this request.');
}

http.interceptors.response.use(undefined, async (error: unknown) => {
  if (axios.isCancel(error)) throw error;
  if (!axios.isAxiosError(error)) throw new ApiError('server', 'Something went wrong. Try again.');
  if (error.code === 'ECONNABORTED') throw new ApiError('busy', 'The server took too long to answer. Try again.');
  throw describeFailure(error.response?.status, await detailOf(error.response?.data));
});

export const toApiError = (e: unknown) =>
  e instanceof ApiError ? e : new ApiError('server', 'Something went wrong. Try again.');

/** The session id travels in the address; the secret that opens it travels in a header. */
export const forSession = (s: Creds, config: AxiosRequestConfig = {}): AxiosRequestConfig => ({
  ...config,
  params: { session_id: s.id, ...config.params },
  headers: { ...config.headers, 'X-Session-Token': s.token },
});

const data = <T>(p: Promise<{ data: T }>) => p.then((r) => r.data);
const get = <T>(path: string, s: Creds, config?: AxiosRequestConfig) => data<T>(http.get(path, forSession(s, config)));
const post = <T>(path: string, s: Creds, body?: unknown, config?: AxiosRequestConfig) =>
  data<T>(http.post(path, body, forSession(s, config)));

function fileBody(file: Blob, name?: string) {
  const body = new FormData();
  body.append('file', file, name ?? (file as File).name);
  return body;
}

export const api = {
  ping: (signal?: AbortSignal) => data(http.get('/ping', { timeout: 20_000, signal })),
  catalog: () => data<Catalog>(http.get('/train/models')),
  auditRecipe: (recipe: Recipe) => data<Audit>(http.post('/case-studies/audit', { recipe })),
  liveCase: (slug: string, seed: number) =>
    data<LiveRun>(http.post(`/case-studies/${slug}/live`, { seed }, { timeout: 90_000 })),
  upload: (file: File, onProgress: (percent: number) => void, signal?: AbortSignal) =>
    data<UploadResponse>(
      http.post('/upload/file', fileBody(file), {
        timeout: 300_000,
        signal,
        onUploadProgress: (e) => e.total && onProgress(Math.round((e.loaded / e.total) * 100)),
      }),
    ),

  state: (s: Creds) => get<SessionState>('/session/state', s),
  extend: (s: Creds) => post<{ expires_at: string }>('/session/extend', s, { days: 7 }),
  clear: (s: Creds) => post<{ success: boolean }>('/session/clear', s),
  setTarget: (s: Creds, target_column: string) =>
    data<{ models_removed: number }>(http.put('/session/target', { target_column }, forSession(s))),

  summary: (s: Creds) => get<Summary>('/eda/summary', s),
  rows: (s: Creds, offset: number, limit: number) => get<RowPage>('/data/rows', s, { params: { offset, limit } }),

  recipe: (s: Creds) => get<RecipeView>('/recipe', s),
  validateRecipe: (s: Creds, recipe: Recipe, signal?: AbortSignal) =>
    post<Report>('/recipe/validate', s, { recipe }, { signal }),
  saveRecipe: (s: Creds, recipe: Recipe, expected_revision: number) =>
    data<RecipeView>(http.put('/recipe', { recipe, expected_revision }, forSession(s))),
  inspect: (
    s: Creds,
    body: { recipe: Recipe; step_index: number; offset: number; limit: number; changed_only: boolean },
    signal?: AbortSignal,
  ) => post<Inspection>('/recipe/inspect', s, body, { signal }),
  exportRecipe: (s: Creds, models: string[]) =>
    get<Blob>('/recipe/export', s, { params: { models: models.join(',') }, responseType: 'blob' }),
  importRecipe: (s: Creds, document: unknown) => post<RecipeView>('/recipe/import', s, { document }),
  preparedData: (s: Creds) => get<Blob>('/recipe/data.csv', s, { responseType: 'blob', timeout: 120_000 }),
  report: (s: Creds, include_sections: Record<string, boolean>) =>
    post<Blob>('/export/pdf', s, { include_sections }, { responseType: 'blob', timeout: 120_000 }),

  train: (s: Creds, models: string[]) => post<{ job_id: string }>('/train', s, { models }),
  job: (s: Creds, jobId: string) => get<Job>(`/train/jobs/${encodeURIComponent(jobId)}`, s),
  results: (s: Creds) => get<Results>('/train/results', s),

  models: (s: Creds) => get<FittedModels>('/predict/models', s),
  predict: (s: Creds, modelId: string, file: Blob, name: string, idColumn?: string) =>
    post<Prediction>(`/predict/${encodeURIComponent(modelId)}`, s, fileBody(file, name), {
      params: idColumn ? { id_column: idColumn } : {},
      timeout: 120_000,
    }),
  holdout: (s: Creds, modelId: string) =>
    get<Blob>(`/predict/${encodeURIComponent(modelId)}/holdout.csv`, s, { responseType: 'blob' }),
  deleteModel: (s: Creds, modelId: string) =>
    data(http.delete(`/predict/${encodeURIComponent(modelId)}`, forSession(s))),

  assistantContext: (s: Creds, page: string, column?: string) =>
    get<AssistantContext>('/groq/context', s, { params: { page, column } }),
};

/** Streams a reply. The server separates tokens with "\n\ndata: ", and a token may itself contain line breaks. */
export async function streamReply(
  s: Creds,
  prompt: string,
  context: { currentStep: string; column?: string },
  onText: (text: string) => void,
  signal: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}/groq/suggest?session_id=${encodeURIComponent(s.id)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Session-Token': s.token },
      body: JSON.stringify({ prompt, context }),
      signal,
    });
  } catch (e) {
    if (signal.aborted) throw e;
    throw describeFailure(undefined, { code: '', message: '', stepId: null });
  }
  if (!res.ok || !res.body) throw describeFailure(res.status, await detailOf(await res.json().catch(() => null)));
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let raw = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (value) raw += value;
    const parts = raw.replace(/^data: /, '').split('\n\ndata: ');
    const ended = parts[parts.length - 1].trimEnd() === '[DONE]';
    if (ended) parts.pop();
    if (parts.some((p) => p.startsWith('Error: ')))
      throw new ApiError('server', 'The assistant stopped with an error on the server.');
    onText(
      parts
        .join('')
        .replace(/\n\n?(d(a(t(a:?)?)?)?)?$/, '')
        .trimEnd(),
    );
    if (ended) return;
    if (done) throw new ApiError('offline', 'The reply was cut off before it finished.');
  }
}

/** Saves a response the browser has already received. */
export function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
