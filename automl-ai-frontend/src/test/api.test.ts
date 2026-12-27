import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, describeFailure, detailOf, forSession, http, streamReply } from '../api/client';

const creds = { id: 'sid', token: 'secret-token' };
afterEach(() => vi.unstubAllGlobals());

describe('session credentials', () => {
  it('puts the id in the address and the token only in a header', () => {
    const config = forSession(creds);
    expect(config.params).toEqual({ session_id: 'sid' });
    expect(config.headers).toEqual({ 'X-Session-Token': 'secret-token' });
    expect(JSON.stringify(config.params)).not.toContain('secret-token');
  });

  it('sends them on a real request', async () => {
    const seen: unknown[] = [];
    vi.spyOn(http, 'get').mockImplementation(async (url, config) => {
      seen.push(url, config);
      return { data: { models: [] } };
    });
    await api.models(creds);
    expect(seen[0]).toBe('/predict/models');
    expect(seen[1]).toMatchObject({ params: { session_id: 'sid' }, headers: { 'X-Session-Token': 'secret-token' } });
  });
});

describe('errors', () => {
  it('reads the server’s code, message and step', async () => {
    await expect(detailOf({ detail: { error: 'STEP_X', message: 'No.', step_id: 's1' } })).resolves.toEqual({
      code: 'STEP_X',
      message: 'No.',
      stepId: 's1',
    });
  });

  it.each([
    [undefined, '', 'offline'],
    [404, 'SESSION_NOT_FOUND', 'expired'],
    [409, 'RAW_DATA_UNAVAILABLE', 'reupload'],
    [410, 'MODEL_EXPIRED', 'gone'],
    [404, 'MODEL_NOT_FOUND', 'gone'],
    [429, 'BUSY', 'busy'],
    [500, '', 'server'],
    [422, 'MISSING_COLUMNS', 'rejected'],
  ])('sorts status %s %s as %s', (status, code, kind) => {
    expect(describeFailure(status, { code, message: 'm', stepId: null }).kind).toBe(kind);
  });
});

describe('assistant stream', () => {
  it('sends the question and screen, and no table data', async () => {
    const fetch = vi.fn(async () => new Response('data: Hello\n\ndata:  there\n\ndata: [DONE]\n\n'));
    vi.stubGlobal('fetch', fetch);
    let text = '';
    await streamReply(creds, 'why?', { currentStep: 'dataset', column: 'age' }, (t) => (text = t), new AbortController().signal);
    expect(text).toBe('Hello there');
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).not.toContain('secret-token');
    expect(JSON.parse(init.body as string)).toEqual({
      prompt: 'why?',
      context: { currentStep: 'dataset', column: 'age' },
    });
  });

  it('reports a reply that stops early', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('data: Half')));
    await expect(streamReply(creds, 'q', { currentStep: 'x' }, () => {}, new AbortController().signal)).rejects.toMatchObject({
      kind: 'offline',
    });
  });
});
