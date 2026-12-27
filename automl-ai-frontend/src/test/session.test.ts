import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../api/client';
import { insert, move } from '../data/recipe';
import { problemWith } from '../data/upload';
import { useSession } from '../state/session';
import { openSession, recipe, view } from './fixtures';

beforeEach(openSession);
const state = () => useSession.getState();

describe('recipe edits', () => {
  it('keeps the balancing step last', () => {
    const balance = { id: 's3', op: 'resample' as const, method: 'smote' };
    const steps = insert(recipe.steps, balance);
    const more = insert(steps, { id: 's4', op: 'scale', method: 'standard', columns: ['age'] });
    expect(more.map((s) => s.id)).toEqual(['s1', 's2', 's4', 's3']);
  });
  it('reorders without changing the original list', () => {
    expect(move(recipe.steps, 0, 1).map((s) => s.id)).toEqual(['s2', 's1']);
    expect(move(recipe.steps, 0, -1)).toBe(recipe.steps);
    expect(recipe.steps.map((s) => s.id)).toEqual(['s1', 's2']);
  });
});

describe('saving a pipeline', () => {
  const next = { ...recipe, steps: recipe.steps.slice(0, 1) };

  it('keeps the earlier version for undo and drops removed models', async () => {
    useSession.setState({ models: { models: [{}], limits: {} } as never });
    const save = vi.spyOn(api, 'saveRecipe').mockResolvedValue(view({ recipe: next, revision: 2, hash: 'h2', models_removed: 1 }));
    await state().save(next);
    expect(save).toHaveBeenCalledWith({ id: 'sid', token: 'tok' }, next, 1);
    expect(state().history).toEqual([recipe]);
    expect(state().revision).toBe(2);
    expect(state().models?.models).toEqual([]);
    expect(state().notice).toMatch(/1 trained model was removed/);
  });

  it('reloads the server’s version when someone else saved first', async () => {
    vi.spyOn(api, 'saveRecipe').mockRejectedValue(new ApiError('rejected', 'Changed.', 409, 'STALE_REVISION'));
    vi.spyOn(api, 'recipe').mockResolvedValue(view({ revision: 7 }));
    await expect(state().save(next)).rejects.toThrow('Changed.');
    expect(state().revision).toBe(7);
    expect(state().history).toEqual([]);
  });
});

describe('a lost session or job', () => {
  it('forgets the credentials of an expired session', () => {
    state().fail(new ApiError('expired', 'Gone.', 404, 'SESSION_NOT_FOUND'));
    expect(state()).toMatchObject({ status: 'expired', creds: null });
  });
  it('says so when the server restarted during training', async () => {
    useSession.setState({ jobId: 'j1' });
    vi.spyOn(api, 'job').mockRejectedValue(new ApiError('rejected', 'No job.', 404, 'JOB_NOT_FOUND'));
    await state().poll();
    expect(state().jobId).toBeNull();
    expect(state().notice).toMatch(/restarted/);
  });
  it('stores only the credentials and job id in the browser', () => {
    useSession.setState({ jobId: 'j2' });
    const kept = JSON.parse(localStorage.getItem('automl-session')!).state;
    expect(Object.keys(kept).sort()).toEqual(['creds', 'jobId']);
  });
});

describe('checks before upload', () => {
  const file = (name: string, size: number) => ({ name, size }) as File;
  it.each([
    ['a.txt', 10, /CSV or XLSX/],
    ['a.csv', 0, /empty/],
    ['a.csv', 16 * 1024 * 1024, /limit/],
  ])('refuses %s of %d bytes', (name, size, message) => {
    expect(problemWith(file(name, size))).toMatch(message);
  });
  it('accepts a small CSV', () => expect(problemWith(file('a.CSV', 10))).toBe(''));
});
