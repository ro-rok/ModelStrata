import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import { api, ApiError } from '../api/client';
import type { Report } from '../api/types';
import { stroke } from '../cases/stroke';
import { recipeOf, type LiveRun } from '../cases/types';
import { correctOrder, insert, move } from '../data/recipe';
import { useSession } from '../state/session';
import Workbench from '../workbench';
import { openSession, report, view } from './fixtures';

const incorrect = recipeOf(stroke.pipelines.incorrect.recipe);
const corrected = recipeOf(stroke.pipelines.corrected.recipe);
const rf = stroke.results.random_forest;
const leaking: Report = {
  ...report,
  ok: false,
  trainable: false,
  output: null,
  leakage: stroke.pipelines.incorrect.audit.findings,
  errors: [{ step_id: 'balance', message: 'Data leakage.', code: 'LEAKAGE_BALANCE_BEFORE_SPLIT' }],
};

const at = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Workbench />
    </MemoryRouter>,
  );
/** The case study is loaded on demand, so wait for it. */
const openCase = async () => {
  at('/case-studies/stroke-leakage');
  await screen.findByRole('heading', { name: /The 99% Accuracy Illusion/ });
};

beforeEach(() => {
  openSession();
  useSession.setState({ data: { ...useSession.getState().data!, fileName: 'stroke.csv', rows: 5110 } });
  vi.spyOn(api, 'ping').mockResolvedValue({});
  vi.spyOn(api, 'inspect').mockReturnValue(new Promise(() => {}));
  vi.spyOn(api, 'validateRecipe').mockImplementation(async (_s, r) =>
    r.steps.some((s) => s.before_split) ? leaking : { ...report, leakage: [] });
});

describe('recipe order', () => {
  it('corrects the faulty order into exactly the corrected recipe', () => {
    expect(correctOrder(incorrect.steps)).toEqual(corrected.steps);
    expect(correctOrder(corrected.steps)).toEqual(corrected.steps);
  });
  it('keeps new and moved steps on their own side of the split', () => {
    const added = insert(incorrect.steps, { id: 'n', op: 'skew', method: 'log', columns: ['bmi'] }, 0);
    expect(added.findIndex((s) => s.id === 'n')).toBe(4);
    expect(move(corrected.steps, 0, 1).map((s) => s.id).slice(0, 2)).toEqual(['fill-bmi', 'drop-id']);
  });
});

describe('case studies', () => {
  it('lists the case study and links to it', async () => {
    at('/case-studies');
    expect(await screen.findByRole('link', { name: 'Open the case study' })).toHaveAttribute('href', '/case-studies/stroke-leakage');
    expect(document.title).toContain('Case Studies');
    expect(screen.queryByRole('complementary', { name: 'Assistant' })).not.toBeInTheDocument();
  });

  it('shows the recorded figures without asking the server to train anything', async () => {
    useSession.setState({ creds: null, status: 'none', data: null, recipe: null, draft: null });
    const live = vi.spyOn(api, 'liveCase');
    const train = vi.spyOn(api, 'train');
    await openCase();
    for (const order of ['contaminated', 'untouched', 'corrected'] as const)
      expect(screen.getAllByText(rf[order].mean.roc_auc.toFixed(3)).length).toBeGreaterThan(0);
    expect(screen.getByText(/the 99 is ROC-AUC, not accuracy/)).toBeInTheDocument();
    expect(screen.getByText(/nothing here is\s+clinically validated/)).toBeInTheDocument();
    expect(screen.getByRole('status', { name: 'Audit result' })).toHaveTextContent('Recorded with the benchmark');
    expect(screen.getAllByRole('table', { name: 'Test rows by true and predicted class' })).toHaveLength(3);
    expect(live).not.toHaveBeenCalled();
    expect(train).not.toHaveBeenCalled();
  });

  it('changes the measure and the model being compared', async () => {
    const user = userEvent.setup();
    await openCase();
    await user.click(screen.getByRole('button', { name: 'PR-AUC' }));
    const table = screen.getByRole('table', { name: 'PR-AUC by model' });
    expect(within(table).getByText(rf.corrected.mean.average_precision.toFixed(3), { exact: false })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'XGBoost' }));
    expect(screen.getByRole('heading', { name: /XGBoost: confusion matrices/ })).toBeInTheDocument();
  });

  it('applies the correction, and runs the audit on the server when asked', async () => {
    const user = userEvent.setup();
    const audit = vi.spyOn(api, 'auditRecipe').mockResolvedValue(stroke.pipelines.corrected.audit);
    await openCase();
    expect(screen.getByRole('status', { name: 'Audit result' })).toHaveTextContent('Step 4: Classes are balanced before the split');
    await user.click(screen.getByRole('button', { name: 'Apply the correction' }));
    expect(screen.getByRole('status', { name: 'Audit result' })).toHaveTextContent('Passed');
    await user.click(screen.getByRole('button', { name: 'Run the audit' }));
    expect(audit).toHaveBeenCalledWith(expect.objectContaining({ steps: corrected.steps }));
    await waitFor(() => expect(screen.getByRole('status', { name: 'Audit result' })).toHaveTextContent('Live: checked just now'));
  });

  it('exports the corrected recipe as a file the workbench can import', async () => {
    const save = vi.spyOn(client, 'saveBlob').mockImplementation(() => {});
    const user = userEvent.setup();
    await openCase();
    await user.click(screen.getByRole('button', { name: 'Export corrected recipe' }));
    const [blob, name] = save.mock.calls[0];
    expect(name).toBe('stroke-leakage-corrected.recipe.json');
    expect(JSON.parse(await blob.text())).toEqual(stroke.pipelines.corrected.recipe);
  });

  it('labels a live run apart from the record, and says when it fails', async () => {
    const run: LiveRun = {
      source: 'live', model: 'random_forest', model_name: 'Random Forest', seed: 42, seconds: 1.7,
      contaminated: rf.contaminated.reference, untouched: rf.untouched.reference, corrected: rf.corrected.reference,
      test: { contaminated: stroke.composition.contaminated.test, corrected: stroke.composition.corrected.test },
    };
    const live = vi.spyOn(api, 'liveCase').mockResolvedValueOnce(run).mockRejectedValueOnce(new ApiError('busy', 'The server is busy.'));
    const user = userEvent.setup();
    await openCase();
    expect(screen.queryByRole('rowheader', { name: /^Live/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Train both now' }));
    expect(live).toHaveBeenCalledWith('stroke-leakage', 42);
    expect(await screen.findByRole('rowheader', { name: 'Live, 1.7 s' })).toBeInTheDocument();
    expect(screen.getByRole('rowheader', { name: 'Recorded' })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Train both now' }));
    expect(await screen.findByText('The server is busy.')).toBeInTheDocument();
    expect(screen.queryByRole('rowheader', { name: /^Live/ })).not.toBeInTheDocument();
  });

  it('opens the leaking pipeline as a draft that is drawn, named and not saved, then corrects it', async () => {
    const save = vi.spyOn(api, 'saveRecipe').mockResolvedValue(view({ recipe: corrected }));
    const user = userEvent.setup();
    await openCase();
    await user.click(screen.getByRole('button', { name: 'Open the incorrect pipeline' }));

    const audit = await screen.findByRole('region', { name: 'Leakage audit' });
    expect(audit).toHaveTextContent('3 steps use test rows');
    expect(audit).toHaveTextContent('Classes are balanced before the split');
    expect(useSession.getState().draft).toEqual(incorrect);
    expect(screen.getByText('too late: rows already prepared')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save pipeline' })).toBeDisabled());
    expect(save).not.toHaveBeenCalled();

    await user.click(within(audit).getByRole('button', { name: 'Apply the correction' }));
    expect(useSession.getState().draft!.steps).toEqual(corrected.steps);
    await waitFor(() => expect(screen.queryByRole('region', { name: 'Leakage audit' })).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save pipeline' })).toBeEnabled());
  });

  it('saves the corrected pipeline when opening it', async () => {
    const save = vi.spyOn(api, 'saveRecipe').mockResolvedValue(view({ recipe: corrected }));
    const user = userEvent.setup();
    await openCase();
    await user.click(screen.getByRole('button', { name: 'Open the corrected pipeline' }));
    await waitFor(() => expect(save).toHaveBeenCalledWith(expect.anything(), corrected, expect.any(Number)));
    expect(await screen.findByRole('heading', { name: 'Pipeline', level: 1 })).toBeInTheDocument();
  });
});
