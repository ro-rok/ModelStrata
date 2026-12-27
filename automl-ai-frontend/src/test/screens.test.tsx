import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../api/client';
import Workbench from '../workbench';
import { useSession } from '../state/session';
import { model, openSession, prediction, recipe, report, view } from './fixtures';

const at = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Workbench />
    </MemoryRouter>,
  );

beforeEach(() => {
  openSession();
  vi.spyOn(api, 'ping').mockResolvedValue({});
  vi.spyOn(api, 'inspect').mockReturnValue(new Promise(() => {}));
  vi.spyOn(api, 'validateRecipe').mockResolvedValue(report);
  vi.spyOn(api, 'models').mockResolvedValue({ models: [model], limits: { rows: 10000, bytes: 5e6, model_ttl_seconds: 2700 } });
});

describe('screens without a dataset', () => {
  beforeEach(() => useSession.setState({ creds: null, status: 'none', data: null, recipe: null, draft: null }));

  it.each(['/dataset', '/pipeline', '/training', '/evaluation', '/predict', '/recipes', '/assistant'])(
    '%s explains how to start',
    (path) => {
      at(path);
      expect(screen.getByRole('heading', { name: 'No dataset is open' })).toBeInTheDocument();
      expect(screen.getByRole('link', { name: 'Open a dataset' })).toHaveAttribute('href', '/workspace');
    },
  );
  it('says when a session has ended', () => {
    useSession.setState({ status: 'expired' });
    at('/predict');
    expect(screen.getByRole('heading', { name: 'This session has ended' })).toBeInTheDocument();
  });
  it('takes an old address to its new screen', () => {
    at('/clean');
    expect(document.title).toContain('Pipeline');
  });
  it('refuses a wrong file type before uploading', async () => {
    const upload = vi.spyOn(api, 'upload');
    at('/workspace');
    const input = document.querySelector<HTMLInputElement>('input[type=file]')!;
    fireEvent.change(input, { target: { files: [new File(['x'], 'notes.txt')] } });
    expect(await screen.findByRole('alert')).toHaveTextContent('Choose a CSV or XLSX file.');
    expect(upload).not.toHaveBeenCalled();
  });
});

describe('pipeline editing', () => {
  /** The canvas shows one step's controls at a time: choose the step first, as a reader would. */
  const choose = (user: ReturnType<typeof userEvent.setup>, n: number) =>
    user.click(screen.getByRole('button', { name: new RegExp(`Step ${n}`) }));

  it('marks a change unsaved, and discarding brings the step back', async () => {
    const user = userEvent.setup();
    at('/pipeline');
    expect(screen.queryByRole('region', { name: 'Unsaved changes' })).not.toBeInTheDocument();
    await choose(user, 2);
    await user.click(screen.getByRole('button', { name: /Remove step 2/ }));
    const bar = screen.getByRole('region', { name: 'Unsaved changes' });
    expect(screen.queryByRole('button', { name: /Encode text.*One-hot/ })).not.toBeInTheDocument();
    await user.click(within(bar).getByRole('button', { name: 'Discard' }));
    expect(screen.getByRole('button', { name: /Encode text.*One-hot/ })).toBeInTheDocument();
  });

  it('does not allow saving an invalid order, and shows why on the step', async () => {
    vi.spyOn(api, 'validateRecipe').mockResolvedValue({
      ...report,
      ok: false,
      output: null,
      errors: [{ step_id: 's1', message: 'Fill the gaps first.' }],
    });
    const user = userEvent.setup();
    at('/pipeline');
    await choose(user, 2);
    await user.click(screen.getByRole('button', { name: 'Move step 2 earlier' }));
    expect(await screen.findByText('Fill the gaps first.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save pipeline' })).toBeDisabled();
  });

  it('saves the edited pipeline and offers undo', async () => {
    const next = { ...recipe, steps: [recipe.steps[0]] };
    const save = vi.spyOn(api, 'saveRecipe').mockResolvedValue(view({ recipe: next, revision: 2 }));
    const user = userEvent.setup();
    at('/pipeline');
    expect(screen.getByRole('button', { name: 'Undo last save' })).toBeDisabled();
    await choose(user, 2);
    await user.click(screen.getByRole('button', { name: /Remove step 2/ }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Save pipeline' })).toBeEnabled());
    await user.click(screen.getByRole('button', { name: 'Save pipeline' }));
    expect(save.mock.calls[0][1]).toEqual(next);
    await waitFor(() => expect(screen.getByRole('button', { name: 'Undo last save' })).toBeEnabled());
  });

  it('adds a step with the chosen columns', async () => {
    const user = userEvent.setup();
    at('/pipeline');
    await user.click(screen.getByRole('button', { name: 'Add step' }));
    const form = screen.getByRole('form', { name: 'Add step' });
    await user.selectOptions(within(form).getByLabelText('Operation'), 'scale');
    await user.click(await within(form).findByRole('checkbox', { name: /age/ }));
    await user.click(within(form).getByRole('button', { name: 'Add step' }));
    expect(useSession.getState().draft?.steps.slice(-1)[0]).toEqual({ id: 's3', op: 'scale', method: 'standard', columns: ['age'] });
  });
});

describe('prediction studio', () => {
  const pick = async (user: ReturnType<typeof userEvent.setup>) => {
    const input = await screen.findByLabelText(/CSV file with the columns/);
    await user.upload(input as HTMLInputElement, new File(['age,city\n1,a\n'], 'new.csv', { type: 'text/csv' }));
    await user.click(screen.getByRole('button', { name: 'Predict' }));
  };

  it('shows results, and why a row was not scored', async () => {
    vi.spyOn(api, 'predict').mockResolvedValue(prediction);
    const user = userEvent.setup();
    at('/predict');
    await pick(user);
    expect(await screen.findByText('age is missing.')).toBeInTheDocument();
    expect(screen.getByText('0.9123')).toBeInTheDocument();
    expect(screen.getByText(/has not been calibrated/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Download CSV' })).toBeEnabled();
  });

  it('leaves the form as it was after scoring the held-out rows', async () => {
    const holdout = new Blob(['source_row_id,age,city\n1,2,a\n']);
    vi.spyOn(api, 'holdout').mockResolvedValue(holdout);
    const predict = vi.spyOn(api, 'predict').mockResolvedValue(prediction);
    const user = userEvent.setup();
    at('/predict');
    await user.click(await screen.findByRole('button', { name: 'Score the held-out test rows' }));
    await screen.findByText('age is missing.');
    expect(predict).toHaveBeenLastCalledWith(expect.anything(), model.model_id, holdout, 'holdout.csv', 'source_row_id');
    expect(screen.getByLabelText(/Row identifier column/)).toHaveValue('');
    expect(screen.getByRole('button', { name: 'Predict' })).toBeDisabled();
    await pick(user);
    expect(predict).toHaveBeenLastCalledWith(expect.anything(), model.model_id, expect.anything(), 'new.csv', undefined);
  });

  it('shows the server’s reason when the file is refused', async () => {
    vi.spyOn(api, 'predict').mockRejectedValue(new ApiError('rejected', 'Missing column: city.', 422, 'MISSING_COLUMNS'));
    const user = userEvent.setup();
    at('/predict');
    await pick(user);
    expect(await screen.findByRole('alert')).toHaveTextContent('Missing column: city.');
  });

  it('asks for training again once the models are gone', async () => {
    vi.spyOn(api, 'models').mockResolvedValue({ models: [], limits: { rows: 1, bytes: 1, model_ttl_seconds: 2700 } });
    at('/predict');
    expect(await screen.findByRole('heading', { name: 'No fitted model is available' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Train models' })).toHaveAttribute('href', '/training');
  });
});

describe('assistant', () => {
  it('draws the conversation and the summary that would be sent', async () => {
    vi.spyOn(api, 'assistantContext').mockResolvedValue({ provider: 'Groq', model: 'm', configured: false, facts: 'Rows: 100' });
    at('/assistant');
    expect(await screen.findByText('Rows: 100')).toBeInTheDocument();
    expect(screen.getByText(/not set up on this server/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
  });
});

describe('navigation', () => {
  it('links every stage of the route and marks the current one', () => {
    vi.spyOn(api, 'summary').mockReturnValue(new Promise(() => {}));
    vi.spyOn(api, 'rows').mockReturnValue(new Promise(() => {}));
    at('/dataset');
    const route = within(screen.getByRole('navigation', { name: 'Workbench' }));
    expect(route.getAllByRole('link').map((a) => a.getAttribute('href'))).toEqual(
      ['/dataset', '/pipeline', '/training', '/evaluation', '/predict', '/workspace', '/recipes', '/assistant', '/case-studies']);
    expect(route.getByRole('link', { name: /^Dataset/ })).toHaveAttribute('aria-current', 'page');
  });
});

describe('training and evaluation', () => {
  it('will not train a pipeline with blockers', async () => {
    useSession.setState({
      report: { ...report, trainable: false, blockers: [{ step_id: null, message: 'Text columns must be encoded.' }] },
      catalog: {
        models: [{ key: 'logistic', name: 'Logistic Regression', score_type: 'probability', allows_missing: false, seeded: true, note: '' }],
        limits: { train_rows: 1, svm_rows: 1, features: 1 },
      },
    });
    at('/training');
    expect(screen.getByText('Text columns must be encoded.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Train 1 model' })).toBeDisabled();
  });

  it('warns that results belong to an earlier pipeline', () => {
    useSession.setState({
      results: {
        results: [
          {
            model_id: 'logistic',
            model_name: 'Logistic Regression',
            model_type: 'logistic',
            score_type: 'probability',
            metrics: model.metrics,
            confusion_matrix: [[10, 2], [3, 5]],
            training_time: 12,
            trained_at: '',
          },
        ],
        evaluation: {
          target: 'label', positive_class: 'yes', negative_class: 'no', test_size: 0.2, seed: 42,
          rows_uploaded: 100, rows_without_target: 0, train_rows: 80, train_positive: 30, train_rows_used: 80,
          train_positive_used: 30, synthetic_rows: 0, duplicated_rows: 0, undersampled_rows: 0, test_rows: 20,
          test_positive: 8, test_rows_unscored: 0, features: 3,
        },
        recipe_hash: 'old',
        trained_at: '',
        stale: true,
      },
    });
    at('/evaluation');
    expect(screen.getByText(/changed after these results/)).toBeInTheDocument();
    expect(screen.getByText(/60.0% accuracy/)).toBeInTheDocument();
  });
});
