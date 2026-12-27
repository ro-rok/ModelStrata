// The whole path through the app in a real browser against the real API.
import { expect, test, type Page } from '@playwright/test';

/** Any uncaught error or console error fails the test. Refusals the test provokes on purpose are listed by status. */
function watch(page: Page, expected: number[] = []) {
  const problems: string[] = [];
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('console', (m) => {
    if (m.type() !== 'error') return;
    if (expected.some((status) => m.text().includes(`status of ${status}`))) return;
    problems.push(m.text());
  });
  return () => expect(problems).toEqual([]);
}

const nav = (page: Page, name: string) =>
  page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name }).click();

async function openHeart(page: Page) {
  await page.goto('/workspace');
  await page.getByRole('button', { name: 'Open the Heart disease sample' }).click();
  // The first upload after a server start also imports the training libraries, which takes a while.
  await expect(page.getByRole('heading', { name: 'Dataset', level: 1 })).toBeVisible({ timeout: 30_000 });
}

async function addStep(page: Page, op: string, method: string | null, columns: string[] | 'all') {
  await page.getByRole('button', { name: 'Add step' }).click();
  const form = page.getByRole('form', { name: 'Add step' });
  await form.getByLabel('Operation').selectOption(op);
  if (method) await form.getByLabel('Method').selectOption(method);
  if (columns === 'all') await form.getByRole('button', { name: 'Select all' }).click();
  else for (const c of columns) await form.getByRole('checkbox', { name: new RegExp(`^${c}\\b`) }).check();
  await form.getByRole('button', { name: 'Add step' }).click();
}

test('upload, build a pipeline, train, predict, export and delete', async ({ page }) => {
  const clean = watch(page);
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await expect(page.getByText(/It got 57 right/)).toBeAttached();
  await page.getByRole('link', { name: 'Open the app' }).first().click();
  await expect(page.getByRole('heading', { name: 'Workspace' })).toBeVisible();

  await openHeart(page);
  await expect(page.getByLabel('Column to predict')).toHaveValue('HeartDisease');
  await expect(page.getByRole('region', { name: 'Uploaded rows, scrollable' })).toBeVisible();

  await nav(page, 'Pipeline');
  await addStep(page, 'encode', 'onehot', 'all');
  await addStep(page, 'scale', 'standard', ['Age', 'MaxHR', 'Cholesterol']);
  await addStep(page, 'resample', 'smote', []);
  await expect(page.getByText('synthetic rows are added to the training set only')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Save pipeline' })).toBeEnabled();
  await page.getByRole('button', { name: /^Scale/ }).click();
  await expect(page.getByRole('region', { name: 'Rows before and after, scrollable' })).toBeVisible();
  await page.getByRole('button', { name: 'Save pipeline' }).click();
  await expect(page.getByText('Ready to train.')).toBeVisible();

  await nav(page, 'Training');
  await page.getByRole('button', { name: 'Train 8 models' }).click();
  await expect(page.getByText('Training finished.')).toBeVisible({ timeout: 60_000 });

  await page.getByRole('link', { name: 'Compare results' }).click();
  const table = page.getByRole('region', { name: 'Models compared, scrollable' });
  await expect(table.getByRole('row')).toHaveCount(9);

  await nav(page, 'Prediction Studio');
  await page.getByRole('button', { name: 'Score the held-out test rows' }).click();
  await expect(page.getByRole('heading', { name: 'Predictions' })).toBeVisible();
  const saved = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download CSV' }).click();
  expect((await saved).suggestedFilename()).toBe('predictions.csv');

  await nav(page, 'Recipes');
  const exported = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download recipe.json' }).click();
  const recipePath = await (await exported).path();
  await page.getByLabel(/Recipe file/).setInputFiles(recipePath);
  await expect(page.getByText(/3 steps imported and saved/)).toBeVisible();
  const pdf = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download report' }).click();
  expect((await pdf).suggestedFilename()).toBe('modelstrata-report.pdf');

  // A reload keeps the session: everything comes back from the server.
  await page.reload();
  await expect(page.getByRole('navigation', { name: 'Workbench' }).getByText('3 steps')).toBeVisible();

  await nav(page, 'Assistant');
  await expect(page.getByText('The assistant is not set up on this server.')).toBeVisible();
  await expect(page.getByLabel('Summary sent with a question')).toContainText('HeartDisease');

  await nav(page, 'Workspace');
  await page.getByRole('button', { name: 'Delete this dataset' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Delete' }).click();
  await expect(page.getByRole('banner').getByText('No dataset open')).toBeVisible();
  clean();
});

test('invalid pipelines and files are explained', async ({ page }) => {
  const clean = watch(page, [422]);
  await openHeart(page);
  await nav(page, 'Training');
  await expect(page.getByRole('alert')).toContainText('Encode or drop these text columns');
  await expect(page.getByRole('button', { name: 'Train 8 models' })).toBeDisabled();

  await nav(page, 'Pipeline');
  await addStep(page, 'encode', 'onehot', 'all');
  await page.getByRole('button', { name: 'Save pipeline' }).click();
  await nav(page, 'Training');
  await page.getByRole('button', { name: 'Clear' }).click();
  await page.getByRole('checkbox', { name: 'Logistic Regression' }).check();
  await page.getByRole('button', { name: 'Train 1 model' }).click();
  await expect(page.getByText('Training finished.')).toBeVisible({ timeout: 60_000 });

  await nav(page, 'Prediction Studio');
  await page.getByLabel(/CSV file with the columns/).setInputFiles({
    name: 'short.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('Age,Sex\n50,M\n'),
  });
  await page.getByRole('button', { name: 'Predict' }).click();
  await expect(page.getByRole('alert')).toContainText('ChestPainType');

  // Changing the pipeline removes the fitted model and marks the results as old.
  await nav(page, 'Pipeline');
  await addStep(page, 'scale', 'minmax', ['Age']);
  await page.getByRole('button', { name: 'Save pipeline' }).click();
  await expect(page.getByText(/trained model was removed/)).toBeVisible();
  await nav(page, 'Prediction Studio');
  await expect(page.getByRole('heading', { name: 'No fitted model is available' })).toBeVisible();
  await nav(page, 'Evaluation');
  await expect(page.getByText(/changed after these results/)).toBeVisible();
  clean();
});

test('narrow screens stay usable and the homepage has both themes', async ({ page }) => {
  const clean = watch(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await openHeart(page);
  const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  for (const [path, heading] of [
    ['pipeline', 'Pipeline'],
    ['training', 'Training'],
    ['predict', 'Prediction Studio'],
    ['recipes', 'Recipes'],
    ['dataset', 'Dataset'],
  ]) {
    await page.getByRole('navigation', { name: 'Workbench' }).locator(`a[href="/${path}"]`).click();
    await expect(page.getByRole('heading', { name: heading, level: 1 })).toBeVisible();
    expect(await overflow(), `${path} scrolls sideways`).toBeLessThanOrEqual(0);
  }
  await page.setViewportSize({ width: 1360, height: 860 });
  await nav(page, 'Pipeline');
  await addStep(page, 'encode', 'label', 'all');
  await expect(page.getByRole('button', { name: 'Save pipeline' })).toBeEnabled();
  await expect(page.getByRole('region', { name: 'Rows before and after, scrollable' })).toBeVisible();

  // The workbench has one look. The homepage follows the browser's preference and can be switched.
  await page.goto('/');
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  clean();
});
