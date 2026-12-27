// The stroke case study in a real browser against the real API: read, audit, open, correct, train, compare.
import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

test('case study: from the leaking pipeline to a trained, corrected one', async ({ page }) => {
  const problems: string[] = [];
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));

  await page.goto('/workspace');
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Case Studies' }).click();
  await page.getByRole('link', { name: 'Open the case study' }).click();
  await expect(page.getByRole('heading', { name: 'The 99% Accuracy Illusion', level: 1 })).toBeVisible();

  // The server audits, and one live run is labelled apart from the record.
  await page.getByRole('button', { name: 'Run the audit' }).click();
  await expect(page.getByRole('status', { name: 'Audit result' })).toContainText('Live: checked just now');
  await page.getByRole('button', { name: 'Train both now' }).click();
  await expect(page.getByRole('rowheader', { name: /^Live, / })).toBeVisible({ timeout: 90_000 });

  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export corrected recipe' }).click();
  const file = await download;
  const exported = JSON.parse(readFileSync(await file.path(), 'utf8'));
  expect(exported.steps.map((s: { id: string }) => s.id)).toEqual(['drop-id', 'fill-bmi', 'encode', 'scale', 'balance']);

  // The leaking pipeline opens in the editor, is named, and cannot be saved.
  await page.getByRole('button', { name: 'Open the incorrect pipeline' }).click();
  const audit = page.getByRole('region', { name: 'Leakage audit', exact: true });
  await expect(audit).toContainText('Classes are balanced before the split', { timeout: 60_000 });
  await expect(page.getByRole('button', { name: 'Save pipeline' })).toBeDisabled();

  await audit.getByRole('button', { name: 'Apply the correction' }).click();
  await expect(audit).toBeHidden();
  await page.getByRole('button', { name: 'Save pipeline' }).click();
  await expect(page.getByText('Ready to train.')).toBeVisible();

  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Training' }).click();
  await page.getByRole('button', { name: 'Train 8 models' }).click();
  await expect(page.getByText('Training finished.')).toBeVisible({ timeout: 90_000 });
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Evaluation' }).click();
  await expect(page.getByRole('heading', { name: 'Every measure' })).toBeVisible();

  // The exported file goes back in through the ordinary import.
  await page.getByRole('navigation', { name: 'Workbench' }).getByRole('link', { name: 'Recipes' }).click();
  await page.getByLabel(/Recipe file/).setInputFiles({
    name: file.suggestedFilename(), mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(exported)),
  });
  await expect(page.getByRole('region', { name: 'In' }).getByRole('status')).toBeVisible();

  expect(problems).toEqual([]);
});
