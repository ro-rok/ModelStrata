// Runs the browser table engine over the parity cases. Bundled by the test with esbuild.
import { readFileSync, writeFileSync } from 'node:fs';
import { readFrame } from '../../../automl-ai-frontend/src/data/csv';
import { runOps } from '../../../automl-ai-frontend/src/data/frame';

const [jobPath, outPath] = process.argv.slice(2);
const job = JSON.parse(readFileSync(jobPath, 'utf8'));
const results: Record<string, unknown> = {};
for (const [name, data] of Object.entries<any>(job)) {
  const frame = await readFrame(new Blob([readFileSync(data.path)]), 'data.csv', data.schema, data.rows);
  if (!frame) throw new Error(`the browser could not read ${name}`);
  for (const test of data.cases) {
    const out = runOps(test.ops, frame);
    results[`${name}|${test.name}`] = out.ok
      ? { columns: out.frame.columns, rows: out.frame.rows.map((r) => [r.i, out.frame.columns.map((c) => r.v[c])]) }
      : { error: out.error };
  }
}
writeFileSync(outPath, JSON.stringify(results));
