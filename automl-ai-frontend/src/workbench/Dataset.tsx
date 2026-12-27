import { Correlations, Rows } from '../app/DatasetViews';
import { useColumns, useTarget } from '../app/logic';
import { Facts, Head, Loading, Notice } from '../app/parts';
import { cell, int, num, TYPE_LABEL } from '../data/format';
import { useSession } from '../state/session';
import { Bars, Bins } from '../ui/charts';

export function DatasetPage() {
  const { schema, summary, column, pick } = useColumns();
  const data = useSession((s) => s.data)!;
  const recipe = useSession((s) => s.recipe);
  const out = useSession((s) => s.report?.output);
  const t = useTarget();
  const s = summary.data;
  const name = column?.column;
  const numbers = s?.numerical_summary[name];
  const categories = s?.categorical_summary[name];
  const hist = s?.histograms[name];
  return (
    <>
      <Head title="Dataset">The file as uploaded. Nothing here changes it: preparation steps are applied to copies during training.</Head>
      {summary.error && <Notice tone="error">{summary.error.message}</Notice>}
      <div className="ps-source">
        <section className="ps-columns" aria-label="Columns">
          <h2>{int(schema.length)} columns in</h2>
          <ul>
            {schema.map((c) => (
              <li key={c.column} className={`${c === column ? 'is-on' : ''} ${c.column === t.target ? 'is-target' : ''}`}>
                <button type="button" aria-pressed={c === column} onClick={() => pick(c.column)}>
                  <b>{c.column}</b>
                  <span>{c.column === t.target ? 'target' : (TYPE_LABEL[c.inferred_type] ?? c.inferred_type)}</span>
                  {!!c.null_count && <em>{int(c.null_count)} missing</em>}
                </button>
              </li>
            ))}
          </ul>
        </section>
        <section className="ps-look" aria-label="Selected column">
          <h2>{name}</h2>
          <p className="small">
            {TYPE_LABEL[column.inferred_type] ?? column.inferred_type}, {int(column.unique_count)} distinct, {column.null_count ? `${int(column.null_count)} missing` : 'none missing'}. For example {column.sample_values.slice(0, 3).map(cell).join(', ')}.
          </p>
          {summary.loading && <Loading />}
          {hist && <Bins counts={hist.counts} edges={hist.edges} label={name} />}
          {numbers && <Facts items={(['mean', 'median', 'std', 'min', 'max', 'skewness'] as const).map((k) => [k === 'std' ? 'std dev' : k, num(numbers[k], 2)])} />}
          {categories && <Bars items={categories.top_values} />}
          {categories && categories.unique_count > categories.top_values.length && <p className="small">Most common shown.</p>}
        </section>
        <section className="ps-panel" aria-label="Where it goes next">
          <h2>What to predict</h2>
          <label className="field">
            <span>Column to predict</span>
            <select value={t.target} disabled={t.busy} onChange={(e) => void t.choose(e.target.value)}>
              {schema.map((c) => (
                <option key={c.column} value={c.column} disabled={c.unique_count !== 2}>{c.column}{c.unique_count !== 2 ? ` (${int(c.unique_count)} values)` : ''}</option>
              ))}
            </select>
          </label>
          <p className="small">{t.info ? `The positive class is “${t.info.positive_class}”, the other is “${t.info.negative_class}”. You can swap them on the Pipeline screen.` : 'Only columns with exactly two values can be predicted.'}</p>
          {t.error && <Notice tone="error">{t.error}</Notice>}
          {recipe && (
            <div className="ps-fork">
              <h3>Then the rows are split</h3>
              <div className="ps-share" style={{ gridTemplateColumns: `${1 - recipe.split.test_size}fr ${recipe.split.test_size}fr` }} aria-hidden="true"><i /><i /></div>
              <p><b className="is-train">{100 - Math.round(recipe.split.test_size * 100)}% training</b> teaches every step and model.</p>
              <p><b className="is-test">{Math.round(recipe.split.test_size * 100)}% test</b> only measures them.</p>
              {out && <p className="small">{int(data.rows)} rows uploaded. After the saved steps, {int(out.train_rows)} training and {int(out.test_rows)} test rows remain{out.train_rows_after_balancing ? ', before balancing' : ''}.</p>}
            </div>
          )}
        </section>
      </div>
      <Rows />
      {s && <Correlations summary={s} />}
    </>
  );
}
