import type { Summary } from '../api/types';
import { cell } from '../data/format';
import { useRows } from './logic';
import { Loading, Notice, Pager, Scroll, Section } from './parts';

const PAGE = 15;

export function Rows() {
  const { offset, setOffset, ...page } = useRows(PAGE);
  return (
    <Section
      title="Uploaded rows"
      aside={page.data && <Pager offset={offset} limit={PAGE} total={page.data.total} onMove={setOffset} />}
    >
      {page.error && <Notice tone="error">{page.error.message}</Notice>}
      {!page.data && page.loading && <Loading />}
      {page.data && (
        <Scroll label="Uploaded rows">
          <table className="grid">
            <caption className="vh">The uploaded file. Rows are numbered from 0.</caption>
            <thead>
              <tr>
                <th scope="col">Row</th>
                {page.data.columns.map((c) => (
                  <th scope="col" key={c}>
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {page.data.rows.map((r) => (
                <tr key={r.row}>
                  <th scope="row">{r.row}</th>
                  {page.data!.columns.map((c) => (
                    <td key={c} className={r.values[c] === null ? 'gap' : ''}>
                      {cell(r.values[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      )}
    </Section>
  );
}

export function Correlations({ summary }: { summary: Summary }) {
  const names = summary.correlation_columns.slice(0, 12);
  if (names.length < 2) return null;
  return (
    <Section title="Correlation between number columns">
      <Scroll label="Correlation">
        <table className="grid corr">
          <thead>
            <tr>
              <td />
              {names.map((n) => (
                <th scope="col" key={n}>
                  {n}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {names.map((n, i) => (
              <tr key={n}>
                <th scope="row">{n}</th>
                {names.map((m, j) => {
                  const v = summary.correlations[i]?.[j];
                  return (
                    <td
                      key={m}
                      style={{ background: `color-mix(in srgb, var(--mark) ${Math.round(Math.abs(v ?? 0) * 60)}%, transparent)` }}
                    >
                      {v === null || v === undefined ? '–' : v.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
      {summary.correlation_columns.length > names.length && (
        <p className="hint">First {names.length} of {summary.correlation_columns.length} number columns.</p>
      )}
    </Section>
  );
}
