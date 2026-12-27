import type { Inspection, Profile, SampleRow } from '../api/types';
import { cell, int, num } from '../data/format';

import { Scroll } from './parts';

const SET = { train: 'Training', test: 'Test', all: 'All rows' } as const;
const STATUS: Record<SampleRow['status'], string> = {
  kept: 'unchanged',
  changed: 'changed',
  removed: 'removed',
  synthetic: 'synthetic',
  duplicate: 'duplicate',
};

const arrow = (a: number, b: number) => (a === b ? int(a) : `${int(a)} → ${int(b)}`);

export function ProfileCell({ p }: { p: Profile | null }) {
  if (!p) return <span className="muted">not present</span>;
  return (
    <>
      {p.distinct === undefined ? (
        <span>
          mean {num(p.mean, 3)} · sd {num(p.std, 3)} · {num(p.min, 2)} to {num(p.max, 2)}
        </span>
      ) : (
        <span>
          {int(p.distinct)} distinct · {p.top?.slice(0, 3).map((t) => `${t.value} (${int(t.count)})`).join(', ')}
        </span>
      )}
      {p.missing > 0 && <span className="warn"> · {int(p.missing)} missing</span>}
    </>
  );
}

/** Columns the step touched first, then as many others as fit. */
function shownColumns(x: Inspection) {
  const touched = new Set([...x.columns_removed, ...x.columns_added, ...Object.keys(x.changed_cells)]);
  const all = [...new Set([...x.sample_columns_before, ...x.sample_columns_after])];
  return [...all.filter((c) => touched.has(c)), ...all.filter((c) => !touched.has(c))].slice(0, 10);
}

export function Sample({ data }: { data: Inspection }) {
  const columns = shownColumns(data);
  return (
    <Scroll label="Rows before and after">
      <table className="grid diff">
        <caption className="vh">Rows before and after this step</caption>
        <thead>
          <tr>
            <th scope="col">Row</th>
            <th scope="col">Set</th>
            <th scope="col">Effect</th>
            {columns.map((c) => (
              <th scope="col" key={c} className={data.columns_added.includes(c) ? 'is-new' : data.columns_removed.includes(c) ? 'is-gone' : ''}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.sample.map((r, i) => (
            <tr key={`${r.row ?? 'new'}-${i}`} className={`is-${r.status}`}>
              <th scope="row">{r.row ?? 'new'}</th>
              <td>{SET[r.partition]}</td>
              <td>{STATUS[r.status]}</td>
              {columns.map((c) => {
                const before = r.before && c in r.before ? r.before[c] : undefined;
                const after = r.after && c in r.after ? r.after[c] : undefined;
                const changed = r.changed.includes(c);
                return (
                  <td key={c} className={changed ? 'is-changed' : ''}>
                    {changed ? (
                      <>
                        <s>{cell(before)}</s> <b>{cell(after)}</b>
                      </>
                    ) : after !== undefined ? (
                      cell(after)
                    ) : before !== undefined ? (
                      <span className="muted">{cell(before)}</span>
                    ) : (
                      ''
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
          {!data.sample.length && (
            <tr>
              <td colSpan={columns.length + 3}>No rows are changed by this step.</td>
            </tr>
          )}
        </tbody>
      </table>
    </Scroll>
  );
}

export function Effect({ data: x }: { data: Inspection }) {
  return (
          <Scroll label="Effect on the data">
            <table className="grid">
              <thead>
                <tr>
                  <th scope="col">Set</th>
                  <th scope="col" className="n">
                    Rows
                  </th>
                  <th scope="col" className="n">
                    Columns
                  </th>
                  <th scope="col" className="n">
                    Missing values
                  </th>
                  <th scope="col" className="n">
                    Positive / negative
                  </th>
                </tr>
              </thead>
              <tbody>
                {x.partitions.map((p) => (
                  <tr key={p.name}>
                    <th scope="row">{SET[p.name]}</th>
                    <td className="n">{arrow(p.rows_before, p.rows_after)}</td>
                    <td className="n">{arrow(p.columns_before, p.columns_after)}</td>
                    <td className="n">{arrow(p.missing_before, p.missing_after)}</td>
                    <td className="n">
                      {p.classes_before && p.classes_after
                        ? `${arrow(p.classes_before.positive, p.classes_after.positive)} / ${arrow(p.classes_before.negative, p.classes_after.negative)}`
                        : '–'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
  );
}

export function Profiles({ data: x }: { data: Inspection }) {
  return (
            <Scroll label="Column profiles">
              <table className="grid">
                <thead>
                  <tr>
                    <th scope="col">Column</th>
                    <th scope="col">Before</th>
                    <th scope="col">After</th>
                  </tr>
                </thead>
                <tbody>
                  {x.profiles.map((p) => (
                    <tr key={p.column}>
                      <th scope="row">{p.column}</th>
                      <td>
                        <ProfileCell p={p.before} />
                      </td>
                      <td>
                        <ProfileCell p={p.after} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
  );
}
