// Charts are plain SVG and HTML. Colours come from the tokens: --mark for values, --imputed for filled ones.
import { memo, useMemo, type CSSProperties } from 'react';
import { domainOf, histogram } from '../data/frame';
import { int, num } from '../data/format';
import type { Frame } from '../data/types';

const vars = (v: Record<string, string | number>) => v as CSSProperties;

/** Used by the homepage. Filled values are a separate stacked segment, so an estimate never passes as a reading. */
export const Histogram = memo(function Histogram(p: {
  frame: Frame;
  column: string;
  w?: number;
  h?: number;
  bins?: number;
}) {
  const { frame, column, w = 320, h = 120, bins = 16 } = p;
  const { now, lo, hi, top } = useMemo(() => {
    const dom = domainOf([frame], column);
    const now = histogram(frame, column, bins, dom);
    return { now, lo: dom[0], hi: dom[1], top: Math.max(1, ...now.map((b) => b.count)) };
  }, [frame, column, bins]);
  if (!now.length) return <p className="hint">No values to draw.</p>;
  const bw = w / bins;
  const y = (n: number) => (n / top) * (h - 6);
  const filled = now.reduce((n, b) => n + b.filled, 0);
  const total = now.reduce((n, b) => n + b.count, 0);
  return (
    <figure className="hist">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`Distribution of ${column}: ${int(total)} values from ${num(lo)} to ${num(hi)}${filled ? `, ${int(filled)} of them filled in` : ''}.`}
      >
        {now.map((b, i) => {
          const a = y(b.count - b.filled);
          const q = y(b.filled);
          return (
            <g key={i}>
              <title>{`${num(b.from)} to ${num(b.to)}: ${int(b.count)} rows${b.filled ? `, ${int(b.filled)} filled` : ''}`}</title>
              <rect x={i * bw + 1} y={h - a} width={bw - 2} height={a} fill="var(--mark)" />
              {q > 0 && <rect x={i * bw + 1} y={h - a - q} width={bw - 2} height={q} fill="var(--imputed)" />}
            </g>
          );
        })}
        <path d={`M0 ${h - 0.5}H${w}`} stroke="var(--grid)" />
      </svg>
      <figcaption>
        <span>{num(lo)}</span>
        <span>{num(hi)}</span>
      </figcaption>
    </figure>
  );
});

/** A histogram the server has already counted. */
export function Bins({ counts, edges, label }: { counts: number[]; edges: number[]; label: string }) {
  const top = Math.max(1, ...counts);
  return (
    <figure className="bins">
      <div role="img" aria-label={`Distribution of ${label}, from ${num(edges[0])} to ${num(edges[edges.length - 1])}.`}>
        {counts.map((n, i) => (
          <i
            key={i}
            title={`${num(edges[i])} to ${num(edges[i + 1])}: ${int(n)} rows`}
            style={vars({ '--k': n / top })}
          />
        ))}
      </div>
      <figcaption>
        <span>{num(edges[0])}</span>
        <span>{num(edges[edges.length - 1])}</span>
      </figcaption>
    </figure>
  );
}

export function Bars({ items }: { items: { value: string; count: number }[] }) {
  const max = Math.max(1, ...items.map((x) => x.count));
  return (
    <ul className="bars">
      {items.map((x) => (
        <li key={x.value}>
          <span title={x.value}>{x.value}</span>
          <i style={vars({ '--k': x.count / max })} aria-hidden="true" />
          <b>{int(x.count)}</b>
        </li>
      ))}
    </ul>
  );
}

/** Rows are what was true, columns what the model said. */
export function Confusion({ matrix, negative, positive }: { matrix: number[][]; negative: string; positive: string }) {
  const max = Math.max(1, ...matrix.flat());
  const names = [negative, positive];
  const words = [
    ['correct', 'false alarm'],
    ['missed', 'correct'],
  ];
  return (
    <table className="conf">
      <caption>Test rows by true and predicted class</caption>
      <thead>
        <tr>
          <td />
          {names.map((n) => (
            <th scope="col" key={n}>
              Predicted {n}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => (
          <tr key={names[i]}>
            <th scope="row">Actual {names[i]}</th>
            {row.map((n, j) => (
              <td key={j} className={i === j ? 'ok' : 'bad'} style={vars({ '--k': (n / max).toFixed(2) })}>
                <b>{int(n)}</b>
                <small>{words[i][j]}</small>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
