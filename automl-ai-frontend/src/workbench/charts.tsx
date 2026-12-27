// Charts for the design previews. Every one draws values the server returned; colours come from each design's tokens.
import type { ReactNode } from 'react';
import type { Prediction, Summary } from '../api/types';

import { int, num } from '../data/format';

/** The shape of one column: counted bins for numbers, the commonest values for text. */
export function Shape({ name, summary, w = 120, h = 28 }: { name: string; summary: Summary; w?: number; h?: number }) {
  const hist = summary.histograms[name];
  const top = summary.categorical_summary[name]?.top_values.slice(0, 8);
  const bars = hist
    ? hist.counts.map((n, i) => ({ n, title: `${num(hist.edges[i])} to ${num(hist.edges[i + 1])}: ${int(n)} rows` }))
    : (top ?? []).map((t) => ({ n: t.count, title: `${t.value}: ${int(t.count)} rows` }));
  if (!bars.length) return <span className="muted">–</span>;
  const max = Math.max(1, ...bars.map((b) => b.n));
  const slot = w / (hist ? bars.length : Math.max(bars.length, 5));
  const gap = hist ? 1 : Math.min(5, slot * 0.3);
  return (
    <svg className={`shape ${hist ? '' : 'is-text'}`} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" role="img" aria-label={hist ? `Distribution of ${name}` : `Commonest values of ${name}`}>
      {bars.map((b, i) => (
        <rect key={i} x={i * slot} y={h - Math.max(1, (b.n / max) * h)} width={slot - gap} height={Math.max(1, (b.n / max) * h)}>
          <title>{b.title}</title>
        </rect>
      ))}
    </svg>
  );
}

/** One stream of a Flow: `n` rows leaving at height `from` and arriving at `to`, `h` thick. */
export interface Band {
  n: number;
  from: number;
  to: number;
  h: number;
  ok: boolean;
  title: string;
}

/** The confusion matrix as a flow: what each test row really was, and what the model called it. A look may draw inside the streams. */
export function Flow({ matrix, negative, positive, inside }: { matrix: number[][]; negative: string; positive: string; inside?: (bands: Band[]) => ReactNode }) {
  const [[tn, fp], [fn, tp]] = matrix;
  const total = tn + fp + fn + tp || 1;
  const [W, H, GAP] = [560, 250, 26];
  const k = (H - GAP) / total;
  const left = { p: 0, n: (tp + fn) * k + GAP };
  const right = { p: 0, n: (tp + fp) * k + GAP };
  const band = (from: number, to: number, n: number, ok: boolean, title: string): Band => ({ n, from, to, h: n * k, ok, title });
  const shape = ({ from: y1, to: y2, h }: Band) => `M150 ${y1}C280 ${y1} 280 ${y2} 410 ${y2}V${y2 + h}C280 ${y2 + h} 280 ${y1 + h} 150 ${y1 + h}Z`;
  const bands = [
    band(left.p, right.p, tp, true, `${int(tp)} ${positive} rows found`),
    band(left.p + tp * k, right.n, fn, false, `${int(fn)} ${positive} rows missed`),
    band(left.n, right.p + tp * k, fp, false, `${int(fp)} ${negative} rows called ${positive}`),
    band(left.n + fp * k, right.n + fn * k, tn, true, `${int(tn)} ${negative} rows correct`),
  ];
  const side = (x: number, y: number, n: number, anchor: 'start' | 'end', word: string, name: string) => (
    <g>
      <rect x={x} y={y} width="8" height={Math.max(1, n * k)} className="post" />
      <text x={anchor === 'end' ? x - 12 : x + 20} y={y + (n * k) / 2 - 3} textAnchor={anchor} className="big">{int(n)}</text>
      <text x={anchor === 'end' ? x - 12 : x + 20} y={y + (n * k) / 2 + 15} textAnchor={anchor}>{`${word} ${name}`}</text>
    </g>
  );
  return (
    <svg className="flow" viewBox={`0 -22 ${W} ${H + 40}`} role="img" aria-label={bands.map((b) => b.title).join(', ')}>
      {bands.map((b) => b.n > 0 && (
        <path key={b.title} d={shape(b)} className={b.ok ? 'ok' : 'bad'}>
          <title>{b.title}</title>
        </path>
      ))}
      {inside?.(bands)}
      {side(142, left.p, tp + fn, 'end', 'really', positive)}
      {side(142, left.n, tn + fp, 'end', 'really', negative)}
      {side(410, right.p, tp + fp, 'start', 'called', positive)}
      {side(410, right.n, tn + fn, 'start', 'called', negative)}
    </svg>
  );
}

/** How the returned scores spread, split by the answer the model gave. */
export function ScoreSpread({ result }: { result: Prediction }) {
  const scores = result.rows.filter((r) => r.score !== null).map((r) => ({ s: r.score!, yes: r.positive === true }));
  if (scores.length < 2) return null;
  const prob = result.score_type === 'probability';
  const lo = prob ? 0 : Math.min(...scores.map((x) => x.s));
  const hi = prob ? 1 : Math.max(...scores.map((x) => x.s));
  const N = 20;
  const bins = Array.from({ length: N }, () => ({ yes: 0, no: 0 }));
  for (const { s, yes } of scores) bins[Math.min(N - 1, Math.max(0, Math.floor(((s - lo) / (hi - lo || 1)) * N)))][yes ? 'yes' : 'no']++;
  const max = Math.max(...bins.map((b) => b.yes + b.no));
  const at = (i: number) => (lo + (i / N) * (hi - lo)).toFixed(2);
  return (
    <figure className="spread">
      <figcaption>
        <b>{prob ? 'Probabilities' : 'Decision scores'} returned</b>
        <span><i className="yes" /> predicted {result.positive_class}</span>
        <span><i className="no" /> predicted {result.negative_class}</span>
      </figcaption>
      <div role="img" aria-label={`${prob ? 'Probabilities' : 'Decision scores'} of ${scores.length} scored rows, from ${at(0)} to ${at(N)}`}>
        {bins.map((b, i) => (
          <span key={i} title={`${at(i)} to ${at(i + 1)}: ${b.yes} ${result.positive_class}, ${b.no} ${result.negative_class}`}>
            {b.yes > 0 && <i className="yes" style={{ height: `${(100 * b.yes) / max}%` }} />}
            {b.no > 0 && <i className="no" style={{ height: `${(100 * b.no) / max}%` }} />}
          </span>
        ))}
      </div>
      <p><span>{at(0)}</span><span>{at(N)}</span></p>
    </figure>
  );
}
