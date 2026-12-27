// Rows as things that can be counted: a wall of bricks for the two sets, and marks that travel where the rows went.
import { useEffect, useRef, type CSSProperties } from 'react';
import { int } from '../../data/format';
import type { Band } from '../charts';
import { MARKS, unitFor } from './units';
import { useMotion } from './useMotion';

const BRICKS = 300;

/** The rows of one set, drawn at the same scale as the other set. Rows a step made are open bricks. */
export function Wall({ rows, made = 0, largest }: { rows: number; made?: number; largest: number }) {
  const unit = unitFor(largest, BRICKS);
  const solid = Math.round((rows - made) / unit);
  const all = Math.max(rows ? 1 : 0, Math.round(rows / unit));
  return (
    <div className="hl-wall">
      <div aria-hidden="true">
        {Array.from({ length: all }, (_, i) => <i key={i} className={i < solid ? '' : 'is-made'} style={{ '--i': i } as CSSProperties} />)}
      </div>
      <p>One brick is {unit === 1 ? 'one row' : `${int(unit)} rows`}{made > 0 && `, open ones synthetic`}</p>
    </div>
  );
}

/** Stops the marks inside a drawing when motion is paused. */
function usePause(live: boolean) {
  const ref = useRef<SVGGElement>(null);
  useEffect(() => {
    const svg = ref.current?.ownerSVGElement;
    if (live) svg?.unpauseAnimations();
    else svg?.pauseAnimations();
  }, [live]);
  return ref;
}

function Mark({ path, seconds, at, className }: { path: string; seconds: number; at: number; className: string }) {
  return (
    <rect x="-4" y="-2" width="8" height="4" className={className}>
      <animateMotion dur={`${seconds}s`} begin={`${(-at * seconds).toFixed(2)}s`} repeatCount="indefinite" path={path} rotate="auto" />
    </rect>
  );
}

/** Test rows on their way from what they were to what the model called them. */
export function Marks({ bands }: { bands: Band[] }) {
  const { still, live } = useMotion();
  const ref = usePause(live);
  const unit = unitFor(bands.reduce((n, b) => n + b.n, 0), MARKS);
  if (still) return null;
  return (
    <g ref={ref} className="hl-marks" aria-hidden="true">
      {bands.flatMap((b, k) => {
        const count = b.n ? Math.max(1, Math.round(b.n / unit)) : 0;
        return Array.from({ length: count }, (_, j) => {
          const lane = ((j * 0.618 + 0.3) % 1) * b.h; // spread over the stream without a pattern
          const [y1, y2] = [b.from + lane, b.to + lane];
          return <Mark key={`${k}-${j}`} className={b.ok ? 'ok' : 'bad'} seconds={7} at={(j + ((j * 0.367 + k * 0.29) % 1) * 0.8) / count} path={`M150 ${y1}C280 ${y1} 280 ${y2} 410 ${y2}`} />;
        });
      })}
    </g>
  );
}

const SPLIT = 'M10 95H90';
const LANES = {
  train: `${SPLIT}C120 95 120 45 150 45H350C380 45 380 95 410 95`,
  test: `${SPLIT}C120 95 120 145 150 145H350C380 145 380 95 410 95`,
};
/** Four rows in five take the upper lane, as in the split the app starts with. */
export function Travellers() {
  const { still, live } = useMotion();
  const ref = usePause(live);
  if (still) return null;
  return (
    <g ref={ref} className="hl-marks" aria-hidden="true">
      {Array.from({ length: 15 }, (_, i) => {
        const set = i % 5 === 2 ? 'test' : 'train';
        return <Mark key={i} className={`is-${set}`} seconds={9} at={i / 15} path={LANES[set]} />;
      })}
    </g>
  );
}
