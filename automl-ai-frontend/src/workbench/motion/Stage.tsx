// The Workspace's opening picture: the open table as the homepage's core of bricks, one layer for each saved step.
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../../api/client';
import { Button } from '../../app/parts';
import { useCreds, useLoad } from '../../app/hooks';
import { cell, int, plural } from '../../data/format';
import { useSession } from '../../state/session';
import { createStack, type Hit, type Stack } from './stack';
import { fileLayer, MAX_COLUMNS, MAX_LAYERS, nextLayer, SHOWN_ROWS, shownColumns, type TableLayer } from './table';
import { useMotion } from './useMotion';

const seen = new Map<string, TableLayer[]>();

/** The file's first rows, then the same rows after each saved step. Asked for once, one step at a time. */
function useLayers() {
  const creds = useCreds();
  const data = useSession((s) => s.data)!;
  const recipe = useSession((s) => s.recipe);
  const revision = useSession((s) => s.revision);
  const key = `${creds.id}:${revision}`;
  const load = useLoad(async (signal) => {
    if (!recipe) return null;
    const known = seen.get(key);
    if (known) return known;
    const layers = [fileLayer(data.fileName, data.rows, await api.rows(creds, 0, SHOWN_ROWS))];
    for (const [i, step] of recipe.steps.slice(0, MAX_LAYERS - 1).entries()) {
      if (signal.aborted) return null;
      try {
        const x = await api.inspect(creds, { recipe, step_index: i, offset: 0, limit: SHOWN_ROWS, changed_only: false }, signal);
        layers.push(nextLayer(layers[i], step, x));
      } catch (e) {
        if (signal.aborted) throw e;
        break; // a step that cannot run is explained on the Pipeline screen; the layers under it still stand
      }
    }
    if (seen.size > 12) seen.clear();
    seen.set(key, layers);
    return layers;
  }, `${key}:${!!recipe}`);
  return { layers: load.data, error: load.error, steps: recipe?.steps.length ?? 0, key };
}

const SET = { file: 'as uploaded', train: 'training row', test: 'test row', all: 'after this step', new: 'made by this step' } as const;
function read(layers: TableLayer[], hit: Hit | null) {
  if (!hit) return null;
  const layer = layers[hit.layer];
  const row = layer.rows[hit.row];
  const column = shownColumns(layer)[hit.column];
  if (!row || !column || row.v[column] === undefined) return null;
  const which = row.row === null ? 'New row' : `Row ${row.row}`;
  return { where: `${which}, ${column}`, value: cell(row.v[column]), missing: row.v[column] === null, more: row.changed.has(column) ? `${SET[row.part]}, set by this step` : SET[row.part] };
}

function Bricks({ layers }: { layers: TableLayer[] }) {
  const { live } = useMotion();
  const host = useRef<HTMLDivElement>(null);
  const stack = useRef<Stack>(null);
  const goal = useRef(layers.length);
  const wake = useRef<() => void>(() => {});
  const alive = useRef(live);
  const [landed, setLanded] = useState(0);
  const [picked, setPicked] = useState<number | null>(null);
  const chosen = useRef<number | null>(null);
  const [hit, setHit] = useState<Hit | null>(null);
  const top = layers.length;

  useEffect(() => {
    const el = host.current!;
    const control = new AbortController();
    const { signal } = control;
    let raf = 0;
    let last = 0;
    let visible = true;
    let late = 0; // frames in a row that took far too long
    let drag: { x: number; turn: number } | null = null;
    goal.current = layers.length;
    const tick = (now: number) => {
      raf = 0;
      const s = stack.current;
      if (!s || signal.aborted) return;
      const dt = Math.min(0.25, (now - last) / 1000); // by the clock, so a slow machine does not get slow motion
      last = now;
      if (late < 8) late = dt > 0.12 ? late + 1 : 0;
      const moving = alive.current && late < 8; // a machine that cannot keep up gets the finished picture
      const { state } = s;
      let busy = false;
      const gap = goal.current - state.p;
      if (gap) {
        state.p = !moving || gap < 0 ? goal.current : Math.min(goal.current, state.p + dt * 0.85);
        busy = true;
        setLanded(Math.floor(state.p + 0.12));
      }
      state.pull.forEach((v, k) => {
        const d = (chosen.current === k ? 1 : 0) - v;
        if (Math.abs(d) < 0.002) return;
        state.pull[k] += moving ? d * Math.min(1, dt * 7) : d;
        busy = true;
      });
      if (moving && !drag) state.turn += dt * 0.16;
      s.render(moving ? 1 - Math.exp(-dt * 3.2) : 1);
      if ((busy || moving) && visible) raf = requestAnimationFrame(tick);
    };
    const kick = () => {
      if (raf || signal.aborted || !stack.current) return;
      last = performance.now();
      raf = requestAnimationFrame(tick);
    };
    wake.current = kick;
    const watcher = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      if (visible) kick();
    });
    watcher.observe(el);
    void createStack(el, layers, signal).then((s) => {
      if (!s) return;
      stack.current = s;
      el.dataset.ready = 'true';
      kick();
    });
    const on = { signal };
    el.addEventListener('pointerdown', (e) => {
      if (stack.current) drag = { x: e.clientX, turn: stack.current.state.turn };
    }, on);
    addEventListener('pointerup', () => (drag = null), on);
    addEventListener('pointercancel', () => (drag = null), on);
    el.addEventListener('pointermove', (e) => {
      const s = stack.current;
      if (!s) return;
      if (drag) {
        s.state.turn = drag.turn + (e.clientX - drag.x) * 0.008;
        setHit(null);
        kick();
      } else if (e.pointerType !== 'touch') setHit(s.hit(e.clientX, e.clientY));
    }, on);
    el.addEventListener('click', (e) => setHit(stack.current?.hit(e.clientX, e.clientY) ?? null), on);
    el.addEventListener('pointerleave', (e) => e.pointerType !== 'touch' && setHit(null), on);
    return () => {
      control.abort();
      cancelAnimationFrame(raf);
      watcher.disconnect();
      stack.current?.dispose();
      stack.current = null;
    };
  }, [layers]);
  useEffect(() => {
    alive.current = live;
    wake.current();
  }, [live]);

  const pull = (k: number) => {
    chosen.current = chosen.current === k ? null : k;
    setPicked(chosen.current);
    wake.current();
  };
  const build = (to: number, from?: number) => {
    if (stack.current && from !== undefined) stack.current.state.p = from;
    goal.current = to;
    chosen.current = null;
    setPicked(null);
    wake.current();
  };
  const r = read(layers, hit);
  return (
    <>
      <div className="hl-core" ref={host}>
        <p className={`hl-read ${r ? '' : 'is-empty'}`}>
          {r ? <>{r.where} <b className={r.missing ? 'is-gap' : ''}>{r.value}</b> {r.more}</> : 'Point at a brick to read its value'}
        </p>
      </div>
      <div className="hl-side">
        <h2>Every step is a layer</h2>
        <ol reversed className="hl-layers" aria-label="Layers, newest first">
          {layers.map((l, k) => (
            <li key={l.key} className={landed > k ? 'is-in' : ''}>
              <button type="button" aria-pressed={picked === k} onClick={() => pull(k)}>
                <b>{l.name}</b>
                <span>{l.note}</span>
              </button>
            </li>
          )).reverse()}
        </ol>
        <div className="row">
          {live && <Button small onClick={() => build(top, 0)}>Build it again</Button>}
          {top === 1 ? <Link className="btn is-small" to="/pipeline">Add the first step</Link> : <Button small quiet onClick={() => build(landed >= top ? 1 : landed + 1, landed >= top ? 0 : undefined)}>{landed >= top ? 'One layer at a time' : 'Next layer'}</Button>}
        </div>
      </div>
    </>
  );
}

export function Stage() {
  const { layers, error, steps, key } = useLayers();
  if (error) return null; // the screen says so itself if the session is gone; the picture is not worth an alarm
  if (!layers) return <section className="hl-stage is-waiting" aria-label="The table, layer by layer"><p role="status">Reading the first rows…</p></section>;
  const shown = Math.min(SHOWN_ROWS, layers[0].rows.length);
  const wide = Math.max(...layers.map((l) => l.columns.length));
  const balanced = layers.some((l) => l.rows.some((r) => r.part === 'new' || r.row === null));
  return (
    <section className="hl-stage" aria-label="The table, layer by layer">
      <Bricks key={key} layers={layers} />
      <p className="hl-key">
        The first {plural(shown, 'row')}, ten to a ring, one block for each column. {layers.length > 1 && <>A bright brick is a value that step set: <b className="is-train">yellow in a training row</b>, <b className="is-test">blue in a test row</b>.</>} A hole is a missing value.
        {balanced && ' Rows that balancing adds or removes are drawn in proportion.'}
        {wide > MAX_COLUMNS && ` Up to ${MAX_COLUMNS} of ${int(wide)} columns are drawn.`}
        {steps > layers.length - 1 && ` ${plural(steps - layers.length + 1, 'later step')} not drawn.`}
      </p>
    </section>
  );
}
