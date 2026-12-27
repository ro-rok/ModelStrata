// The pipeline as a canvas. It draws what the engine runs: one split, then one step after another, then the models.
// There are no branches to edit because the engine has none; the two lanes are the two sets of rows.
import { useEffect, useRef, useState, type CSSProperties } from 'react';
import type { Inspection, Recipe, Report, Step } from '../api/types';
import { useInspection, usePipeline, type Pipeline } from '../app/logic';
import { Button, Head, Loading, Notice, Pager } from '../app/parts';
import { Split } from '../app/Split';
import { StepEditor } from '../app/StepEditor';
import { Profiles } from '../app/StepInspector';
import { cell, int, plural } from '../data/format';
import { correctOrder, methodLabel, opInfo } from '../data/recipe';
import { useSession } from '../state/session';
import { learns, partition, reachOf, useStepEffects } from './facts';

type Pick = { kind: 'step' } | { kind: 'split' } | { kind: 'add'; at: number };

const size = (rows: number, columns: number) => `${int(rows)} × ${int(columns)}`;

function Lanes({ train, test, children }: { train: string; test: string; children?: React.ReactNode }) {
  return (
    <li className="ps-link">
      <span className="is-train"><i />{train}</span>
      {children}
      <span className="is-test"><i />{test}</span>
    </li>
  );
}

function Node({ p, s, i, on, onPick }: { p: Pipeline; s: Step; i: number; on: boolean; onPick: () => void }) {
  const reach = reachOf(s);
  const bad = p.errorsOf(s).length > 0;
  const what = learns(s);
  const leak = reach === 'leak';
  const whole = leak || reach === 'early';
  const trains = whole ? 'Runs on every row' : reach === 'train-only' ? 'Changes training rows' : what ? 'Learns, then applies' : 'Applies';
  const tests = leak ? 'Test rows included' : whole ? 'Learns nothing' : reach === 'train-only' ? 'Passes by untouched' : 'Applies only';
  return (
    <li className={`ps-node is-${reach} ${on ? 'is-on' : ''} ${bad && !leak ? 'is-bad' : ''}`}>
      <button type="button" aria-pressed={on} onClick={onPick}>
        <span className="ps-name">
          <b>{opInfo(s.op).label}</b>
          <small>Step {i + 1}</small>
          <em>{[s.method && methodLabel(s.op, s.method), s.columns && plural(s.columns.length, 'column')].filter(Boolean).join(', ') || 'whole training set'}</em>
        </span>
        <span className="ps-port is-train">{trains}</span>
        <span className="ps-port is-test">{tests}</span>
      </button>
      {bad && !leak && <p className="err">{p.errorsOf(s)[0].message}</p>}
    </li>
  );
}

function Plus({ at, on, onPick }: { at: number; on: boolean; onPick: () => void }) {
  return (
    <button type="button" className={`ps-plus ${on ? 'is-on' : ''}`} onClick={onPick} aria-label={`Insert a step at position ${at + 1}`} title="Insert a step here">
      <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M6 1v10M1 6h10" stroke="currentColor" strokeWidth="1.8" /></svg>
    </button>
  );
}

function Diagram({ p, pick, onPick, effects }: { p: Pipeline; pick: Pick; onPick: (x: Pick, step?: Step) => void; effects: (Inspection | undefined)[] }) {
  const { draft, report } = p;
  const data = useSession((s) => s.data!);
  const box = useRef<HTMLDivElement>(null);
  const out = report?.output;
  const first = partition(effects[0], 'train');
  const firstTest = partition(effects[0], 'test');
  const balance = draft.steps.findIndex((s) => s.op === 'resample' && !s.before_split);
  const steps = draft.steps.map((s, i) => ({ s, i }));
  const whole = steps.filter((x) => x.s.before_split);
  const parted = steps.filter((x) => !x.s.before_split);
  useEffect(() => {
    const el = box.current?.querySelector<HTMLElement>('.ps-node.is-on');
    const area = box.current;
    if (el && area) area.scrollTo({ left: el.offsetLeft + el.offsetWidth <= area.clientWidth ? 0 : el.offsetLeft - area.clientWidth / 2 + 100, behavior: 'smooth' });
  }, [p.index, pick.kind, draft.steps.length]);
  // Between the split and the first step the table still has every uploaded column.
  const start = out && !parted.length
    ? { train: size(out.train_rows, out.columns.length), test: size(out.test_rows, out.columns.length) }
    : { train: first ? size(first.rows_before, first.columns_before) : 'training rows', test: firstTest ? size(firstTest.rows_before, firstTest.columns_before) : 'test rows' };
  return (
    <div className="ps-canvas" ref={box} role="region" aria-label="Pipeline canvas, scrollable" tabIndex={0}>
      <ol style={{ '--n': draft.steps.length } as CSSProperties}>
        <li className="ps-end"><b>{data.fileName}</b><span>{size(data.rows, data.schema.length)}</span></li>
        <li className="ps-link is-one"><i /></li>
        {whole.map(({ s, i }) => [
          <Node key={s.id} p={p} s={s} i={i} on={pick.kind === 'step' && i === p.index} onPick={() => onPick({ kind: 'step' }, s)} />,
          <li key={`w${s.id}`} className="ps-link is-one"><i /></li>,
        ])}
        <li className={`ps-node is-split ${pick.kind === 'split' ? 'is-on' : ''} ${whole.length ? 'is-late' : ''}`}>
          <button type="button" aria-pressed={pick.kind === 'split'} onClick={() => onPick({ kind: 'split' })}>
            <span className="ps-name"><b>Split</b><em>{whole.length ? 'too late: rows already prepared' : `stratified, seed ${draft.split.seed}`}</em></span>
            <span className="ps-port is-train">{100 - Math.round(draft.split.test_size * 100)}% training</span>
            <span className="ps-port is-test">{Math.round(draft.split.test_size * 100)}% test</span>
          </button>
        </li>
        {parted.map(({ s, i }, n) => {
          const before = effects[i - 1];
          const [tr, te] = [partition(before, 'train'), partition(before, 'test')];
          return [
            <Lanes key={`w${s.id}`} train={n === 0 ? start.train : tr ? size(tr.rows_after, tr.columns_after) : ' '} test={n === 0 ? start.test : te ? size(te.rows_after, te.columns_after) : ' '}>
              <Plus at={i} on={pick.kind === 'add' && pick.at === i} onPick={() => onPick({ kind: 'add', at: i })} />
            </Lanes>,
            <Node key={s.id} p={p} s={s} i={i} on={pick.kind === 'step' && i === p.index} onPick={() => onPick({ kind: 'step' }, s)} />,
          ];
        })}
        <Lanes
          train={out ? size(out.train_rows_after_balancing ?? out.train_rows, out.columns.length) : ' '}
          test={out ? size(out.test_rows, out.columns.length) : ' '}
        >
          {balance < 0 && <Plus at={draft.steps.length} on={pick.kind === 'add' && pick.at === draft.steps.length} onPick={() => onPick({ kind: 'add', at: draft.steps.length })} />}
        </Lanes>
        <li className="ps-node is-models">
          <div>
            <span className="ps-name"><b>Models</b><em>{report?.trainable ? 'ready for this table' : 'cannot use this yet'}</em></span>
            <span className="ps-port is-train">Fits the models</span>
            <span className="ps-port is-test">Scores them</span>
          </div>
        </li>
      </ol>
    </div>
  );
}

const SETS = { train: 'training', test: 'test', all: 'all' } as const;
function BeforeAfter({ draft, index, revision }: { draft: Recipe; index: number; revision: number }) {
  const v = useInspection(draft, index, revision, 8);
  const x = v.data;
  if (v.error) return <Notice tone="error">{v.error.message}</Notice>;
  if (!x) return <Loading label="Running the steps up to here…" />;
  const touched = new Set([...x.columns_removed, ...x.columns_added, ...Object.keys(x.changed_cells)]);
  const order = (list: string[]) => [...list.filter((c) => touched.has(c)), ...list.filter((c) => !touched.has(c))].slice(0, 6);
  const sides = [
    { name: 'Before', columns: order(x.sample_columns_before), of: 'before' as const },
    { name: 'After', columns: order(x.sample_columns_after), of: 'after' as const },
  ];
  const train = partition(x, 'train')!;
  const test = x.partitions.find((p) => p.name === 'test');
  return (
    <>
      <div className="ps-inspect-h">
        <p>
          {x.mode === 'train_fit' ? 'Anything learned here comes from the training rows only, and is then applied to the test rows unchanged.' : 'No target is set, so this preview uses all rows.'}
          {!!x.synthetic_rows && ` ${int(x.synthetic_rows)} synthetic rows are added to the training set only.`}
          {!!x.duplicated_rows && ` ${int(x.duplicated_rows)} training rows are repeated. Test rows are untouched.`}
        </p>
        <label className="check"><input type="checkbox" checked={v.onlyChanged} onChange={(e) => v.setOnlyChanged(e.target.checked)} /> Only rows this step changes</label>
        <Pager offset={v.offset} limit={v.limit} total={x.sample_total} onMove={v.setOffset} />
      </div>
      <div className="ps-sides" role="region" aria-label="Rows before and after, scrollable" tabIndex={0}>
        {sides.map((side) => {
          const [a, b] = side.of === 'before' ? [train.rows_before, test?.rows_before] : [train.rows_after, test?.rows_after];
          return (
            <div key={side.name} className={`is-${side.of}`}>
              <h3>{side.name} <small>{int(a)} {train.name === 'all' ? 'rows' : 'training'}{b !== undefined && `, ${int(b)} test`}, {plural(side.of === 'before' ? train.columns_before : train.columns_after, 'column')}</small></h3>
              <div className="table-wrap" role="region" aria-label={`${side.name} this step, scrollable`} tabIndex={0}>
                <table className="grid">
                  <thead><tr><th scope="col">Row</th><th scope="col">Set</th>{side.columns.map((c) => <th scope="col" key={c} className={touched.has(c) ? 'is-touched' : ''}>{c}</th>)}{!side.columns.length && <th scope="col">Changed columns</th>}</tr></thead>
                  <tbody>
                    {x.sample.map((r, i) => {
                      const values = r[side.of];
                      return (
                        <tr key={i}>
                          <th scope="row">{r.row ?? 'new'}</th>
                          <td><span className={`ps-set is-${r.partition}`}>{SETS[r.partition]}</span></td>
                          {values && !side.columns.length ? (
                            <td className="muted">{side.of === 'after' ? 'No changed column remains' : 'Not present yet'}</td>
                          ) : values ? (
                            side.columns.map((c) => <td key={c} className={r.changed.includes(c) || x.columns_added.includes(c) ? 'is-hit' : values[c] === null ? 'gap' : ''}>{c in values ? cell(values[c]) : ''}</td>)
                          ) : (
                            <td colSpan={side.columns.length} className="muted">{side.of === 'before' ? (r.status === 'synthetic' ? 'Made by this step' : 'Repeated by this step') : 'Removed by this step'}</td>
                          )}
                        </tr>
                      );
                    })}
                    {!x.sample.length && <tr><td colSpan={side.columns.length + 2}>No rows are changed by this step.</td></tr>}
                  </tbody>
                </table>
              </div>
            </div>
          );
        })}
      </div>
      {(!!x.columns_added.length || !!x.columns_removed.length || !!Object.keys(x.changed_cells).length) && (
        <dl className="ps-diff">
          {!!x.columns_added.length && <div><dt>Columns added</dt><dd>{x.columns_added.join(', ')}</dd></div>}
          {!!x.columns_removed.length && <div><dt>Columns removed</dt><dd>{x.columns_removed.join(', ')}</dd></div>}
          {!!Object.keys(x.changed_cells).length && <div><dt>Cells changed</dt><dd>{Object.entries(x.changed_cells).map(([c, n]) => `${c} ${int(n)}`).join(', ')}</dd></div>}
        </dl>
      )}
      {!!x.profiles.length && <details className="ps-more"><summary>Column profiles before and after</summary><Profiles data={x} /></details>}
    </>
  );
}

const SCOPE = {
  'train-fit': (s: Step) => `Fitted on training rows only: it learns ${learns(s)}. Test rows and new files get the same values, never their own.`,
  both: () => 'Learns nothing from the data. The same rule runs on training rows, test rows and new files.',
  'train-only': () => 'Touches training rows only. Test rows go past it unchanged, and it does not run on new files.',
  'download-only': () => 'For preparing a download only. It depends on row order, so models cannot be trained after it.',
  leak: () => 'Runs before the split, on every row, so the test rows take part. Such a pipeline cannot be saved or trained.',
  early: () => 'Runs before the split. It learns nothing from the rows, so it lets nothing through from the test rows.',
};

function StepPanel({ p, step, i }: { p: Pipeline; step: Step; i: number }) {
  const reach = reachOf(step);
  return (
    <>
      <h2>{opInfo(step.op).label}</h2>
      <p className={`ps-scope is-${reach}`}>{SCOPE[reach](step)}</p>
      <dl className="ps-conf">
        {step.method && <div><dt>Method</dt><dd>{methodLabel(step.op, step.method)}{step.method === 'constant' ? ` “${String(step.value)}”` : ''}</dd></div>}
        {step.columns && <div><dt>{plural(step.columns.length, 'column')}</dt><dd className="ps-chips">{step.columns.map((c) => <span key={c}>{c}</span>)}</dd></div>}
      </dl>
      {p.errorsOf(step).map((e) => <Notice tone="error" key={e.message}>{e.message}</Notice>)}
      {p.warningsOf(step).map((w) => <Notice tone="warn" key={w.message}>{w.message}</Notice>)}
      <div className="row">
        <Button primary onClick={() => p.setEditing(step)} aria-label={`Edit step ${i + 1}`}>Edit</Button>
        <Button icon="left" disabled={!p.canShift(i, -1)} aria-label={`Move step ${i + 1} earlier`} onClick={() => p.shift(i, -1)}>Earlier</Button>
        <Button icon="right" disabled={!p.canShift(i, 1)} aria-label={`Move step ${i + 1} later`} onClick={() => p.shift(i, 1)}>Later</Button>
        <Button icon="trash" aria-label={`Remove step ${i + 1}: ${opInfo(step.op).label}`} onClick={() => p.remove(step)}>Remove</Button>
      </div>
    </>
  );
}

function State({ report, p }: { report: Report | null; p: Pipeline }) {
  if (p.checking) return <p className="ps-state">Checking…</p>;
  if (report?.trainable) return <p className="ps-state is-ok">{p.unsaved ? 'Save to train with this pipeline.' : 'Ready to train.'}</p>;
  return <p className="ps-state is-wait">{report?.blockers[0]?.message ?? report?.errors[0]?.message ?? 'Not trainable yet.'}</p>;
}

function LeakageAudit({ p }: { p: Pipeline }) {
  const found = p.report?.leakage ?? [];
  if (!found.length) return null;
  return (
    <section className="ps-leak" aria-label="Leakage audit">
      <div>
        <h2>Leakage audit: {plural(found.length, 'step')} {found.length === 1 ? 'uses' : 'use'} test rows</h2>
        <ol>
          {found.map((f) => (
            <li key={f.step_id} className={`is-${f.severity}`}>
              <button type="button" onClick={() => p.pick(f.step_id)}>Step {f.step}</button>
              <b>{f.title}</b> <em>{f.severity}</em>
              <p>{f.detail}</p>
            </li>
          ))}
        </ol>
      </div>
      <div className="ps-fix">
        <Button primary onClick={() => p.change({ ...p.draft, steps: correctOrder(p.draft.steps) })}>Apply the correction</Button>
        <p className="small">Moves the split ahead of every step and balancing to the end. Then save and train.</p>
      </div>
    </section>
  );
}

export function PipelinePage() {
  const p = usePipeline();
  const { draft, report } = p;
  const [picked, setPicked] = useState<Pick>({ kind: 'step' });
  const leaking = draft.steps.some((s) => s.before_split);
  const effects = useStepEffects(draft, p.revision, !!report?.ok && !p.checking && !leaking);
  // The canvas opens at its beginning, so the first step is the one described.
  const { pick } = p;
  const opening = useRef(draft.steps[0]?.id);
  useEffect(() => {
    if (opening.current) pick(opening.current);
  }, [pick]);
  const step = draft.steps[p.index];
  const adding = p.editing === 'new' && picked.kind === 'add';
  const choose = (next: Pick, s?: Step) => {
    setPicked(next);
    if (s) p.pick(s.id);
    p.setEditing(next.kind === 'add' ? 'new' : null);
  };
  const done = () => {
    p.setEditing(null);
    setPicked({ kind: 'step' });
  };
  return (
    <>
      <Head title="Pipeline" actions={
        <>
          <Button icon="undo" disabled={!p.canUndo} onClick={() => void p.undo()}>Undo last save</Button>
          <Button onClick={() => choose({ kind: 'add', at: draft.steps.length })}>Add step</Button>
        </>
      }>
        One path, run in this order during training and again, without relearning, on every file you score.
      </Head>
      {p.error && <Notice tone="error">{p.error}</Notice>}
      {p.general.map((e) => <Notice tone="error" key={e.message}>{e.message}</Notice>)}
      <LeakageAudit p={p} />
      <div className="ps-bench">
        <Diagram p={p} pick={picked} onPick={choose} effects={effects} />
        <div className="ps-legend">
          <span className="is-train"><i /> Training rows</span>
          <span className="is-test"><i /> Test rows</span>
          <State report={report} p={p} />
          {p.unsaved && (
            <div className="ps-save" role="region" aria-label="Unsaved changes">
              <p><b>Unsaved changes.</b> {p.hasModels ? 'Saving removes the fitted models.' : 'Training uses the saved pipeline.'}</p>
              <Button small onClick={p.discard} disabled={p.busy}>Discard</Button>
              <Button small primary busy={p.busy} disabled={!p.canSave} onClick={() => void p.save()}>Save pipeline</Button>
            </div>
          )}
        </div>
      </div>
      <div className="ps-below">
        <section className="ps-panel" aria-label="Configuration">
          {adding ? (
            <>
              <h2>New step</h2>
              <StepEditor key={`new${picked.at}`} draft={draft} editing={null} at={picked.at} onCancel={done} onApply={(s) => { p.apply(s, picked.at); setPicked({ kind: 'step' }); }} />
            </>
          ) : p.editing && p.editing !== 'new' ? (
            <>
              <h2>Edit step</h2>
              <StepEditor key={p.editing.id} draft={draft} editing={p.editing} onCancel={done} onApply={p.apply} />
            </>
          ) : picked.kind === 'split' ? (
            <Split draft={draft} report={report} onChange={p.change} />
          ) : step ? (
            <StepPanel p={p} step={step} i={p.index} />
          ) : (
            <>
              <h2>No steps yet</h2>
              <p className="small">The uploaded columns go to the models as they are. Use a plus on the canvas to insert the first step.</p>
            </>
          )}
        </section>
        <section className="ps-inspect" aria-label="Before and after">
          <h2>{step ? `What step ${p.index + 1} does to the rows` : 'Before and after'}</h2>
          {leaking ? (
            <p className="small">Row by row changes are shown once every step runs after the split. Apply the correction to see them.</p>
          ) : step ? (
            <BeforeAfter key={step.id} draft={draft} index={p.index} revision={p.revision} />
          ) : (
            <p className="small">Add a step to see exactly which rows, columns and values it changes.</p>
          )}
        </section>
      </div>
    </>
  );
}
