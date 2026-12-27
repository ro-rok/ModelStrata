// The open dataset as layers: the file at the base, then the table after each saved step, as the server's own inspection
// reports it. The first rows of the file stand for the rest. A value the server did not send is never guessed.
import type { Inspection, RowPage, Step } from '../../api/types';
import { int, isMissing, plural } from '../../data/format';
import { describeStep, opInfo } from '../../data/recipe';
import type { Cell } from '../../data/types';

/** What the server allows for one inspection. */
export const SHOWN_ROWS = 100;
export const MAX_COLUMNS = 40;
export const MAX_LAYERS = 8;
const RING = 10;

export type Part = 'file' | 'train' | 'test' | 'all' | 'new';
export interface LayerRow {
  /** Row number in the uploaded file. A row a step made has none. */
  row: number | null;
  part: Part;
  v: Record<string, Cell | undefined>;
  changed: Set<string>;
}
export interface TableLayer {
  key: string;
  name: string;
  note: string;
  columns: string[];
  rows: LayerRow[];
}
export interface Brick {
  column: number;
  ring: number;
  slot: number;
  part: Part;
  changed: boolean;
  /** Where the value stands within its column, 0 to 1. It only sets brightness. */
  level: number;
}

export function fileLayer(name: string, total: number, page: RowPage): TableLayer {
  return {
    key: 'file',
    name,
    note: `${plural(total, 'row')}, ${plural(page.columns.length, 'column')}`,
    columns: page.columns,
    rows: page.rows.slice(0, SHOWN_ROWS).map((r) => ({ row: r.row, part: 'file', v: r.values, changed: new Set() })),
  };
}

const list = (names: string[]) => (names.length > 2 ? plural(names.length, 'column') : names.join(' and '));

/** What the step did, in the numbers the server counted over every row. */
export function sayEffect(x: Inspection): string {
  if (x.synthetic_rows) return `${int(x.synthetic_rows)} training rows made`;
  if (x.duplicated_rows) return `${int(x.duplicated_rows)} training rows repeated`;
  if (x.rows_removed) return `${plural(x.rows_removed, 'row')} removed`;
  const [out, into] = [x.columns_removed, x.columns_added];
  if (out.length && into.length) return `${plural(out.length, 'column')} became ${int(into.length)}`;
  if (out.length) return `${list(out)} removed`;
  if (into.length) return `${list(into)} added`;
  const gaps = x.partitions.reduce((n, p) => n + p.missing_before - p.missing_after, 0);
  if (gaps > 0) return `${plural(gaps, 'gap')} filled`;
  const cells = Object.values(x.changed_cells).reduce((a, b) => a + b, 0);
  return cells ? `${plural(cells, 'value')} changed` : 'nothing changed';
}

/** The table after one more step. `x` is that step inspected from the first row, unchanged rows included. */
export function nextLayer(below: TableLayer, step: Step, x: Inspection): TableLayer {
  const layer = { key: step.id, name: step.method ? describeStep(step) : opInfo(step.op).label, note: sayEffect(x) };
  const seen = new Map(x.sample.map((r) => [r.row, r]));
  if (step.op === 'resample') {
    // The server lists the rows balancing makes or removes, not which of the rows shown here are among them, so both are
    // drawn at the scale of the rows already there, and removed ones leave rows without a number.
    const train = x.partitions.find((p) => p.name === 'train');
    const here = below.rows.filter((r) => r.part === 'train').length;
    const share = train?.rows_before ? here / train.rows_before : 0;
    const same = below.rows.map((r) => ({ ...r, changed: new Set<string>() }));
    if (x.rows_removed) {
      let left = Math.round(train!.rows_after * share);
      const rows = same.flatMap((r) => (r.part !== 'train' ? [r] : left-- > 0 ? [{ ...r, row: null, v: {} }] : []));
      return { ...layer, columns: below.columns, rows };
    }
    const made = x.sample.filter((r) => r.status === 'synthetic' || r.status === 'duplicate');
    const added = made.slice(0, Math.round(x.rows_added * share)).map((r): LayerRow => ({ row: r.row, part: 'new', v: r.after ?? {}, changed: new Set() }));
    return { ...layer, columns: below.columns, rows: [...same, ...added] };
  }
  const gone = new Set(x.columns_removed);
  const columns = [...below.columns.filter((c) => !gone.has(c)), ...x.columns_added];
  const rows = below.rows.flatMap((old): LayerRow[] => {
    const r = seen.get(old.row);
    if (!r?.after) return []; // removed by this step, or left out of the split because it has no target
    const v: LayerRow['v'] = {};
    for (const c of columns) v[c] = c in r.after ? r.after[c] : r.changed.includes(c) || x.columns_added.includes(c) ? undefined : old.v[c];
    return [{ row: old.row, part: r.partition, v, changed: new Set([...r.changed, ...x.columns_added]) }];
  });
  return { ...layer, columns, rows };
}

function levels(layer: TableLayer, column: string): (v: Cell | undefined) => number {
  const known = layer.rows.map((r) => r.v[column]).filter((v) => !isMissing(v));
  if (known.every((v) => typeof v === 'number')) {
    const [lo, hi] = [Math.min(...known), Math.max(...known)];
    return (v) => (isMissing(v) || hi === lo ? 0.5 : (Number(v) - lo) / (hi - lo));
  }
  const kinds = [...new Set(known.map(String))].sort();
  return (v) => (isMissing(v) || kinds.length < 2 ? 0.5 : kinds.indexOf(String(v)) / (kinds.length - 1));
}

export const shownColumns = (layer: TableLayer) => layer.columns.slice(0, MAX_COLUMNS);
export const rings = (layer: TableLayer) => Math.max(1, Math.ceil(layer.rows.length / RING));
export const SLOTS = RING;

/** One brick for each cell that has a value. A missing value leaves a hole; one the server did not send is still a brick. */
export function bricksOf(layer: TableLayer): Brick[] {
  const columns = shownColumns(layer);
  return columns.flatMap((name, column) => {
    const level = levels(layer, name);
    return layer.rows.flatMap((r, i): Brick[] =>
      r.v[name] === null
        ? []
        : [{ column, ring: Math.floor(i / RING), slot: i % RING, part: r.part, changed: r.changed.has(name), level: level(r.v[name]) }],
    );
  });
}
