import { describe, expect, it } from 'vitest';
import type { Inspection, RowPage, Step } from '../api/types';
import { bricksOf, fileLayer, nextLayer, sayEffect } from '../workbench/motion/table';
import { unitFor } from '../workbench/motion/units';

const page: RowPage = {
  total: 1000,
  offset: 0,
  columns: ['age', 'city', 'label'],
  rows: [
    { row: 0, values: { age: 20, city: 'a', label: 'no' } },
    { row: 1, values: { age: null, city: 'b', label: 'yes' } },
    { row: 2, values: { age: 60, city: 'a', label: 'no' } },
  ],
};
const part = (name: 'train' | 'test', before: number, after = before, missing = 0): Inspection['partitions'][number] => ({
  name, rows_before: before, rows_after: after, columns_before: 3, columns_after: 3, missing_before: missing, missing_after: 0, classes_before: null, classes_after: null,
});
const inspected = (patch: Partial<Inspection>): Inspection => ({
  step_id: 's1', op: 'impute', mode: 'train_fit', offset: 0, limit: 100, warnings: [], partitions: [part('train', 800, 800, 7), part('test', 200, 200, 2)],
  columns_added: [], columns_removed: [], rows_removed: 0, rows_added: 0, changed_cells: {}, profiles: [], sample_columns_before: [], sample_columns_after: [], sample: [], sample_total: 0, ...patch,
});
const file = fileLayer('toy.csv', page.total, page);
const fill: Step = { id: 's1', op: 'impute', method: 'median', columns: ['age'] };
const filled = nextLayer(file, fill, inspected({
  changed_cells: { age: 9 },
  sample: [
    { row: 0, partition: 'train', status: 'kept', before: { age: 20 }, after: { age: 20 }, changed: [] },
    { row: 1, partition: 'test', status: 'changed', before: { age: null }, after: { age: 40 }, changed: ['age'] },
    { row: 2, partition: 'train', status: 'kept', before: { age: 60 }, after: { age: 60 }, changed: [] },
  ],
}));

describe('the open table as layers', () => {
  it('counts the whole file and leaves a hole where a value is missing', () => {
    expect(file.note).toBe('1,000 rows, 3 columns');
    expect(bricksOf(file)).toHaveLength(8);
  });
  it('marks only what a step changed, in the set the row belongs to', () => {
    expect(filled.note).toBe('9 gaps filled');
    const hot = bricksOf(filled).filter((b) => b.changed);
    expect(hot).toEqual([expect.objectContaining({ part: 'test', slot: 1, column: 0, level: 0.5 })]);
    expect(filled.rows[1].v).toEqual({ age: 40, city: 'b', label: 'yes' });
  });
  it('replaces encoded columns, and never guesses a value the server did not send', () => {
    const step: Step = { id: 's2', op: 'encode', method: 'onehot', columns: ['city'] };
    const x = inspected({
      partitions: [part('train', 800), part('test', 200)], columns_removed: ['city'], columns_added: ['city_a', 'city_b'],
      sample: [0, 1, 2].map((row) => ({ row, partition: 'train' as const, status: 'kept' as const, before: {}, after: { city_a: row % 2 }, changed: [] })),
    });
    const layer = nextLayer(filled, step, x);
    expect(layer.note).toBe('1 column became 2');
    expect(layer.columns).toEqual(['age', 'label', 'city_a', 'city_b']);
    expect(layer.rows[0].v).toMatchObject({ age: 20, city_a: 0 });
    expect(layer.rows[0].v.city_b).toBeUndefined();
  });
  it('drops the rows a step removed', () => {
    const x = inspected({ rows_removed: 9, sample: [{ row: 0, partition: 'train', status: 'kept', before: {}, after: {}, changed: [] }, { row: 1, partition: 'test', status: 'removed', before: {}, after: null, changed: [] }] });
    const layer = nextLayer(file, { id: 's1', op: 'drop_missing_rows', columns: ['age'] } as Step, x);
    expect(layer.note).toBe('9 rows removed');
    expect(layer.rows.map((r) => r.row)).toEqual([0]);
  });
  it('draws balanced rows in proportion, and gives rows no number when the server does not say which stayed', () => {
    const step: Step = { id: 's3', op: 'resample', method: 'smote' } as Step;
    const made = Array.from({ length: 100 }, () => ({ row: null, partition: 'train' as const, status: 'synthetic' as const, before: null, after: { age: 1 }, changed: [] }));
    const more = nextLayer(filled, step, inspected({ rows_added: 400, synthetic_rows: 400, sample: made }));
    expect(more.note).toBe('400 training rows made');
    expect(more.rows.filter((r) => r.part === 'new')).toHaveLength(1); // two training rows shown, half as many again made
    const fewer = nextLayer(filled, { ...step, method: 'random_undersample' }, inspected({ rows_removed: 400, partitions: [part('train', 800, 400), part('test', 200)] }));
    expect(fewer.rows.map((r) => [r.part, r.row])).toEqual([['train', null], ['test', 1]]);
  });
  it('says when nothing changed', () => expect(sayEffect(inspected({ partitions: [part('train', 8)] }))).toBe('nothing changed'));
  it('picks a round number of rows for one mark', () => expect([40, 1022, 7778].map((n) => unitFor(n, 56))).toEqual([1, 20, 200]));
});
