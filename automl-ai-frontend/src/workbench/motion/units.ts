import { plural } from '../../data/format';

/** The smallest round number of rows per mark that keeps the marks within `most`. */
export function unitFor(rows: number, most: number) {
  for (let power = 1; ; power *= 10) for (const n of [1, 2, 5]) if (rows / (n * power) <= most) return n * power;
}

/** Marks in the picture of where the test rows went. */
export const MARKS = 56;
export const markNote = (rows: number) => `One moving mark is about ${plural(unitFor(rows, MARKS), 'row')}.`;
