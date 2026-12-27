// The samples shipped with the app, and the checks made before a file leaves the browser. The server checks again.
import { bytes } from './format';

export const SAMPLES = [
  { file: 'stroke.csv', name: 'Stroke prediction', about: '5,110 rows, rare positive class, gaps in one column.' },
  { file: 'heart.csv', name: 'Heart disease', about: '918 rows, nothing missing, text columns to encode.' },
  { file: 'water_potability.csv', name: 'Water potability', about: '3,276 rows, numbers only, many gaps.' },
];
export const LIMIT = 15 * 1024 * 1024;

export function problemWith(file: File): string {
  if (!/\.(csv|xlsx)$/i.test(file.name)) return 'Choose a CSV or XLSX file.';
  if (!file.size) return 'That file is empty.';
  if (file.size > LIMIT) return `That file is ${bytes(file.size)}. The limit is ${bytes(LIMIT)}.`;
  return '';
}
