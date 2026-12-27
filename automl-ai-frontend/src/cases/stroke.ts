// The recorded stroke benchmark, shipped with the app so the page needs no server and trains nothing.
import record from './stroke.v1.json';
import type { Benchmark } from './types';

export const stroke = record as unknown as Benchmark;
export const SLUG = 'stroke-leakage';
export const TITLE = 'The 99% Accuracy Illusion — Stroke Prediction and Data Leakage';
