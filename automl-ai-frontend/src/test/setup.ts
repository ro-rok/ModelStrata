import '@testing-library/jest-dom/vitest';
import { cleanup } from '@testing-library/react';
import { afterEach, vi } from 'vitest';

// jsdom has no layout, media queries or native dialogs.
window.matchMedia ??= ((query: string) => ({
  matches: false,
  media: query,
  addEventListener: () => {},
  removeEventListener: () => {},
})) as unknown as typeof window.matchMedia;
window.scrollTo = () => {};
Element.prototype.scrollTo = () => {};
Object.assign(SVGElement.prototype, { pauseAnimations: () => {}, unpauseAnimations: () => {} });
globalThis.IntersectionObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof IntersectionObserver;
// As current Chrome does: it returns a promise, which must not leak out of an effect.
Element.prototype.scrollIntoView = (() => Promise.resolve()) as unknown as Element['scrollIntoView'];

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
});
