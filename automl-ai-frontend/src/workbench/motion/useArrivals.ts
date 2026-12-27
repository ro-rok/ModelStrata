// Lets the parts of a page arrive as they are reached, and slides an item to its new place when a list changes order.
// The screens know nothing about it: this watches what they put on the page and marks it.
import { useEffect, type RefObject } from 'react';

const ARRIVE =
  '.ps-panel, .sec, .ps-look, .ps-columns, .ps-rank, .ps-flowbox, .ps-explain, .ps-inspect, .hl-stage, .ps-bench, .ps-in, .ps-chain li, .ps-recipe li, .ps-line > li, .ps-switch > div, .ps-try, .ps-node, .bins, .bars, .spread, .flow, .ps-share, .ps-rank li, .empty';
/** Parts whose own marks come in one after another. */
const ROWS = '.bins i, .bars li, .spread > div > span';
const GLIDE = '.ps-canvas li, .ps-rank li, .ps-recipe li, .grid tbody tr';

export function useArrivals(ref: RefObject<HTMLElement | null>, live: boolean) {
  useEffect(() => {
    const root = ref.current;
    if (!live || !root) return;
    const known = new WeakSet<Element>();
    const places = new WeakMap<HTMLElement, { x: number; y: number; in: Element | null }>();
    const waiting = new Set<HTMLElement>();
    const timers = new Set<number>();
    const arrive = (el: HTMLElement, turn: number) => {
      el.style.setProperty('--turn', String(Math.min(turn, 7))); // the last of many should not keep anyone waiting
      el.dataset.in = '';
      // Once it has played the mark goes, or moving the item in a list would play it again.
      const timer = window.setTimeout(() => {
        timers.delete(timer);
        delete el.dataset.in;
      }, 2600);
      timers.add(timer);
    };
    const watcher = new IntersectionObserver(
      (entries) => {
        let turn = 0;
        for (const { target, isIntersecting, boundingClientRect } of entries) {
          const el = target as HTMLElement;
          if (!isIntersecting) continue;
          watcher.unobserve(el);
          waiting.delete(el);
          delete el.dataset.wait;
          if (boundingClientRect.bottom < 0) continue; // jumped over: simply there
          arrive(el, turn++);
        }
      },
      { rootMargin: '100000px 100000px -4% 100000px' },
    );
    const where = (el: HTMLElement) => ({ x: el.offsetLeft, y: el.offsetTop, in: el.offsetParent });
    const scan = (glide: boolean) => {
      for (const el of root.querySelectorAll<HTMLElement>(GLIDE)) {
        const old = places.get(el);
        const now = where(el);
        places.set(el, now);
        if (!glide || !old || old.in !== now.in || (old.x === now.x && old.y === now.y)) continue;
        el.animate([{ transform: `translate(${old.x - now.x}px, ${old.y - now.y}px)` }, { transform: 'none' }], { duration: 520, easing: 'cubic-bezier(0.2, 0.9, 0.25, 1)' });
      }
      let node = 0;
      for (const el of root.querySelectorAll<HTMLElement>(ARRIVE)) {
        if (known.has(el)) continue;
        known.add(el);
        el.querySelectorAll<HTMLElement>(ROWS).forEach((x, i) => x.style.setProperty('--i', String(Math.min(i % 24, 23))));
        // The canvas and the list of fitted models scroll sideways and hide what is outside, so their items come in together.
        if (el.matches('.ps-node, .ps-switch > div')) {
          arrive(el, node++);
          continue;
        }
        el.dataset.wait = '';
        waiting.add(el);
        watcher.observe(el);
      }
    };
    scan(false);
    const changes = new MutationObserver(() => scan(true));
    changes.observe(root, { childList: true, subtree: true });
    const resized = () => scan(false);
    addEventListener('resize', resized);
    return () => {
      changes.disconnect();
      watcher.disconnect();
      removeEventListener('resize', resized);
      timers.forEach(clearTimeout);
      waiting.forEach((el) => delete el.dataset.wait);
    };
  }, [ref, live]);
}
