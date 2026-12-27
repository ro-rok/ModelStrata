import { useLayoutEffect, useRef } from 'react';

/** The marker under the current stop travels there from the last one. */
export function useMarker(path: string, live: boolean) {
  const ref = useRef<HTMLDivElement>(null);
  const last = useRef<DOMRect | null>(null);
  useLayoutEffect(() => {
    const here = ref.current?.querySelector<HTMLElement>('.ps-stop a.active');
    const now = here?.getBoundingClientRect() ?? null;
    const old = last.current;
    last.current = now;
    if (!live || !here || !now || !old || (old.left === now.left && old.width === now.width)) return;
    const from = `translate(${old.left - now.left}px, ${old.top - now.top}px) scale(${old.width / now.width}, ${old.height / now.height})`;
    here.animate([{ transform: from }, { transform: 'none' }], { duration: 420, easing: 'cubic-bezier(0.3, 0.9, 0.25, 1)', pseudoElement: '::before' });
  }, [path, live]);
  return ref;
}
