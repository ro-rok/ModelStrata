import { create } from 'zustand';
import { useMedia } from '../../app/hooks';

const KEY = 'automl-motion';
const read = () => {
  try {
    return localStorage.getItem(KEY) === 'paused';
  } catch {
    return false;
  }
};

const useStore = create<{ paused: boolean; toggle: () => void }>((set, get) => ({
  paused: read(),
  toggle() {
    const paused = !get().paused;
    set({ paused });
    try {
      localStorage.setItem(KEY, paused ? 'paused' : 'moving');
    } catch {
      /* storage blocked: the choice lasts until the page closes */
    }
  },
}));

/** `still`: the system asks for less motion. `paused`: the reader pressed Pause motion. `live`: things may move. */
export function useMotion() {
  const { paused, toggle } = useStore();
  const still = useMedia('(prefers-reduced-motion: reduce)');
  return { still, paused, toggle, live: !still && !paused };
}
