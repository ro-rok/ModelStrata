import { useState } from 'react';

const KEY = 'automl-ask-box';

/** Open by default on a wide screen. Hiding it is remembered. */
export function useAskBox(wide: boolean) {
  const [hidden, setHidden] = useState(() => {
    try {
      return localStorage.getItem(KEY) === 'hidden';
    } catch {
      return false;
    }
  });
  const [sheet, setSheet] = useState(false);
  const set = (open: boolean) => {
    if (!wide) return setSheet(open);
    setHidden(!open);
    try {
      localStorage.setItem(KEY, open ? 'open' : 'hidden');
    } catch {
      /* storage blocked: the choice lasts until the page closes */
    }
  };
  return { open: wide ? !hidden : sheet, set };
}
