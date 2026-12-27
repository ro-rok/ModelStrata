import { useEffect, useState } from 'react';
import { toApiError, type ApiError, type Creds } from '../api/client';
import { useSession } from '../state/session';

/** The open session. Screens using this are only drawn while one is ready. */
export function useCreds(): Creds {
  return useSession((s) => s.creds)!;
}

/** Loads something for the screen and reloads it when the key changes. */
export function useLoad<T>(load: (signal: AbortSignal) => Promise<T>, key: string, wait = 0) {
  const [state, setState] = useState<{ key: string; data: T | null; error: ApiError | null }>({
    key: '',
    data: null,
    error: null,
  });
  const [again, setAgain] = useState(0);
  const full = `${key}#${again}`;
  useEffect(() => {
    const control = new AbortController();
    const timer = setTimeout(() => {
      load(control.signal).then(
        (data) => !control.signal.aborted && setState({ key: full, data, error: null }),
        (e) => {
          if (control.signal.aborted) return;
          const error = toApiError(e);
          if (error.kind === 'expired' || error.kind === 'reupload') useSession.getState().fail(error);
          setState({ key: full, data: null, error });
        },
      );
    }, wait);
    return () => {
      clearTimeout(timer);
      control.abort();
    };
    // The key names everything the loader reads.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [full]);
  const loading = state.key !== full;
  return {
    data: state.data,
    error: loading ? null : state.error,
    loading,
    reload: () => setAgain((n) => n + 1),
  };
}

export function useMedia(query: string) {
  const [on, setOn] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const m = matchMedia(query);
    const update = () => setOn(m.matches);
    m.addEventListener('change', update);
    return () => m.removeEventListener('change', update);
  }, [query]);
  return on;
}
