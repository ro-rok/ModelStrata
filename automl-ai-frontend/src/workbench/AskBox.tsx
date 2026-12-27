// The assistant as a box that is always there: a column beside the work on a wide screen, a bar at the foot of a narrow one.
// It is the app's own chat, with the same rules about what is sent.
import { useEffect, useRef } from 'react';
import { Chat } from '../app/Chat';
import { Button } from '../app/parts';
import { useSession } from '../state/session';
import { Icon } from '../ui/Icon';

export function AskBox({ path, ready, open, set }: { path: string; ready: boolean; open: boolean; set: (open: boolean) => void }) {
  const data = useSession((s) => s.data);
  const bar = useRef<HTMLButtonElement>(null);
  const was = useRef(open);
  // Closing hands the keyboard back to the button that opens it again.
  useEffect(() => {
    if (was.current && !open) bar.current?.focus({ preventScroll: true });
    was.current = open;
  }, [open]);
  if (!open)
    return (
      <button ref={bar} type="button" className="ask-bar" aria-expanded={false} onClick={() => set(true)}>
        <Icon name="chat" /> <b>Ask AI</b> <span>about this screen</span>
      </button>
    );
  return (
    <aside className="ask-box" aria-label="Assistant" onKeyDown={(e) => e.key === 'Escape' && set(false)}>
      <div className="ask-head">
        <h2>Ask AI</h2>
        <p>{data ? `About ${data.fileName}` : 'No dataset open'}</p>
        <Button small quiet icon="x" aria-label="Hide assistant" onClick={() => set(false)} />
      </div>
      {ready ? (
        <Chat page={path} />
      ) : (
        <div className="chat">
          <p className="chat-log">Open a dataset and ask what a column, a step or a score means. Nothing is sent until you do.</p>
          <div className="composer">
            <label className="vh" htmlFor="ask">Your question</label>
            <textarea id="ask" rows={2} disabled placeholder="Waiting for a dataset" />
          </div>
        </div>
      )}
    </aside>
  );
}
