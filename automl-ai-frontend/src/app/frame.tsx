// The parts around a screen that say what state the session is in.
import { Component, useEffect, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { useServer } from '../state/server';
import { useSession } from '../state/session';
import { Button, Empty, Head, Loading, Notice } from './parts';

export function Banner() {
  const s = useSession();
  const wake = useServer((x) => x.wake);
  const check = useServer((x) => x.check);
  // Re-read the clock now and then so the expiry warning appears without a reload.
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 60_000);
    return () => clearInterval(t);
  }, []);
  if (wake === 'waking') return <Notice tone="warn">The server is waking up. This can take up to a minute.</Notice>;
  if (wake === 'down')
    return (
      <Notice
        tone="error"
        action={
          <Button small onClick={() => void check().then(() => useSession.getState().open())}>
            Try again
          </Button>
        }
      >
        The server is not answering.
      </Notice>
    );
  if (s.notice)
    return (
      <Notice
        tone="warn"
        action={
          <Button small quiet icon="x" aria-label="Dismiss" onClick={() => s.say('')} />
        }
      >
        {s.notice}
      </Notice>
    );
  const left = s.data ? Date.parse(s.data.expiresAt) - now : Infinity;
  if (left < 864e5)
    return (
      <Notice
        tone="warn"
        action={
          <Button small onClick={() => void s.extend().catch((e) => s.say(s.fail(e)))}>
            Keep for 7 more days
          </Button>
        }
      >
        This dataset is deleted from the server in {left < 36e5 ? 'less than an hour' : `about ${Math.round(left / 36e5)} hours`}.
      </Notice>
    );
  return null;
}

/** What stands in for a screen when there is nothing to show on it yet. */
export function Gate({ children }: { children: ReactNode }) {
  const status = useSession((s) => s.status);
  const error = useSession((s) => s.error);
  const creds = useSession((s) => s.creds);
  const toWorkspace = (
    <Link className="btn is-primary" to="/workspace">
      Open a dataset
    </Link>
  );
  if (status === 'ready') return children;
  if (status === 'expired')
    return (
      <Empty title="This session has ended">
        <p>The server no longer has this dataset. Upload the file again to continue.</p>
        {toWorkspace}
      </Empty>
    );
  if (status === 'reupload')
    return (
      <Empty title="Upload the file again">
        <p>{error}</p>
        {toWorkspace}
      </Empty>
    );
  if (status === 'unreachable')
    return (
      <Empty title="Your session could not be opened">
        <p>{error}</p>
        <Button primary onClick={() => void useSession.getState().open()}>
          Try again
        </Button>
      </Empty>
    );
  if (creds) return <Loading label="Opening your session…" />;
  return (
    <Empty title="No dataset is open">
      <p>Upload a CSV or XLSX file, or open one of the samples.</p>
      {toWorkspace}
    </Empty>
  );
}

/** A fault in one screen must not take the rest of the app with it. */
export class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError = () => ({ failed: true });
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <>
        <Head title="This screen stopped working">Your saved work is on the server. Reload the page.</Head>
        <Button primary onClick={() => location.reload()}>
          Reload
        </Button>
      </>
    );
  }
}

export function NotFound() {
  return (
    <>
      <Head title="This page does not exist">Your dataset and pipeline are unchanged.</Head>
      <Link className="btn is-primary" to="/workspace">
        Go to the workspace
      </Link>
    </>
  );
}
