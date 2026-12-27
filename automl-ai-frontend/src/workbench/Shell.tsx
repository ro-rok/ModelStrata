// The header, the route the data takes, and the assistant beside the page.
import { useRef } from 'react';
import { Link } from 'react-router-dom';
import { useMedia } from '../app/hooks';
import { Button } from '../app/parts';
import { plural } from '../data/format';
import { useSession } from '../state/session';
import { Mark } from '../ui/Icon';
import { Route } from './RouteLine';
import type { ShellProps } from './types';
import { AskBox } from './AskBox';
import { useArrivals } from './motion/useArrivals';
import { useMarker } from './motion/useMarker';
import { useMotion } from './motion/useMotion';
import { useAskBox } from './useAskBox';

export function Shell({ path, ready, banner, children }: ShellProps) {
  const data = useSession((s) => s.data);
  const wide = useMedia('(min-width: 1180px)');
  const ask = useAskBox(wide);
  // The Assistant screen is the same conversation at full size.
  // Case studies are reading pages about their own data, not about the open file.
  const boxed = path !== 'assistant' && !path.startsWith('case-studies');
  const motion = useMotion();
  const live = motion.live;
  const frame = useMarker(path, live);
  const main = useRef<HTMLElement>(null);
  useArrivals(main, live);
  return (
    <div ref={frame} className={`app-ui ps is-highlighter ${boxed && wide && ask.open ? 'has-ask' : ''} ${motion.still ? '' : 'is-moving'} ${motion.paused ? 'is-resting' : ''}`}>
      <a className="skip" href="#main">Skip to content</a>
      <header className="ps-top">
        <Link className="ps-brand" to="/" aria-label="ModelStrata, home page"><Mark /> ModelStrata</Link>
        <p title={data?.fileName}>{data ? <><b>{data.fileName}</b> {plural(data.rows, 'row')}</> : 'No dataset open'}</p>
        {!motion.still && <Button small quiet aria-pressed={motion.paused} onClick={motion.toggle}>Pause<span className="hl-word">motion</span></Button>}
      </header>
      <Route path={path} />
      {banner}
      <div className="ps-work">
        <main id="main" ref={main} tabIndex={-1}>{children}</main>
        {boxed && <AskBox path={path} ready={ready} {...ask} />}
      </div>
    </div>
  );
}
