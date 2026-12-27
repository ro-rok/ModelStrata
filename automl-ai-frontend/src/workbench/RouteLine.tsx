import { useEffect, useRef, type ReactNode } from 'react';
import { NavLink } from 'react-router-dom';
import { useNotes } from '../app/logic';
import { int } from '../data/format';
import { useSession } from '../state/session';
import { useStages, type StageState } from './facts';

function Stop({ to, label, note, state, area }: { to: string; label: string; note: ReactNode; state: StageState; area: string }) {
  return (
    <li className={`ps-stop is-${area} is-${state}`}>
      <NavLink to={`/${to}`}>
        <b>{label}</b>
        <span>{note}</span>
      </NavLink>
    </li>
  );
}

/** The navigation is the path the data takes. Every count on it comes from the open session. */
export function Route({ path }: { path: string }) {
  const line = useRef<HTMLOListElement>(null);
  // On a narrow screen the route scrolls, so bring the current stop into it.
  useEffect(() => {
    const here = line.current?.querySelector<HTMLElement>('a.active');
    if (here) line.current!.scrollLeft = here.offsetLeft - 90;
  }, [path]);
  const s = useStages();
  const notes = useNotes();
  const data = useSession((x) => x.data);
  const report = useSession((x) => x.report);
  const job = useSession((x) => x.job);
  const results = useSession((x) => x.results);
  const out = report?.output;
  const trained = !!results && !results.stale;
  return (
    <nav className="ps-route" aria-label="Workbench">
      <ol ref={line}>
        <Stop area="dataset" to="dataset" label="Dataset" state={s.dataset} note={data ? `${int(data.rows)} × ${int(data.schema.length)}` : 'no file open'} />
        <li className="ps-wire is-raw" aria-hidden="true"><i /></li>
        <Stop area="pipeline" to="pipeline" label="Pipeline" state={s.pipeline} note={notes.pipeline || (data ? 'no steps' : 'split and steps')} />
        <li className="ps-wire is-train" aria-hidden="true"><i /><span>{out ? `${int(out.train_rows_after_balancing ?? out.train_rows)} training rows` : 'training rows'}</span></li>
        <Stop area="training" to="training" label="Training" state={s.training} note={s.training === 'now' ? `${job?.current_iteration ?? 0} of ${job?.total_iterations ?? 0}` : trained ? 'fitted' : 'not run'} />
        <li className="ps-wire is-fit" aria-hidden="true"><i /><span>fitted models</span></li>
        <li className="ps-wire is-test" aria-hidden="true"><i /><span>{out ? `${int(out.test_rows)} test rows go around training` : 'test rows go around training'}</span></li>
        <Stop area="evaluation" to="evaluation" label="Evaluation" state={s.evaluation} note={notes.evaluation || 'no results'} />
        <li className="ps-wire is-keep" aria-hidden="true"><i /></li>
        <Stop area="predict" to="predict" label="Prediction Studio" state={s.predict} note={notes.predict || 'no model yet'} />
      </ol>
      <ul className="ps-tools">
        <li><NavLink to="/workspace">Workspace</NavLink></li>
        <li><NavLink to="/recipes">Recipes</NavLink></li>
        <li><NavLink to="/assistant">Assistant</NavLink></li>
        <li><NavLink to="/case-studies">Case Studies</NavLink></li>
      </ul>
    </nav>
  );
}
