import { Link } from 'react-router-dom';
import { useTraining } from '../app/logic';
import { Button, Head, Loading, Notice } from '../app/parts';
import { int, plural } from '../data/format';
import { inputs } from './facts';
import { Wall } from './motion/Rows';

export function TrainingPage() {
  const t = useTraining();
  const { catalog, report, job } = t;
  if (!catalog) return t.catalogError ? <Notice tone="error">{t.catalogError}</Notice> : <Loading />;
  const out = report?.output;
  const fitting = out ? (out.train_rows_after_balancing ?? out.train_rows) : 0;
  const active = job && (job.status === 'pending' || job.status === 'running');
  return (
    <>
      <Head title="Training" actions={<Button primary busy={t.busy} disabled={!t.canTrain} onClick={() => void t.train()}>{t.label}</Button>}>
        Every model is fitted on the same training rows and scored on the same held-out rows, with a fixed seed.
      </Head>
      {t.error && <Notice tone="error">{t.error}</Notice>}
      {t.unsaved && <Notice tone="warn" action={<Link className="btn is-small" to="/pipeline">Review</Link>}>The pipeline has unsaved changes. Training uses the saved version.</Notice>}
      {report && !report.trainable && (
        <Notice tone="error" action={<Link className="btn is-small" to="/pipeline">Open pipeline</Link>}>
          {[...report.errors, ...report.blockers].map((b) => <p key={b.message}>{b.message}</p>)}
        </Notice>
      )}
      {active && (
        <div className="progress ps-running" role="status">
          <progress max={100} value={job.progress} aria-label="Training" />
          <span>{job.current_model ? `${job.current_model} (${job.current_iteration} of ${job.total_iterations})` : 'Preparing the data…'}</span>
        </div>
      )}
      {job?.status === 'completed' && <Notice tone="ok" action={<Link className="btn is-small is-primary" to="/evaluation">Compare results</Link>}>Training finished.</Notice>}
      {job?.status === 'failed' && job.error && <Notice tone="error">{job.error.message} {job.error.suggested_action}</Notice>}
      <div className={`ps-fit ${active ? 'is-running' : ''}`}>
        <section className="ps-in is-train" aria-label="Rows used to fit">
          <h2>In</h2>
          <b>{out ? int(fitting) : '–'}</b>
          <p>training rows{!!out?.synthetic_rows && `, ${int(out.synthetic_rows)} of them synthetic`}</p>
          <b>{inputs(report) ?? '–'}</b>
          <p>input columns</p>
          {report?.target && <p className="ps-aim">to predict <strong>{report.target.name} = {report.target.positive_class}</strong></p>}
          {out && <Wall rows={fitting} made={out.synthetic_rows ?? 0} largest={Math.max(fitting, out.test_rows)} />}
        </section>
        <section className="ps-chain" aria-label="Models">
          <div className="sec-h">
            <h2>Fitted one after another</h2>
            <Button small quiet onClick={t.toggleAll}>{t.allOn ? 'Clear' : 'Select all'}</Button>
          </div>
          <ol>
            {catalog.models.map((m) => (
              <li key={m.key} className={`${t.isOn(m.key) ? '' : 'is-out'} ${active && job.current_model === m.name ? 'is-now' : ''}`}>
                <label className="check">
                  <input type="checkbox" checked={t.isOn(m.key)} onChange={(e) => t.toggle(m.key, e.target.checked)} />
                  <b>{m.name}</b>
                </label>
                <span>{m.allows_missing ? 'Accepts gaps' : 'Gaps must be filled'}</span>
                <span className={m.score_type === 'decision' ? 'is-decision' : ''}>{m.score_type === 'probability' ? 'Gives a probability' : 'Gives a decision score'}</span>
                {m.note && <p>{m.note}</p>}
              </li>
            ))}
          </ol>
          <p className="hint">Settings are fixed defaults with no tuning. Limits: {int(catalog.limits.train_rows)} training rows ({int(catalog.limits.svm_rows)} for the support vector machine) and {plural(catalog.limits.features, 'column')}.</p>
        </section>
        <section className="ps-in is-test" aria-label="Rows kept aside">
          <h2>Kept aside</h2>
          <b>{out ? int(out.test_rows) : '–'}</b>
          <p>test rows. No step and no model sees them while it is being fitted. Afterwards every model is scored on the same ones.</p>
          {out && <Wall rows={out.test_rows} made={0} largest={Math.max(fitting, out.test_rows)} />}
        </section>
      </div>
    </>
  );
}
