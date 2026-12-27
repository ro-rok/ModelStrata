import { Link } from 'react-router-dom';
import { fitTime, share, useLeaderboard } from '../app/logic';
import { Button, Empty, Facts, Head, Notice, Scroll, Section } from '../app/parts';
import { int } from '../data/format';
import { METRICS } from '../data/metrics';
import { Confusion } from '../ui/charts';
import { Flow } from './charts';
import { baseline } from './facts';
import { Marks } from './motion/Rows';
import { markNote } from './motion/units';

export function EvaluationPage() {
  const { results, sort, setSort, pick, ordered, failed, best, current, reload } = useLeaderboard();
  if (!results)
    return (
      <>
        <Head title="Evaluation">Held-out results appear here after training.</Head>
        <Empty title="Nothing trained yet"><Link className="btn is-primary" to="/training">Choose models</Link></Empty>
      </>
    );
  const e = results.evaluation;
  const metric = METRICS.find((m) => m.key === sort)!;
  const chance = sort === 'accuracy' ? { at: baseline(e), text: 'always giving the commoner answer' } : sort === 'roc_auc' ? { at: 0.5, text: 'chance' } : null;
  return (
    <>
      <Head title="Evaluation" actions={current?.available_for_prediction && !results.stale ? <Link className="btn is-primary" to="/predict">Use in Prediction Studio</Link> : undefined}>
        Scores on rows no step or model learned from. ROC-AUC and average precision are computed from model scores, not from yes/no answers.
      </Head>
      {results.stale && <Notice tone="warn" action={<Link className="btn is-small" to="/training">Train again</Link>}>The pipeline or target changed after these results. They describe the earlier version.</Notice>}
      {failed.map((r) => <Notice tone="error" key={r.model_id}>{r.model_name} failed: {r.error}</Notice>)}
      {!ordered.length && <Button onClick={reload}>Reload results</Button>}
      {current && (
        <div className="ps-eval">
          <section className="ps-rank" aria-label="Ranking">
            <div className="ps-metrics" role="group" aria-label="Rank by">
              {METRICS.map((m) => <button type="button" key={m.key} aria-pressed={m.key === sort} onClick={() => setSort(m.key)}>{m.label}</button>)}
            </div>
            <p className="small">{metric.note}{chance && <> The line marks {chance.text}, {chance.at.toFixed(3)}.</>}</p>
            <ol>
              {ordered.map((r) => (
                <li key={r.model_id} className={r === current ? 'is-on' : ''}>
                  <button type="button" aria-pressed={r === current} onClick={() => pick(r.model_id)}>
                    <span>{r.model_name}</span>
                    <b>{r.metrics[sort].toFixed(3)}</b>
                    <i><i style={{ width: `${100 * r.metrics[sort]}%` }} />{chance && <u style={{ left: `${100 * chance.at}%` }} />}</i>
                  </button>
                </li>
              ))}
            </ol>
          </section>
          <section className="ps-flowbox" aria-label="Where the test rows ended up">
            <h2>{current.model_name}: where {int(current.test_rows ?? e.test_rows)} test rows ended up</h2>
            {current.confusion_matrix && (
              <>
                <Flow key={current.model_id} inside={(bands) => <Marks bands={bands} />} matrix={current.confusion_matrix} negative={`${e.target} ${e.negative_class}`} positive={`${e.target} ${e.positive_class}`} />
                <p className="ps-key"><span className="ok"><i /> right</span><span className="bad"><i /> wrong</span><span className="note">{markNote(current.confusion_matrix.flat().reduce((a, b) => a + b, 0))}</span></p>
                <Confusion matrix={current.confusion_matrix} negative={e.negative_class} positive={e.positive_class} />
              </>
            )}
            {current.warnings?.map((w) => <Notice tone="warn" key={w}>{w}</Notice>)}
            {!!current.test_rows_unscored && <p className="small">{int(current.test_rows_unscored)} test rows could not be scored by this pipeline and are not counted.</p>}
            {(!current.available_for_prediction || results.stale) && <p className="small">{current.not_kept ?? 'This fitted model is no longer held by the server. Train again to use it.'}</p>}
          </section>
        </div>
      )}
      <Section title="Every measure">
        <Scroll label="Models compared">
          <table className="grid">
            <thead><tr><th scope="col">Model</th>{METRICS.map((m) => <th scope="col" className="n" key={m.key} title={m.note}>{m.label}</th>)}<th scope="col" className="n">Fit time</th></tr></thead>
            <tbody>
              {ordered.map((r) => (
                <tr key={r.model_id} className={r === current ? 'is-on' : ''}>
                  <th scope="row">{r.model_name}</th>
                  {METRICS.map((m) => <td key={m.key} className={`n ${r.metrics[m.key] === best[m.key] ? 'is-best' : ''}`}>{r.metrics[m.key].toFixed(3)}</td>)}
                  <td className="n">{fitTime(r.training_time)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
        <p className="hint">Bold is the best value in its column on this split.</p>
      </Section>
      <Section title="What was measured">
        <Facts items={[
          ['Rows uploaded', int(e.rows_uploaded)],
          ['Without a target', int(e.rows_without_target)],
          ['Training rows', `${int(e.train_rows)} (${int(e.train_positive)} positive)`],
          ['Used to fit', `${int(e.train_rows_used)} (${int(e.train_positive_used)} positive)`],
          ['Synthetic, training only', int(e.synthetic_rows)],
          ['Test rows', `${int(e.test_rows)} (${int(e.test_positive)} positive)`],
          ['Test rows not scored', int(e.test_rows_unscored)],
          ['Input columns', int(e.features)],
          ['Seed', String(e.seed)],
        ]} />
        <p className="small">
          One stratified split, no cross-validation: small gaps between models can be chance. The positive class is “{e.positive_class}” of {e.target}, {share(e.test_positive, e.test_rows)} of test rows,
          so always giving the commoner answer would already score {(100 * baseline(e)).toFixed(1)}% accuracy. Accuracy, precision, recall and F1 use each model’s own yes/no answer.
        </p>
      </Section>
    </>
  );
}
