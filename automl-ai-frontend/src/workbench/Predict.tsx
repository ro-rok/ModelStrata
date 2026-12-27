import { Link } from 'react-router-dom';
import type { FittedModel, Prediction } from '../api/types';
import { usePredictionRows, useScoring, useStudio } from '../app/logic';
import { Button, Empty, Facts, Head, Loading, Notice, Pager, Scroll, Section } from '../app/parts';
import { Expiry } from '../app/Expiry';
import { bytes, int, plural } from '../data/format';
import { SCORE_MEANING } from '../data/metrics';
import { describeStep } from '../data/recipe';
import { ScoreSpread } from './charts';

function Output({ result }: { result: Prediction }) {
  const list = usePredictionRows(result);
  const s = result.summary;
  const prob = result.score_type === 'probability';
  return (
    <Section title="Predictions" aside={<Button primary icon="download" onClick={list.download}>Download CSV</Button>}>
      <Facts items={[['Rows in the file', int(s.rows)], ['Scored', int(s.scored)], ['Not scored', int(s.not_scored)], [`Predicted ${result.positive_class}`, int(s.predicted_positive)], ['With notes', int(s.rows_with_notes)]]} />
      <ScoreSpread result={result} />
      <p className="small">{SCORE_MEANING[result.score_type]}</p>
      {!!s.ignored_columns.length && <p className="small">Not used by the model: <span className="mono">{s.ignored_columns.join(', ')}</span></p>}
      <div className="tbar">
        <label className="field is-inline">
          <span>Show</span>
          <select value={list.only} onChange={(e) => list.show(e.target.value)}>
            <option value="all">All rows</option>
            <option value="not_scored">Rows not scored</option>
            <option value="notes">Rows with notes</option>
          </select>
        </label>
        <Pager offset={list.offset} limit={list.limit} total={list.total} onMove={list.setOffset} />
      </div>
      <Scroll label="Predictions">
        <table className="grid">
          <thead>
            <tr>
              <th scope="col" className="n">Row</th>
              {result.id_columns.map((c) => <th scope="col" key={c}>{c}</th>)}
              <th scope="col">Predicted {result.target}</th>
              <th scope="col" className="n">{prob ? 'Probability' : 'Decision score'}</th>
              <th scope="col">Why not scored, or notes</th>
            </tr>
          </thead>
          <tbody>
            {list.rows.map((r) => (
              <tr key={r.row} className={r.status === 'not_scored' ? 'is-removed' : ''}>
                <th scope="row" className="n">{r.row}</th>
                {r.ids.map((v, i) => <td key={result.id_columns[i]}>{v ?? ''}</td>)}
                <td>{r.label === null ? <span className="warn">not scored</span> : <span className={`ps-answer ${r.positive ? 'is-yes' : ''}`}>{r.label}</span>}</td>
                <td className="n">{r.score === null ? '' : r.score.toFixed(4)}</td>
                <td className="wrap">{[r.reason, ...r.notes].filter(Boolean).join(' ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </Section>
  );
}

/** The same path as training, with nothing left to learn: file, check, fitted steps, model, answers. */
function Line({ model }: { model: FittedModel }) {
  const s = useScoring(model);
  return (
    <>
      <ol className="ps-line">
        <li>
          <h2>New file</h2>
          <form onSubmit={(e) => (e.preventDefault(), s.predict())}>
            <label className="field">
              <span>CSV file with the columns listed here</span>
              <input type="file" accept=".csv" onChange={(e) => s.choose(e.target.files?.[0])} />
            </label>
            <label className="field">
              <span>Row identifier column (optional)</span>
              <input value={s.idColumn} maxLength={200} onChange={(e) => s.setIdColumn(e.target.value)} />
            </label>
            <Button primary type="submit" busy={s.busy} disabled={!s.file}>{s.busy ? 'Scoring…' : 'Predict'}</Button>
          </form>
          <p className="small">Up to {int(s.limits.rows)} rows and {bytes(s.limits.bytes)}.</p>
        </li>
        <li>
          <h2>{plural(model.inputs.length, 'column')} checked</h2>
          <ul className="ps-chips">{model.inputs.map((c) => <li key={c.name}><span>{c.name}</span> <small>{c.kind}</small></li>)}</ul>
          <p className="small">Column order does not matter. Extra columns are ignored and listed.</p>
        </li>
        <li>
          <h2>{plural(model.steps.length, 'fitted step')}</h2>
          <ol className="plain">{model.steps.map((x, i) => <li key={i}>{describeStep(x)} <small className="muted">{plural(x.columns.length, 'column')}</small></li>)}</ol>
          <p className="small">The saved steps are applied as fitted: nothing is learned from this file.</p>
        </li>
        <li className="is-model">
          <h2>{model.model_name}</h2>
          <p>answers {model.target}: <b>{model.positive_class}</b> or <b>{model.negative_class}</b>, with a {model.score_type === 'probability' ? 'probability' : 'decision score'}.</p>
          <p className="small">Held in memory, expires <Expiry model={model} />.</p>
        </li>
      </ol>
      <div className="ps-try">
        <p><b>No file to hand?</b> The {model.target} answers for the test rows are known, and no model learned from them.</p>
        <Button onClick={s.scoreHoldout}>Score the held-out test rows</Button>
        <Button quiet icon="download" onClick={s.downloadHoldout}>Download them</Button>
      </div>
      {s.error && <Notice tone="error">{s.error}</Notice>}
      {s.result && <Output result={s.result} />}
    </>
  );
}

export function PredictPage() {
  const { models, model, minutes, pick, remove } = useStudio();
  if (!models) return <Loading />;
  return (
    <>
      <Head title="Prediction Studio">Score new rows with a fitted pipeline and model.</Head>
      {!model ? (
        <Empty title="No fitted model is available">
          <p>Fitted models live in the server’s memory for up to {minutes} minutes. They are removed when the pipeline or target changes, and when the server restarts or goes to sleep.</p>
          <Link className="btn is-primary" to="/training">Train models</Link>
        </Empty>
      ) : (
        <>
          <fieldset className="ps-switch">
            <legend>Fitted model</legend>
            {models.models.map((m) => (
              <div key={m.model_id} className={m === model ? 'is-on' : ''}>
                <label>
                  <input type="radio" name="model" checked={m === model} onChange={() => pick(m.model_id)} />
                  <b>{m.model_name}</b>
                  <small>ROC-AUC {m.metrics.roc_auc.toFixed(3)}</small>
                  <small>recall {m.metrics.recall.toFixed(3)}, precision {m.metrics.precision.toFixed(3)}</small>
                </label>
                <Button small quiet icon="trash" aria-label={`Delete fitted ${m.model_name}`} onClick={() => void remove(m.model_id)} />
              </div>
            ))}
          </fieldset>
          <Line key={model.model_id} model={model} />
        </>
      )}
    </>
  );
}
