// The stroke case study: what was done, what is wrong with it, the correction, and the figures for both.
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { api, saveBlob, toApiError } from '../api/client';
import type { Audit, Step } from '../api/types';
import { Button, Facts, Head, Notice, Scroll } from '../app/parts';
import { int } from '../data/format';
import { correctOrder, describeStep } from '../data/recipe';
import { Bars, Confusion } from '../ui/charts';
import { reachOf } from '../workbench/facts';
import { useOpenInWorkbench } from './open';
import { stroke, SLUG, TITLE } from './stroke';
import { recipeOf, type LiveRun, type Measure, type Order, type Outcome } from './types';

const { data, composition, results, pipelines, config } = stroke;
const SAMPLE = { file: data.file, rows: data.rows };

const ORDERS: { key: Order; label: string; note: string }[] = [
  { key: 'contaminated', label: 'Contaminated', note: 'as reported' },
  { key: 'untouched', label: 'Same faulty order', note: 'on real unseen rows' },
  { key: 'corrected', label: 'Corrected', note: 'on real unseen rows' },
];
const MEASURES: { key: Measure; label: string }[] = [
  { key: 'roc_auc', label: 'ROC-AUC' },
  { key: 'average_precision', label: 'PR-AUC' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1', label: 'F1' },
  { key: 'accuracy', label: 'Accuracy' },
];

const percent = (a: number, b: number) => `${((100 * a) / b).toFixed(1)}%`;
const download = (name: keyof typeof pipelines) =>
  saveBlob(
    new Blob([JSON.stringify(pipelines[name].recipe, null, 2)], { type: 'application/json' }),
    `${SLUG}-${name}${name === 'incorrect' ? '-educational-only' : ''}.recipe.json`,
  );

function PipelineList({ steps }: { steps: Step[] }) {
  const whole = steps.filter((s) => s.before_split);
  const parted = steps.filter((s) => !s.before_split);
  const item = (s: Step) => (
    <li key={s.id} className={`is-${reachOf(s)}`}>
      <b>{describeStep(s)}</b>
      <span>
        {reachOf(s) === 'leak' ? 'on every row, test rows included' : s.before_split ? 'on every row, learns nothing' : s.op === 'resample' ? 'training rows only' : (s.columns?.join(', ') ?? '')}
      </span>
    </li>
  );
  return (
    <div className="ps-recipe">
      <ol>
        {whole.map(item)}
        <li className="is-splitline">Split: stratified, {Math.round(config.test_size * 100)}% test</li>
        {parted.map(item)}
      </ol>
    </div>
  );
}

function AuditResult({ audit, live }: { audit: Audit; live: boolean }) {
  return (
    <div role="status" aria-label="Audit result">
      <p>
        <span className={`ps-tag ${audit.passed ? 'is-ok' : ''}`}>{audit.passed ? 'Passed' : `${audit.findings.length} findings`}</span>{' '}
        <small>{live ? 'Live: checked just now by the server.' : 'Recorded with the benchmark.'}</small>
      </p>
      <ul className="plain">
        {audit.findings.map((f) => (
          <li key={f.step_id}>
            <b>Step {f.step}: {f.title}.</b> <span className="ps-tag">{f.severity}</span> {f.detail}
          </li>
        ))}
        {audit.checks.map((c) => (
          <li key={c.label}>{c.passed ? 'Passed' : 'Failed'}: {c.label.toLowerCase()}</li>
        ))}
      </ul>
      <p className="small">{audit.scope}</p>
    </div>
  );
}

function Pipelines() {
  const workbench = useOpenInWorkbench(SAMPLE);
  const incorrect = pipelines.incorrect.recipe;
  const [fixed, setFixed] = useState(false);
  const [checked, setChecked] = useState<Audit | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState('');
  const shown = fixed ? correctOrder(incorrect.steps) : incorrect.steps;
  const audit = checked ?? (fixed ? pipelines.corrected.audit : pipelines.incorrect.audit);
  const run = async () => {
    setChecking(true);
    setError('');
    try {
      setChecked(await api.auditRecipe({ ...recipeOf(incorrect), steps: shown }));
    } catch (e) {
      setError(toApiError(e).message);
    } finally {
      setChecking(false);
    }
  };
  return (
    <>
      <section className="ps-panel" aria-labelledby="pipelines">
        <h2 id="pipelines">3. The two pipelines</h2>
        <div className="ps-pair">
          <section aria-label="Incorrect pipeline">
            <h3>{fixed ? 'Original pipeline, correction applied' : 'Original order'} {!fixed && <span className="ps-tag">Educational only</span>}</h3>
            <PipelineList steps={shown} />
            <div className="row">
              <Button busy={workbench.busy === 'incorrect'} disabled={workbench.blocked} onClick={() => void workbench.open('incorrect', recipeOf(incorrect), false)}>
                Open the incorrect pipeline
              </Button>
              <Button quiet icon="download" onClick={() => download('incorrect')}>Recipe</Button>
            </div>
          </section>
          <section aria-label="Corrected pipeline">
            <h3>Corrected order <span className="ps-tag is-ok">Split first</span></h3>
            <PipelineList steps={pipelines.corrected.recipe.steps} />
            <div className="row">
              <Button primary busy={workbench.busy === 'corrected'} disabled={workbench.blocked} onClick={() => void workbench.open('corrected', recipeOf(pipelines.corrected.recipe), true)}>
                Open the corrected pipeline
              </Button>
              <Button icon="download" onClick={() => download('corrected')}>Export corrected recipe</Button>
            </div>
          </section>
        </div>
        {workbench.error && <Notice tone="error">{workbench.error}</Notice>}
        <p className="small">
          Opening loads the stroke sample as your dataset. The incorrect pipeline arrives as an unsaved draft: the workbench
          draws it and names the leaking steps, and will not save or train it.
        </p>
      </section>
      <section className="ps-panel" aria-labelledby="audit">
        <h2 id="audit">4. The leakage audit</h2>
        <AuditResult audit={audit} live={!!checked} />
        <div className="row">
          <Button busy={checking} onClick={() => void run()}>Run the audit</Button>
          <Button primary={!fixed} onClick={() => { setFixed(!fixed); setChecked(null); }}>
            {fixed ? 'Show the original order' : 'Apply the correction'}
          </Button>
        </div>
        {error && <Notice tone="error">{error}</Notice>}
      </section>
    </>
  );
}

function Results() {
  const [measure, setMeasure] = useState<Measure>('roc_auc');
  const [model, setModel] = useState('random_forest');
  const label = MEASURES.find((m) => m.key === measure)!.label;
  const picked = results[model];
  return (
    <section className="ps-panel" aria-labelledby="results">
      <h2 id="results">5. Results, side by side</h2>
      <p className="small">
        Recorded figures: mean ± standard deviation over {config.seeds.length} splits. The contaminated column and the other
        two are <b>not measured on the same rows</b>: compare the last two with each other, not with the first.
      </p>
      <div className="ps-metrics" role="group" aria-label="Measure">
        {MEASURES.map((m) => (
          <button type="button" key={m.key} aria-pressed={m.key === measure} onClick={() => setMeasure(m.key)}>{m.label}</button>
        ))}
      </div>
      <Scroll label={`${label} by model and pipeline`}>
        <table className="grid">
          <caption className="small">{label} by model</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              {ORDERS.map((o) => (
                <th scope="col" className={`n is-${o.key}`} key={o.key}>{o.label}<br /><small>{o.note}</small></th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(results).map(([key, r]) => (
              <tr key={key} className={key === model ? 'is-on' : ''}>
                <th scope="row"><button type="button" aria-pressed={key === model} onClick={() => setModel(key)}>{r.name}</button></th>
                {ORDERS.map((o) => (
                  <td key={o.key} className={`n is-${o.key}`}>
                    {r[o.key].mean[measure].toFixed(3)} <small>± {r[o.key].std[measure].toFixed(3)}</small>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
      <h3>{picked.name}: confusion matrices on split seed {config.reference_seed}</h3>
      <p className="hint">Choose a model in the table. Yes or no is each model’s own answer, with no threshold tuning.</p>
      <div className="ps-three">
        {ORDERS.map((o) => (
          <div key={o.key}>
            <b>{o.label} <small>{o.note}</small></b>
            <Confusion matrix={picked[o.key].reference.confusion_matrix} negative="no stroke" positive="stroke" />
          </div>
        ))}
      </div>
    </section>
  );
}

function Live() {
  const [seed, setSeed] = useState(config.reference_seed);
  const [run, setRun] = useState<LiveRun | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const start = async () => {
    setBusy(true);
    setError('');
    try {
      setRun(await api.liveCase(SLUG, seed));
    } catch (e) {
      setRun(null);
      setError(toApiError(e).message);
    } finally {
      setBusy(false);
    }
  };
  const row = (name: string, outcome: (o: Order) => Outcome) => (
    <tr>
      <th scope="row">{name}</th>
      {ORDERS.map((o) => (
        <td key={o.key} className={`n is-${o.key}`}>{outcome(o.key).metrics.roc_auc.toFixed(3)}</td>
      ))}
    </tr>
  );
  return (
    <>
      <h3>Run it live</h3>
      <p className="small">Trains one random forest in both orders on the server, for the split you choose. Nothing is kept. It takes a few seconds, longer if the server is asleep.</p>
      <div className="ps-live">
        <label className="field">
          <span>Split seed</span>
          <input type="number" min={0} max={9999} value={seed} onChange={(e) => setSeed(Math.min(9999, Math.max(0, Math.trunc(Number(e.target.value)) || 0)))} />
        </label>
        <Button busy={busy} onClick={() => void start()}>{busy ? 'Training…' : 'Train both now'}</Button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {run && (
        <Scroll label="Live run">
          <table className="grid">
            <caption className="small">Random forest ROC-AUC, seed {run.seed}</caption>
            <thead>
              <tr>
                <th scope="col">Source</th>
                {ORDERS.map((o) => <th scope="col" className={`n is-${o.key}`} key={o.key}>{o.label}</th>)}
              </tr>
            </thead>
            <tbody>
              {row(`Live, ${run.seconds} s`, (o) => run[o])}
              {run.seed === config.reference_seed && row('Recorded', (o) => results.random_forest[o].reference)}
            </tbody>
          </table>
        </Scroll>
      )}
    </>
  );
}

export default function StrokeCase() {
  const rf = results.random_forest;
  const dirty = composition.contaminated;
  const fair = composition.corrected;
  const nb = stroke.notebook;
  const commoner = percent(data.negative, data.rows);
  return (
    <>
      <Head title="The 99% Accuracy Illusion" actions={<Link className="btn" to="/case-studies">All case studies</Link>}>
        Stroke prediction and data leakage. A worked example about measurement, not a medical tool: nothing here is
        clinically validated or should inform a decision about anyone’s health.
      </Head>
      <div className="ps-case" aria-label={TITLE}>
        <div className="ps-headline">
          {ORDERS.map((o) => (
            <div key={o.key} className={`is-${o.key}`}>
              <b>{rf[o.key].mean.roc_auc.toFixed(3)}</b>
              <span>{o.label}</span>
              <small>{o.note}. Random forest ROC-AUC, mean of {config.seeds.length} splits.</small>
            </div>
          ))}
        </div>
        <Notice tone="warn">
          About the title: the 99 is ROC-AUC, not accuracy. The notebook printed {(100 * nb.printed.random_forest.accuracy!).toFixed(1)}% accuracy
          and {nb.printed.random_forest.roc_auc} ROC-AUC for its random forest. Always answering “no stroke” already scores {commoner} accuracy.
        </Notice>

        <section className="ps-panel" aria-labelledby="experiment">
          <h2 id="experiment">1. The original experiment</h2>
          <p>
            A <a href={nb.repository}>student notebook</a> trained eight classifiers to predict stroke from age, health and lifestyle
            columns. It filled missing BMI values, encoded the text columns, used SMOTE to make synthetic stroke cases until both
            classes were the same size, and only then split the rows into training and test. It reported ROC-AUC of 0.99 for its
            three best models and suggested them for further development.
          </p>
        </section>

        <section className="ps-panel" aria-labelledby="data">
          <h2 id="data">2. The data and its imbalance</h2>
          <Facts items={[['Rows', int(data.rows)], ['With a stroke', `${int(data.positive)} (${percent(data.positive, data.rows)})`], ['Missing BMI', int(data.missing_bmi)], ['Columns', String(data.columns)]]} />
          <div className="ps-three">
            <div>
              <b>The file</b>
              <Bars items={[{ value: 'No stroke', count: data.negative }, { value: 'Stroke', count: data.positive }]} />
            </div>
            <div>
              <b>Contaminated test set</b>
              <Bars items={[{ value: 'No stroke', count: dirty.test.negative }, { value: 'Stroke, real', count: dirty.test.positive - dirty.test.synthetic_positive }, { value: 'Stroke, synthetic', count: dirty.test.synthetic_positive }]} />
            </div>
            <div>
              <b>Corrected test set</b>
              <Bars items={[{ value: 'No stroke', count: fair.test.negative }, { value: 'Stroke, real', count: fair.test.positive }]} />
            </div>
          </div>
          <p className="small">
            Test sets shown for split seed {config.reference_seed}. In the corrected order SMOTE raises the training rows from {int(fair.train.positive)} to {int(fair.train_balanced.positive)} stroke
            cases; the test rows are left as they were.
          </p>
        </section>

        <Pipelines />
        <Results />

        <section className="ps-panel" aria-labelledby="why">
          <h2 id="why">6. Why the original figures mislead</h2>
          <ul className="plain">
            <li><b>The test set was manufactured.</b> {int(dirty.test.synthetic_positive)} of its {int(dirty.test.positive)} stroke rows ({percent(dirty.test.synthetic_positive, dirty.test.positive)}) are synthetic, interpolated between real rows that are also in training.</li>
            <li><b>The class balance was not real.</b> Half the contaminated test rows are strokes, against {percent(data.positive, data.rows)} in the file. Precision, F1 and PR-AUC depend on that share.</li>
            <li><b>It is a different population.</b> The two pipelines are not tested on the same rows, so subtracting one score from the other measures no single effect.</li>
            <li>
              <b>The models were not better for it.</b> Given only real training rows and then tested on real unseen rows, the faulty
              order’s random forest scores {rf.untouched.mean.roc_auc.toFixed(3)}, close to the corrected {rf.corrected.mean.roc_auc.toFixed(3)}. What leakage broke is the report.
            </li>
            <li>
              <b>The corrected model is weak where it counts.</b> At its default yes or no it finds {(100 * rf.corrected.mean.recall).toFixed(0)}% of strokes,
              and {(100 * rf.corrected.mean.precision).toFixed(0)}% of its alarms are right.
            </li>
          </ul>
          <h3>Other problems in the notebook</h3>
          <ul className="plain">
            <li>BMI gaps were filled with the median of all rows, and categories were read from all rows, before the split.</li>
            <li>“Unknown” smoking status, {int(1544)} rows, was rewritten as the commonest answer, “never smoked”. The one “Other” gender became “Male”.</li>
            <li>SMOTE interpolated 0/1 columns and unscaled numbers, so glucose dominated the distances and categories became fractions before being cast back.</li>
            <li>K-Nearest Neighbors was fitted on unscaled values while the other models used scaled ones.</li>
            <li>One unstratified split, no spread, accuracy as a headline, no PR-AUC, and feature importance read from the contaminated test set.</li>
            <li>The data path pointed at one computer, versions were not pinned and the dataset was not cited.</li>
          </ul>
          <p className="small">The corrected recipe keeps “Unknown” and “Other” as categories. It still uses plain SMOTE on 0/1 columns, which is a simplification, not a recommendation.</p>
        </section>

        <section className="ps-panel" aria-labelledby="reproduce">
          <h2 id="reproduce">7. Check the figures</h2>
          <Live />
          <h3>The notebook, run again</h3>
          <p className="small">Its own preparation, seed and model settings on current libraries, contaminated order included.</p>
          <Scroll label="Notebook figures, printed and re-run">
            <table className="grid">
              <thead><tr><th scope="col">Model</th><th scope="col" className="n">Accuracy, printed</th><th scope="col" className="n">Accuracy, re-run</th><th scope="col" className="n">ROC-AUC, printed</th><th scope="col" className="n">ROC-AUC, re-run</th></tr></thead>
              <tbody>
                {Object.entries(nb.printed).map(([key, printed]) => (
                  <tr key={key}>
                    <th scope="row">{results[key].name}</th>
                    <td className="n">{printed.accuracy!.toFixed(4)}</td>
                    <td className="n">{nb.rerun[key].metrics.accuracy.toFixed(4)}</td>
                    <td className="n">{printed.roc_auc!.toFixed(2)}</td>
                    <td className="n">{nb.rerun[key].metrics.roc_auc.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
          <dl className="ps-prov">
            <div><dt>Benchmark</dt><dd>version {stroke.benchmark_version}, recorded {stroke.recorded_on}: <code>{stroke.command}</code></dd></div>
            <div><dt>Libraries</dt><dd>{Object.entries(stroke.environment).map(([k, v]) => `${k} ${v}`).join(', ')}</dd></div>
            <div><dt>Data</dt><dd><a href={data.url}>{data.name}</a> by {data.author}. {data.licence}. {data.terms} Original source: {data.origin}.</dd></div>
            <div><dt>SHA-256</dt><dd>{data.sha256}</dd></div>
          </dl>
        </section>
      </div>
    </>
  );
}
