// Where data and recipes enter and leave the path, and the assistant beside it.
import { useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { Chat } from '../app/Chat';
import { REPORT_PARTS, useDatasetLife, useFacts, useRecipes } from '../app/logic';
import { Button, Facts, Head, Loading, Notice, Section } from '../app/parts';
import { Upload } from '../app/Upload';
import { int } from '../data/format';
import { describeStep } from '../data/recipe';
import { useSession } from '../state/session';
import { Confirm } from '../ui/Dialog';
import { reachOf } from './facts';
import { Travellers } from './motion/Rows';
import { Stage } from './motion/Stage';

function Current() {
  const s = useSession();
  const life = useDatasetLife();
  const [asking, setAsking] = useState(false);
  const data = s.data!;
  return (
    <section className="ps-panel" aria-label="Open dataset">
      <h2>{data.fileName}</h2>
      <Facts items={[['Rows', int(data.rows)], ['Columns', int(data.schema.length)], ['Missing values', int(data.schema.reduce((n, c) => n + c.null_count, 0))]]} />
      <p className="small">
        {s.report?.target ? `Predicting ${s.report.target.name}: ${s.report.target.positive_class} against ${s.report.target.negative_class}. ` : 'Choose a two-value column to predict. '}
        Deleted from the server on {new Date(data.expiresAt).toLocaleString()}.
      </p>
      {!data.recoverable && <Notice tone="warn">This file is too large to be stored. If the server restarts you will need to upload it again.</Notice>}
      <Link className="btn is-primary" to="/pipeline">Open the pipeline</Link>
      <div className="row">
        <Button small onClick={life.extend}>Keep for 7 more days</Button>
        <Button small icon="trash" onClick={() => setAsking(true)}>Delete this dataset</Button>
      </div>
      {asking && (
        <Confirm title="Delete this dataset?" body={`This removes ${data.fileName}, the pipeline, results and fitted models from the server. It cannot be undone.`} yes="Delete" onClose={() => setAsking(false)} onYes={life.remove} />
      )}
    </section>
  );
}

function Explain({ inside }: { inside?: ReactNode }) {
  return (
    <section className="ps-explain" aria-label="How it works">
      <h2>Two sets of rows, one path</h2>
      <svg viewBox="0 0 460 190" role="img" aria-label="Rows split into training and test. Training rows pass through the steps and into the models. Test rows pass through the same steps, go around the models and meet them at evaluation.">
        <path className="raw" d="M10 95H90" />
        <path className="train" d="M90 95C120 95 120 45 150 45H350C380 45 380 95 410 95" />
        <path className="test" d="M90 95C120 95 120 145 150 145H350C380 145 380 95 410 95" />
        {inside}
        <rect x="165" y="25" width="70" height="140" rx="10" /><text x="200" y="99">Steps</text>
        <rect x="275" y="25" width="70" height="42" rx="10" /><text x="310" y="50">Models</text>
        <circle cx="90" cy="95" r="7" /><circle cx="410" cy="95" r="7" />
        <text x="90" y="125">Split</text><text x="426" y="72">Evaluation</text>
      </svg>
      <p><b className="is-train">Training rows</b> teach the steps and the models.</p>
      <p><b className="is-test">Test rows</b> get the same steps, applied without learning, and only ever measure.</p>
    </section>
  );
}

export function WorkspacePage() {
  const status = useSession((s) => s.status);
  const creds = useSession((s) => s.creds);
  const ready = status === 'ready';
  return (
    <>
      <Head title="Workspace">Build a preparation pipeline, train classifiers on it, and score new files with the same steps.</Head>
      {status === 'expired' && <Notice tone="warn">Your earlier session has ended. Upload the file again.</Notice>}
      {creds && status === 'loading' && <Loading label="Opening your session…" />}
      {ready && <Stage />}
      <div className="ps-begin">
        <section className="ps-panel is-entry" aria-label="Start"><Upload replacing={ready} /></section>
        {ready ? <Current /> : <Explain inside={<Travellers />} />}
      </div>
    </>
  );
}

export function RecipesPage() {
  const r = useRecipes();
  const problem = (at: string) => r.problem(at) && <Notice tone="error">{r.problem(at)}</Notice>;
  return (
    <>
      <Head title="Recipes">A recipe is the pipeline as a small JSON file: the steps and settings, never your rows or fitted values.</Head>
      <div className="ps-ports">
        <section className="ps-panel" aria-label="In">
          <h2>In: import recipe</h2>
          <label className="field">
            <span>Recipe file. It is checked against this dataset before anything changes.</span>
            <input type="file" accept=".json,application/json" disabled={r.busy === 'import'} onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = '';
              if (file) r.importFile(file);
            }} />
          </label>
          {r.imported && <Notice tone="ok">{r.imported}</Notice>}
          {problem('import')}
        </section>
        <section className="ps-recipe" aria-label="Saved pipeline">
          <div className="sec-h"><h2>Saved pipeline</h2><Link className="btn is-small" to="/pipeline">Edit</Link></div>
          <ol>
            <li className="is-start">Predict <b>{r.recipe.target ?? 'nothing yet'}</b>, {Math.round(r.recipe.split.test_size * 100)}% test, seed {r.recipe.split.seed}</li>
            {r.recipe.steps.map((s) => (
              <li key={s.id} className={`is-${reachOf(s)}`}><b>{describeStep(s)}</b><span>{s.columns?.join(', ') ?? 'training rows'}</span></li>
            ))}
            {!r.recipe.steps.length && <li>No steps.</li>}
          </ol>
        </section>
        <div className="ps-outs">
          <section className="ps-panel" aria-label="Out: recipe">
            <h2>Out: recipe file</h2>
            {!!r.models.length && (
              <fieldset>
                <legend>Models to name in the file</legend>
                <div className="checks">
                  {r.models.map((m) => (
                    <label className="check" key={m.model_id}><input type="checkbox" checked={r.named(m.model_id)} onChange={(e) => r.toggle(m.model_id, e.target.checked)} /><span>{m.model_name}</span></label>
                  ))}
                </div>
              </fieldset>
            )}
            <Button primary icon="download" busy={r.busy === 'export'} onClick={r.exportRecipe}>Download recipe.json</Button>
            <p className="small">It does include column names and any fill value you typed. Fitted models are not exported: retrain after importing.</p>
            {problem('export')}
          </section>
          <section className="ps-panel" aria-label="Out: prepared data">
            <h2>Out: prepared data</h2>
            <p className="small">The table after the saved steps, with each row’s original number and whether it was a training or test row.</p>
            <Button icon="download" busy={r.busy === 'data'} onClick={r.prepared}>Download CSV</Button>
            {problem('data')}
          </section>
          <section className="ps-panel" aria-label="Out: report">
            <h2>Out: PDF report</h2>
            <div className="checks">
              {REPORT_PARTS.map(([key, label]) => (
                <label className="check" key={key}><input type="checkbox" checked={r.parts[key]} onChange={(e) => r.setPart(key, e.target.checked)} /><span>{label}</span></label>
              ))}
            </div>
            <Button icon="download" busy={r.busy === 'pdf'} disabled={!r.anyPart} onClick={r.report}>Download report</Button>
            {problem('pdf')}
          </section>
        </div>
      </div>
    </>
  );
}

export function AssistantPage() {
  const { schema, column, setColumn, context } = useFacts();
  return (
    <>
      <Head title="Assistant">Explains what the app has measured. It does not run steps, train models or change anything.</Head>
      {context.data && !context.data.configured && <Notice tone="warn">The assistant is not set up on this server. Every other part of the app works without it.</Notice>}
      <div className="ps-talk">
        <section className="ps-panel" aria-label="What is sent">
          <h2>What is sent with a question</h2>
          <p className="small">Your question and the summary below go to {context.data?.provider ?? 'the model provider'}. Rows, cell values and the file are not sent. Column names are. Anything you type in the question is sent as written.</p>
          <label className="field">
            <span>Add detail about one column</span>
            <select value={column} onChange={(e) => setColumn(e.target.value)}><option value="">None</option>{schema?.map(({ column: c }) => <option key={c}>{c}</option>)}</select>
          </label>
          {context.loading && <Loading />}
          {context.error && <Notice tone="error">{context.error.message}</Notice>}
          {context.data && <pre className="code" tabIndex={0} aria-label="Summary sent with a question">{context.data.facts}</pre>}
        </section>
        <Section title="Conversation"><Chat page="assistant" column={column || undefined} /></Section>
      </div>
    </>
  );
}
