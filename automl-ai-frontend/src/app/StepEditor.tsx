import type { Op, Recipe, Step } from '../api/types';
import { int } from '../data/format';
import { OPS } from '../data/recipe';
import { useStepForm } from './logic';
import { Button, Loading, Notice } from './parts';

export function StepEditor({
  draft,
  editing,
  at,
  onApply,
  onCancel,
}: {
  draft: Recipe;
  editing: Step | null;
  /** Where a new step goes. Left out, it goes last. */
  at?: number;
  onApply: (step: Step) => void;
  onCancel: () => void;
}) {
  const f = useStepForm({ draft, editing, at, onApply });
  const { op, info, method, value, offered, chosen, needsColumns, ready, prefix } = f;

  return (
    <form
      className="editor"
      aria-label={editing ? 'Edit step' : 'Add step'}
      onSubmit={(e) => {
        e.preventDefault();
        if (ready) f.apply();
      }}
    >
      <div className="fields">
        <label className="field">
          <span>Operation</span>
          <select value={op} onChange={(e) => f.changeOp(e.target.value as Op)} disabled={!!editing}>
            {OPS.map((o) => (
              <option key={o.op} value={o.op}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        {info.methods.length > 0 && (
          <label className="field">
            <span>Method</span>
            <select value={method} onChange={(e) => f.setMethod(e.target.value)}>
              {info.methods.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
        )}
        {method === 'constant' && (
          <label className="field">
            <span>Value</span>
            <input value={value} maxLength={100} onChange={(e) => f.setValue(e.target.value)} />
          </label>
        )}
      </div>
      <p className="small">{info.about}</p>
      {op === 'encode' && method === 'onehot' && (
        <label className="check">
          <input type="checkbox" checked={f.dropFirst} onChange={(e) => f.setDropFirst(e.target.checked)} />
          Leave out the first category of each column
        </label>
      )}
      {needsColumns && (
        <fieldset>
          <legend>
            Columns{' '}
            {offered.length > 1 && (
              <Button small quiet onClick={f.toggleAll}>
                {chosen.length === offered.length ? 'Clear' : 'Select all'}
              </Button>
            )}
          </legend>
          {prefix.loading && !prefix.data && <Loading />}
          <div className="checks">
            {offered.map((c) => (
              <label className="check" key={c.name}>
                <input
                  type="checkbox"
                  checked={f.isOn(c.name)}
                  onChange={(e) => f.toggle(c.name, e.target.checked)}
                />
                <span>{c.name}</span>
                <small>{c.missing ? `${int(c.missing)} missing` : c.kind}</small>
              </label>
            ))}
          </div>
          {!offered.length && !prefix.loading && (
            <p className="small">No column at this point of the pipeline fits this operation.</p>
          )}
        </fieldset>
      )}
      {prefix.error && <Notice tone="error">{prefix.error.message}</Notice>}
      <div className="row">
        <Button primary type="submit" disabled={!ready}>
          {editing ? 'Update step' : 'Add step'}
        </Button>
        <Button onClick={onCancel}>Cancel</Button>
      </div>
    </form>
  );
}
