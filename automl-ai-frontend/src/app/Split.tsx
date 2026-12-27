import type { Recipe, Report } from '../api/types';
import { Section } from './parts';

export function Split({ draft, report, onChange }: { draft: Recipe; report: Report | null; onChange: (r: Recipe) => void }) {
  const t = report?.target;
  return (
    <Section title="Split">
      <div className="fields">
        <label className="field">
          <span>Test share</span>
          <select
            value={draft.split.test_size}
            onChange={(e) => onChange({ ...draft, split: { ...draft.split, test_size: Number(e.target.value) } })}
          >
            {[...new Set([0.1, 0.2, 0.25, 0.3, 0.4, draft.split.test_size])].sort().map((v) => (
              <option key={v} value={v}>
                {Math.round(v * 100)}%
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Seed</span>
          <input
            type="number"
            min={0}
            max={2147483647}
            value={draft.split.seed}
            onChange={(e) => {
              const seed = Math.trunc(Number(e.target.value));
              if (seed >= 0 && seed <= 2147483647) onChange({ ...draft, split: { ...draft.split, seed } });
            }}
          />
        </label>
        {t && (
          <label className="field">
            <span>Positive class of {t.name}</span>
            <select value={t.positive_class} onChange={(e) => onChange({ ...draft, positive_class: e.target.value })}>
              <option>{t.positive_class}</option>
              <option>{t.negative_class}</option>
            </select>
          </label>
        )}
      </div>
      <p className="small">
        Rows are split first, keeping the class balance. Test rows never teach any step or model.
      </p>
    </Section>
  );
}
