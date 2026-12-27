import { bytes } from '../data/format';
import { LIMIT, SAMPLES } from '../data/upload';
import { Icon } from '../ui/Icon';
import { useUpload } from './logic';
import { Button, Notice } from './parts';

export function Upload({ replacing }: { replacing: boolean }) {
  const { percent, busy, error, over, take, sample, drop, cancel } = useUpload();
  return (
    <>
      <label
        className={`drop ${over ? 'is-over' : ''}`}
        {...drop}
      >
        <Icon name="file" size={20} />
        <b>{replacing ? 'Open another dataset' : 'Upload a dataset'}</b>
        <span>CSV or XLSX, up to {bytes(LIMIT)}. Drop it here or choose a file.</span>
        <input
          type="file"
          accept=".csv,.xlsx"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) void take(file);
          }}
        />
      </label>
      {busy && (
        <div className="progress" role="status">
          <progress max={100} value={percent ?? 0} aria-label="Upload" />
          <span>{(percent ?? 0) < 100 ? `Uploading ${percent}%` : 'Reading the file…'}</span>
          <Button small quiet onClick={cancel}>
            Cancel
          </Button>
        </div>
      )}
      {error && <Notice tone="error">{error}</Notice>}
      <ul className="samples">
        {SAMPLES.map((s) => (
          <li key={s.file}>
            <div>
              <b>{s.name}</b>
              <small>{s.about}</small>
            </div>
            <Button small disabled={busy} onClick={() => void sample(s.file)} aria-label={`Open the ${s.name} sample`}>
              Open
            </Button>
          </li>
        ))}
      </ul>
      <p className="hint">
        Do not upload personal or sensitive data. The file is kept on the server for up to 7 days.
      </p>
    </>
  );
}
