import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Icon, type IconName } from '../ui/Icon';

export function Head({ title, children, actions }: { title: string; children?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="head">
      <div>
        <h1 tabIndex={-1}>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {actions && <div className="row">{actions}</div>}
    </header>
  );
}

export function Section({
  title,
  aside,
  children,
  id,
}: {
  title: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
  id?: string;
}) {
  return (
    <section className="sec" id={id}>
      <div className="sec-h">
        <h2>{title}</h2>
        {aside && <div className="row">{aside}</div>}
      </div>
      {children}
    </section>
  );
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  primary?: boolean;
  quiet?: boolean;
  small?: boolean;
  icon?: IconName;
  busy?: boolean;
};
export function Button({ primary, quiet, small, icon, busy, disabled, className = '', children, ...rest }: ButtonProps) {
  return (
    <button
      type="button"
      {...rest}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      className={`btn ${primary ? 'is-primary' : ''} ${quiet ? 'is-quiet' : ''} ${small ? 'is-small' : ''} ${className}`}
    >
      {icon && <Icon name={icon} />}
      {children}
    </button>
  );
}

export function Notice({
  tone = 'info',
  children,
  action,
}: {
  tone?: 'info' | 'warn' | 'error' | 'ok';
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className={`notice is-${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      <Icon name={tone === 'ok' ? 'check' : 'warn'} />
      <div>{children}</div>
      {action}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="empty">
      <h2>{title}</h2>
      {children}
    </div>
  );
}

export const Loading = ({ label = 'Loading…' }: { label?: string }) => (
  <p className="loading" role="status">
    {label}
  </p>
);

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="facts">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** A table that scrolls on its own, reachable by keyboard. */
export function Scroll({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="table-wrap" tabIndex={0} role="region" aria-label={`${label}, scrollable`}>
      {children}
    </div>
  );
}

export function Pager({
  offset,
  limit,
  total,
  onMove,
}: {
  offset: number;
  limit: number;
  total: number;
  onMove: (offset: number) => void;
}) {
  return (
    <nav className="pager" aria-label="Pages of rows">
      <Button small quiet icon="left" aria-label="Previous rows" disabled={offset <= 0} onClick={() => onMove(Math.max(0, offset - limit))} />
      <span>
        {total ? `${offset + 1}–${Math.min(total, offset + limit)} of ${total.toLocaleString('en-US')}` : '0 rows'}
      </span>
      <Button small quiet icon="right" aria-label="Next rows" disabled={offset + limit >= total} onClick={() => onMove(offset + limit)} />
    </nav>
  );
}
