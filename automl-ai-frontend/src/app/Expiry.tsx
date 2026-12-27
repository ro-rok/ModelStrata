import type { FittedModel } from '../api/types';
import { useCountdown } from './logic';

export function Expiry({ model }: { model: FittedModel }) {
  const { left, text } = useCountdown(model);
  return <span className={left < 300 ? 'warn' : ''}>{text}</span>;
}
