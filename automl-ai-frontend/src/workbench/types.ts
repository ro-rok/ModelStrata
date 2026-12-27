import type { ReactNode } from 'react';

export interface ShellProps {
  path: string;
  ready: boolean;
  banner: ReactNode;
  children: ReactNode;
}
