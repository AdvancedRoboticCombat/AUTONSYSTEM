import { ReactNode } from 'react';
import { cn } from '@/lib/utils';

interface DashboardPanelProps {
  /** short index shown in the red chip before the title, e.g. "01" */
  tag: string;
  title: string;
  /** drawn instead of the title text (the title stays the panel's name) */
  mark?: ReactNode;
  /** sits in the middle of the header, between two rules */
  center?: ReactNode;
  /** small readout at the right end of the header */
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function DashboardPanel({ tag, title, mark, center, aside, children, className }: DashboardPanelProps) {
  return (
    <section className={cn('panel', className)} aria-label={title}>
      <div className="panel-frame" aria-hidden="true">
        <div className="panel-border" />
        <div className="panel-fill" />
      </div>
      <header className="panel-head">
        <span className="panel-tag">{tag}</span>
        {mark ?? <h2 className="panel-title">{title}</h2>}
        <span className="panel-rule" />
        {center}
        {center && <span className="panel-rule panel-rule-reverse" />}
        {aside && <span className="panel-aside">{aside}</span>}
      </header>
      <div className="panel-content">{children}</div>
    </section>
  );
}
