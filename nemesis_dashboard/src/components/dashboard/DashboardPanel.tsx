import { ReactNode } from 'react';
import { cn } from '@/lib/utils';

interface DashboardPanelProps {
  title: string;
  subtitle?: string;
  icon?: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
  noPadding?: boolean;
  accent?: 'default' | 'emerald' | 'amber' | 'crimson';
}

const ACCENT_TOP: Record<NonNullable<DashboardPanelProps['accent']>, string> = {
  default: '',
  emerald: 'border-t-emerald-500/50',
  amber: 'border-t-amber-500/60',
  crimson: 'border-t-red-500/75',
};

export function DashboardPanel({
  title,
  subtitle,
  icon,
  aside,
  children,
  className,
  bodyClassName,
  noPadding = false,
  accent = 'default',
}: DashboardPanelProps) {
  return (
    <section
      className={cn(
        'pit-card h-full flex flex-col overflow-hidden min-h-0',
        ACCENT_TOP[accent],
        className,
      )}
    >
      <header className="flex items-center justify-between gap-2 px-3.5 py-2 border-b border-white/[0.06] bg-white/[0.015] flex-shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          {icon && <span className="text-slate-400 flex-shrink-0">{icon}</span>}
          <h2 className="pit-heading truncate">{title}</h2>
          {subtitle && (
            <span className="hidden sm:inline text-[11px] text-slate-500 truncate">
              {subtitle}
            </span>
          )}
        </div>
        {aside && (
          <div className="flex items-center gap-2 flex-shrink-0">
            {aside}
          </div>
        )}
      </header>
      <div
        className={cn(
          'flex-1 min-h-0 overflow-hidden',
          noPadding ? '' : 'p-3',
          bodyClassName,
        )}
      >
        {children}
      </div>
    </section>
  );
}
