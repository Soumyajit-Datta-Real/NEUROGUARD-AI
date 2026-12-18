import type { ReactNode } from "react";

export function PageHeader({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 border-b border-border-soft/70 pb-6">
      <div className="min-w-0">
        <p className="mb-2 flex items-center gap-2 text-[9px] font-semibold tracking-[0.24em] text-cyan-accent uppercase">
          <span aria-hidden="true" className="h-px w-5 bg-cyan-accent/60" />
          Neuroguard workspace
        </p>
        <h1 className="text-2xl leading-tight font-semibold tracking-tight text-ink sm:text-[28px]">
          {title}
        </h1>
        <p className="mt-2 max-w-3xl text-[13px] leading-6 text-ink-muted">
          {description}
        </p>
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}
