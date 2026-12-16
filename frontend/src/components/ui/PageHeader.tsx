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
    <div className="flex flex-wrap items-end justify-between gap-4 border-b border-border-soft/80 pb-6">
      <div>
        <p className="mb-2 text-[9px] font-semibold tracking-[0.24em] text-cyan-accent uppercase">
          Neuroguard workspace
        </p>
        <h1 className="text-[26px] leading-tight font-semibold tracking-tight text-ink">{title}</h1>
        <p className="mt-2 max-w-3xl text-[13px] leading-6 text-ink-muted">{description}</p>
      </div>
      {action}
    </div>
  );
}
