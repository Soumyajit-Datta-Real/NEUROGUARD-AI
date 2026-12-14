import { Construction } from "lucide-react";

/**
 * Shown on modules that are not built yet. It lists the work that is missing
 * so the interface never fakes a feature that does not exist.
 */
export function PlannedPanel({
  title,
  summary,
  missing,
}: {
  title: string;
  summary: string;
  missing: string[];
}) {
  return (
    <div className="rounded-lg border border-dashed border-border bg-navy-900/60 p-6">
      <div className="flex items-center gap-2 text-warn">
        <Construction className="h-4 w-4" aria-hidden="true" />
        <span className="text-[11px] font-semibold tracking-widest uppercase">
          Module not built yet
        </span>
      </div>
      <h2 className="mt-3 text-base font-semibold text-ink">{title}</h2>
      <p className="mt-1 max-w-2xl text-sm text-ink-muted">{summary}</p>
      <p className="mt-5 text-[11px] font-semibold tracking-widest text-ink-dim uppercase">
        Required before this page shows data
      </p>
      <ul className="mt-2 space-y-1.5 text-sm text-ink-muted">
        {missing.map((item) => (
          <li key={item} className="flex gap-2">
            <span aria-hidden="true" className="text-ink-dim">
              &mdash;
            </span>
            <span>{item}</span>
          </li>
        ))}
      </ul>
      <p className="mt-5 text-xs text-ink-dim">
        This page shows no sample recordings, example metrics or placeholder
        predictions on purpose.
      </p>
    </div>
  );
}
