import type { ReactNode } from "react";

type CardProps = {
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
  padded?: boolean;
};

export function Card({
  title,
  subtitle,
  action,
  children,
  className = "",
  padded = true,
}: CardProps) {
  return (
    <section
      className={`rounded-lg border border-border bg-navy-850 ${className}`}
    >
      {(title || action) && (
        <header className="flex items-start justify-between gap-4 border-b border-border-soft px-4 py-3">
          <div>
            {title && (
              <h2 className="text-[13px] font-semibold tracking-wide text-ink uppercase">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="mt-1 text-xs text-ink-muted">{subtitle}</p>
            )}
          </div>
          {action}
        </header>
      )}
      <div className={padded ? "p-4" : ""}>{children}</div>
    </section>
  );
}
