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
      className={`overflow-hidden rounded-2xl border border-border/70 bg-gradient-to-b from-navy-850/95 to-navy-850/80 shadow-[0_18px_50px_rgba(2,8,23,0.22)] backdrop-blur-sm ${className}`}
    >
      {(title || action) && (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-border-soft/80 px-5 py-4">
          <div className="min-w-0">
            {title && (
              <h2 className="text-[12px] font-semibold tracking-[0.12em] text-ink uppercase">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="mt-1 text-xs leading-5 text-ink-muted">{subtitle}</p>
            )}
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </header>
      )}
      <div className={padded ? "p-5" : ""}>{children}</div>
    </section>
  );
}
