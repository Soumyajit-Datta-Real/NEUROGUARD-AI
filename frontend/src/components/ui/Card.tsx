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
      className={`rounded-xl border border-border/80 bg-navy-850/90 shadow-[0_10px_30px_rgba(2,8,23,0.14)] ${className}`}
    >
      {(title || action) && (
        <header className="flex items-start justify-between gap-4 border-b border-border-soft/90 px-5 py-4">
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
      <div className={padded ? "p-5" : ""}>{children}</div>
    </section>
  );
}
