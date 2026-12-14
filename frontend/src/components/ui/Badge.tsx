import type { ReactNode } from "react";

type Tone = "neutral" | "ok" | "warn" | "danger" | "info";

const TONE_CLASSES: Record<Tone, string> = {
  neutral: "border-border text-ink-muted",
  ok: "border-ok/40 bg-ok/10 text-ok",
  warn: "border-warn/40 bg-warn/10 text-warn",
  danger: "border-danger/40 bg-danger/10 text-danger",
  info: "border-cyan-accent/40 bg-cyan-accent/10 text-cyan-accent",
};

export function Badge({
  tone = "neutral",
  children,
}: {
  tone?: Tone;
  children: ReactNode;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium tracking-wide uppercase ${TONE_CLASSES[tone]}`}
    >
      {children}
    </span>
  );
}
