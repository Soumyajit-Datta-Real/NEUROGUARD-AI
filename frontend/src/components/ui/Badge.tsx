import type { ReactNode } from "react";

type Tone = "neutral" | "ok" | "warn" | "danger" | "info";

const TONE_CLASSES: Record<Tone, string> = {
  neutral: "border-border/80 bg-navy-800/60 text-ink-muted",
  ok: "border-ok/35 bg-ok/10 text-ok",
  warn: "border-warn/35 bg-warn/10 text-warn",
  danger: "border-danger/35 bg-danger/10 text-danger",
  info: "border-cyan-accent/35 bg-cyan-accent/10 text-cyan-accent",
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
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold tracking-[0.08em] uppercase ${TONE_CLASSES[tone]}`}
    >
      {children}
    </span>
  );
}
