type State = "ok" | "warn" | "error" | "idle";

const STYLES: Record<State, { dot: string; glyph: string; label: string }> = {
  ok: { dot: "bg-ok", glyph: "\u25CF", label: "OK" },
  warn: { dot: "bg-warn", glyph: "\u25B2", label: "Degraded" },
  error: { dot: "bg-danger", glyph: "\u2716", label: "Unavailable" },
  idle: { dot: "bg-ink-dim", glyph: "\u25CB", label: "Unknown" },
};

/**
 * Status marker. The glyph and text carry the meaning, so the colour is
 * never the only signal.
 */
export function StatusDot({
  state,
  label,
}: {
  state: State;
  label?: string;
}) {
  const style = STYLES[state];
  return (
    <span className="inline-flex items-center gap-2 text-xs text-ink-muted">
      <span
        aria-hidden="true"
        className={`h-2 w-2 rounded-full ${style.dot}`}
      />
      <span>{label ?? style.label}</span>
    </span>
  );
}
