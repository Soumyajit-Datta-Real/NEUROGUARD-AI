type State = "ok" | "warn" | "error" | "idle";

const STYLES: Record<State, { dot: string; ring: string; label: string }> = {
  ok: { dot: "bg-ok", ring: "ring-ok/20", label: "OK" },
  warn: { dot: "bg-warn", ring: "ring-warn/20", label: "Degraded" },
  error: { dot: "bg-danger", ring: "ring-danger/20", label: "Unavailable" },
  idle: { dot: "bg-ink-dim", ring: "ring-ink-dim/20", label: "Unknown" },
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
    <span
      role="status"
      className="inline-flex items-center gap-2 text-xs text-ink-muted"
    >
      <span
        aria-hidden="true"
        className={`h-2 w-2 rounded-full ring-4 ${style.dot} ${style.ring}`}
      />
      {label !== "" && <span>{label ?? style.label}</span>}
    </span>
  );
}
