import { RefreshCw } from "lucide-react";

import { api } from "../../lib/api";
import { useApi } from "../../lib/useApi";
import { StatusDot } from "../ui/StatusDot";

export function TopBar() {
  const { data, error, loading, reload } = useApi(api.health);

  const state = loading ? "idle" : error ? "error" : data?.status === "ok" ? "ok" : "warn";
  const label = loading
    ? "Checking backend"
    : error
      ? "Backend offline"
      : data?.status === "ok"
        ? "Backend online"
        : "Backend degraded";

  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-border-soft bg-navy-900/80 px-5">
      <div className="flex items-center gap-3 text-xs text-ink-dim">
        <span className="font-mono tracking-wide">api</span>
        <span className="font-mono text-ink-muted">{api.baseUrl}</span>
      </div>
      <div className="flex items-center gap-4">
        <StatusDot state={state} label={label} />
        <button
          type="button"
          onClick={reload}
          className="inline-flex items-center gap-1.5 rounded border border-border px-2 py-1 text-xs text-ink-muted hover:border-cyan-accent/50 hover:text-ink"
        >
          <RefreshCw className="h-3 w-3" aria-hidden="true" />
          Refresh
        </button>
      </div>
    </header>
  );
}
