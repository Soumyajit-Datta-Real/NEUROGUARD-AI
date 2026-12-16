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
    <header className="flex h-[76px] shrink-0 items-center justify-between border-b border-border-soft bg-navy-950/75 px-7 backdrop-blur-md">
      <div>
        <p className="text-[9px] font-semibold tracking-[0.2em] text-ink-dim uppercase">
          Clinical research workstation
        </p>
        <div className="mt-1 flex items-center gap-2 text-xs">
          <span className="font-mono text-ink-dim">API</span>
          <span className="font-mono text-ink-muted">{api.baseUrl}</span>
        </div>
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
