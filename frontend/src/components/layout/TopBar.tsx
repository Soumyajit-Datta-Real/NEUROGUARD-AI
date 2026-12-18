import { useLocation } from "react-router-dom";
import { Menu, RefreshCw } from "lucide-react";

import { api } from "../../lib/api";
import { NAV_ITEMS } from "../../lib/nav";
import { useApi } from "../../lib/useApi";
import { StatusDot } from "../ui/StatusDot";

export function TopBar({ onMenu }: { onMenu: () => void }) {
  const { data, error, loading, reload } = useApi(api.health);
  const location = useLocation();
  const current =
    NAV_ITEMS.find((item) =>
      item.path === "/" ? location.pathname === "/" : location.pathname.startsWith(item.path),
    ) ?? null;

  const state = loading ? "idle" : error ? "error" : data?.status === "ok" ? "ok" : "warn";
  const label = loading
    ? "Checking backend"
    : error
      ? "Backend offline"
      : data?.status === "ok"
        ? "Backend online"
        : "Backend degraded";

  return (
    <header className="sticky top-0 z-20 flex h-[68px] shrink-0 items-center justify-between gap-3 border-b border-border-soft/80 bg-navy-950/80 px-4 backdrop-blur-xl sm:px-6 lg:h-[76px] lg:px-8">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onMenu}
          aria-label="Open navigation"
          className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-border-soft bg-navy-850/70 text-ink-muted hover:border-cyan-accent/40 hover:text-ink lg:hidden"
        >
          <Menu className="h-4 w-4" aria-hidden="true" />
        </button>
        <div className="min-w-0">
          <p className="truncate text-[9px] font-semibold tracking-[0.2em] text-ink-dim uppercase">
            Clinical research workstation
          </p>
          <div className="mt-1 flex min-w-0 items-center gap-2 text-xs">
            <span className="truncate font-medium text-ink">
              {current?.label ?? "NEUROGUARD AI"}
            </span>
            <span className="hidden text-ink-dim sm:inline">/</span>
            <span className="hidden truncate font-mono text-[11px] text-ink-dim sm:inline">
              {api.baseUrl}
            </span>
          </div>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2 sm:gap-3">
        <div className="hidden items-center gap-2 rounded-full border border-border-soft bg-navy-850/70 px-3 py-1.5 sm:inline-flex">
          <StatusDot state={state} label={label} />
        </div>
        <div className="sm:hidden">
          <StatusDot state={state} label="" />
        </div>
        <button
          type="button"
          onClick={reload}
          aria-label="Refresh backend status"
          className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-border-soft bg-navy-850/70 px-2.5 text-xs text-ink-muted transition-colors hover:border-cyan-accent/40 hover:text-ink"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
            aria-hidden="true"
          />
          <span className="hidden sm:inline">Refresh</span>
        </button>
      </div>
    </header>
  );
}
