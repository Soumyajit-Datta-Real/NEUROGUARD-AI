import { NavLink } from "react-router-dom";
import { ShieldCheck, X } from "lucide-react";

import { NAV_ITEMS } from "../../lib/nav";

const WORKSPACE_PATHS = new Set([
  "/",
  "/workstation",
  "/upload",
  "/analysis",
  "/analytics",
  "/models",
  "/reports",
]);

export function Sidebar({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const workspaceItems = NAV_ITEMS.filter((item) => WORKSPACE_PATHS.has(item.path));
  const systemItems = NAV_ITEMS.filter((item) => !WORKSPACE_PATHS.has(item.path));

  function renderItems(items: typeof NAV_ITEMS) {
    return (
      <ul className="space-y-1">
        {items.map(({ path, label, icon: Icon, ready }) => (
          <li key={path}>
            <NavLink
              to={path}
              end={path === "/"}
              onClick={onClose}
              className={({ isActive }) =>
                [
                  "group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-[12px] font-medium transition-all duration-150",
                  isActive
                    ? "bg-gradient-to-r from-blue-accent/20 via-blue-accent/10 to-transparent text-white shadow-[inset_0_0_0_1px_rgba(91,141,239,0.22)]"
                    : "text-ink-muted hover:bg-navy-800/70 hover:text-ink",
                ].join(" ")
              }
            >
              {({ isActive }) => (
                <>
                  <span
                    aria-hidden="true"
                    className={[
                      "absolute top-1/2 left-0 h-5 w-[3px] -translate-y-1/2 rounded-r-full transition-opacity",
                      isActive ? "bg-cyan-accent opacity-100" : "opacity-0",
                    ].join(" ")}
                  />
                  <span
                    className={[
                      "flex h-7 w-7 shrink-0 items-center justify-center rounded-lg transition-colors",
                      isActive
                        ? "bg-cyan-accent/15 text-cyan-accent"
                        : "bg-navy-800/60 text-ink-dim group-hover:text-ink-muted",
                    ].join(" ")}
                  >
                    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                  </span>
                  <span className="flex-1 truncate">{label}</span>
                  {!ready && (
                    <span className="font-mono text-[9px] tracking-widest text-ink-dim uppercase">
                      soon
                    </span>
                  )}
                </>
              )}
            </NavLink>
          </li>
        ))}
      </ul>
    );
  }

  return (
    <aside
      className={[
        "fixed inset-y-0 left-0 z-40 flex h-full w-[268px] shrink-0 flex-col border-r border-border-soft/90 bg-navy-900/95 shadow-[16px_0_48px_rgba(0,0,0,0.28)] backdrop-blur-xl transition-transform duration-200 ease-out lg:static lg:z-auto lg:translate-x-0 lg:shadow-[8px_0_32px_rgba(0,0,0,0.14)]",
        open ? "translate-x-0" : "-translate-x-full",
      ].join(" ")}
    >
      <div className="flex h-[76px] items-center gap-3 border-b border-border-soft/80 px-5">
        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-cyan-accent/20 bg-navy-850 shadow-inner">
          <img
            src="/neuroguard-ai-mark.png"
            alt=""
            aria-hidden="true"
            className="h-8 w-8 object-contain"
          />
        </div>
        <div className="min-w-0 flex-1 leading-tight">
          <p className="text-[12px] font-bold tracking-[0.12em] text-ink">
            NEUROGUARD
          </p>
          <p className="mt-1 text-[10px] font-bold tracking-[0.34em] text-cyan-accent">
            AI
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close navigation"
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-border-soft text-ink-muted hover:bg-navy-800 hover:text-ink lg:hidden"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-5" aria-label="Main">
        <p className="mb-2 px-3 text-[9px] font-semibold tracking-[0.22em] text-ink-dim uppercase">
          Workspace
        </p>
        {renderItems(workspaceItems)}

        <p className="mt-6 mb-2 px-3 text-[9px] font-semibold tracking-[0.22em] text-ink-dim uppercase">
          System
        </p>
        {renderItems(systemItems)}
      </nav>

      <div className="border-t border-border-soft/80 p-4">
        <div className="rounded-xl border border-warn/20 bg-warn/[0.04] px-3 py-3">
          <div className="flex items-center gap-2 text-warn">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span className="text-[10px] font-semibold tracking-[0.12em] uppercase">
              Research only
            </span>
          </div>
          <p className="mt-1.5 text-[10px] leading-relaxed text-ink-dim">
            Not a medical device. Outputs are research findings, not diagnoses.
          </p>
        </div>
      </div>
    </aside>
  );
}
