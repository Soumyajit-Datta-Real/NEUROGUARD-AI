import { NavLink } from "react-router-dom";

import { NAV_ITEMS } from "../../lib/nav";

export function Sidebar() {
  return (
    <aside className="flex w-[236px] shrink-0 flex-col border-r border-border-soft bg-navy-900/95 shadow-[12px_0_32px_rgba(0,0,0,0.12)]">
      <div className="flex h-[76px] items-center justify-center border-b border-border-soft px-4">
        <img
          src="/neuroguard-ai-mark.png"
          alt=""
          aria-hidden="true"
          className="h-11 w-11 shrink-0 object-contain"
        />
        <div className="ml-2 min-w-0 leading-tight">
          <p className="text-[12px] font-bold tracking-[0.11em] text-ink">
            NEUROGUARD
          </p>
          <p className="mt-1 text-[10px] font-bold tracking-[0.32em] text-cyan-accent">
            AI
          </p>
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-4" aria-label="Main">
        <p className="mb-2 px-2 text-[9px] font-semibold tracking-[0.22em] text-ink-dim uppercase">
          Workspace
        </p>
        <ul className="space-y-1">
          {NAV_ITEMS.map(({ path, label, icon: Icon, ready }) => (
            <li key={path}>
              <NavLink
                to={path}
                end={path === "/"}
                className={({ isActive }) =>
                  [
                    "group flex items-center gap-3 rounded-md px-3 py-2.5 text-[12px] font-medium transition-all",
                    isActive
                      ? "border border-blue-accent/20 bg-blue-accent/12 text-white shadow-[inset_3px_0_0_0_var(--color-cyan-accent)]"
                      : "border border-transparent text-ink-muted hover:border-border-soft hover:bg-navy-800/70 hover:text-ink",
                  ].join(" ")
                }
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="flex-1 truncate">{label}</span>
                {!ready && (
                  <span className="font-mono text-[9px] tracking-widest text-ink-dim uppercase">
                    soon
                  </span>
                )}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      <div className="border-t border-border-soft px-4 py-3">
        <p className="text-[10px] leading-relaxed text-ink-dim">
          Research and education only.
          <br />
          Not a medical device.
        </p>
      </div>
    </aside>
  );
}
