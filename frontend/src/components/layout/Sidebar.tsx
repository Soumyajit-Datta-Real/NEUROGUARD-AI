import { NavLink } from "react-router-dom";

import { NAV_ITEMS } from "../../lib/nav";

export function Sidebar() {
  return (
    <aside className="flex w-60 shrink-0 flex-col border-r border-border-soft bg-navy-900">
      <div className="flex items-center gap-2.5 px-4 py-4">
        <div
          aria-hidden="true"
          className="grid h-8 w-8 place-items-center rounded border border-cyan-accent/40 bg-cyan-accent/10 font-mono text-[13px] font-bold text-cyan-accent"
        >
          NG
        </div>
        <div className="leading-tight">
          <p className="text-[13px] font-semibold tracking-[0.14em] text-ink">
            NEUROGUARD
          </p>
          <p className="font-mono text-[10px] tracking-[0.3em] text-cyan-accent">
            AI
          </p>
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 py-2" aria-label="Main">
        <ul className="space-y-0.5">
          {NAV_ITEMS.map(({ path, label, icon: Icon, ready }) => (
            <li key={path}>
              <NavLink
                to={path}
                end={path === "/"}
                className={({ isActive }) =>
                  [
                    "flex items-center gap-2.5 rounded px-2.5 py-2 text-[13px] transition-colors",
                    isActive
                      ? "bg-navy-700 text-ink shadow-[inset_2px_0_0_0_var(--color-cyan-accent)]"
                      : "text-ink-muted hover:bg-navy-800 hover:text-ink",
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
