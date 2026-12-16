import { Outlet } from "react-router-dom";

import { Sidebar } from "./Sidebar";
import { TopBar } from "./TopBar";

export function AppShell() {
  return (
    <div className="flex h-full min-h-[680px]">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-[1440px] px-7 py-7">
            <Outlet />
          </div>
        </main>
        <footer className="shrink-0 border-t border-border-soft bg-navy-950/95 px-7 py-3 backdrop-blur">
          <p className="text-[10px] leading-relaxed text-ink-dim">
            NEUROGUARD AI is an experimental research and educational platform.
            Its outputs are AI-generated research findings and are not medical
            diagnoses. They must not be used independently for clinical
            decision-making. EEG interpretation requires qualified medical
            expertise.
          </p>
        </footer>
      </div>
    </div>
  );
}
