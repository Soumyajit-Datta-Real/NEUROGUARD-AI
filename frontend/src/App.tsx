import { Route, Routes } from "react-router-dom";

import { AppShell } from "./components/layout/AppShell";
import { plannedRoutes } from "./lib/plannedRoutes";
import { AIAnalysis } from "./pages/AIAnalysis";
import { Datasets } from "./pages/Datasets";
import { EEGWorkstation } from "./pages/EEGWorkstation";
import { ModelLaboratory } from "./pages/ModelLaboratory";
import { Overview } from "./pages/Overview";
import { Planned } from "./pages/Planned";
import { Reports } from "./pages/Reports";
import { ResearchAnalytics } from "./pages/ResearchAnalytics";
import { Settings } from "./pages/Settings";
import { UploadRecordings } from "./pages/UploadRecordings";

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/" element={<Overview />} />
        <Route path="/upload" element={<UploadRecordings />} />
        <Route path="/workstation" element={<EEGWorkstation />} />
        <Route path="/analysis" element={<AIAnalysis />} />
        <Route path="/analytics" element={<ResearchAnalytics />} />
        <Route path="/models" element={<ModelLaboratory />} />
        <Route path="/reports" element={<Reports />} />
        <Route path="/datasets" element={<Datasets />} />
        <Route path="/settings" element={<Settings />} />
        {plannedRoutes.map((route) => (
          <Route
            key={route.path}
            path={route.path}
            element={<Planned {...route.page} />}
          />
        ))}
        <Route
          path="*"
          element={
            <Planned
              title="Page not found"
              description="This address does not match a page in this build."
              summary="Use the navigation on the left."
              missing={["A valid route"]}
            />
          }
        />
      </Route>
    </Routes>
  );
}
