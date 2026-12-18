import { Link } from "react-router-dom";
import {
  Activity,
  ArrowUpRight,
  Brain,
  Cpu,
  Database,
  FilePlus2,
  Server,
  Waves,
  type LucideIcon,
} from "lucide-react";

import { api } from "../lib/api";
import { useApi } from "../lib/useApi";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import { StatusDot } from "../components/ui/StatusDot";

function Tile({
  label,
  value,
  hint,
  icon: Icon,
}: {
  label: string;
  value: string;
  hint: string;
  icon: LucideIcon;
}) {
  return (
    <div className="group rounded-2xl border border-border/70 bg-gradient-to-b from-navy-850/95 to-navy-850/75 px-5 py-4 shadow-[0_14px_36px_rgba(2,8,23,0.18)] transition-colors hover:border-cyan-accent/30">
      <div className="flex items-center justify-between gap-3">
        <p className="text-[10px] font-semibold tracking-[0.16em] text-ink-dim uppercase">
          {label}
        </p>
        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-navy-800/80 text-cyan-accent/80 transition-colors group-hover:text-cyan-accent">
          <Icon className="h-4 w-4" aria-hidden="true" />
        </span>
      </div>
      <p className="mt-2 font-mono text-xl text-ink">{value}</p>
      <p className="mt-1 text-[11px] leading-5 text-ink-muted">{hint}</p>
    </div>
  );
}

const QUICK_ACTIONS: {
  to: string;
  title: string;
  description: string;
  icon: LucideIcon;
}[] = [
  {
    to: "/upload",
    title: "Upload a recording",
    description: "Add an EDF, EDF+ or CSV file and check its header.",
    icon: FilePlus2,
  },
  {
    to: "/workstation",
    title: "Open EEG Workstation",
    description: "Inspect traces, filters, events and annotations.",
    icon: Waves,
  },
  {
    to: "/analysis",
    title: "Run AI Analysis",
    description: "Score a stored recording with the active model.",
    icon: Activity,
  },
  {
    to: "/models",
    title: "Model Laboratory",
    description: "Review checkpoints, splits, metrics and registry.",
    icon: Brain,
  },
];

export function Overview() {
  const health = useApi(api.health);
  const info = useApi(api.systemInfo);
  const models = useApi(api.models);
  const recordings = useApi(api.recordings.list);

  const activeModel = models.data?.models.find(
    (m) => m.model_name === models.data?.active_model_id,
  );
  const pythonVersion = info.data?.python_version ?? "...";
  const platformVersion = health.data?.version ?? info.data?.version ?? "...";

  return (
    <div className="space-y-6">
      <PageHeader
        title="Overview"
        description="Platform state of this build. Every value below is read from the running backend or the model registry. There are no sample recordings or example metrics."
        action={<Badge tone="info">Research workspace</Badge>}
      />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Tile
          icon={Server}
          label="Platform version"
          value={platformVersion}
          hint={health.data ? `${health.data.app} backend` : "reading backend"}
        />
        <Tile
          icon={Brain}
          label="Active model"
          value={activeModel?.version ?? "none"}
          hint={
            activeModel
              ? `${activeModel.model_name} · ${activeModel.architecture}`
              : "No trained checkpoint is registered yet"
          }
        />
        <Tile
          icon={Database}
          label="Recordings"
          value={recordings.data ? String(recordings.data.total) : "..."}
          hint={
            recordings.error
              ? "Backend did not return the recording list"
              : "Stored on this machine, not used for training"
          }
        />
        <Tile
          icon={Cpu}
          label="Python runtime"
          value={pythonVersion}
          hint={info.data ? info.data.environment : "reading backend"}
        />
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {QUICK_ACTIONS.map(({ to, title, description, icon: Icon }) => (
          <Link
            key={to}
            to={to}
            className="group flex items-start gap-3 rounded-2xl border border-border/70 bg-navy-850/70 p-4 transition-all hover:-translate-y-0.5 hover:border-cyan-accent/35 hover:bg-navy-800/70"
          >
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-cyan-accent/10 text-cyan-accent">
              <Icon className="h-4 w-4" aria-hidden="true" />
            </span>
            <span className="min-w-0 flex-1">
              <span className="flex items-center justify-between gap-2 text-sm font-medium text-ink">
                {title}
                <ArrowUpRight
                  className="h-3.5 w-3.5 shrink-0 text-ink-dim transition-colors group-hover:text-cyan-accent"
                  aria-hidden="true"
                />
              </span>
              <span className="mt-1 block text-xs leading-5 text-ink-muted">
                {description}
              </span>
            </span>
          </Link>
        ))}
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card
          title="Service health"
          subtitle="Import and database checks run on each request"
          className="xl:col-span-2"
        >
          {health.error && (
            <p className="text-sm text-danger">{health.error}</p>
          )}
          {health.loading && !health.data && (
            <p className="text-sm text-ink-muted">Checking backend...</p>
          )}
          {health.data && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <StatusDot
                  state={health.data.status === "ok" ? "ok" : "warn"}
                  label={
                    health.data.status === "ok"
                      ? "All components ready"
                      : "One or more components unavailable"
                  }
                />
                <span className="text-xs text-ink-dim">
                  {health.data.components.length + 1} components checked
                </span>
              </div>
              <ul className="divide-y divide-border-soft/70">
                {[health.data.database, ...health.data.components].map((c) => (
                  <li key={c.name} className="flex items-start gap-3 py-2.5">
                    <StatusDot
                      state={c.status === "available" ? "ok" : "error"}
                      label=""
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-baseline justify-between gap-4">
                        <span className="font-mono text-xs text-ink">{c.name}</span>
                        <span className="shrink-0 text-[10px] tracking-[0.12em] text-ink-dim uppercase">
                          {c.status === "available" ? "available" : "unavailable"}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        {c.detail}
                      </p>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Card>

        <Card title="Dataset and model status">
          <dl className="space-y-4 text-sm">
            <div>
              <dt className="text-[10px] tracking-[0.14em] text-ink-dim uppercase">
                Training dataset
              </dt>
              <dd className="mt-1 text-ink">CHB-MIT Scalp EEG</dd>
              <dd className="mt-0.5 text-xs leading-5 text-ink-muted">
                Local records prepared with patient-wise splits. See the README
                for measured coverage.
              </dd>
            </div>
            <div>
              <dt className="text-[10px] tracking-[0.14em] text-ink-dim uppercase">
                Registered models
              </dt>
              <dd className="mt-1 font-mono text-ink">
                {models.data ? models.data.models.length : "..."}
              </dd>
              <dd className="mt-0.5 max-w-xs text-xs leading-5 text-ink-muted">
                {models.data?.note ?? "Reading the model registry."}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] tracking-[0.14em] text-ink-dim uppercase">
                Evaluation results
              </dt>
              <dd className="mt-1 text-xs leading-5 text-ink-muted">
                Real patient-independent evaluation metrics come from stored
                runs and are shown on the{" "}
                <Link className="text-cyan-accent hover:underline" to="/analytics">
                  Research Analytics page
                </Link>
                .
              </dd>
            </div>
          </dl>
        </Card>
      </div>

      <Card title="Build roadmap for this workspace">
        <ul className="grid gap-x-8 gap-y-1 text-sm md:grid-cols-2">
          {[
            ["Project skeleton, API and design system", "ready"],
            ["EEG upload, checksum storage and EDF parsing", "ready"],
            ["Signal processing and segmentation", "ready"],
            ["CHB-MIT preparation and patient-wise splits", "ready"],
            ["Model training and evaluation", "ready"],
            ["Inference, uncertainty and explainability", "ready"],
            ["Research analytics page", "ready"],
            ["Model Laboratory page", "ready"],
            ["Research report generation", "ready"],
            ["Automated test suite", "planned"],
          ].map(([label, state]) => (
            <li
              key={label}
              className="flex items-center justify-between gap-3 border-b border-border-soft/60 py-2 last:border-0"
            >
              <span className="text-ink-muted">{label}</span>
              <Badge tone={state === "ready" ? "ok" : "neutral"}>{state}</Badge>
            </li>
          ))}
        </ul>
        <p className="mt-4 text-xs text-ink-dim">
          API reference:{" "}
          <Link className="text-cyan-accent hover:underline" to="/settings">
            Settings shows the live endpoints
          </Link>
          . Dataset source notes are on the{" "}
          <Link className="text-cyan-accent hover:underline" to="/datasets">
            Dataset Information page
          </Link>
          .
        </p>
      </Card>
    </div>
  );
}
