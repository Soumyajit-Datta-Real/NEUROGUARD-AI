import { Link } from "react-router-dom";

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
}: {
  label: string;
  value: string;
  hint: string;
}) {
  return (
    <div className="rounded-xl border border-border/80 bg-navy-850/90 px-5 py-4 shadow-[0_10px_30px_rgba(2,8,23,0.12)]">
      <p className="text-[10px] font-semibold tracking-[0.16em] text-ink-dim uppercase">
        {label}
      </p>
      <p className="mt-2 font-mono text-lg text-ink">{value}</p>
      <p className="mt-1 text-[11px] text-ink-muted">{hint}</p>
    </div>
  );
}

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
        action={<Badge tone="warn">Release 0.1 &middot; scaffolding</Badge>}
      />

      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <Tile
          label="Platform version"
          value={platformVersion}
          hint={health.data ? `${health.data.app} backend` : "reading backend"}
        />
        <Tile
          label="Model version"
          value={activeModel?.version ?? "none"}
          hint={
            activeModel
              ? `${activeModel.architecture} on ${activeModel.training_dataset ?? "unknown dataset"}`
              : "No trained checkpoint is registered yet"
          }
        />
        <Tile
          label="Recordings"
          value={
            recordings.data ? String(recordings.data.total) : "..."
          }
          hint={
            recordings.error
              ? "Backend did not return the recording list"
              : "Stored on this machine, not used for training"
          }
        />
        <Tile
          label="Python runtime"
          value={pythonVersion}
          hint={info.data ? info.data.environment : "reading backend"}
        />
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
              <ul className="divide-y divide-border-soft">
                {[health.data.database, ...health.data.components].map((c) => (
                  <li key={c.name} className="flex items-start gap-3 py-2">
                    <StatusDot
                      state={c.status === "available" ? "ok" : "error"}
                      label=""
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-baseline justify-between gap-4">
                        <span className="font-mono text-xs text-ink">{c.name}</span>
                        <span className="shrink-0 text-[11px] tracking-wide text-ink-dim uppercase">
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
          <dl className="space-y-3 text-sm">
            <div>
              <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                Training dataset
              </dt>
              <dd className="mt-1 text-ink">CHB-MIT Scalp EEG</dd>
                              <dd className="text-xs text-ink-muted">
                Local subset prepared with patient-wise splits. See the README
                for measured coverage.
              </dd>
            </div>
            <div>
              <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                Registered models
              </dt>
              <dd className="mt-1 font-mono text-ink">
                {models.data ? models.data.models.length : "..."}
              </dd>
              <dd className="max-w-xs text-xs text-ink-muted">
                {models.data?.note ?? "Reading the model registry."}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                Evaluation results
              </dt>
              <dd className="mt-1 text-xs text-ink-muted">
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
        <ul className="grid gap-x-8 gap-y-2 text-sm md:grid-cols-2">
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
              className="flex items-center justify-between gap-3 border-b border-border-soft py-1.5 last:border-0"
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
