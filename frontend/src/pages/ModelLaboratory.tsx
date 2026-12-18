import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  KeyRound,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  Trash2,
} from "lucide-react";

import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import {
  ApiError,
  api,
  type CheckpointSummary,
  type ModelComparisonGroup,
  type ModelLabResponse,
} from "../lib/api";
import { formatBytes, formatDateTime } from "../lib/format";

const TOKEN_KEY = "neuroguard-admin-token";

function num(value: unknown, digits = 3): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "-";
  return value.toFixed(digits);
}

function pct(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "-";
  return `${(value * 100).toFixed(1)}%`;
}

function Disclaimer() {
  return (
    <p className="flex items-start gap-2 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      Research finding only. Not a medical diagnosis. Every checkpoint,
      configuration, split and metric on this page is read from files on this
      machine or from stored evaluation rows.
    </p>
  );
}

function Tile({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint?: string;
}) {
  return (
    <div className="rounded-lg border border-border bg-navy-850 px-4 py-3">
      <p className="text-[10px] font-semibold tracking-[0.16em] text-ink-dim uppercase">
        {label}
      </p>
      <p className="mt-2 font-mono text-lg text-ink">{value}</p>
      {hint && <p className="mt-1 text-[11px] text-ink-muted">{hint}</p>}
    </div>
  );
}

const LOWER_IS_BETTER = new Set(["false_alarms_per_hour"]);

function metricLabel(key: string): string {
  return key.replace(/_/g, " ");
}

function ComparisonGroupCard({ group }: { group: ModelComparisonGroup }) {
  const metrics = Object.entries(group.metrics);
  return (
    <div className="rounded-lg border border-border-soft bg-navy-900/40 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone="info">{group.architecture}</Badge>
        {group.dataset && <Badge tone="neutral">{group.dataset}</Badge>}
        <span className="font-mono text-[11px] text-ink-muted">
          {group.checkpoint_count} checkpoint(s)
        </span>
        {group.seeds.length > 0 && (
          <span className="font-mono text-[11px] text-ink-dim">
            seeds {group.seeds.join(", ")}
          </span>
        )}
      </div>
      <p className="mt-2 font-mono text-[10px] break-all text-ink-dim">
        {group.checkpoints.join(" · ")}
      </p>
      {metrics.length === 0 ? (
        <p className="mt-3 text-xs text-ink-dim">
          This group has no stored test metrics.
        </p>
      ) : (
        <div className="mt-3 grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
          {metrics.map(([key, value]) => (
            <div
              key={key}
              className="rounded border border-border-soft bg-navy-850 px-3 py-2"
            >
              <p className="text-[10px] tracking-wider text-ink-dim uppercase">
                {metricLabel(key)}
                {LOWER_IS_BETTER.has(key) ? " (lower is better)" : ""}
              </p>
              <p className="mt-1 font-mono text-base text-ink">
                {value.mean.toFixed(3)}
                {value.n > 1 ? (
                  <span className="text-xs text-ink-muted">
                    {" "}± {value.std.toFixed(3)}
                  </span>
                ) : (
                  <span className="text-[11px] text-ink-dim"> single run</span>
                )}
              </p>
              <p className="mt-0.5 font-mono text-[10px] text-ink-dim">
                range {value.min.toFixed(3)}-{value.max.toFixed(3)} · n={value.n}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function ComparisonCard({ groups }: { groups: ModelComparisonGroup[] }) {
  return (
    <Card
      title="Checkpoint comparison"
      subtitle="Test metrics grouped by architecture and dataset. Mean, sample standard deviation (ddof=1) and range are computed from stored checkpoint metrics. No value is inferred."
    >
      {groups.length === 0 ? (
        <p className="text-sm text-ink-muted">
          No checkpoint has stored test metrics yet. Train or copy a checkpoint
          with metrics.json to compare runs here.
        </p>
      ) : (
        <div className="space-y-3">
          {groups.map((group) => (
            <ComparisonGroupCard
              key={`${group.architecture}:${group.dataset ?? "none"}`}
              group={group}
            />
          ))}
        </div>
      )}
    </Card>
  );
}

function JsonBlock({ value }: { value: unknown }) {
  if (value == null) return <p className="text-xs text-ink-dim">Not stored.</p>;
  return (
    <pre className="max-h-64 overflow-auto rounded border border-border-soft bg-navy-900 px-2 py-1.5 font-mono text-[11px] whitespace-pre-wrap text-ink-muted">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

function MetricPairs({ metrics }: { metrics: Record<string, unknown> | null }) {
  if (!metrics || Object.keys(metrics).length === 0) {
    return <p className="text-xs text-ink-dim">Not stored.</p>;
  }
  return (
    <dl className="grid grid-cols-2 gap-1 text-[11px]">
      {Object.entries(metrics).map(([key, value]) => (
        <div key={key} className="flex justify-between gap-2 border-b border-border-soft py-0.5">
          <dt className="text-ink-dim">{key}</dt>
          <dd className="font-mono text-ink">
            {typeof value === "number"
              ? Number.isInteger(value)
                ? String(value)
                : value.toFixed(4)
              : typeof value === "object"
                ? JSON.stringify(value)
                : String(value)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function CheckpointRow({ checkpoint }: { checkpoint: CheckpointSummary }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border-b border-border-soft last:border-0">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        className="flex w-full flex-wrap items-center gap-3 px-4 py-2.5 text-left text-xs hover:bg-navy-700/30"
      >
        {open ? (
          <ChevronDown className="h-3.5 w-3.5 text-ink-dim" aria-hidden="true" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 text-ink-dim" aria-hidden="true" />
        )}
        <span className="font-mono text-ink">{checkpoint.path}</span>
        <Badge tone="neutral">{checkpoint.architecture}</Badge>
        {checkpoint.dataset && <Badge tone="neutral">{checkpoint.dataset}</Badge>}
        {checkpoint.is_active && <Badge tone="ok">active</Badge>}
        {checkpoint.registered_model_name && !checkpoint.is_active && (
          <Badge tone="info">registered</Badge>
        )}
        <span className="ml-auto flex flex-wrap items-center gap-2 font-mono text-[11px] text-ink-muted">
          <span>seed {checkpoint.seed ?? "-"}</span>
          <span>epoch {checkpoint.best_epoch ?? "-"}</span>
          <span>{formatBytes(checkpoint.size_bytes)}</span>
          {checkpoint.inference_compatible ? (
            <Badge tone="ok">inference ready</Badge>
          ) : (
            <Badge tone="neutral">not for seizure inference</Badge>
          )}
        </span>
      </button>
      {open && (
        <div className="space-y-4 border-t border-border-soft bg-navy-900/40 px-4 py-3 text-xs">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">Description</p>
              <p className="mt-1 text-ink">{checkpoint.description || "-"}</p>
            </div>
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">Labels</p>
              <p className="mt-1 font-mono text-ink">
                {checkpoint.labels.length > 0 ? checkpoint.labels.join(", ") : "-"}
              </p>
            </div>
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">Channels / threshold</p>
              <p className="mt-1 font-mono text-ink">
                {checkpoint.channel_count ?? "-"} channels · threshold{" "}
                {checkpoint.threshold ?? "-"}
              </p>
            </div>
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">Modified</p>
              <p className="mt-1 font-mono text-ink">
                {formatDateTime(checkpoint.modified_at)}
              </p>
            </div>
          </div>
          <div>
            <p className="text-[10px] tracking-widest text-ink-dim uppercase">Files</p>
            <ul className="mt-1 flex flex-wrap gap-2 font-mono text-[11px] text-ink-muted">
              {checkpoint.files.map((file) => (
                <li key={file.name} className="rounded border border-border-soft px-2 py-0.5">
                  {file.name} · {formatBytes(file.size_bytes)}
                </li>
              ))}
            </ul>
          </div>
          <div className="grid gap-4 xl:grid-cols-2">
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">
                Training configuration
              </p>
              <div className="mt-1">
                <JsonBlock value={checkpoint.training_config} />
              </div>
            </div>
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">
                Split information
              </p>
              <div className="mt-1">
                <JsonBlock value={checkpoint.split} />
              </div>
            </div>
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">
                Validation metrics
              </p>
              <div className="mt-1">
                <MetricPairs metrics={checkpoint.validation_metrics} />
              </div>
            </div>
            <div>
              <p className="text-[10px] tracking-widest text-ink-dim uppercase">
                Test metrics
              </p>
              <div className="mt-1">
                <MetricPairs metrics={checkpoint.test_metrics} />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function ModelLaboratory() {
  const [adminToken, setAdminToken] = useState<string>(
    () => sessionStorage.getItem(TOKEN_KEY) ?? "",
  );
  const [tokenInput, setTokenInput] = useState(adminToken);
  const [data, setData] = useState<ModelLabResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const [busy, setBusy] = useState<string | null>(null);

  const [registerName, setRegisterName] = useState("");
  const [registerVersion, setRegisterVersion] = useState("0.1.0");
  const [registerPath, setRegisterPath] = useState("");
  const [registerActivate, setRegisterActivate] = useState(true);
  const [researchStatusDraft, setResearchStatusDraft] = useState<
    Record<string, "experimental" | "validated" | "unusable">
  >({});
  const [researchRationale, setResearchRationale] = useState<Record<string, string>>({});

  const [recipeId, setRecipeId] = useState("");
  const [runName, setRunName] = useState("");
  const [seedsText, setSeedsText] = useState("42");
  const [epochsText, setEpochsText] = useState("");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .modelLab(adminToken || undefined)
      .then((result) => {
        if (cancelled) return;
        setData(result);
        setError(null);
      })
      .catch((caught: unknown) => {
        if (cancelled) return;
        setData(null);
        setError(
          caught instanceof ApiError
            ? caught.message
            : "The Model Laboratory catalog could not be loaded.",
        );
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [adminToken, reloadToken]);

  useEffect(() => {
    if (recipeId) return;
    const first = data?.training_recipes.find((recipe) => recipe.available);
    if (first) setRecipeId(first.id);
  }, [data, recipeId]);

  const hasRunningJob =
    data?.training_jobs.some((job) => job.status === "running") ?? false;

  useEffect(() => {
    if (!hasRunningJob) return;
    const timer = window.setInterval(
      () => setReloadToken((value) => value + 1),
      3000,
    );
    return () => window.clearInterval(timer);
  }, [hasRunningJob]);

  function applyToken() {
    const clean = tokenInput.trim();
    setAdminToken(clean);
    if (clean) sessionStorage.setItem(TOKEN_KEY, clean);
    else sessionStorage.removeItem(TOKEN_KEY);
  }

  async function runAction(key: string, action: () => Promise<string>) {
    if (busy) return;
    setBusy(key);
    setError(null);
    setMessage(null);
    try {
      setMessage(await action());
      setReloadToken((value) => value + 1);
    } catch (caught: unknown) {
      setError(
        caught instanceof ApiError ? caught.message : "The action failed.",
      );
    } finally {
      setBusy(null);
    }
  }

  function register() {
    void runAction("register", async () => {
      const entry = await api.registerModel({
        model_name: registerName.trim(),
        version: registerVersion.trim(),
        model_dir: registerPath,
        activate: registerActivate,
      });
      setRegisterName("");
      return `Registered ${entry.model_name} v${entry.version}.`;
    });
  }

  function activate(name: string) {
    void runAction(`activate:${name}`, async () => {
      await api.activateModel(name);
      return `${name} is now the active model.`;
    });
  }

  function unregister(name: string) {
    void runAction(`unregister:${name}`, async () => {
      const result = await api.unregisterModel(name);
      return `${result.model_name} was removed from the registry. Checkpoint files stay on disk.`;
    });
  }

  function updateResearchStatus(
    name: string,
    status: "experimental" | "validated" | "unusable",
  ) {
    const rationale = researchRationale[name]?.trim() ?? "";
    void runAction(`research-status:${name}`, async () => {
      await api.setResearchStatus(name, status, rationale, adminToken);
      return `${name} research status set to ${status}.`;
    });
  }

  function startTraining() {
    void runAction("train", async () => {
      const seeds = seedsText
        .split(/[,\s]+/)
        .filter(Boolean)
        .map((item) => Number(item));
      const epochs = epochsText.trim() ? Number(epochsText.trim()) : null;
      const job = await api.startTraining(
        { recipe: recipeId, run_name: runName.trim(), seeds, epochs },
        adminToken,
      );
      setRunName("");
      return `Training job ${job.id.slice(0, 8)} started for runs/${job.run_name}.`;
    });
  }

  const completed = (data?.checkpoints ?? []).filter(
    (item) => item.registered_model_name === null,
  );
  const authorized = data?.training.authorized ?? false;
  const configured = data?.training.configured ?? false;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Laboratory"
        description="Model architectures, versions and checkpoints on this machine. Each checkpoint shows its training configuration, patient-wise split, validation and test metrics, and stored evaluation history. Checkpoint activation and training live here; training needs the admin role."
        action={
          <div className="flex items-center gap-2">
            <Badge tone="warn">research only</Badge>
            <button
              type="button"
              onClick={() => setReloadToken((value) => value + 1)}
              className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink"
            >
              <RefreshCw className="h-3 w-3" aria-hidden="true" />
              Refresh
            </button>
          </div>
        }
      />

      <Disclaimer />

      {error && (
        <p
          role="alert"
          className="flex items-start gap-2 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          {error}
        </p>
      )}
      {message && (
        <p className="rounded border border-ok/40 bg-ok/10 px-3 py-2 text-sm text-ok">
          {message}
        </p>
      )}

      {loading && !data && (
        <Card title="Loading model catalog">
          <p className="text-sm text-ink-muted">Reading checkpoints and registry...</p>
        </Card>
      )}

      {data && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            <Tile
              label="Architectures"
              value={String(data.architectures.length)}
              hint="found on disk or in the registry"
            />
            <Tile
              label="Checkpoints"
              value={String(data.checkpoints.length)}
              hint="folders with model.pt"
            />
            <Tile
              label="Registered models"
              value={String(data.registered_models.length)}
              hint={`active: ${data.active_model_id ?? "none"}`}
            />
            <Tile
              label="Stored evaluations"
              value={String(data.evaluations.length)}
              hint="rows from the evaluation script"
            />
            <Tile
              label="Comparison groups"
              value={String(data.comparisons.length)}
              hint="architecture and dataset groups with test metrics"
            />
          </div>

          <Card
            title="Architectures"
            subtitle="Grouped from real checkpoint metadata and registry entries."
            padded={false}
          >
            {data.architectures.length === 0 ? (
              <p className="px-4 py-6 text-sm text-ink-muted">
                No checkpoint exists under the model directory yet.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-navy-900 text-ink-dim">
                    <tr>
                      <th className="px-4 py-2 font-medium">Architecture</th>
                      <th className="px-4 py-2 font-medium">Description</th>
                      <th className="px-4 py-2 font-medium">Checkpoints</th>
                      <th className="px-4 py-2 font-medium">Datasets</th>
                      <th className="px-4 py-2 font-medium">Registered models</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-soft text-ink-muted">
                    {data.architectures.map((item) => (
                      <tr key={item.architecture}>
                        <td className="px-4 py-2 font-mono text-ink">
                          {item.architecture}
                        </td>
                        <td className="px-4 py-2">{item.description}</td>
                        <td className="px-4 py-2 font-mono">{item.checkpoint_count}</td>
                        <td className="px-4 py-2 font-mono">
                          {item.datasets.length > 0 ? item.datasets.join(", ") : "-"}
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {item.registered_models.length > 0
                            ? item.registered_models.join(", ")
                            : "-"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>

          <Card
            title="Checkpoints"
            subtitle="Select a row to view its training configuration, split and metrics. Files are read-only here."
            padded={false}
          >
            {data.checkpoints.length === 0 ? (
              <p className="px-4 py-6 text-sm text-ink-muted">
                No checkpoint folder with model.pt was found.
              </p>
            ) : (
              <div>
                {data.checkpoints.map((checkpoint) => (
                  <CheckpointRow key={checkpoint.path} checkpoint={checkpoint} />
                ))}
              </div>
            )}
          </Card>

          <ComparisonCard groups={data.comparisons} />

          <Card
            title="Registered models and checkpoint management"
            subtitle="Register a checkpoint, set the active model, or remove a model from the registry. Removal does not delete files."
          >
            <div className="space-y-5">
              <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-5">
                <label className="text-xs text-ink-muted">
                  Model name
                  <input
                    value={registerName}
                    onChange={(event) => setRegisterName(event.target.value)}
                    placeholder="seizure-chbmit-seed42"
                    className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                  />
                </label>
                <label className="text-xs text-ink-muted">
                  Version
                  <input
                    value={registerVersion}
                    onChange={(event) => setRegisterVersion(event.target.value)}
                    className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                  />
                </label>
                <label className="text-xs text-ink-muted xl:col-span-2">
                  Checkpoint folder
                  <select
                    value={registerPath}
                    onChange={(event) => setRegisterPath(event.target.value)}
                    className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                  >
                    <option value="">Choose a checkpoint</option>
                    {data.checkpoints
                      .filter((item) => item.inference_compatible)
                      .map((item) => (
                        <option key={item.path} value={item.path}>
                          {item.path}
                        </option>
                      ))}
                  </select>
                </label>
                <div className="flex items-end gap-2">
                  <label className="flex items-center gap-1 text-xs text-ink-muted">
                    <input
                      type="checkbox"
                      checked={registerActivate}
                      onChange={(event) => setRegisterActivate(event.target.checked)}
                    />
                    Activate
                  </label>
                  <button
                    type="button"
                    onClick={register}
                    disabled={
                      busy !== null ||
                      !registerName.trim() ||
                      !registerVersion.trim() ||
                      !registerPath
                    }
                    className="inline-flex items-center gap-1 rounded bg-cyan-accent/15 px-3 py-1.5 text-xs font-medium text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {busy === "register" && (
                      <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                    )}
                    Register
                  </button>
                </div>
              </div>
              <p className="text-[11px] text-ink-dim">
                Only checkpoints that are inference compatible for the seizure
                model are listed. Unregistered checkpoints can be registered
                after review. {completed.length} checkpoint(s) are unregistered.
              </p>

              {data.registered_models.length === 0 ? (
                <p className="text-sm text-ink-muted">
                  No model is registered yet. Register a checkpoint above to use
                  it for analysis.
                </p>
              ) : (
                <div className="overflow-x-auto rounded border border-border-soft">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-navy-900 text-ink-dim">
                      <tr>
                        <th className="px-3 py-2 font-medium">Model</th>
                        <th className="px-3 py-2 font-medium">Version</th>
                        <th className="px-3 py-2 font-medium">Architecture</th>
                        <th className="px-3 py-2 font-medium">Checkpoint</th>
                        <th className="px-3 py-2 font-medium">Runtime</th>
                        <th className="px-3 py-2 font-medium">Research status</th>
                        <th className="px-3 py-2 font-medium">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border-soft text-ink-muted">
                      {data.registered_models.map((entry) => (
                        <tr key={entry.model_name}>
                          <td className="px-3 py-2 font-mono text-ink">
                            {entry.model_name}
                          </td>
                          <td className="px-3 py-2 font-mono">{entry.version}</td>
                          <td className="px-3 py-2 font-mono">{entry.architecture}</td>
                          <td className="px-3 py-2 font-mono">
                            {entry.checkpoint_location}
                          </td>
                          <td className="px-3 py-2">
                            {entry.is_active ? (
                              <Badge tone="ok">active</Badge>
                            ) : (
                              <Badge tone="neutral">registered</Badge>
                            )}
                          </td>
                          <td className="min-w-64 px-3 py-2">
                            <Badge
                              tone={
                                (entry.research_status ?? "experimental") === "validated"
                                  ? "ok"
                                  : (entry.research_status ?? "experimental") === "unusable"
                                    ? "danger"
                                    : "warn"
                              }
                            >
                              {entry.research_status ?? "experimental"}
                            </Badge>
                            <div className="mt-2 space-y-1">
                              <select
                                aria-label={`Research status for ${entry.model_name}`}
                                value={
                                  researchStatusDraft[entry.model_name] ??
                                  entry.research_status ??
                                  "experimental"
                                }
                                onChange={(event) =>
                                  {
                                    const next = event.target.value;
                                    if (
                                      next === "experimental" ||
                                      next === "validated" ||
                                      next === "unusable"
                                    ) {
                                      setResearchStatusDraft((current) => ({
                                        ...current,
                                        [entry.model_name]: next,
                                      }));
                                    }
                                  }
                                }
                                className="w-full rounded border border-border bg-navy-900 px-2 py-1 text-[11px] text-ink"
                              >
                                <option value="experimental">experimental</option>
                                <option value="validated">validated for research use</option>
                                <option value="unusable">unusable</option>
                              </select>
                              <input
                                type="text"
                                minLength={10}
                                maxLength={512}
                                aria-label={`Research status rationale for ${entry.model_name}`}
                                placeholder="Document review rationale (10+ characters)"
                                value={researchRationale[entry.model_name] ?? ""}
                                onChange={(event) =>
                                  setResearchRationale((current) => ({
                                    ...current,
                                    [entry.model_name]: event.target.value,
                                  }))
                                }
                                className="w-full rounded border border-border bg-navy-900 px-2 py-1 text-[11px] text-ink"
                              />
                              <button
                                type="button"
                                onClick={() =>
                                  updateResearchStatus(
                                    entry.model_name,
                                    researchStatusDraft[entry.model_name] ??
                                      entry.research_status ??
                                      "experimental",
                                  )
                                }
                                disabled={
                                  !authorized ||
                                  busy !== null ||
                                  (researchRationale[entry.model_name]?.trim().length ??
                                    0) < 10
                                }
                                className="rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-cyan-accent disabled:cursor-not-allowed disabled:opacity-40"
                              >
                                Save status
                              </button>
                              <p className="text-[10px] text-ink-dim">
                                Validated means reviewed for research use, not clinical use.
                              </p>
                            </div>
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex justify-end gap-2">
                              <button
                                type="button"
                                onClick={() => activate(entry.model_name)}
                                disabled={busy !== null || entry.is_active}
                                className="rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-cyan-accent disabled:cursor-not-allowed disabled:opacity-40"
                              >
                                Activate
                              </button>
                              <button
                                type="button"
                                onClick={() => unregister(entry.model_name)}
                                disabled={busy !== null}
                                className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-danger disabled:cursor-not-allowed disabled:opacity-40"
                              >
                                <Trash2 className="h-3 w-3" aria-hidden="true" />
                                Unregister
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </Card>

          <Card
            title="Evaluation history"
            subtitle="Stored held-out evaluation runs from the research evaluation script."
            padded={false}
          >
            {data.evaluations.length === 0 ? (
              <p className="px-4 py-6 text-sm text-ink-muted">
                No evaluation run is stored yet. Run the evaluation script to add
                real held-out results.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-navy-900 text-ink-dim">
                    <tr>
                      <th className="px-3 py-2 font-medium">Model</th>
                      <th className="px-3 py-2 font-medium">Version</th>
                      <th className="px-3 py-2 font-medium">Architecture</th>
                      <th className="px-3 py-2 font-medium">Dataset</th>
                      <th className="px-3 py-2 font-medium">Partition</th>
                      <th className="px-3 py-2 font-medium">Seed</th>
                      <th className="px-3 py-2 font-medium">AUROC</th>
                      <th className="px-3 py-2 font-medium">F1</th>
                      <th className="px-3 py-2 font-medium">FA/hour</th>
                      <th className="px-3 py-2 font-medium">Created</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-soft text-ink-muted">
                    {data.evaluations.map((row) => (
                      <tr key={row.id}>
                        <td className="px-3 py-2 text-ink">{row.model_name}</td>
                        <td className="px-3 py-2">{row.model_version}</td>
                        <td className="px-3 py-2 font-mono">{row.architecture}</td>
                        <td className="px-3 py-2">{row.dataset}</td>
                        <td className="px-3 py-2">{row.partition}</td>
                        <td className="px-3 py-2 font-mono">{row.seed ?? "-"}</td>
                        <td className="px-3 py-2 font-mono">{num(row.headline.auroc)}</td>
                        <td className="px-3 py-2 font-mono">{pct(row.headline.f1)}</td>
                        <td className="px-3 py-2 font-mono">
                          {num(row.headline.false_alarms_per_hour, 2)}
                        </td>
                        <td className="px-3 py-2">{formatDateTime(row.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>

          <Card
            title="Training controls"
            subtitle="Training runs real training jobs on local exported features. Only the admin role can start a run."
          >
            <div className="space-y-4">
              <div className="flex flex-wrap items-end gap-3">
                <div className="text-xs">
                  <p className="text-ink-dim">Role status</p>
                  <div className="mt-1 flex flex-wrap gap-2">
                    {!configured && (
                      <Badge tone="danger">training disabled on backend</Badge>
                    )}
                    {configured && !authorized && (
                      <Badge tone="warn">admin token needed</Badge>
                    )}
                    {authorized && <Badge tone="ok">admin role verified</Badge>}
                  </div>
                </div>
                <label className="block w-full min-w-0 text-xs text-ink-muted sm:min-w-64 sm:flex-1">
                  {data.training.header} (kept only for this browser tab)
                  <input
                    type="password"
                    value={tokenInput}
                    onChange={(event) => setTokenInput(event.target.value)}
                    autoComplete="off"
                    className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                  />
                </label>
                <button
                  type="button"
                  onClick={applyToken}
                  className="inline-flex items-center gap-1 rounded border border-border px-3 py-1.5 text-xs text-ink-muted hover:text-cyan-accent"
                >
                  <KeyRound className="h-3 w-3" aria-hidden="true" />
                  Check role
                </button>
              </div>

              {!configured && (
                <p className="text-sm text-ink-muted">
                  Set NEUROGUARD_ADMIN_TOKEN on the backend to enable the admin
                  role. Training stays disabled until then.
                </p>
              )}

              {configured && !authorized && (
                <p className="text-sm text-ink-muted">
                  Enter the admin token above. Training controls appear only after
                  the backend verifies the role.
                </p>
              )}

              {authorized && (
                <div className="grid gap-3 rounded border border-border-soft bg-navy-900/40 p-4 md:grid-cols-2 xl:grid-cols-5">
                  <label className="text-xs text-ink-muted xl:col-span-2">
                    Recipe
                    <select
                      value={recipeId}
                      onChange={(event) => setRecipeId(event.target.value)}
                      className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                    >
                      {data.training_recipes.map((recipe) => (
                        <option
                          key={recipe.id}
                          value={recipe.id}
                          disabled={!recipe.available}
                        >
                          {recipe.label}
                          {recipe.available ? "" : " (features not ready)"}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="text-xs text-ink-muted">
                    Run name
                    <input
                      value={runName}
                      onChange={(event) => setRunName(event.target.value)}
                      placeholder="lab-run-1"
                      className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                    />
                  </label>
                  <label className="text-xs text-ink-muted">
                    Seeds
                    <input
                      value={seedsText}
                      onChange={(event) => setSeedsText(event.target.value)}
                      placeholder="42,43"
                      className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                    />
                  </label>
                  <label className="text-xs text-ink-muted">
                    Epochs (optional)
                    <input
                      value={epochsText}
                      onChange={(event) => setEpochsText(event.target.value)}
                      placeholder="default"
                      className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                    />
                  </label>
                  <div className="flex items-end">
                    <button
                      type="button"
                      onClick={startTraining}
                      disabled={
                        busy !== null ||
                        !recipeId ||
                        !runName.trim() ||
                        !seedsText.trim()
                      }
                      className="inline-flex items-center gap-1 rounded bg-cyan-accent/15 px-3 py-1.5 text-xs font-medium text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {busy === "train" ? (
                        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      ) : (
                        <Play className="h-3 w-3" aria-hidden="true" />
                      )}
                      Start training
                    </button>
                  </div>
                  <p className="text-[11px] text-ink-dim md:col-span-2 xl:col-span-5">
                    Files are written to runs/&lt;run name&gt; under the model
                    directory. A completed run still needs registration before it
                    can be used for analysis.
                  </p>
                </div>
              )}

              {data.training_jobs.length > 0 && (
                <div className="space-y-2">
                  <p className="text-[11px] text-ink-dim">
                    Jobs are stored in the database, so the list survives a
                    backend restart. A job left running by a stopped backend is
                    marked failed on startup.
                    {hasRunningJob
                      ? " This page refreshes every 3 s while a job runs."
                      : ""}
                  </p>
                  <div className="overflow-x-auto rounded border border-border-soft">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-navy-900 text-ink-dim">
                        <tr>
                          <th className="px-3 py-2 font-medium">Job</th>
                          <th className="px-3 py-2 font-medium">Recipe</th>
                          <th className="px-3 py-2 font-medium">Run</th>
                          <th className="px-3 py-2 font-medium">Seed progress</th>
                          <th className="px-3 py-2 font-medium">Status</th>
                          <th className="px-3 py-2 font-medium">Last message</th>
                          <th className="px-3 py-2 font-medium">Started</th>
                          <th className="px-3 py-2 font-medium">Finished</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border-soft text-ink-muted">
                        {data.training_jobs.map((job) => {
                          const total = job.seeds.length;
                          const done = Math.min(job.seeds_done, total);
                          const percent = total > 0 ? (done / total) * 100 : 0;
                          return (
                            <tr key={job.id}>
                              <td className="px-3 py-2 font-mono">{job.id.slice(0, 8)}</td>
                              <td className="px-3 py-2">{job.recipe}</td>
                              <td className="px-3 py-2 font-mono">{job.output_folder}</td>
                              <td className="min-w-40 px-3 py-2">
                                <div className="h-1.5 w-full overflow-hidden rounded bg-navy-700">
                                  <div
                                    className={
                                      job.status === "failed"
                                        ? "h-full bg-danger"
                                        : job.status === "completed"
                                          ? "h-full bg-ok"
                                          : "h-full bg-cyan-accent"
                                    }
                                    style={{ width: `${percent}%` }}
                                  />
                                </div>
                                <p className="mt-1 font-mono text-[11px]">
                                  {done} / {total} seeds done
                                  {job.status === "running" && job.current_seed != null
                                    ? ` · seed ${job.current_seed}`
                                    : ""}
                                </p>
                                <p className="font-mono text-[10px] text-ink-dim">
                                  seeds {job.seeds.join(", ")}
                                </p>
                              </td>
                              <td className="px-3 py-2">
                                <Badge
                                  tone={
                                    job.status === "completed"
                                      ? "ok"
                                      : job.status === "failed"
                                        ? "danger"
                                        : "warn"
                                  }
                                >
                                  {job.status}
                                </Badge>
                              </td>
                              <td className="max-w-72 px-3 py-2 text-[11px]">
                                <span className="block truncate" title={job.message ?? ""}>
                                  {job.message ?? "-"}
                                </span>
                                {job.error && (
                                  <span className="mt-1 block text-[11px] text-danger">
                                    {job.error}
                                  </span>
                                )}
                              </td>
                              <td className="px-3 py-2">{formatDateTime(job.started_at)}</td>
                              <td className="px-3 py-2">{formatDateTime(job.finished_at)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </Card>

          <p className="text-[11px] text-ink-dim">{data.note}</p>
        </>
      )}

      <p className="text-[11px] text-ink-dim">
        Research finding only. Not a medical diagnosis.
      </p>
    </div>
  );
}
