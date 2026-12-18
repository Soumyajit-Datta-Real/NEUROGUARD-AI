import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Loader2, Play, RefreshCw, ShieldAlert } from "lucide-react";

import { AnnotationComparisonPanel } from "../components/AnnotationComparisonPanel";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import {
  ApiError,
  api,
  type AnalysisDetail,
  type AnalysisSummary,
  type InferenceCompatibility,
  type ModelRegistryEntry,
  type ScoringSummary,
} from "../lib/api";
import { formatDateTime, formatDuration, formatHertz } from "../lib/format";
import { useApi } from "../lib/useApi";

function statusTone(status: string): "neutral" | "ok" | "warn" | "danger" | "info" {
  if (status === "completed") return "ok";
  if (status === "failed") return "danger";
  if (status === "running") return "info";
  return "warn";
}

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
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

function percent(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${(value * 100).toFixed(1)}%`;
}

function Disclaimer() {
  return (
    <p className="flex items-start gap-2 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      Research finding only. Not a medical diagnosis. Model scores are not
      clinical certainty.
    </p>
  );
}

function QualityWarnings({ scoring }: { scoring: ScoringSummary | null }) {
  const quality = scoring?.quality;
  if (!quality) return null;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        <Badge tone={quality.flagged_windows > 0 ? "warn" : "ok"}>
          {quality.flagged_windows} of {quality.windows_checked} windows flagged
        </Badge>
        <Badge tone="neutral">
          flat &lt; {quality.thresholds.flat_std_uv} µV
        </Badge>
        <Badge tone="neutral">
          amplitude &gt; {quality.thresholds.high_ptp_uv} µV
        </Badge>
      </div>
      {quality.warnings.length === 0 ? (
        <p className="text-xs text-ink-muted">
          No flat channel or high-amplitude window was found on the model
          channels.
        </p>
      ) : (
        <ul className="space-y-1 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
          {quality.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function CalibrationBlock({ model }: { model: ModelRegistryEntry | undefined }) {
  const calibration = model?.evaluation_metadata?.calibration;
  if (!calibration || !calibration.bins) return null;
  const entries = Object.entries(calibration.bins);
  if (entries.length === 0) return null;
  return (
    <div>
      <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
        Model calibration (held-out partitions)
      </p>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        {entries.map(([partition, report]) => (
          <div
            key={partition}
            className="rounded border border-border-soft bg-navy-900 px-3 py-2 text-xs text-ink-muted"
          >
            <p className="font-mono text-ink">{partition}</p>
            <p className="mt-1">
              Brier score <span className="font-mono text-ink">{report.brier_score.toFixed(4)}</span>
              {" · "}ECE <span className="font-mono text-ink">{report.ece.toFixed(4)}</span>
            </p>
            <p className="mt-0.5 text-[11px] text-ink-dim">
              {report.samples} windows, {report.positives} seizure
            </p>
          </div>
        ))}
      </div>
      <p className="mt-1.5 text-[11px] text-ink-dim">
        Brier score: mean squared probability error. ECE: gap between predicted
        probability and observed seizure rate. Lower is better.
      </p>
    </div>
  );
}

function NemotronSummaryPanel({
  detail,
  configured,
}: {
  detail: AnalysisDetail;
  configured: boolean;
}) {
  const [summary, setSummary] = useState(detail.nemotron_summary);
  const [model, setModel] = useState(detail.nemotron_model);
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setSummary(detail.nemotron_summary);
    setModel(detail.nemotron_model);
    setConsent(false);
    setError(null);
  }, [detail.id, detail.nemotron_summary, detail.nemotron_model]);

  async function generate() {
    setBusy(true);
    setError(null);
    try {
      const result = await api.analyses.nemotronSummary(detail.id);
      setSummary(result.summary);
      setModel(result.model);
      setConsent(false);
    } catch (caught) {
      setError(
        caught instanceof ApiError
          ? caught.message
          : "Nemotron could not explain this analysis.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-3 rounded-lg border border-blue-accent/30 bg-blue-accent/5 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-ink">Nemotron Ultra explanation</h3>
          <p className="mt-1 text-xs text-ink-muted">
            A language-model summary of the completed EEG model output, not a second
            signal detector or a diagnosis.
          </p>
        </div>
        {model && <Badge tone="info">{model}</Badge>}
      </div>

      {summary && (
        <div className="whitespace-pre-wrap rounded-md border border-border-soft bg-navy-900/80 p-3 text-sm leading-6 text-ink">
          {summary}
        </div>
      )}

      {!summary && !configured ? (
        <p className="text-xs text-warn">
          Nemotron is not configured. Add your NVIDIA API key as{" "}
          <code className="font-mono">NEUROGUARD_NVIDIA_API_KEY</code> in{" "}
          <code className="font-mono">backend/.env</code>, then restart the backend.
        </p>
      ) : !summary ? (
        <>
          <label className="flex items-start gap-2 text-xs leading-5 text-ink-muted">
            <input
              type="checkbox"
              checked={consent}
              onChange={(event) => setConsent(event.target.checked)}
              className="mt-1 accent-cyan-accent"
            />
            <span>
              I consent to send structured scores, event times, signal-quality
              warnings, and channel labels to NVIDIA for this explanation. Raw EEG,
              recording filenames, and subject identifiers are not sent.
            </span>
          </label>
          <button
            type="button"
            onClick={generate}
            disabled={!consent || busy || detail.status !== "completed"}
            className="inline-flex items-center gap-2 rounded-md bg-cyan-accent/15 px-3 py-2 text-xs font-semibold text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {busy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            {summary ? "Load saved explanation" : "Explain with Nemotron"}
          </button>
        </>
      ) : null}

      {error && (
        <p role="alert" className="text-xs text-danger">
          {error}
        </p>
      )}
      <p className="text-[11px] leading-5 text-ink-dim">
        AI-generated research commentary can be inaccurate. Review the measured
        scores and signal yourself; this is not medical advice.
      </p>
    </section>
  );
}

function AnalysisDetailPanel({
  detail,
  model,
}: {
  detail: AnalysisDetail;
  model: ModelRegistryEntry | undefined;
}) {
  const scoring = detail.scoring;
  return (
    <div className="space-y-4">
      <Disclaimer />

      {detail.status === "failed" && (
        <p
          role="alert"
          className="flex items-start gap-2 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          {detail.error_message ?? "The analysis failed."}
        </p>
      )}

      {(detail.status === "queued" || detail.status === "running") && (
        <p className="inline-flex items-center gap-2 text-sm text-ink-muted">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
          The job is {detail.status}. This view refreshes on its own.
        </p>
      )}

      {scoring && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Tile
              label="Windows scored"
              value={String(scoring.windows_scored)}
              hint={`${formatDuration(scoring.duration_seconds)} recording`}
            />
            <Tile
              label="Positive windows"
              value={String(scoring.positive_windows)}
              hint={`threshold ${scoring.threshold}`}
            />
            <Tile
              label="Candidate events"
              value={String(scoring.event_count)}
              hint={
                scoring.events_per_hour != null
                  ? `${scoring.events_per_hour.toFixed(2)} per hour`
                  : "no duration"
              }
            />
            <Tile
              label="Max smoothed probability"
              value={scoring.max_smoothed_probability.toFixed(4)}
              hint={`mean ${scoring.mean_smoothed_probability.toFixed(4)}`}
            />
          </div>

          <div className="flex flex-wrap gap-2 text-[11px] text-ink-muted">
            <Badge tone="neutral">
              merge gap {scoring.event_config.merge_gap_seconds} s
            </Badge>
            <Badge tone="neutral">
              min event {scoring.event_config.min_event_seconds} s
            </Badge>
            <Badge tone="neutral">
              smooth {scoring.event_config.smooth_windows} windows
            </Badge>
          </div>
        </>
      )}

      {scoring && (
        <div>
          <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
            Signal quality warnings
          </p>
          <div className="mt-2">
            <QualityWarnings scoring={scoring} />
          </div>
        </div>
      )}

      <CalibrationBlock model={model} />

      {detail.status === "completed" && (
        <div>
          <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
            Candidate events
          </p>
          {detail.events.length === 0 ? (
            <p className="mt-2 text-sm text-ink-muted">
              No window reached the threshold, so this recording has no
              candidate event. That is not proof that the recording is normal.
            </p>
          ) : (
            <div className="mt-2 overflow-x-auto rounded border border-border-soft">
              <table className="w-full text-left text-xs">
                <thead className="bg-navy-900 text-ink-dim">
                  <tr>
                    <th className="px-3 py-2 font-medium">#</th>
                    <th className="px-3 py-2 font-medium">Start</th>
                    <th className="px-3 py-2 font-medium">End</th>
                    <th className="px-3 py-2 font-medium">Score</th>
                    <th className="px-3 py-2 font-medium">Uncertainty</th>
                    <th className="px-3 py-2 font-medium">Top channels (share)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-soft text-ink-muted">
                  {detail.events.map((event, index) => (
                    <tr key={event.id}>
                      <td className="px-3 py-1.5 font-mono">{index + 1}</td>
                      <td className="px-3 py-1.5 font-mono">
                        {event.start_time.toFixed(2)} s
                      </td>
                      <td className="px-3 py-1.5 font-mono">
                        {event.end_time.toFixed(2)} s
                      </td>
                      <td className="px-3 py-1.5 font-mono text-ink">
                        {event.model_score.toFixed(4)}
                      </td>
                      <td className="px-3 py-1.5 font-mono">
                        {event.uncertainty != null
                          ? event.uncertainty.toFixed(3)
                          : "-"}
                      </td>
                      <td className="px-3 py-1.5">
                        {event.relevant_channels &&
                        event.relevant_channels.length > 0 ? (
                          <span className="flex flex-wrap gap-1">
                            {event.relevant_channels.map((item) => (
                              <span
                                key={item.channel}
                                className="rounded border border-border px-1.5 py-0.5 font-mono text-[11px] text-ink-muted"
                              >
                                {item.channel} {percent(item.share)}
                              </span>
                            ))}
                          </span>
                        ) : (
                          "-"
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {scoring?.uncertainty_method && (
            <p className="mt-2 text-[11px] text-ink-dim">
              Uncertainty: {scoring.uncertainty_method}
            </p>
          )}
          {scoring?.attribution_method && (
            <p className="mt-1 text-[11px] text-ink-dim">
              Channel attribution: {scoring.attribution_method}
            </p>
          )}
        </div>
      )}

      {detail.status === "completed" && (
        <div>
          <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
            Expert annotation comparison
          </p>
          <div className="mt-2">
            <AnnotationComparisonPanel
              analysisId={detail.id}
              recordingId={detail.recording_id}
            />
          </div>
        </div>
      )}
    </div>
  );
}

export function AIAnalysis() {
  const models = useApi(api.models);
  const recordings = useApi(api.recordings.list);
  const analyses = useApi(api.analyses.list);
  const systemInfo = useApi(api.systemInfo);

  const [recordingId, setRecordingId] = useState("");
  const [modelName, setModelName] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<AnalysisDetail | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [experimentalAcknowledged, setExperimentalAcknowledged] = useState(false);
  const [compatibility, setCompatibility] =
    useState<InferenceCompatibility | null>(null);
  const [compatibilityError, setCompatibilityError] = useState<string | null>(null);
  const [compatibilityLoading, setCompatibilityLoading] = useState(false);

  const registry = models.data;
  const modelList = registry?.models ?? [];
  const recordingList = recordings.data?.recordings ?? [];
  const analysisList: AnalysisSummary[] = analyses.data?.analyses ?? [];
  const nemotronConfigured =
    systemInfo.data?.features.nemotron_explanations === true;

  useEffect(() => {
    if (modelName && modelList.some((m) => m.model_name === modelName)) return;
    setModelName(registry?.active_model_id ?? modelList[0]?.model_name ?? "");
  }, [registry, modelList, modelName]);

  useEffect(() => {
    if (recordingId && recordingList.some((r) => r.id === recordingId)) return;
    setRecordingId(recordingList[0]?.id ?? "");
  }, [recordingList, recordingId]);

  useEffect(() => {
    if (!recordingId || !modelName) {
      setCompatibility(null);
      setCompatibilityError(null);
      return;
    }
    let cancelled = false;
    setCompatibilityLoading(true);
    setCompatibilityError(null);
    api.recordings
      .compatibility(recordingId, modelName)
      .then((result) => {
        if (!cancelled) setCompatibility(result);
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setCompatibility(null);
          setCompatibilityError(
            caught instanceof ApiError
              ? caught.message
              : "Recording compatibility could not be checked.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setCompatibilityLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [recordingId, modelName]);

  useEffect(() => {
    if (selectedId) return;
    if (analysisList.length > 0) setSelectedId(analysisList[0].id);
  }, [analysisList, selectedId]);

  const pending = analysisList.some(
    (item) => item.status === "queued" || item.status === "running",
  );

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    const load = () => {
      api.analyses
        .get(selectedId)
        .then((result) => {
          if (!cancelled) {
            setDetail(result);
            setError(null);
          }
        })
        .catch((caught: unknown) => {
          if (!cancelled) {
            setDetail(null);
            setError(
              caught instanceof ApiError ? caught.message : "Analysis could not be loaded.",
            );
          }
        });
    };
    load();
    const timer = setInterval(() => {
      if (pending || !detail || detail.status === "queued" || detail.status === "running") {
        load();
        analyses.reload();
      }
    }, 1500);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId, pending, detail?.status]);

  const selectedModel = modelList.find((m) => m.model_name === detail?.model_name);
  const selectedRunModel = modelList.find((m) => m.model_name === modelName);
  const selectedResearchStatus = selectedRunModel?.research_status ?? "experimental";
  const falseAlarmsPerHour =
    selectedRunModel?.evaluation_metadata?.test?.false_alarms_per_hour;

  async function startAnalysis() {
    if (!recordingId || busy) return;
    setBusy(true);
    setError(null);
    try {
      const created = await api.analyses.create(
        recordingId,
        modelName || undefined,
        selectedResearchStatus === "experimental" && experimentalAcknowledged,
      );
      setSelectedId(created.id);
      setDetail(created);
      analyses.reload();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "The analysis was not queued.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="AI Analysis"
        description="Queue seizure-event inference on a stored EDF recording and read the candidate events, uncertainty, channel attribution and signal-quality warnings. All values come from the real job run."
        action={<Badge tone="warn">research only</Badge>}
      />

      <Disclaimer />

      <Card title="Run an analysis">
        {models.error && <p className="text-sm text-danger">{models.error}</p>}
        {models.loading && !models.data && (
          <p className="text-sm text-ink-muted">Loading registered models...</p>
        )}
        {models.data && modelList.length === 0 && (
          <div className="space-y-2 text-sm text-ink-muted">
            <p>
              No trained model is registered yet, so no analysis can run. Register
              a checkpoint from the model directory with the API first.
            </p>
            <pre className="overflow-x-auto rounded border border-border-soft bg-navy-900 px-3 py-2 font-mono text-[11px] text-ink-muted">
{`curl -X POST http://127.0.0.1:8000/api/v1/models/register \\
  -H "Content-Type: application/json" \\
  -d '{"model_name": "seizure-chbmit-seed42", "version": "0.1.0", "model_dir": "seizure-chbmit/seed-42", "activate": true}'`}
            </pre>
            <p className="text-xs text-ink-dim">
              Trained checkpoints are local and git-ignored. The README shows how
              to train and register one.
            </p>
          </div>
        )}
        {modelList.length > 0 && (
          <div className="space-y-4">
            {recordingList.length === 0 ? (
              <p className="text-sm text-ink-muted">
                No recording is stored yet.{" "}
                <Link to="/upload" className="text-cyan-accent hover:underline">
                  Upload an EDF recording
                </Link>{" "}
                first. Inference accepts EDF/EDF+ at 256 Hz with all model
                channels.
              </p>
            ) : (
              <div className="flex flex-wrap items-end gap-4">
                <label className="block w-full min-w-0 text-xs text-ink-muted sm:min-w-64 sm:flex-1">
                  Recording
                  <select
                    value={recordingId}
                    onChange={(event) => setRecordingId(event.target.value)}
                    className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                  >
                    {recordingList.map((recording) => (
                      <option key={recording.id} value={recording.id}>
                        {recording.original_filename} · {recording.channel_count ?? "?"} ch ·{" "}
                        {formatHertz(recording.sampling_frequency)} ·{" "}
                        {formatDuration(recording.duration_seconds)}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="block w-full min-w-0 text-xs text-ink-muted sm:min-w-64 sm:flex-1">
                  Model
                  <select
                    value={modelName}
                    onChange={(event) => {
                      setModelName(event.target.value);
                      setExperimentalAcknowledged(false);
                    }}
                    className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                  >
                    {modelList.map((model) => (
                      <option key={model.model_name} value={model.model_name}>
                        {model.model_name} · v{model.version}
                        {` · ${model.research_status ?? "experimental"}`}
                        {model.is_active ? " · active" : ""}
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  onClick={startAnalysis}
                  disabled={
                    busy ||
                    !recordingId ||
                    !modelName ||
                    compatibilityLoading ||
                    !compatibility?.compatible ||
                    (selectedResearchStatus === "experimental" &&
                      !experimentalAcknowledged) ||
                    selectedResearchStatus === "unusable"
                  }
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-accent/15 px-3 py-2 text-sm font-medium text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40 sm:w-auto"
                >
                  {busy ? (
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  ) : (
                    <Play className="h-4 w-4" aria-hidden="true" />
                  )}
                  Start analysis
                </button>
              </div>
            )}
            {compatibilityLoading && (
              <p className="text-xs text-ink-muted">
                Checking the selected recording against this model...
              </p>
            )}
            {compatibilityError && (
              <p role="alert" className="text-xs text-danger">
                {compatibilityError}
              </p>
            )}
            {compatibility && (
              <div
                className={`space-y-1 rounded border px-3 py-2 text-xs ${
                  compatibility.compatible
                    ? "border-ok/30 bg-ok/5 text-ink-muted"
                    : "border-danger/30 bg-danger/5 text-danger"
                }`}
              >
                <p className="font-semibold">
                  {compatibility.compatible
                    ? "Recording is compatible with this model."
                    : "This recording cannot be analyzed by the selected model."}
                </p>
                {compatibility.blocking_reasons.map((reason) => (
                  <p key={reason}>{reason}</p>
                ))}
                {compatibility.warnings.map((warning) => (
                  <p key={warning}>{warning}</p>
                ))}
                <p className="text-[11px] opacity-80">{compatibility.note}</p>
              </div>
            )}
            {selectedResearchStatus === "experimental" && (
              <label className="flex items-start gap-2 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-5 text-warn">
                <input
                  type="checkbox"
                  checked={experimentalAcknowledged}
                  onChange={(event) =>
                    setExperimentalAcknowledged(event.target.checked)
                  }
                  className="mt-1 accent-cyan-accent"
                />
                <span>
                  I reviewed the available held-out evidence and acknowledge this
                  checkpoint is experimental. Its output is for research only and
                  may include false alarms or missed events.
                </span>
              </label>
            )}
            {selectedResearchStatus === "unusable" && (
              <p role="alert" className="text-xs text-danger">
                This checkpoint is marked unusable and cannot be selected for inference.
              </p>
            )}
            {typeof falseAlarmsPerHour === "number" && (
              <p className="rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-5 text-warn">
                The selected checkpoint reported {falseAlarmsPerHour.toFixed(1)} false
                alarms per hour on its held-out test data. Treat its output as
                experimental research only; this model is not validated for clinical
                use.
              </p>
            )}
            {error && (
              <p
                role="alert"
                className="flex items-start gap-2 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                {error}
              </p>
            )}
            <p className="text-xs text-ink-dim">
              Inference needs an EDF/EDF+ recording at 256 Hz with all model
              channels. CSV files are rejected because their signal unit is
              unknown. The stored file is opened read-only.
            </p>
          </div>
        )}
      </Card>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card
          title="Analyses"
          subtitle="Newest first. Queued and running jobs refresh on their own."
          className="xl:col-span-1"
          action={
            <button
              type="button"
              onClick={analyses.reload}
              className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink"
            >
              <RefreshCw className="h-3 w-3" aria-hidden="true" />
              Refresh
            </button>
          }
          padded={false}
        >
          {analyses.error && (
            <p className="px-4 py-3 text-sm text-danger">{analyses.error}</p>
          )}
          {analyses.loading && !analyses.data && (
            <p className="px-4 py-3 text-sm text-ink-muted">Loading analyses...</p>
          )}
          {analyses.data && analysisList.length === 0 && (
            <p className="px-4 py-6 text-sm text-ink-muted">
              No analysis has been queued yet.
            </p>
          )}
          {analysisList.length > 0 && (
            <ul className="divide-y divide-border-soft">
              {analysisList.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedId(item.id)}
                    className={[
                      "w-full px-4 py-2.5 text-left text-xs transition-colors",
                      selectedId === item.id
                        ? "bg-navy-700/60"
                        : "hover:bg-navy-800/50",
                    ].join(" ")}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-ink">
                        {item.recording_filename ?? item.recording_id.slice(0, 8)}
                      </span>
                      <Badge tone={statusTone(item.status)}>{item.status}</Badge>
                    </div>
                    <p className="mt-1 truncate text-[11px] text-ink-muted">
                      {item.model_name ?? "model"} · {item.event_count} events
                    </p>
                    <p className="mt-0.5 text-[10px] text-ink-dim">
                      {formatDateTime(item.started_at ?? null)}
                    </p>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card
          title={detail ? `Analysis ${detail.id.slice(0, 8)}` : "Analysis result"}
          subtitle={
            detail
              ? `${detail.recording_filename ?? detail.recording_id} · ${detail.model_name ?? "model"} v${detail.model_version ?? "?"}`
              : "Select an analysis on the left."
          }
          className="xl:col-span-2"
        >
          {!detail && (
            <p className="text-sm text-ink-muted">
              No analysis is selected. Start one above, or pick an existing job.
            </p>
          )}
          {detail && (
            <div className="space-y-5">
              <AnalysisDetailPanel detail={detail} model={selectedModel} />
              <NemotronSummaryPanel
                key={detail.id}
                detail={detail}
                configured={nemotronConfigured}
              />
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
