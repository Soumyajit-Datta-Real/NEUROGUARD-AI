import { useEffect, useState, type ReactNode } from "react";
import { AlertTriangle, RefreshCw, ShieldAlert } from "lucide-react";

import {
  CalibrationPlot,
  PrecisionRecallPlot,
  RocPlot,
} from "../components/charts/ResearchCharts";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import {
  ApiError,
  api,
  type ConfidenceInterval,
  type EvaluationSummary,
  type ResearchMetricsResponse,
} from "../lib/api";
import { formatDateTime } from "../lib/format";

function pct(value: number | null | undefined, digits = 1): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${(value * 100).toFixed(digits)}%`;
}

function num(value: number | null | undefined, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return value.toFixed(digits);
}

function ciText(
  interval: ConfidenceInterval | null | undefined,
  formatter: (value: number) => string,
): string {
  if (!interval) return "95% CI not available";
  return `95% CI ${formatter(interval[0])} to ${formatter(interval[1])}`;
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

function Disclaimer() {
  return (
    <p className="flex items-start gap-2 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      Research finding only. Not a medical diagnosis. Every value on this page
      comes from a stored evaluation run on held-out patients.
    </p>
  );
}

function ScrollTable({ children }: { children: ReactNode }) {
  return (
    <div className="overflow-x-auto rounded border border-border-soft">
      <table className="w-full text-left text-xs">{children}</table>
    </div>
  );
}

function SectionTitle({ children }: { children: ReactNode }) {
  return (
    <h3 className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
      {children}
    </h3>
  );
}

function optionLabel(item: EvaluationSummary): string {
  return `${item.model_name} v${item.model_version} · seed ${item.seed ?? "-"} · ${item.partition} · ${formatDateTime(item.created_at)}`;
}

function EmptyState() {
  return (
    <Card title="No stored evaluations yet">
      <p className="text-sm text-ink-muted">
        Metrics appear here only after a real evaluation run writes them to the
        database. No example values are displayed.
      </p>
      <pre className="mt-3 overflow-x-auto rounded border border-border-soft bg-navy-900 px-3 py-2 font-mono text-[11px] text-ink-muted">
{`cd backend
./.venv/Scripts/python.exe -m app.ml.evaluation \\
  --features data/features/chbmit \\
  --model-dir seizure-chbmit/seed-42,seizure-chbmit/seed-43,seizure-chbmit/seed-44 \\
  --model-name seizure-chbmit-seed42,seizure-chbmit-seed43,seizure-chbmit-seed44`}
      </pre>
      <p className="mt-2 text-xs text-ink-dim">
        The script loads the saved checkpoints, scores the held-out test
        patients, measures processing time and stores all metrics in
        <span className="font-mono"> research_evaluations</span>. Reload this page
        after the command finishes.
      </p>
    </Card>
  );
}

export function ResearchAnalytics() {
  const [data, setData] = useState<ResearchMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [reloadToken, setReloadToken] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .researchMetrics(selectedId || undefined)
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
            : "Research metrics could not be loaded.",
        );
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, reloadToken]);

  const selected = data?.selected ?? null;
  const payload = selected?.metrics ?? {};
  const headline = payload.headline ?? selected?.headline;
  const windowMetrics = payload.window_metrics;
  const eventMetrics = payload.event_metrics;
  const calibration = payload.calibration;
  const intervals = selected?.confidence_intervals ?? payload.confidence_intervals;
  const windowIntervals = intervals?.window_metrics;
  const eventIntervals = intervals?.event_metrics;
  const perSubject = payload.per_subject ?? [];
  const perRecording = payload.per_recording ?? [];
  const errorAnalysis = payload.error_analysis;
  const comparison = data?.comparison ?? [];
  const currentId = selectedId || selected?.id || "";
  const testCases = payload.split?.cases?.[selected?.partition ?? "test"] ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Analytics"
        description="Patient-independent evaluation of stored seizure models. Confusion matrix, ROC and precision-recall curves, confidence intervals, calibration, per-subject and per-recording performance, error analysis and model comparison all come from saved evaluation runs."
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

      {loading && !data && (
        <Card title="Loading research metrics">
          <p className="text-sm text-ink-muted">Reading stored evaluations...</p>
        </Card>
      )}

      {data && data.total === 0 && <EmptyState />}

      {data && data.model_summaries.length > 0 && (
        <Card
          title="Across stored evaluations"
          subtitle="Unweighted means across saved runs sharing the same model, dataset, and partition. Each run contributes equally."
        >
          <ScrollTable>
            <thead className="bg-navy-900 text-ink-dim">
              <tr>
                <th className="px-3 py-2 font-medium">Model / dataset</th>
                <th className="px-3 py-2 font-medium">Partition</th>
                <th className="px-3 py-2 font-medium">Runs</th>
                <th className="px-3 py-2 font-medium">Mean sensitivity</th>
                <th className="px-3 py-2 font-medium">Mean event F1</th>
                <th className="px-3 py-2 font-medium">Mean false alarms/hour</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-soft text-ink-muted">
              {data.model_summaries.map((summary) => (
                <tr
                  key={`${summary.model_name}-${summary.model_version}-${summary.dataset}-${summary.partition}`}
                >
                  <td className="px-3 py-2">
                    <span className="font-mono text-ink">
                      {summary.model_name} v{summary.model_version}
                    </span>
                    <span className="block text-[10px] text-ink-dim">
                      {summary.dataset}
                    </span>
                  </td>
                  <td className="px-3 py-2">{summary.partition}</td>
                  <td className="px-3 py-2 font-mono">{summary.evaluation_count}</td>
                  <td className="px-3 py-2 font-mono">
                    {pct(summary.mean_event_sensitivity)}
                  </td>
                  <td className="px-3 py-2 font-mono">
                    {pct(summary.mean_event_f1)}
                  </td>
                  <td className="px-3 py-2 font-mono">
                    {num(summary.mean_false_alarms_per_hour)}
                  </td>
                </tr>
              ))}
            </tbody>
          </ScrollTable>
        </Card>
      )}

      {data && data.total > 0 && !selected && !loading && (
        <Card title="No evaluation selected">
          <p className="text-sm text-ink-muted">
            No stored evaluation is available for this selection.
          </p>
        </Card>
      )}

      {data && selected && headline && (
        <>
          <Card title="Evaluation" subtitle="Choose a stored run to inspect. The selector shows the model, seed, partition and time of the run.">
            <div className="flex flex-wrap items-end gap-4">
              <label className="block w-full min-w-0 text-xs text-ink-muted sm:min-w-72 sm:flex-1">
                Stored evaluation
                <select
                  value={currentId}
                  onChange={(event) => setSelectedId(event.target.value)}
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                >
                  {data.evaluations.map((item) => (
                    <option key={item.id} value={item.id}>
                      {optionLabel(item)}
                    </option>
                  ))}
                </select>
              </label>
              <div className="flex flex-wrap gap-2 text-[11px] text-ink-muted">
                <Badge tone="neutral">{selected.dataset}</Badge>
                <Badge tone="neutral">{selected.partition}</Badge>
                <Badge tone="neutral">threshold {selected.threshold}</Badge>
                {selected.seed != null && (
                  <Badge tone="neutral">seed {selected.seed}</Badge>
                )}
              </div>
            </div>
            <dl className="mt-4 grid gap-2 text-xs sm:grid-cols-2 xl:grid-cols-4">
              <div>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">Model</dt>
                <dd className="mt-0.5 font-mono text-ink">
                  {selected.model_name} v{selected.model_version}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">Architecture</dt>
                <dd className="mt-0.5 font-mono text-ink">{selected.architecture || "-"}</dd>
              </div>
              <div>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">Generated</dt>
                <dd className="mt-0.5 font-mono text-ink">
                  {formatDateTime(payload.generated_at ?? selected.created_at)}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">Processing time</dt>
                <dd className="mt-0.5 font-mono text-ink">
                  {num(selected.processing_seconds, 2)} s
                </dd>
              </div>
              <div>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">Event rule</dt>
                <dd className="mt-0.5 font-mono text-ink">
                  smooth {payload.event_config?.smooth_windows ?? "-"} · min{" "}
                  {payload.event_config?.min_event_seconds ?? "-"} s · merge{" "}
                  {payload.event_config?.merge_gap_seconds ?? "-"} s
                </dd>
              </div>
              <div>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">Split seed</dt>
                <dd className="mt-0.5 font-mono text-ink">
                  {selected.split_seed ?? payload.split?.seed ?? "-"}
                </dd>
              </div>
              <div className="sm:col-span-2 xl:col-span-2">
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                  Held-out cases
                </dt>
                <dd className="mt-0.5 font-mono text-ink">
                  {testCases.length > 0 ? testCases.join(", ") : "-"}
                </dd>
              </div>
            </dl>
          </Card>

          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Tile
              label="AUROC"
              value={num(headline.auroc, 3)}
              hint={ciText(windowIntervals?.auroc, (v) => num(v, 3))}
            />
            <Tile
              label="AUPRC"
              value={num(headline.auprc, 3)}
              hint={ciText(windowIntervals?.auprc, (v) => num(v, 3))}
            />
            <Tile
              label="Recall / sensitivity (window)"
              value={pct(headline.recall)}
              hint={ciText(windowIntervals?.recall, (v) => pct(v))}
            />
            <Tile
              label="Specificity (window)"
              value={pct(headline.specificity)}
              hint={ciText(windowIntervals?.specificity, (v) => pct(v))}
            />
            <Tile
              label="Precision (window)"
              value={pct(headline.precision)}
              hint={ciText(windowIntervals?.precision, (v) => pct(v))}
            />
            <Tile
              label="F1 (window)"
              value={pct(headline.f1)}
              hint={ciText(windowIntervals?.f1, (v) => pct(v))}
            />
            <Tile
              label="False alarms per hour"
              value={num(headline.false_alarms_per_hour, 2)}
              hint={ciText(eventIntervals?.false_alarms_per_hour, (v) => num(v, 2))}
            />
            <Tile
              label="Processing time"
              value={`${num(selected.processing_seconds, 2)} s`}
              hint="feature load, scoring and metrics"
            />
          </div>
          {intervals?.method && (
            <p className="text-[11px] text-ink-dim">{intervals.method}</p>
          )}

          <Card
            title="Confusion matrix (windows)"
            subtitle={`Threshold ${windowMetrics?.threshold ?? selected.threshold} applied to smoothed window probabilities on the ${selected.partition} partition.`}
          >
            {!windowMetrics ? (
              <p className="text-sm text-ink-muted">
                No window-level confusion matrix is stored for this evaluation.
              </p>
            ) : (
              <div className="grid gap-4 lg:grid-cols-3">
                <div className="lg:col-span-2">
                  <ScrollTable>
                    <thead className="bg-navy-900 text-ink-dim">
                      <tr>
                        <th className="px-3 py-2 font-medium">AI prediction</th>
                        <th className="px-3 py-2 font-medium">Expert background</th>
                        <th className="px-3 py-2 font-medium">Expert seizure</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border-soft text-ink-muted">
                      <tr>
                        <th className="px-3 py-2 font-medium text-ink">AI background</th>
                        <td className="px-3 py-2 font-mono">
                          {windowMetrics.true_negative} TN
                        </td>
                        <td className="px-3 py-2 font-mono text-warn">
                          {windowMetrics.false_negative} FN (missed)
                        </td>
                      </tr>
                      <tr>
                        <th className="px-3 py-2 font-medium text-ink">AI seizure</th>
                        <td className="px-3 py-2 font-mono text-warn">
                          {windowMetrics.false_positive} FP (false alarm)
                        </td>
                        <td className="px-3 py-2 font-mono text-ok">
                          {windowMetrics.true_positive} TP
                        </td>
                      </tr>
                    </tbody>
                  </ScrollTable>
                  <p className="mt-2 text-[11px] text-ink-dim">
                    {windowMetrics.samples} windows: {windowMetrics.positives}{" "}
                    expert-seizure windows and {windowMetrics.negatives}{" "}
                    background windows. Rows are AI predictions; columns are
                    expert labels from the saved annotation rule.
                  </p>
                </div>
                <div className="grid grid-cols-2 gap-2 self-start">
                  <Tile label="Accuracy" value={pct(windowMetrics.accuracy)} />
                  <Tile
                    label="Balanced accuracy"
                    value={pct(windowMetrics.balanced_accuracy)}
                  />
                  <Tile label="Sensitivity" value={pct(windowMetrics.sensitivity)} />
                  <Tile label="Specificity" value={pct(windowMetrics.specificity)} />
                  <Tile label="Precision" value={pct(windowMetrics.precision)} />
                  <Tile label="F1" value={pct(windowMetrics.f1)} />
                </div>
              </div>
            )}
          </Card>

          <div className="grid gap-4 xl:grid-cols-2">
            <Card
              title="ROC curve"
              subtitle={`AUROC ${num(windowMetrics?.auroc ?? headline.auroc, 3)} · all thresholds on held-out windows`}
            >
              <RocPlot
                curve={windowMetrics?.roc_curve}
                auroc={windowMetrics?.auroc ?? headline.auroc}
              />
            </Card>
            <Card
              title="Precision-recall curve"
              subtitle={`AUPRC ${num(windowMetrics?.auprc ?? headline.auprc, 3)} · class imbalance makes this more informative than accuracy`}
            >
              <PrecisionRecallPlot
                curve={windowMetrics?.precision_recall_curve}
                auprc={windowMetrics?.auprc ?? headline.auprc}
                baseline={
                  windowMetrics && windowMetrics.samples > 0
                    ? windowMetrics.positives / windowMetrics.samples
                    : null
                }
              />
            </Card>
          </div>

          <Card
            title="Event-level performance"
            subtitle={`Seizure events on ${selected.partition} records: ${eventMetrics?.hours ?? "-"} hours, ${eventMetrics?.seizures ?? "-"} annotated seizures.`}
          >
            {!eventMetrics ? (
              <p className="text-sm text-ink-muted">
                No event-level metrics are stored for this evaluation.
              </p>
            ) : (
              <>
                <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                  <Tile
                    label="Seizures detected"
                    value={`${eventMetrics.detected}/${eventMetrics.seizures}`}
                    hint="candidate event overlaps annotation"
                  />
                  <Tile
                    label="Event sensitivity"
                    value={pct(eventMetrics.sensitivity)}
                    hint={ciText(eventIntervals?.sensitivity, (v) => pct(v))}
                  />
                  <Tile
                    label="Event precision"
                    value={pct(eventMetrics.precision)}
                    hint={ciText(eventIntervals?.precision, (v) => pct(v))}
                  />
                  <Tile
                    label="Event F1"
                    value={pct(eventMetrics.f1)}
                    hint={ciText(eventIntervals?.f1, (v) => pct(v))}
                  />
                  <Tile
                    label="Predicted events"
                    value={String(eventMetrics.predicted_events)}
                    hint={`${eventMetrics.false_alarms} false alarms`}
                  />
                  <Tile
                    label="False alarms per hour"
                    value={num(eventMetrics.false_alarms_per_hour, 2)}
                    hint={ciText(
                      eventIntervals?.false_alarms_per_hour,
                      (v) => num(v, 2),
                    )}
                  />
                  <Tile
                    label="Median detection delay"
                    value={
                      eventMetrics.detection_delay_seconds
                        ? `${num(eventMetrics.detection_delay_seconds.median, 2)} s`
                        : "-"
                    }
                    hint="negative means earlier than the annotation onset"
                  />
                  <Tile
                    label="Evaluation hours"
                    value={num(eventMetrics.hours, 2)}
                    hint={`${selected.partition} records scored`}
                  />
                </div>
                <p className="mt-3 text-[11px] text-ink-dim">
                  Event precision is detected seizures divided by predicted
                  events. Event sensitivity is detected seizures divided by
                  annotated seizures. Confidence intervals for event metrics
                  resample test records.
                </p>
              </>
            )}
          </Card>

          <Card
            title="Calibration view"
            subtitle="Raw model probability against the observed seizure fraction on held-out windows."
          >
            {!calibration ? (
              <p className="text-sm text-ink-muted">
                No calibration report is stored for this evaluation.
              </p>
            ) : (
              <div className="grid gap-4 xl:grid-cols-3">
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-2">
                    <Tile
                      label="Brier score"
                      value={num(calibration.brier_score, 4)}
                      hint="lower is better"
                    />
                    <Tile
                      label="ECE"
                      value={num(calibration.ece, 4)}
                      hint="expected calibration error"
                    />
                    <Tile
                      label="Windows"
                      value={String(calibration.samples)}
                      hint={`${calibration.positives} seizure windows`}
                    />
                    <Tile
                      label="Reliability bins"
                      value={String(calibration.bin_count)}
                      hint="equal-width probability bins"
                    />
                  </div>
                  <p className="text-[11px] text-ink-dim">{calibration.method}</p>
                </div>
                <div className="xl:col-span-2">
                  <CalibrationPlot calibration={calibration} />
                  <div className="mt-3 max-h-64 overflow-y-auto rounded border border-border-soft">
                    <table className="w-full text-left text-[11px]">
                      <thead className="sticky top-0 bg-navy-900 text-ink-dim">
                        <tr>
                          <th className="px-2 py-1.5 font-medium">Probability bin</th>
                          <th className="px-2 py-1.5 font-medium">Windows</th>
                          <th className="px-2 py-1.5 font-medium">Mean predicted</th>
                          <th className="px-2 py-1.5 font-medium">Observed seizure</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                        {calibration.reliability.map((bin) => (
                          <tr key={`${bin.bin_lower}-${bin.bin_upper}`}>
                            <td className="px-2 py-1">
                              {num(bin.bin_lower, 2)} - {num(bin.bin_upper, 2)}
                            </td>
                            <td className="px-2 py-1">{bin.count}</td>
                            <td className="px-2 py-1">
                              {bin.mean_probability != null
                                ? num(bin.mean_probability, 4)
                                : "-"}
                            </td>
                            <td className="px-2 py-1">
                              {bin.observed_rate != null
                                ? num(bin.observed_rate, 4)
                                : "-"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </Card>

          <Card
            title="Per-subject performance"
            subtitle="Every held-out patient in this evaluation. Event metrics come from candidate events; window metrics use smoothed probabilities at the saved threshold."
          >
            {perSubject.length === 0 ? (
              <p className="text-sm text-ink-muted">No per-subject rows are stored.</p>
            ) : (
              <ScrollTable>
                <thead className="bg-navy-900 text-ink-dim">
                  <tr>
                    <th className="px-2 py-1.5 font-medium">Subject</th>
                    <th className="px-2 py-1.5 font-medium">Records</th>
                    <th className="px-2 py-1.5 font-medium">Hours</th>
                    <th className="px-2 py-1.5 font-medium">Seizures (detected)</th>
                    <th className="px-2 py-1.5 font-medium">Event recall</th>
                    <th className="px-2 py-1.5 font-medium">Event precision</th>
                    <th className="px-2 py-1.5 font-medium">False alarms</th>
                    <th className="px-2 py-1.5 font-medium">FA/hour</th>
                    <th className="px-2 py-1.5 font-medium">Window precision</th>
                    <th className="px-2 py-1.5 font-medium">Window recall</th>
                    <th className="px-2 py-1.5 font-medium">Window specificity</th>
                    <th className="px-2 py-1.5 font-medium">Window F1</th>
                    <th className="px-2 py-1.5 font-medium">AUROC</th>
                    <th className="px-2 py-1.5 font-medium">AUPRC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                  {perSubject.map((row) => (
                    <tr key={row.subject}>
                      <td className="px-2 py-1.5 text-ink">{row.subject}</td>
                      <td className="px-2 py-1.5">{row.records}</td>
                      <td className="px-2 py-1.5">{num(row.hours, 2)}</td>
                      <td className="px-2 py-1.5">
                        {row.seizures} ({row.detected})
                      </td>
                      <td className="px-2 py-1.5">{pct(row.sensitivity)}</td>
                      <td className="px-2 py-1.5">{pct(row.precision)}</td>
                      <td className="px-2 py-1.5">{row.false_alarms}</td>
                      <td className="px-2 py-1.5">{num(row.false_alarms_per_hour, 2)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_precision)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_recall)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_specificity)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_f1)}</td>
                      <td className="px-2 py-1.5">{num(row.window_auroc, 3)}</td>
                      <td className="px-2 py-1.5">{num(row.window_auprc, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </ScrollTable>
            )}
          </Card>

          <Card
            title="Per-recording performance"
            subtitle="Each held-out record in this evaluation. Detection delay is the candidate event start minus seizure onset."
          >
            {perRecording.length === 0 ? (
              <p className="text-sm text-ink-muted">No per-recording rows are stored.</p>
            ) : (
              <ScrollTable>
                <thead className="bg-navy-900 text-ink-dim">
                  <tr>
                    <th className="px-2 py-1.5 font-medium">Record</th>
                    <th className="px-2 py-1.5 font-medium">Subject</th>
                    <th className="px-2 py-1.5 font-medium">Hours</th>
                    <th className="px-2 py-1.5 font-medium">Seizures (detected)</th>
                    <th className="px-2 py-1.5 font-medium">Event recall</th>
                    <th className="px-2 py-1.5 font-medium">Event precision</th>
                    <th className="px-2 py-1.5 font-medium">False alarms</th>
                    <th className="px-2 py-1.5 font-medium">FA/hour</th>
                    <th className="px-2 py-1.5 font-medium">Delay median (s)</th>
                    <th className="px-2 py-1.5 font-medium">Window precision</th>
                    <th className="px-2 py-1.5 font-medium">Window recall</th>
                    <th className="px-2 py-1.5 font-medium">Window specificity</th>
                    <th className="px-2 py-1.5 font-medium">Window F1</th>
                    <th className="px-2 py-1.5 font-medium">AUROC</th>
                    <th className="px-2 py-1.5 font-medium">AUPRC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                  {perRecording.map((row) => (
                    <tr key={row.record}>
                      <td className="px-2 py-1.5 text-ink">{row.record}</td>
                      <td className="px-2 py-1.5">{row.subject}</td>
                      <td className="px-2 py-1.5">{num(row.hours, 2)}</td>
                      <td className="px-2 py-1.5">
                        {row.seizures} ({row.detected})
                      </td>
                      <td className="px-2 py-1.5">{pct(row.event_sensitivity)}</td>
                      <td className="px-2 py-1.5">{pct(row.event_precision)}</td>
                      <td className="px-2 py-1.5">{row.false_alarms}</td>
                      <td className="px-2 py-1.5">{num(row.false_alarms_per_hour, 2)}</td>
                      <td className="px-2 py-1.5">
                        {row.detection_delay_seconds
                          ? num(row.detection_delay_seconds.median, 2)
                          : "-"}
                      </td>
                      <td className="px-2 py-1.5">{pct(row.window_precision)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_recall)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_specificity)}</td>
                      <td className="px-2 py-1.5">{pct(row.window_f1)}</td>
                      <td className="px-2 py-1.5">{num(row.window_auroc, 3)}</td>
                      <td className="px-2 py-1.5">{num(row.window_auprc, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </ScrollTable>
            )}
          </Card>

          <Card
            title="Error analysis"
            subtitle="Missed seizures, false-alarm events and the windows that drive them. These are measured results, not selected examples."
          >
            {!errorAnalysis ? (
              <p className="text-sm text-ink-muted">
                No error analysis is stored for this evaluation.
              </p>
            ) : (
              <div className="space-y-5">
                <section>
                  <SectionTitle>Missed seizures</SectionTitle>
                  {errorAnalysis.missed_seizures.length === 0 ? (
                    <p className="mt-2 text-sm text-ink-muted">
                      No annotated seizure was missed in this evaluation.
                    </p>
                  ) : (
                    <div className="mt-2">
                      <ScrollTable>
                        <thead className="bg-navy-900 text-ink-dim">
                          <tr>
                            <th className="px-2 py-1.5 font-medium">Record</th>
                            <th className="px-2 py-1.5 font-medium">Subject</th>
                            <th className="px-2 py-1.5 font-medium">Seizure (s)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border-soft font-mono text-warn">
                          {errorAnalysis.missed_seizures.map((item, index) => (
                            <tr key={`${item.record}-${item.seizure[0]}-${index}`}>
                              <td className="px-2 py-1.5">{item.record}</td>
                              <td className="px-2 py-1.5">{item.subject}</td>
                              <td className="px-2 py-1.5">
                                {item.seizure[0].toFixed(2)} - {item.seizure[1].toFixed(2)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </ScrollTable>
                    </div>
                  )}
                </section>

                <section>
                  <SectionTitle>
                    False-alarm events ({errorAnalysis.false_alarm_count})
                  </SectionTitle>
                  {errorAnalysis.false_alarm_events.length === 0 ? (
                    <p className="mt-2 text-sm text-ink-muted">
                      No false-alarm event was produced in this evaluation.
                    </p>
                  ) : (
                    <div className="mt-2 space-y-2">
                      <ScrollTable>
                        <thead className="bg-navy-900 text-ink-dim">
                          <tr>
                            <th className="px-2 py-1.5 font-medium">Record</th>
                            <th className="px-2 py-1.5 font-medium">Subject</th>
                            <th className="px-2 py-1.5 font-medium">Start (s)</th>
                            <th className="px-2 py-1.5 font-medium">Stop (s)</th>
                            <th className="px-2 py-1.5 font-medium">Duration (s)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                          {errorAnalysis.false_alarm_events.slice(0, 50).map((item, index) => (
                            <tr key={`${item.record}-${item.start}-${index}`}>
                              <td className="px-2 py-1.5">{item.record}</td>
                              <td className="px-2 py-1.5">{item.subject}</td>
                              <td className="px-2 py-1.5">{num(item.start, 2)}</td>
                              <td className="px-2 py-1.5">{num(item.stop, 2)}</td>
                              <td className="px-2 py-1.5">
                                {num(item.duration_seconds, 2)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </ScrollTable>
                      {errorAnalysis.false_alarm_events.length > 50 && (
                        <p className="text-[11px] text-ink-dim">
                          Showing the first 50 of{" "}
                          {errorAnalysis.false_alarm_events.length} false-alarm
                          events. All events are stored in the evaluation record.
                        </p>
                      )}
                    </div>
                  )}
                </section>

                <div className="grid gap-4 xl:grid-cols-2">
                  <section>
                    <SectionTitle>Highest-probability background windows</SectionTitle>
                    {errorAnalysis.highest_probability_background_windows.length === 0 ? (
                      <p className="mt-2 text-sm text-ink-muted">No background windows.</p>
                    ) : (
                      <div className="mt-2">
                        <ScrollTable>
                          <thead className="bg-navy-900 text-ink-dim">
                            <tr>
                              <th className="px-2 py-1.5 font-medium">Record</th>
                              <th className="px-2 py-1.5 font-medium">Onset (s)</th>
                              <th className="px-2 py-1.5 font-medium">Probability</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                            {errorAnalysis.highest_probability_background_windows.map(
                              (item, index) => (
                                <tr key={`${item.record}-${item.onset}-${index}`}>
                                  <td className="px-2 py-1.5">{item.record}</td>
                                  <td className="px-2 py-1.5">{num(item.onset, 2)}</td>
                                  <td className="px-2 py-1.5">{num(item.probability, 4)}</td>
                                </tr>
                              ),
                            )}
                          </tbody>
                        </ScrollTable>
                      </div>
                    )}
                  </section>
                  <section>
                    <SectionTitle>Lowest-probability seizure windows</SectionTitle>
                    {errorAnalysis.lowest_probability_seizure_windows.length === 0 ? (
                      <p className="mt-2 text-sm text-ink-muted">No seizure windows.</p>
                    ) : (
                      <div className="mt-2">
                        <ScrollTable>
                          <thead className="bg-navy-900 text-ink-dim">
                            <tr>
                              <th className="px-2 py-1.5 font-medium">Record</th>
                              <th className="px-2 py-1.5 font-medium">Onset (s)</th>
                              <th className="px-2 py-1.5 font-medium">Probability</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                            {errorAnalysis.lowest_probability_seizure_windows.map(
                              (item, index) => (
                                <tr key={`${item.record}-${item.onset}-${index}`}>
                                  <td className="px-2 py-1.5">{item.record}</td>
                                  <td className="px-2 py-1.5">{num(item.onset, 2)}</td>
                                  <td className="px-2 py-1.5">{num(item.probability, 4)}</td>
                                </tr>
                              ),
                            )}
                          </tbody>
                        </ScrollTable>
                      </div>
                    )}
                  </section>
                </div>
              </div>
            )}
          </Card>

          <Card
            title="Model comparison"
            subtitle="Latest stored evaluation for each model on the same dataset and partition. Select a row to inspect its full report."
          >
            {comparison.length === 0 ? (
              <p className="text-sm text-ink-muted">
                No model comparison rows are stored.
              </p>
            ) : (
              <ScrollTable>
                <thead className="bg-navy-900 text-ink-dim">
                  <tr>
                    <th className="px-2 py-1.5 font-medium">Model</th>
                    <th className="px-2 py-1.5 font-medium">Version</th>
                    <th className="px-2 py-1.5 font-medium">Seed</th>
                    <th className="px-2 py-1.5 font-medium">Threshold</th>
                    <th className="px-2 py-1.5 font-medium">AUROC</th>
                    <th className="px-2 py-1.5 font-medium">AUPRC</th>
                    <th className="px-2 py-1.5 font-medium">Recall</th>
                    <th className="px-2 py-1.5 font-medium">Specificity</th>
                    <th className="px-2 py-1.5 font-medium">Precision</th>
                    <th className="px-2 py-1.5 font-medium">F1</th>
                    <th className="px-2 py-1.5 font-medium">FA/hour</th>
                    <th className="px-2 py-1.5 font-medium">Time (s)</th>
                    <th className="px-2 py-1.5 font-medium"></th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-soft font-mono text-ink-muted">
                  {comparison.map((row) => (
                    <tr
                      key={row.evaluation_id}
                      className={
                        row.evaluation_id === selected.id ? "bg-navy-700/40" : ""
                      }
                    >
                      <td className="px-2 py-1.5 text-ink">{row.model_name}</td>
                      <td className="px-2 py-1.5">{row.model_version}</td>
                      <td className="px-2 py-1.5">{row.seed ?? "-"}</td>
                      <td className="px-2 py-1.5">{row.threshold}</td>
                      <td className="px-2 py-1.5">{num(row.headline.auroc, 3)}</td>
                      <td className="px-2 py-1.5">{num(row.headline.auprc, 3)}</td>
                      <td className="px-2 py-1.5">{pct(row.headline.recall)}</td>
                      <td className="px-2 py-1.5">{pct(row.headline.specificity)}</td>
                      <td className="px-2 py-1.5">{pct(row.headline.precision)}</td>
                      <td className="px-2 py-1.5">{pct(row.headline.f1)}</td>
                      <td className="px-2 py-1.5">
                        {num(row.headline.false_alarms_per_hour, 2)}
                      </td>
                      <td className="px-2 py-1.5">{num(row.processing_seconds, 2)}</td>
                      <td className="px-2 py-1.5">
                        <button
                          type="button"
                          onClick={() => setSelectedId(row.evaluation_id)}
                          disabled={row.evaluation_id === selected.id}
                          className="rounded border border-border px-2 py-0.5 text-[11px] text-ink-muted hover:text-cyan-accent disabled:cursor-default disabled:opacity-40"
                        >
                          {row.evaluation_id === selected.id ? "showing" : "view"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </ScrollTable>
            )}
            <p className="mt-2 text-[11px] text-ink-dim">
              {data.note ??
                `${data.total} stored evaluation run(s). All figures are measured on held-out patients.`}
            </p>
          </Card>

          <p className="text-[11px] text-ink-dim">
            Research finding only. Not a medical diagnosis.
          </p>
        </>
      )}
    </div>
  );
}
