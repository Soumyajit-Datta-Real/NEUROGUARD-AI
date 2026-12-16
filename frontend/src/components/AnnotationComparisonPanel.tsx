import { useCallback, useEffect, useState } from "react";
import { Trash2 } from "lucide-react";

import {
  ApiError,
  api,
  type AnnotationComparison,
} from "../lib/api";
import { useApi } from "../lib/useApi";
import { Badge } from "./ui/Badge";

type MatchMode = "any" | "one_to_one";

function percent(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${(value * 100).toFixed(1)}%`;
}

function SmallNumberField({
  label,
  value,
  onChange,
  min,
  max,
  step,
  suffix,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step: number;
  suffix?: string;
}) {
  return (
    <label className="block text-[11px] text-ink-muted">
      {label}
      <span className="mt-1 flex items-center gap-1">
        <input
          type="number"
          value={Number.isFinite(value) ? value : ""}
          min={min}
          max={max}
          step={step}
          onChange={(event) => {
            const next = Number(event.target.value);
            if (Number.isFinite(next)) onChange(next);
          }}
          className="w-full rounded border border-border bg-navy-900 px-2 py-1 font-mono text-xs text-ink"
        />
        {suffix && <span className="text-[10px] text-ink-dim">{suffix}</span>}
      </span>
    </label>
  );
}

function WindowTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded border border-border-soft bg-navy-850 px-2.5 py-2">
      <p className="text-[9px] font-semibold tracking-widest text-ink-dim uppercase">
        {label}
      </p>
      <p className="mt-1 font-mono text-sm text-ink">{value}</p>
    </div>
  );
}

/**
 * Annotation storage and comparison panel. Imported reference labels are used
 * by default; event/window metrics come from the analysis endpoint.
 */
export function AnnotationComparisonPanel({
  analysisId,
  recordingId,
  onAnnotationsChanged,
}: {
  analysisId: string | null;
  recordingId: string;
  onAnnotationsChanged?: () => void;
}) {
  const annotations = useApi(
    useCallback(() => api.recordings.annotations(recordingId), [recordingId]),
  );
  const [minOverlap, setMinOverlap] = useState(0);
  const [minAnnotationCoveragePct, setMinAnnotationCoveragePct] = useState(0);
  const [minEventCoveragePct, setMinEventCoveragePct] = useState(0);
  const [matchMode, setMatchMode] = useState<MatchMode>("any");
  const [windowOverlapPct, setWindowOverlapPct] = useState(50);
  const [includeResearcherAnnotations, setIncludeResearcherAnnotations] =
    useState(false);
  const [comparison, setComparison] = useState<AnnotationComparison | null>(null);
  const [comparisonError, setComparisonError] = useState<string | null>(null);
  const [comparisonLoading, setComparisonLoading] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [annotationStart, setAnnotationStart] = useState("");
  const [annotationDuration, setAnnotationDuration] = useState("");
  const [annotationDescription, setAnnotationDescription] = useState("");
  const [savingAnnotation, setSavingAnnotation] = useState(false);
  const [annotationError, setAnnotationError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);

  useEffect(() => {
    if (!analysisId) {
      setComparison(null);
      setComparisonError(null);
      setComparisonLoading(false);
      return;
    }
    let cancelled = false;
    setComparisonLoading(true);
    api.analyses
      .comparison(analysisId, {
        minOverlapSeconds: minOverlap,
        minAnnotationCoverage: minAnnotationCoveragePct / 100,
        minEventCoverage: minEventCoveragePct / 100,
        matchMode,
        windowOverlapFraction: windowOverlapPct / 100,
        includeResearcherAnnotations,
      })
      .then((result) => {
        if (cancelled) return;
        setComparison(result);
        setComparisonError(null);
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setComparison(null);
        setComparisonError(
          error instanceof ApiError
            ? error.message
            : "The comparison could not be loaded.",
        );
      })
      .finally(() => {
        if (!cancelled) setComparisonLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    analysisId,
    minOverlap,
    minAnnotationCoveragePct,
    minEventCoveragePct,
    matchMode,
    windowOverlapPct,
    includeResearcherAnnotations,
    reloadToken,
  ]);

  async function importAnnotations() {
    setImporting(true);
    setImportError(null);
    try {
      await api.recordings.importAnnotations(recordingId);
      annotations.reload();
      setReloadToken((value) => value + 1);
      onAnnotationsChanged?.();
    } catch (error) {
      setImportError(
        error instanceof ApiError
          ? error.message
          : "The annotations could not be imported.",
      );
    } finally {
      setImporting(false);
    }
  }

  async function addResearcherAnnotation() {
    const onset = Number(annotationStart);
    const duration = Number(annotationDuration);
    if (!Number.isFinite(onset) || !Number.isFinite(duration) || duration <= 0) {
      setAnnotationError("Enter a non-negative start and a positive duration.");
      return;
    }
    setSavingAnnotation(true);
    setAnnotationError(null);
    try {
      await api.recordings.addAnnotation(recordingId, {
        onset,
        duration,
        description: annotationDescription.trim(),
      });
      setAnnotationStart("");
      setAnnotationDuration("");
      setAnnotationDescription("");
      annotations.reload();
      setReloadToken((value) => value + 1);
      onAnnotationsChanged?.();
    } catch (error) {
      setAnnotationError(
        error instanceof ApiError
          ? error.message
          : "The researcher annotation could not be saved.",
      );
    } finally {
      setSavingAnnotation(false);
    }
  }

  async function removeResearcherAnnotation(annotationId: string) {
    setAnnotationError(null);
    try {
      await api.recordings.removeAnnotation(recordingId, annotationId);
      annotations.reload();
      setReloadToken((value) => value + 1);
      onAnnotationsChanged?.();
    } catch (error) {
      setAnnotationError(
        error instanceof ApiError
          ? error.message
          : "The researcher annotation could not be removed.",
      );
    }
  }

  const annotationData = annotations.data;
  const windowResult = comparison?.window_comparison;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0 text-xs text-ink-muted">
          <p className="font-mono text-ink">
            {annotations.loading && !annotationData
              ? "Loading annotations..."
              : `${annotationData?.annotation_count ?? 0} annotation(s) in the database`}
          </p>
          {annotationData?.note && (
            <p className="mt-1 text-[11px] text-ink-dim">{annotationData.note}</p>
          )}
          {annotations.error && (
            <p className="mt-1 text-danger">{annotations.error}</p>
          )}
        </div>
        <button
          type="button"
          onClick={importAnnotations}
          disabled={importing}
          className="rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-cyan-accent disabled:opacity-40"
        >
          {importing ? "Importing..." : "Import annotations"}
        </button>
      </div>
      {importError && (
        <p role="alert" className="text-sm text-danger">
          {importError}
        </p>
      )}

      {annotationData && annotationData.annotations.length > 0 && (
        <ul className="max-h-32 space-y-1 overflow-y-auto rounded border border-border-soft bg-navy-900 px-3 py-2 text-xs text-ink-muted">
          {annotationData.annotations.map((item, index) => (
            <li
              key={item.id ?? `${item.onset}-${index}`}
              className="flex items-center justify-between gap-2 font-mono"
            >
              <span>
                {item.onset.toFixed(2)}-{item.end.toFixed(2)} s ·{" "}
                  {item.description || item.source} [{item.source}]
              </span>
              {item.source === "researcher" && item.id && (
                <button
                  type="button"
                  aria-label="Delete researcher annotation"
                  onClick={() => {
                    if (item.id) void removeResearcherAnnotation(item.id);
                  }}
                  className="rounded p-1 text-ink-dim hover:text-danger"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      <div className="rounded border border-border-soft bg-navy-900 p-3">
        <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
          Add researcher annotation
        </p>
        <div className="mt-2 grid gap-2 sm:grid-cols-4">
          <label className="text-[11px] text-ink-muted">
            Start (seconds)
            <input
              type="number"
              min="0"
              step="0.01"
              value={annotationStart}
              onChange={(event) => setAnnotationStart(event.target.value)}
              className="mt-1 w-full rounded border border-border bg-navy-850 px-2 py-1 text-xs text-ink"
            />
          </label>
          <label className="text-[11px] text-ink-muted">
            Duration (seconds)
            <input
              type="number"
              min="0.01"
              step="0.01"
              value={annotationDuration}
              onChange={(event) => setAnnotationDuration(event.target.value)}
              className="mt-1 w-full rounded border border-border bg-navy-850 px-2 py-1 text-xs text-ink"
            />
          </label>
          <label className="text-[11px] text-ink-muted sm:col-span-2">
            Description
            <input
              type="text"
              maxLength={512}
              value={annotationDescription}
              onChange={(event) => setAnnotationDescription(event.target.value)}
              className="mt-1 w-full rounded border border-border bg-navy-850 px-2 py-1 text-xs text-ink"
            />
          </label>
        </div>
        <button
          type="button"
          onClick={addResearcherAnnotation}
          disabled={savingAnnotation}
          className="mt-2 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-cyan-accent disabled:opacity-40"
        >
          {savingAnnotation ? "Saving..." : "Add annotation"}
        </button>
        {annotationError && (
          <p role="alert" className="mt-2 text-xs text-danger">
            {annotationError}
          </p>
        )}
      </div>

      {!analysisId && (
        <p className="text-sm text-ink-muted">
          Run a completed AI analysis for this recording to compare its events
          with the expert annotations.
        </p>
      )}

      {analysisId && (
        <>
          <label className="flex items-start gap-2 text-[11px] leading-5 text-ink-muted">
            <input
              type="checkbox"
              checked={includeResearcherAnnotations}
              onChange={(event) =>
                setIncludeResearcherAnnotations(event.target.checked)
              }
              className="mt-1 accent-cyan-accent"
            />
            <span>
              Include locally added researcher annotations as reference labels.
              Imported annotations remain the default comparison source.
            </span>
          </label>
          <div className="rounded border border-border-soft bg-navy-900 px-3 py-3">
            <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
              Matching rules
            </p>
            <div className="mt-2 grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
              <SmallNumberField
                label="Min overlap"
                value={minOverlap}
                onChange={setMinOverlap}
                min={0}
                max={3600}
                step={0.1}
                suffix="s"
              />
              <SmallNumberField
                label="Min annotation coverage"
                value={minAnnotationCoveragePct}
                onChange={setMinAnnotationCoveragePct}
                min={0}
                max={100}
                step={5}
                suffix="%"
              />
              <SmallNumberField
                label="Min event coverage"
                value={minEventCoveragePct}
                onChange={setMinEventCoveragePct}
                min={0}
                max={100}
                step={5}
                suffix="%"
              />
              <SmallNumberField
                label="Window overlap"
                value={windowOverlapPct}
                onChange={setWindowOverlapPct}
                min={0}
                max={100}
                step={5}
                suffix="%"
              />
              <label className="block text-[11px] text-ink-muted">
                Match mode
                <select
                  value={matchMode}
                  onChange={(event) =>
                    setMatchMode(event.target.value as MatchMode)
                  }
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1 text-xs text-ink"
                >
                  <option value="any">Any overlap</option>
                  <option value="one_to_one">One-to-one</option>
                </select>
              </label>
            </div>
            <p className="mt-2 text-[11px] text-ink-dim">
              Overlap is the time both intervals share. Coverage is the share of
              one interval that lies inside the other. Window overlap is the
              share of a window that must lie inside an annotation for the
              window to count as expert-positive. Changes apply at once.
            </p>
          </div>

          {comparisonLoading && !comparison && (
            <p className="text-sm text-ink-muted">Loading comparison...</p>
          )}
          {comparisonError && (
            <p role="alert" className="text-sm text-danger">
              {comparisonError}
            </p>
          )}

          {comparison && !comparison.annotations_available && (
            <p className="text-sm text-ink-muted">
              No expert annotation is stored for this recording, so no
              comparison was made. Import annotations from the EDF+ file or a
              CHB-MIT summary first. A recording without annotations is not
              proof that it is neurologically normal.
            </p>
          )}

          {comparison && comparison.annotations_available && (
            <div className="space-y-4 text-xs text-ink-muted">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
                    Event-level comparison
                  </p>
                  {comparisonLoading && (
                    <span className="text-[11px] text-ink-dim">updating...</span>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  <Badge tone="ok">
                    {comparison.summary.matched_events} matched AI event(s)
                  </Badge>
                  <Badge
                    tone={
                      comparison.summary.missed_annotations > 0 ? "warn" : "ok"
                    }
                  >
                    {comparison.summary.missed_annotations} missed event(s)
                  </Badge>
                  <Badge
                    tone={comparison.summary.extra_events > 0 ? "warn" : "ok"}
                  >
                    {comparison.summary.extra_events} extra AI flag(s)
                  </Badge>
                </div>
                <p className="text-[11px] text-ink-dim">{comparison.rule}</p>

                <div>
                  <p className="text-[10px] font-semibold tracking-widest text-ok uppercase">
                    Matched events
                  </p>
                  {comparison.matches.length === 0 ? (
                    <p className="mt-1 text-[11px] text-ink-dim">
                      No AI event matches an expert annotation under these
                      rules.
                    </p>
                  ) : (
                    <ul className="mt-1 space-y-1">
                      {comparison.matches.map((match, index) => {
                        const event = comparison.events[match.event_index];
                        return (
                          <li
                            key={`${match.event_index}-${match.annotation_index}-${index}`}
                            className="font-mono"
                          >
                            AI {match.event_start.toFixed(2)}-
                            {match.event_end.toFixed(2)} s
                            {event ? ` (score ${event.model_score.toFixed(4)})` : ""}{" "}
                            ↔ annotation {match.annotation_onset.toFixed(2)}-
                            {match.annotation_end.toFixed(2)} s ·{" "}
                            {match.description || "annotation"} · overlap{" "}
                            {match.overlap_seconds.toFixed(2)} s · annotation{" "}
                            {percent(match.annotation_coverage)} · event{" "}
                            {percent(match.event_coverage)}
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>

                <div>
                  <p className="text-[10px] font-semibold tracking-widest text-warn uppercase">
                    Missed events
                  </p>
                  {comparison.missed_annotations.length === 0 ? (
                    <p className="mt-1 text-[11px] text-ink-dim">
                      Every expert annotation has a matching AI event.
                    </p>
                  ) : (
                    <ul className="mt-1 space-y-0.5 font-mono text-warn">
                      {comparison.missed_annotations.map((item, index) => (
                        <li key={item.id ?? `${item.onset}-${index}`}>
                          {item.onset.toFixed(2)}-{item.end.toFixed(2)} s ·{" "}
                          {item.description || "annotation"}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <div>
                  <p className="text-[10px] font-semibold tracking-widest text-warn uppercase">
                    Extra AI flags
                  </p>
                  {comparison.extra_events.length === 0 ? (
                    <p className="mt-1 text-[11px] text-ink-dim">
                      No AI event is without an expert annotation.
                    </p>
                  ) : (
                    <ul className="mt-1 space-y-0.5 font-mono text-warn">
                      {comparison.extra_events.map((event, index) => (
                        <li key={event.id ?? `${event.start_time}-${index}`}>
                          {event.start_time.toFixed(2)}-{event.end_time.toFixed(2)} s
                          {" · "}score {event.model_score.toFixed(4)}
                          {event.uncertainty != null
                            ? ` · uncertainty ${event.uncertainty.toFixed(3)}`
                            : ""}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>

              <div className="rounded border border-border-soft bg-navy-900 px-3 py-3">
                <div className="flex items-center justify-between">
                  <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
                    Window-level comparison
                  </p>
                  {comparisonLoading && (
                    <span className="text-[11px] text-ink-dim">updating...</span>
                  )}
                </div>
                {windowResult?.available ? (
                  <>
                    <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <WindowTile
                        label="True positive"
                        value={String(windowResult.true_positive)}
                      />
                      <WindowTile
                        label="False positive"
                        value={String(windowResult.false_positive)}
                      />
                      <WindowTile
                        label="False negative"
                        value={String(windowResult.false_negative)}
                      />
                      <WindowTile
                        label="True negative"
                        value={String(windowResult.true_negative)}
                      />
                    </div>
                    <div className="mt-2 flex flex-wrap gap-2">
                      <Badge tone="neutral">
                        Sensitivity {percent(windowResult.sensitivity)}
                      </Badge>
                      <Badge tone="neutral">
                        Precision {percent(windowResult.precision)}
                      </Badge>
                      <Badge tone="neutral">
                        Specificity {percent(windowResult.specificity)}
                      </Badge>
                      <Badge tone="neutral">
                        F1 {percent(windowResult.f1)}
                      </Badge>
                      <Badge tone="neutral">
                        Accuracy {percent(windowResult.accuracy)}
                      </Badge>
                    </div>
                    <p className="mt-2 text-[11px] text-ink-dim">
                      {windowResult.total_windows} windows ·{" "}
                      {windowResult.expert_positive_windows} expert-positive ·{" "}
                      {windowResult.predicted_positive_windows} AI-positive ·
                      threshold{" "}
                      {windowResult.threshold != null
                        ? windowResult.threshold
                        : "-"}
                    </p>
                    <p className="mt-1 text-[11px] text-ink-dim">
                      {windowResult.rule}
                    </p>
                  </>
                ) : (
                  <p className="mt-2 text-ink-muted">
                    {windowResult?.note ??
                      "Window comparison is not available for this analysis."}
                  </p>
                )}
              </div>

              <p className="text-[11px] text-ink-dim">
                Research finding only. Not a medical diagnosis.
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );
}
