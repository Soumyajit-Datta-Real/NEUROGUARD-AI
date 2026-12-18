import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Loader2,
  Play,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

import { AnnotationComparisonPanel } from "../components/AnnotationComparisonPanel";
import { EEGTrace } from "../components/charts/EEGTrace";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import {
  ApiError,
  api,
  type AnalysisDetail,
  type Normalisation,
  type RecordingSummary,
  type SegmentResult,
  type SignalWindow,
  type WindowFeatures,
} from "../lib/api";
import { formatDuration, formatHertz } from "../lib/format";
import { useApi } from "../lib/useApi";

function NumberField({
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
  step: number | "any";
  suffix?: string;
}) {
  return (
    <label className="block text-xs text-ink-muted">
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
          className="w-full rounded border border-border bg-navy-900 px-2 py-1.5 font-mono text-sm text-ink"
        />
        {suffix && <span className="text-[11px] text-ink-dim">{suffix}</span>}
      </span>
    </label>
  );
}

function dominantBand(window: WindowFeatures): [string, number] {
  const entries = Object.entries(window.relative_power);
  if (entries.length === 0) return ["-", 0];
  return entries.reduce((best, current) => (current[1] > best[1] ? current : best));
}

function WorkstationPanel({ recording }: { recording: RecordingSummary }) {
  const channels = useApi(
    useCallback(() => api.recordings.channels(recording.id), [recording.id]),
  );

  const [selectedChannels, setSelectedChannels] = useState<string[]>([]);
  const initialisedChannels = useRef(false);
  const [start, setStart] = useState(0);
  const [duration, setDuration] = useState(10);
  const [lowCut, setLowCut] = useState(0.5);
  const [highCut, setHighCut] = useState(40);
  const [notch, setNotch] = useState<"none" | "50" | "60">("none");
  const [normalisation, setNormalisation] = useState<Normalisation>("none");
  const [windowSeconds, setWindowSeconds] = useState(2);
  const [overlap, setOverlap] = useState(0);

  const [signal, setSignal] = useState<SignalWindow | null>(null);
  const [signalError, setSignalError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [segment, setSegment] = useState<SegmentResult | null>(null);
  const [segmentError, setSegmentError] = useState<string | null>(null);
  const [segmenting, setSegmenting] = useState(false);

  const [amplitudeScale, setAmplitudeScale] = useState(1);
  const [showEvents, setShowEvents] = useState(true);
  const [showAnnotations, setShowAnnotations] = useState(true);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [analysisDetail, setAnalysisDetail] = useState<AnalysisDetail | null>(null);
  const [extrasError, setExtrasError] = useState<string | null>(null);

  const analyses = useApi(
    useCallback(() => api.analyses.list(recording.id), [recording.id]),
  );
  const annotations = useApi(
    useCallback(() => api.recordings.annotations(recording.id), [recording.id]),
  );
  const completedAnalysis =
    analyses.data?.analyses.find((item) => item.status === "completed") ?? null;
  const completedAnalysisId = completedAnalysis?.id ?? null;

  useEffect(() => {
    if (!completedAnalysisId) {
      setAnalysisDetail(null);
      return;
    }
    let cancelled = false;
    api.analyses
      .get(completedAnalysisId)
      .then((detail) => {
        if (cancelled) return;
        setAnalysisDetail(detail);
        setExtrasError(null);
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setExtrasError(
          error instanceof ApiError
            ? error.message
            : "Analysis details could not be loaded.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [completedAnalysisId]);

  const events = analysisDetail?.events ?? [];
  const selectedEvent =
    events.find((event) => event.id === selectedEventId) ?? null;
  const qualityByChannel = new Map(
    (signal?.quality?.channels ?? []).map((item) => [item.name, item]),
  );

  const totalDuration = recording.duration_seconds ?? 0;
  const channelKey = selectedChannels.join(",");

  useEffect(() => {
    if (initialisedChannels.current || !channels.data) return;
    initialisedChannels.current = true;
    setSelectedChannels(channels.data.channels.map((channel) => channel.name));
  }, [channels.data]);

  useEffect(() => {
    if (!channelKey) {
      setSignal(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    const timer = setTimeout(() => {
      api.recordings
        .signal(recording.id, {
          startSeconds: start,
          durationSeconds: Math.max(1, duration),
          lowCut,
          highCut,
          notchFreq: notch === "none" ? null : Number(notch),
          normalisation,
          channels: selectedChannels,
        })
        .then((result) => {
          if (cancelled) return;
          setSignal(result);
          setSignalError(null);
        })
        .catch((error: unknown) => {
          if (cancelled) return;
          setSignal(null);
          setSignalError(
            error instanceof ApiError ? error.message : "The signal view could not be loaded.",
          );
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 250);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    recording.id,
    start,
    duration,
    lowCut,
    highCut,
    notch,
    normalisation,
    channelKey,
  ]);

  function toggleChannel(name: string) {
    setSelectedChannels((current) =>
      current.includes(name)
        ? current.filter((item) => item !== name)
        : [...current, name],
    );
  }

  function move(offset: number) {
    const next = Math.max(0, Math.min(start + offset, Math.max(0, totalDuration - 1)));
    setStart(Number(next.toFixed(3)));
  }

  function zoomHorizontal(factor: number) {
    const next = Math.max(1, Math.min(120, duration * factor));
    const centre = start + duration / 2;
    const nextStart = Math.max(
      0,
      Math.min(centre - next / 2, Math.max(0, totalDuration - next)),
    );
    setStart(Number(nextStart.toFixed(3)));
    setDuration(Number(next.toFixed(3)));
  }

  function resetView() {
    setStart(0);
    setDuration(10);
    setAmplitudeScale(1);
  }

  function jumpToEvent(eventStart: number, eventEnd: number) {
    const span = Math.max(4, Math.min(120, Math.ceil((eventEnd - eventStart + 4) * 2) / 2));
    setStart(
      Number(Math.max(0, eventStart - 2).toFixed(3)),
    );
    setDuration(span);
    setShowEvents(true);
  }

  async function runSegmentation() {
    if (selectedChannels.length === 0) return;
    setSegmenting(true);
    setSegmentError(null);
    try {
      const result = await api.recordings.segment(recording.id, {
        low_cut: lowCut,
        high_cut: highCut,
        notch_freq: notch === "none" ? null : Number(notch),
        normalisation,
        window_seconds: windowSeconds,
        overlap,
        channels: selectedChannels,
      });
      setSegment(result);
    } catch (error) {
      setSegment(null);
      setSegmentError(
        error instanceof ApiError ? error.message : "Segmentation failed.",
      );
    } finally {
      setSegmenting(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-4">
        <Card title="Controls" className="xl:col-span-1">
          <div className="space-y-4">
            <div>
              <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
                Time
              </p>
              <div className="mt-2 flex items-end gap-2">
                <NumberField
                  label="Start"
                  value={start}
                  onChange={setStart}
                  min={0}
                  max={Math.max(0, totalDuration)}
                  step={0.5}
                  suffix="s"
                />
                <NumberField
                  label="Length"
                  value={duration}
                  onChange={setDuration}
                  min={1}
                  max={120}
                  step={1}
                  suffix="s"
                />
              </div>
              <div className="mt-2 flex gap-2">
                <button
                  type="button"
                  onClick={() => move(-duration)}
                  className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink"
                >
                  <ChevronLeft className="h-3 w-3" aria-hidden="true" />
                  Back
                </button>
                <button
                  type="button"
                  onClick={() => move(duration)}
                  className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink"
                >
                  Forward
                  <ChevronRight className="h-3 w-3" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div>
              <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
                Filters
              </p>
              <div className="mt-2 flex gap-2">
                <NumberField
                  label="Low cut"
                  value={lowCut}
                  onChange={setLowCut}
                  min={0}
                  max={200}
                  step="any"
                  suffix="Hz"
                />
                <NumberField
                  label="High cut"
                  value={highCut}
                  onChange={setHighCut}
                  min={0.1}
                  max={500}
                  step="any"
                  suffix="Hz"
                />
              </div>
              <label className="mt-2 block text-xs text-ink-muted">
                Notch
                <select
                  value={notch}
                  onChange={(event) => setNotch(event.target.value as "none" | "50" | "60")}
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                >
                  <option value="none">No notch</option>
                  <option value="50">50 Hz</option>
                  <option value="60">60 Hz</option>
                </select>
              </label>
              <label className="mt-2 block text-xs text-ink-muted">
                Normalisation
                <select
                  value={normalisation}
                  onChange={(event) =>
                    setNormalisation(event.target.value as Normalisation)
                  }
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                >
                  <option value="none">None (recording units)</option>
                  <option value="zscore">Z-score per channel</option>
                  <option value="robust">Robust (median / IQR)</option>
                </select>
              </label>
            </div>

            <div>
              <div className="flex items-center justify-between">
                <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
                  Channels
                </p>
                <button
                  type="button"
                  onClick={() => {
                    const all = channels.data?.channels.map((c) => c.name) ?? [];
                    setSelectedChannels(
                      selectedChannels.length === all.length ? [] : all,
                    );
                  }}
                  className="text-[11px] text-ink-muted hover:text-cyan-accent"
                >
                  {selectedChannels.length === (channels.data?.channel_count ?? 0)
                    ? "Clear all"
                    : "Select all"}
                </button>
              </div>
              {channels.loading && (
                <p className="mt-2 text-xs text-ink-dim">Loading channels...</p>
              )}
              {channels.error && (
                <p className="mt-2 text-xs text-danger">{channels.error}</p>
              )}
              <div className="mt-2 max-h-56 space-y-1 overflow-y-auto pr-1">
                {channels.data?.channels.map((channel) => {
                  const flags = qualityByChannel.get(channel.name)?.flags ?? [];
                  return (
                    <label
                      key={channel.name}
                      className="flex items-center gap-2 text-xs text-ink-muted"
                    >
                      <input
                        type="checkbox"
                        checked={selectedChannels.includes(channel.name)}
                        onChange={() => toggleChannel(channel.name)}
                        className="accent-cyan-accent"
                      />
                      <span className="font-mono text-ink">{channel.name}</span>
                      {flags.length > 0 && (
                        <span
                          title={flags.join(", ")}
                          className="rounded border border-warn/40 bg-warn/10 px-1 text-[9px] tracking-wide text-warn uppercase"
                        >
                          {flags.includes("flat") ? "flat" : "high amp"}
                        </span>
                      )}
                      <span className="ml-auto text-[10px] text-ink-dim">
                        {channel.kind}
                      </span>
                    </label>
                  );
                })}
              </div>
              <p className="mt-2 text-[11px] text-ink-dim">
                Flags show signal quality in the current view window (flat:
                std &lt; {signal?.quality?.thresholds.flat_std_uv ?? 0.05} µV;
                high amp: peak-to-peak &gt;{" "}
                {signal?.quality?.thresholds.high_ptp_uv ?? 500} µV). The
                filtered view is downsampled for display only. Segmentation
                uses every sample.
              </p>
            </div>
          </div>
        </Card>

        <Card
          title="Signal view"
          subtitle={`${formatHertz(recording.sampling_frequency)} · ${formatDuration(recording.duration_seconds)} recording`}
          className="xl:col-span-3"
          action={
            loading ? (
              <span className="inline-flex items-center gap-1.5 text-[11px] text-ink-dim">
                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                loading
              </span>
            ) : (
              <Badge tone="info">
                {signal ? `${signal.sample_count} points` : "no view"}
              </Badge>
            )
          }
        >
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => zoomHorizontal(0.5)}
              disabled={duration <= 1}
              className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink disabled:opacity-40"
            >
              <ZoomIn className="h-3 w-3" aria-hidden="true" />
              Zoom in (time)
            </button>
            <button
              type="button"
              onClick={() => zoomHorizontal(2)}
              disabled={duration >= 120}
              className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink disabled:opacity-40"
            >
              <ZoomOut className="h-3 w-3" aria-hidden="true" />
              Zoom out (time)
            </button>
            <span className="text-[11px] text-ink-dim">Vertical scale</span>
            {[0.5, 1, 2, 4].map((scale) => (
              <button
                key={scale}
                type="button"
                onClick={() => setAmplitudeScale(scale)}
                className={[
                  "rounded border px-2 py-1 font-mono text-[11px]",
                  amplitudeScale === scale
                    ? "border-cyan-accent/50 bg-cyan-accent/10 text-cyan-accent"
                    : "border-border text-ink-muted hover:text-ink",
                ].join(" ")}
              >
                {scale}x
              </button>
            ))}
            <button
              type="button"
              onClick={resetView}
              className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink"
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              Reset view
            </button>
            <label className="ml-auto inline-flex items-center gap-1.5 text-[11px] text-ink-muted">
              <input
                type="checkbox"
                checked={showEvents}
                onChange={(event) => setShowEvents(event.target.checked)}
                className="accent-cyan-accent"
              />
              AI events ({events.length})
            </label>
            <label className="inline-flex items-center gap-1.5 text-[11px] text-ink-muted">
              <input
                type="checkbox"
                checked={showAnnotations}
                onChange={(event) => setShowAnnotations(event.target.checked)}
                className="accent-cyan-accent"
              />
              Expert annotations ({annotations.data?.annotation_count ?? 0})
            </label>
          </div>

          {signalError && (
            <p
              role="alert"
              className="flex items-start gap-2 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              {signalError}
            </p>
          )}
          {!signalError && !signal && !loading && (
            <p className="px-1 py-8 text-sm text-ink-muted">
              Select at least one channel to see the signal.
            </p>
          )}
          {signal && signal.channels.length > 0 && (
            <EEGTrace
              channels={signal.channels}
              startSeconds={signal.start_seconds}
              sampleRate={signal.displayed_sampling_frequency}
              unit={signal.unit}
              normalised={signal.config.normalisation !== "none"}
              events={events}
              annotations={annotations.data?.annotations ?? []}
              showEvents={showEvents}
              showAnnotations={showAnnotations}
              amplitudeScale={amplitudeScale}
            />
          )}
          {signal?.quality && signal.quality.warnings.length > 0 && (
            <ul className="mt-3 space-y-1 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
              {signal.quality.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          )}
          {signal && signal.warnings.length > 0 && (
            <ul className="mt-3 space-y-1 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
              {signal.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card
        title="Window segmentation"
        subtitle="Cuts the filtered recording into fixed windows and estimates band power with Welch. Band power is the mean of the selected channels."
        action={
          <button
            type="button"
            onClick={runSegmentation}
            disabled={segmenting || selectedChannels.length === 0}
            className="inline-flex items-center gap-2 rounded bg-cyan-accent/15 px-3 py-1.5 text-sm font-medium text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {segmenting ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="h-4 w-4" aria-hidden="true" />
            )}
            Run segmentation
          </button>
        }
      >
        <div className="grid gap-3 sm:grid-cols-4">
          <NumberField
            label="Window"
            value={windowSeconds}
            onChange={setWindowSeconds}
            min={0.25}
            max={600}
            step="any"
            suffix="s"
          />
          <NumberField
            label="Overlap"
            value={overlap}
            onChange={setOverlap}
            min={0}
            max={0.9}
            step="any"
            suffix="0-0.9"
          />
        </div>

        {segmentError && (
          <p role="alert" className="mt-3 text-sm text-danger">
            {segmentError}
          </p>
        )}

        {segment && (
          <div className="mt-4 space-y-3">
            <div className="flex flex-wrap gap-2 text-[11px] text-ink-muted">
              <Badge tone="neutral">{segment.window_count} windows</Badge>
              <Badge tone="neutral">step {segment.step_seconds} s</Badge>
              <Badge tone="neutral">
                bands {Object.keys(segment.bands).join(", ")}
              </Badge>
              <Badge tone="neutral">{segment.channels.length} channels</Badge>
            </div>

            {segment.warnings.length > 0 && (
              <ul className="space-y-1 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
                {segment.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            )}

            {segment.windows.length > 0 && (
              <div className="overflow-x-auto rounded border border-border-soft">
                <table className="w-full text-left text-xs">
                  <thead className="bg-navy-900 text-ink-dim">
                    <tr>
                      <th className="px-3 py-2 font-medium">#</th>
                      <th className="px-3 py-2 font-medium">Start</th>
                      <th className="px-3 py-2 font-medium">End</th>
                      <th className="px-3 py-2 font-medium">RMS</th>
                      <th className="px-3 py-2 font-medium">Total power</th>
                      <th className="px-3 py-2 font-medium">Dominant band</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-soft text-ink-muted">
                    {segment.windows.slice(0, 50).map((window) => {
                      const [band, share] = dominantBand(window);
                      return (
                        <tr key={window.index}>
                          <td className="px-3 py-1.5 font-mono">{window.index + 1}</td>
                          <td className="px-3 py-1.5 font-mono">
                            {window.start_seconds.toFixed(2)} s
                          </td>
                          <td className="px-3 py-1.5 font-mono">
                            {window.end_seconds.toFixed(2)} s
                          </td>
                          <td className="px-3 py-1.5 font-mono">
                            {window.rms.toFixed(3)}
                          </td>
                          <td className="px-3 py-1.5 font-mono">
                            {window.total_power.toFixed(3)}
                          </td>
                          <td className="px-3 py-1.5">
                            <span className="text-ink">{band}</span>{" "}
                            <span className="text-ink-dim">
                              ({(share * 100).toFixed(1)}% of band power)
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {segment.window_count > 50 && (
              <p className="text-[11px] text-ink-dim">
                Showing the first 50 windows of {segment.window_count}.
              </p>
            )}
            <p className="text-[11px] text-ink-dim">
              Band power unit: {signal?.unit === "µV" ? "µV² (Welch estimate)" : "recording units squared"}.
              These values are features, not findings or diagnoses.
            </p>
          </div>
        )}
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card
          title="AI candidate events and explainability"
          subtitle={
            analysisDetail
              ? `Analysis ${analysisDetail.id.slice(0, 8)} · ${analysisDetail.model_name ?? "model"} v${analysisDetail.model_version ?? "?"}`
              : "Latest completed analysis for this recording"
          }
        >
          {extrasError && <p className="text-sm text-danger">{extrasError}</p>}
          {!completedAnalysisId && (
            <p className="text-sm text-ink-muted">
              No completed AI analysis exists for this recording yet.{" "}
              <Link to="/analysis" className="text-cyan-accent hover:underline">
                Run one on the AI Analysis page
              </Link>{" "}
              to see candidate events on the trace.
            </p>
          )}
          {completedAnalysisId && analysisDetail && (
            <div className="space-y-3">
              {events.length === 0 ? (
                <p className="text-sm text-ink-muted">
                  The model produced no candidate event for this recording.
                </p>
              ) : (
                <div className="overflow-x-auto rounded border border-border-soft">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-navy-900 text-ink-dim">
                      <tr>
                        <th className="px-3 py-2 font-medium">#</th>
                        <th className="px-3 py-2 font-medium">Start</th>
                        <th className="px-3 py-2 font-medium">End</th>
                        <th className="px-3 py-2 font-medium">Score</th>
                        <th className="px-3 py-2 font-medium">Uncertainty</th>
                        <th className="px-3 py-2" />
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border-soft text-ink-muted">
                      {events.map((event, index) => (
                        <tr
                          key={event.id}
                          className={
                            selectedEventId === event.id ? "bg-navy-700/50" : ""
                          }
                        >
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
                          <td className="px-3 py-1.5 text-right">
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedEventId(event.id);
                                jumpToEvent(event.start_time, event.end_time);
                              }}
                              className="rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-cyan-accent"
                            >
                              View
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {selectedEvent && (
                <div className="rounded border border-border-soft bg-navy-900 px-3 py-2 text-xs text-ink-muted">
                  <p className="text-[10px] font-semibold tracking-widest text-ink-dim uppercase">
                    Selected event {selectedEvent.start_time.toFixed(2)}-
                    {selectedEvent.end_time.toFixed(2)} s
                  </p>
                  <p className="mt-1">
                    Score{" "}
                    <span className="font-mono text-ink">
                      {selectedEvent.model_score.toFixed(4)}
                    </span>
                    {" · "}Uncertainty{" "}
                    <span className="font-mono text-ink">
                      {selectedEvent.uncertainty != null
                        ? selectedEvent.uncertainty.toFixed(3)
                        : "-"}
                    </span>
                  </p>
                  {selectedEvent.relevant_channels &&
                  selectedEvent.relevant_channels.length > 0 ? (
                    <ul className="mt-2 space-y-1">
                      {selectedEvent.relevant_channels.map((item) => (
                        <li
                          key={item.channel}
                          className="flex items-center gap-2 font-mono"
                        >
                          <span className="w-24 truncate text-ink">
                            {item.channel}
                          </span>
                          <span className="h-1.5 flex-1 overflow-hidden rounded bg-navy-700">
                            <span
                              className="block h-full bg-cyan-accent"
                              style={{
                                width: `${Math.max(2, item.share * 100)}%`,
                              }}
                            />
                          </span>
                          <span className="w-12 text-right">
                            {(item.share * 100).toFixed(1)}%
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-1 text-[11px] text-ink-dim">
                      No positive channel contribution was found for this event.
                    </p>
                  )}
                  <p className="mt-2 text-[11px] text-ink-dim">
                    Uncertainty is the entropy of the event score (0 firm, 1 near
                    0.5). Channel shares come from the linear model weights at the
                    event peak window. They do not show the biological cause.
                  </p>
                </div>
              )}
              {analysisDetail.scoring?.quality && (
                <p className="text-[11px] text-ink-dim">
                  Job quality check:{" "}
                  {analysisDetail.scoring.quality.flagged_windows} of{" "}
                  {analysisDetail.scoring.quality.windows_checked} scored windows
                  flagged.
                </p>
              )}
            </div>
          )}
        </Card>

        <Card
          title="Expert annotations and AI comparison"
          subtitle="Annotations stored in the database, compared with the latest completed AI analysis"
        >
          <AnnotationComparisonPanel
            analysisId={completedAnalysisId}
            recordingId={recording.id}
            onAnnotationsChanged={annotations.reload}
          />
        </Card>
      </div>
    </div>
  );
}

export function EEGWorkstation() {
  const list = useApi(api.recordings.list);
  const [selectedId, setSelectedId] = useState("");

  const recordings = list.data?.recordings ?? [];

  useEffect(() => {
    if (selectedId && recordings.some((item) => item.id === selectedId)) return;
    setSelectedId(recordings[0]?.id ?? "");
  }, [recordings, selectedId]);

  const selected = recordings.find((item) => item.id === selectedId) ?? null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="EEG Workstation"
        description="Inspect one stored recording: configurable filters, normalisation and window segmentation. The engine reads the file read-only; every change happens in memory."
        action={<Badge tone="info">read-only</Badge>}
      />

      <Card title="Recording">
        {list.loading && !list.data && (
          <p className="text-sm text-ink-muted">Loading recordings...</p>
        )}
        {list.error && <p className="text-sm text-danger">{list.error}</p>}
        {list.data && recordings.length === 0 && (
          <p className="text-sm text-ink-muted">
            No recording is stored yet.{" "}
            <Link to="/upload" className="text-cyan-accent hover:underline">
              Upload one first
            </Link>
            .
          </p>
        )}
        {recordings.length > 0 && (
          <div className="flex flex-wrap items-end gap-4">
            <label className="block w-full min-w-0 text-xs text-ink-muted sm:min-w-64 sm:flex-1">
              Stored recording
              <select
                value={selectedId}
                onChange={(event) => setSelectedId(event.target.value)}
                className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
              >
                {recordings.map((recording) => (
                  <option key={recording.id} value={recording.id}>
                    {recording.original_filename} · {recording.channel_count ?? "?"} ch ·{" "}
                    {formatDuration(recording.duration_seconds)}
                  </option>
                ))}
              </select>
            </label>
            {selected && (
              <dl className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-ink-muted">
                <div>
                  <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                    Format
                  </dt>
                  <dd className="font-mono text-ink">{selected.file_format}</dd>
                </div>
                <div>
                  <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                    Rate
                  </dt>
                  <dd className="font-mono text-ink">
                    {formatHertz(selected.sampling_frequency)}
                  </dd>
                </div>
                <div>
                  <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                    Status
                  </dt>
                  <dd className="font-mono text-ink">{selected.processing_status}</dd>
                </div>
                <div>
                  <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                    Source
                  </dt>
                  <dd className="font-mono text-ink">{selected.dataset_source}</dd>
                </div>
              </dl>
            )}
          </div>
        )}
      </Card>

      {selected && <WorkstationPanel key={selected.id} recording={selected} />}
    </div>
  );
}
