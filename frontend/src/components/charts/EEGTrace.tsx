import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

import type { SignalChannelData } from "../../lib/api";
import {
  traceWindowBounds,
  visibleAnnotations,
  visibleEvents,
} from "../../lib/traceWindow";

const LINE_COLOURS = [
  "#22d3ee",
  "#a78bfa",
  "#34d399",
  "#fbbf24",
  "#f472b6",
  "#60a5fa",
  "#fb923c",
  "#4ade80",
];

type TraceEvent = {
  start_time: number;
  end_time: number;
  model_score: number;
  uncertainty: number | null;
  predicted_class?: string;
};

type TraceAnnotation = {
  onset: number;
  end: number;
  description: string;
};

type EEGTraceProps = {
  channels: SignalChannelData[];
  startSeconds: number;
  sampleRate: number;
  unit: string;
  normalised: boolean;
  events?: TraceEvent[];
  annotations?: TraceAnnotation[];
  showEvents?: boolean;
  showAnnotations?: boolean;
  amplitudeScale?: number;
};

function spread(values: number[]): number {
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return Number.isFinite(low) && Number.isFinite(high) ? high - low : 0;
}

/**
 * Multi-channel trace. Channels are stacked with a fixed offset so each one
 * stays readable. The offset is for display only; it is not signal data.
 * AI candidate events shade the reviewed window; expert annotations are drawn
 * as dashed vertical markers.
 */
export function EEGTrace({
  channels,
  startSeconds,
  sampleRate,
  unit,
  normalised,
  events = [],
  annotations = [],
  showEvents = true,
  showAnnotations = true,
  amplitudeScale = 1,
}: EEGTraceProps) {
  const container = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = container.current;
    if (!element) return;
    if (channels.length === 0 || sampleRate <= 0) {
      Plotly.purge(element);
      return;
    }

    const raw = channels.map((channel) => ({
      ...channel,
      values: channel.data.map(Number),
    }));
    const step = Math.max(1e-9, Math.max(...raw.map((c) => spread(c.values))) * 1.3);
    const offsets = raw.map((_, index) => (raw.length - 1 - index) * step);
    const times = raw[0].values.map((_, index) => startSeconds + index / sampleRate);
    const { viewStart, viewEnd } = traceWindowBounds(
      startSeconds,
      sampleRate,
      raw[0].values.length,
    );

    const traces = raw.map((channel, index) => ({
      x: times,
      y: channel.values.map((value) => value + offsets[index]),
      customdata: channel.values,
      type: "scattergl",
      mode: "lines",
      name: channel.name,
      line: { width: 1.1, color: LINE_COLOURS[index % LINE_COLOURS.length] },
      hovertemplate: `${channel.name}<br>%{x:.3f} s<br>%{customdata:.3f}<extra></extra>`,
    }));

    const shapes: Record<string, unknown>[] = [];
    const labels: Record<string, unknown>[] = [];

    if (showEvents) {
      for (const event of visibleEvents(events, viewStart, viewEnd)) {
        shapes.push({
          type: "rect",
          xref: "x",
          yref: "paper",
          x0: event.start_time,
          x1: event.end_time,
          y0: 0,
          y1: 1,
          fillcolor: "rgba(34, 211, 238, 0.10)",
          line: { color: "rgba(34, 211, 238, 0.65)", width: 1 },
          layer: "below",
        });
        const span = event.end_time - event.start_time;
        if (span >= (viewEnd - viewStart) * 0.04 || events.length <= 20) {
          labels.push({
            x: event.start_time,
            y: 1,
            xref: "x",
            yref: "paper",
            text: `AI ${event.model_score.toFixed(2)}`,
            showarrow: false,
            xanchor: "left",
            yanchor: "top",
            font: { size: 10, color: "#22d3ee" },
          });
        }
      }
    }

    if (showAnnotations) {
      for (const annotation of visibleAnnotations(annotations, viewStart, viewEnd)) {
        shapes.push({
          type: "line",
          xref: "x",
          yref: "paper",
          x0: annotation.onset,
          x1: annotation.onset,
          y0: 0,
          y1: 1,
          line: { color: "#fbbf24", width: 1.5, dash: "dot" },
        });
        labels.push({
          x: annotation.onset,
          y: 1,
          xref: "x",
          yref: "paper",
          text: annotation.description || "annotation",
          showarrow: false,
          xanchor: "left",
          yanchor: "top",
          font: { size: 10, color: "#fbbf24" },
        });
      }
    }

    const fullLow = -step * 1.1;
    const fullHigh = (raw.length - 1) * step + step * 1.1;
    const centre = (fullLow + fullHigh) / 2;
    const span = Math.max(1e-9, (fullHigh - fullLow) / Math.max(0.25, amplitudeScale));

    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0a1322",
      margin: { l: 92, r: 18, t: 22, b: 44 },
      height: Math.max(280, raw.length * 84 + 100),
      showlegend: false,
      hovermode: "closest",
      font: { color: "#93a7bd", size: 11, family: "ui-monospace, monospace" },
      xaxis: {
        title: { text: "time (s)", font: { size: 11 } },
        gridcolor: "rgba(148,163,184,0.12)",
        zeroline: false,
        color: "#7f93a8",
        range: [viewStart, viewEnd],
      },
      yaxis: {
        tickvals: offsets,
        ticktext: raw.map((c) => c.name),
        gridcolor: "rgba(148,163,184,0.07)",
        zeroline: false,
        color: "#93a7bd",
        range: [centre - span / 2, centre + span / 2],
      },
      shapes,
      annotations: labels,
    };

    void Plotly.react(element, traces, layout, {
      displaylogo: false,
      responsive: true,
      scrollZoom: true,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    });

    return () => {
      Plotly.purge(element);
    };
  }, [
    channels,
    startSeconds,
    sampleRate,
    normalised,
    events,
    annotations,
    showEvents,
    showAnnotations,
    amplitudeScale,
  ]);

  return (
    <div>
      <div
        ref={container}
        className="w-full"
        role="img"
        aria-label="EEG traces with AI event and expert annotation overlays"
      />
      <p className="mt-1 text-[11px] text-ink-dim">
        Channels are stacked with a display offset. Height shows amplitude in{" "}
        {normalised ? "normalised units (spread = 1)" : unit}. AI candidate
        events are shaded cyan; expert annotations from the file are dotted
        amber lines. Drag to zoom, double click to reset.
      </p>
    </div>
  );
}
