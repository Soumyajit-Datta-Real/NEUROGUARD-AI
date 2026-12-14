import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

import type { SignalChannelData } from "../../lib/api";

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

type EEGTraceProps = {
  channels: SignalChannelData[];
  startSeconds: number;
  sampleRate: number;
  unit: string;
  normalised: boolean;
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
 */
export function EEGTrace({
  channels,
  startSeconds,
  sampleRate,
  unit,
  normalised,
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

    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0a1322",
      margin: { l: 92, r: 18, t: 10, b: 44 },
      height: Math.max(260, raw.length * 84 + 90),
      showlegend: false,
      hovermode: "closest",
      font: { color: "#93a7bd", size: 11, family: "ui-monospace, monospace" },
      xaxis: {
        title: { text: "time (s)", font: { size: 11 } },
        gridcolor: "rgba(148,163,184,0.12)",
        zeroline: false,
        color: "#7f93a8",
      },
      yaxis: {
        tickvals: offsets,
        ticktext: raw.map((c) => c.name),
        gridcolor: "rgba(148,163,184,0.07)",
        zeroline: false,
        color: "#93a7bd",
        range: [-step * 1.1, (raw.length - 1) * step + step * 1.1],
      },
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
  }, [channels, startSeconds, sampleRate, normalised]);

  return (
    <div>
      <div ref={container} className="w-full" role="img" aria-label="EEG traces" />
      <p className="mt-1 text-[11px] text-ink-dim">
        Channels are stacked with a display offset. Height shows amplitude in{" "}
        {normalised ? "normalised units (spread = 1)" : unit}. Drag to zoom, double
        click to reset.
      </p>
    </div>
  );
}
