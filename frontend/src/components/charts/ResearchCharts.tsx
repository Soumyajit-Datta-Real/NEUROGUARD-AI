import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

import type { ResearchCalibration, ResearchWindowMetrics } from "../../lib/api";

type PlotTrace = Record<string, unknown>;
type PlotLayout = Record<string, unknown>;

function PlotFrame({
  traces,
  layout,
  ariaLabel,
}: {
  traces: PlotTrace[];
  layout: PlotLayout;
  ariaLabel: string;
}) {
  const container = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = container.current;
    if (!element) return;
    const fullLayout: PlotLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0a1322",
      font: { color: "#93a7bd", size: 11, family: "ui-monospace, monospace" },
      margin: { l: 58, r: 18, t: 16, b: 46 },
      height: 310,
      showlegend: false,
      hovermode: "closest",
      ...layout,
    };
    void Plotly.react(element, traces, fullLayout, {
      displaylogo: false,
      responsive: true,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
    });
    return () => {
      Plotly.purge(element);
    };
  }, [traces, layout]);

  return (
    <div
      ref={container}
      className="w-full"
      role="img"
      aria-label={ariaLabel}
    />
  );
}

function NoCurve({ text }: { text: string }) {
  return (
    <p className="flex h-[220px] items-center justify-center text-sm text-ink-muted">
      {text}
    </p>
  );
}

export function RocPlot({
  curve,
  auroc,
}: {
  curve: ResearchWindowMetrics["roc_curve"] | undefined;
  auroc: number | null | undefined;
}) {
  if (!curve || curve.fpr.length === 0) {
    return <NoCurve text="No ROC curve points are stored for this evaluation." />;
  }
  const traces: PlotTrace[] = [
    {
      x: curve.fpr,
      y: curve.tpr,
      type: "scatter",
      mode: "lines",
      line: { color: "#22d3ee", width: 2 },
      fill: "tozeroy",
      fillcolor: "rgba(34,211,238,0.08)",
      hovertemplate: "FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
    },
    {
      x: [0, 1],
      y: [0, 1],
      type: "scatter",
      mode: "lines",
      line: { color: "#6b7d99", width: 1, dash: "dash" },
      hoverinfo: "skip",
    },
  ];
  const layout: PlotLayout = {
    xaxis: { title: { text: "False positive rate" }, range: [0, 1], gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
    yaxis: { title: { text: "True positive rate" }, range: [0, 1], gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
  };
  return (
    <div>
      <PlotFrame
        traces={traces}
        layout={layout}
        ariaLabel={`ROC curve with AUROC ${auroc ?? "not available"}`}
      />
      <p className="mt-1 text-[11px] text-ink-dim">
        Each point is a probability threshold. AUROC{" "}
        <span className="font-mono text-ink">
          {auroc != null ? auroc.toFixed(3) : "-"}
        </span>
        . The dashed line is chance.
      </p>
    </div>
  );
}

export function PrecisionRecallPlot({
  curve,
  auprc,
  baseline,
}: {
  curve: ResearchWindowMetrics["precision_recall_curve"] | undefined;
  auprc: number | null | undefined;
  baseline: number | null | undefined;
}) {
  if (!curve || curve.recall.length === 0) {
    return (
      <NoCurve text="No precision-recall curve points are stored for this evaluation." />
    );
  }
  const traces: PlotTrace[] = [
    {
      x: curve.recall,
      y: curve.precision,
      type: "scatter",
      mode: "lines",
      line: { color: "#a78bfa", width: 2 },
      fill: "tozeroy",
      fillcolor: "rgba(167,139,250,0.08)",
      hovertemplate: "Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
    },
  ];
  if (baseline != null) {
    traces.push({
      x: [0, 1],
      y: [baseline, baseline],
      type: "scatter",
      mode: "lines",
      line: { color: "#6b7d99", width: 1, dash: "dash" },
      hoverinfo: "skip",
    });
  }
  const layout: PlotLayout = {
    xaxis: { title: { text: "Recall (sensitivity)" }, range: [0, 1], gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
    yaxis: { title: { text: "Precision" }, range: [0, 1], gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
  };
  return (
    <div>
      <PlotFrame
        traces={traces}
        layout={layout}
        ariaLabel={`Precision-recall curve with AUPRC ${auprc ?? "not available"}`}
      />
      <p className="mt-1 text-[11px] text-ink-dim">
        AUPRC <span className="font-mono text-ink">{auprc != null ? auprc.toFixed(3) : "-"}</span>
        {baseline != null && (
          <>
            {" "}· positive-window rate{" "}
            <span className="font-mono text-ink">{baseline.toFixed(4)}</span> (dashed line)
          </>
        )}
        .
      </p>
    </div>
  );
}

export function CalibrationPlot({
  calibration,
}: {
  calibration: ResearchCalibration | undefined;
}) {
  const rows = (calibration?.reliability ?? []).filter(
    (row) =>
      row.count > 0 &&
      row.mean_probability != null &&
      row.observed_rate != null,
  );
  if (!calibration || rows.length === 0) {
    return <NoCurve text="No reliability bins are stored for this evaluation." />;
  }
  const traces: PlotTrace[] = [
    {
      x: rows.map((row) => row.mean_probability),
      y: rows.map((row) => row.observed_rate),
      customdata: rows.map((row) => row.count),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#34d399", width: 2 },
      marker: {
        color: "#34d399",
        size: rows.map((row) =>
          Math.max(6, Math.min(22, Math.sqrt(row.count) * 0.8)),
        ),
      },
      hovertemplate:
        "Mean predicted %{x:.3f}<br>Observed seizure fraction %{y:.3f}<br>Windows %{customdata}<extra></extra>",
    },
    {
      x: [0, 1],
      y: [0, 1],
      type: "scatter",
      mode: "lines",
      line: { color: "#6b7d99", width: 1, dash: "dash" },
      hoverinfo: "skip",
    },
  ];
  const layout: PlotLayout = {
    xaxis: { title: { text: "Mean predicted seizure probability" }, range: [0, 1], gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
    yaxis: { title: { text: "Observed seizure fraction" }, range: [0, 1], gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
  };
  return (
    <div>
      <PlotFrame
        traces={traces}
        layout={layout}
        ariaLabel="Calibration reliability plot"
      />
      <p className="mt-1 text-[11px] text-ink-dim">
        Marker size grows with the number of windows in the bin. The dashed
        line is perfect calibration. This plot uses raw window probabilities
        from the held-out partition.
      </p>
    </div>
  );
}
