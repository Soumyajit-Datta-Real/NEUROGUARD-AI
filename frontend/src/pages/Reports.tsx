import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  Download,
  FileText,
  Loader2,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";

import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import { ApiError, api } from "../lib/api";
import { formatBytes, formatDateTime, formatDuration } from "../lib/format";
import { useApi } from "../lib/useApi";

function Disclaimer() {
  return (
    <p className="flex items-start gap-2 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      Research finding only. Not a medical diagnosis. Every generated report
      carries this disclaimer and lists the real stored analysis values.
    </p>
  );
}

export function Reports() {
  const analyses = useApi(api.analyses.list);
  const reports = useApi(api.reports.list);
  const [analysisId, setAnalysisId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const completed = (analyses.data?.analyses ?? []).filter(
    (item) => item.status === "completed",
  );

  useEffect(() => {
    if (analysisId && completed.some((item) => item.id === analysisId)) return;
    setAnalysisId(completed[0]?.id ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analyses.data, analysisId]);

  async function generate() {
    if (!analysisId || busy) return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const report = await api.analyses.createReport(analysisId);
      setMessage(`Report ${report.id.slice(0, 8)} was generated.`);
      reports.reload();
    } catch (caught: unknown) {
      setError(
        caught instanceof ApiError
          ? caught.message
          : "The report could not be generated.",
      );
    } finally {
      setBusy(false);
    }
  }

  const reportList = reports.data?.reports ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Reports"
        description="Generate a PDF research report from a completed analysis and download stored reports. Each report uses the real recording metadata, model version, candidate events, signal-quality warnings and expert annotation comparison."
      />

      <Disclaimer />

      <Card title="Generate a report">
        {analyses.error && (
          <p className="mb-3 text-sm text-danger">{analyses.error}</p>
        )}
        {analyses.loading && !analyses.data && (
          <p className="text-sm text-ink-muted">Loading analyses...</p>
        )}
        {analyses.data && completed.length === 0 && (
          <p className="text-sm text-ink-muted">
            No completed analysis exists yet. Run one on the{" "}
            <Link to="/analysis" className="text-cyan-accent hover:underline">
              AI Analysis page
            </Link>{" "}
            first. A report needs a completed analysis with stored events.
          </p>
        )}
        {completed.length > 0 && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-end gap-4">
              <label className="block w-full min-w-0 text-xs text-ink-muted sm:min-w-72 sm:flex-1">
                Completed analysis
                <select
                  value={analysisId}
                  onChange={(event) => setAnalysisId(event.target.value)}
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                >
                  {completed.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.recording_filename ?? item.recording_id.slice(0, 8)} ·{" "}
                      {item.model_name ?? "model"} v{item.model_version ?? "?"} ·{" "}
                      {formatDateTime(item.completed_at ?? item.started_at)} ·{" "}
                      {formatDuration(item.scoring?.duration_seconds ?? null)}
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                onClick={generate}
                disabled={busy || !analysisId}
                className="inline-flex items-center gap-2 rounded bg-cyan-accent/15 px-3 py-1.5 text-sm font-medium text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {busy ? (
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                ) : (
                  <FileText className="h-4 w-4" aria-hidden="true" />
                )}
                Generate PDF report
              </button>
            </div>
            <p className="text-xs text-ink-dim">
              The PDF is built from the stored analysis result. It includes a
              mandatory research-only disclaimer, recording and model metadata,
              analysis settings, signal-quality warnings, candidate events,
              expert annotation comparison and limitations.
            </p>
          </div>
        )}
        {error && (
          <p
            role="alert"
            className="mt-3 flex items-start gap-2 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            {error}
          </p>
        )}
        {message && (
          <p className="mt-3 rounded border border-ok/40 bg-ok/10 px-3 py-2 text-sm text-ok">
            {message}
          </p>
        )}
      </Card>

      <Card
        title="Stored reports"
        subtitle="Newest first. Download opens the generated PDF from the backend report folder."
        action={
          <button
            type="button"
            onClick={reports.reload}
            className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-ink"
          >
            <RefreshCw className="h-3 w-3" aria-hidden="true" />
            Refresh
          </button>
        }
        padded={false}
      >
        {reports.error && (
          <p className="px-4 py-3 text-sm text-danger">{reports.error}</p>
        )}
        {reports.loading && !reports.data && (
          <p className="px-4 py-3 text-sm text-ink-muted">Loading reports...</p>
        )}
        {reports.data && reportList.length === 0 && (
          <p className="px-4 py-6 text-sm text-ink-muted">
            No report has been generated yet. Select a completed analysis above
            and generate one.
          </p>
        )}
        {reportList.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-navy-900 text-ink-dim">
                <tr>
                  <th className="px-4 py-2 font-medium">Report</th>
                  <th className="px-4 py-2 font-medium">Recording</th>
                  <th className="px-4 py-2 font-medium">Model</th>
                  <th className="px-4 py-2 font-medium">Analysis</th>
                  <th className="px-4 py-2 font-medium">Created</th>
                  <th className="px-4 py-2 font-medium">Size</th>
                  <th className="px-4 py-2 font-medium"></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-soft text-ink-muted">
                {reportList.map((report) => (
                  <tr key={report.id}>
                    <td className="px-4 py-2 font-mono text-ink">
                      {report.id.slice(0, 8)}
                    </td>
                    <td className="px-4 py-2">
                      {report.recording_filename ?? report.recording_id.slice(0, 8)}
                    </td>
                    <td className="px-4 py-2">
                      {report.model_name ?? "model"} v{report.model_version ?? "?"}
                    </td>
                    <td className="px-4 py-2 font-mono">
                      {report.analysis_id.slice(0, 8)}
                    </td>
                    <td className="px-4 py-2">{formatDateTime(report.created_at)}</td>
                    <td className="px-4 py-2 font-mono">
                      {formatBytes(report.size_bytes)}
                    </td>
                    <td className="px-4 py-2">
                      <a
                        href={api.reports.downloadUrl(report)}
                        download={`neuroguard-report-${report.id.slice(0, 8)}.pdf`}
                        className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:text-cyan-accent"
                      >
                        <Download className="h-3 w-3" aria-hidden="true" />
                        Download PDF
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <p className="text-[11px] text-ink-dim">
        Research finding only. Not a medical diagnosis.
      </p>
    </div>
  );
}
