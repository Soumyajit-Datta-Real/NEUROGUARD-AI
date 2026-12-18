import { useCallback, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, FileUp, Trash2, Upload } from "lucide-react";

import {
  ApiError,
  api,
  uploadRecording,
  type ChannelsResponse,
  type RecordingDetail,
  type RecordingSummary,
} from "../lib/api";
import { useApi } from "../lib/useApi";
import {
  formatBytes,
  formatDateTime,
  formatDuration,
  formatHertz,
} from "../lib/format";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";

const ACCEPTED = [".edf", ".csv"];
const DATASET_SOURCES = [
  { value: "upload", label: "Local file (own research data)" },
  { value: "eegmmidb", label: "EEG Motor Movement/Imagery (EEGMMIDB)" },
  { value: "eegmat", label: "Mental arithmetic (eegmat)" },
  { value: "chb-mit", label: "CHB-MIT Scalp EEG" },
  { value: "tusz", label: "TUSZ seizure corpus" },
  { value: "other", label: "Other public dataset" },
];

function StatusPill({ status }: { status: string }) {
  if (status === "ready") return <Badge tone="ok">ready</Badge>;
  if (status === "failed") return <Badge tone="danger">failed</Badge>;
  return <Badge tone="neutral">{status}</Badge>;
}

export function UploadRecordings() {
  const info = useApi(api.systemInfo);
  const list = useApi(api.recordings.list);

  const [file, setFile] = useState<File | null>(null);
  const [datasetSource, setDatasetSource] = useState("upload");
  const [subjectRef, setSubjectRef] = useState("");
  const [samplingRate, setSamplingRate] = useState("");
  const [dragging, setDragging] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RecordingDetail | null>(null);
  const [channels, setChannels] = useState<ChannelsResponse | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const maxMb = info.data?.max_upload_mb ?? 512;
  const isCsv = file?.name.toLowerCase().endsWith(".csv") ?? false;

  const chooseFile = useCallback(
    (candidate: File | undefined) => {
      if (!candidate) return;
      setError(null);
      setResult(null);
      setChannels(null);
      const lower = candidate.name.toLowerCase();
      if (!ACCEPTED.some((ext) => lower.endsWith(ext))) {
        setFile(null);
        setError(`Only ${ACCEPTED.join(" and ")} files are accepted.`);
        return;
      }
      if (candidate.size > maxMb * 1024 * 1024) {
        setFile(null);
        setError(`File is larger than the ${maxMb} MB limit.`);
        return;
      }
      setFile(candidate);
    },
    [maxMb],
  );

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!file || progress !== null) return;
    if (isCsv && !samplingRate) {
      setError("Enter the sampling rate in hertz for a CSV file.");
      return;
    }
    setError(null);
    setProgress(0);
    try {
      const detail = await uploadRecording(
        file,
        {
          datasetSource,
          subjectRef: subjectRef.trim() || undefined,
          samplingRate: isCsv ? samplingRate : undefined,
        },
        setProgress,
      );
      setResult(detail);
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      setSamplingRate("");
      const channelPayload = await api.recordings.channels(detail.id);
      setChannels(channelPayload);
      list.reload();
    } catch (caught) {
      setError(
        caught instanceof ApiError ? caught.message : "Upload failed.",
      );
    } finally {
      setProgress(null);
    }
  }

  async function remove(recording: RecordingSummary) {
    setBusyId(recording.id);
    setError(null);
    try {
      await api.recordings.remove(recording.id);
      if (result?.id === recording.id) {
        setResult(null);
        setChannels(null);
      }
      list.reload();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Delete failed.");
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Upload Recordings"
        description="Upload an EDF, EDF+ or CSV recording. The backend checks the file, stores it under a random id, hashes it and reads the header with MNE. The stored file is never changed."
        action={<Badge tone="info">{`limit ${maxMb} MB`}</Badge>}
      />

      <div className="grid gap-4 xl:grid-cols-3">
        <Card
          title="New recording"
          subtitle="EDF, EDF+ or CSV with a stated sampling rate"
          className="xl:col-span-2"
        >
          <form onSubmit={submit} className="space-y-4">
            <div
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                chooseFile(event.dataTransfer.files[0]);
              }}
              className={[
                "rounded-lg border border-dashed px-4 py-8 text-center transition-colors",
                dragging
                  ? "border-cyan-accent bg-cyan-accent/5"
                  : "border-border bg-navy-900/50",
              ].join(" ")}
            >
              <FileUp
                className="mx-auto h-6 w-6 text-ink-dim"
                aria-hidden="true"
              />
              <p className="mt-2 text-sm text-ink">
                Drop an EEG file here, or choose a file.
              </p>
              <p className="mt-1 text-xs text-ink-muted">
                Allowed: {ACCEPTED.join(", ")}. Maximum {maxMb} MB.
              </p>
              <input
                ref={inputRef}
                type="file"
                accept={ACCEPTED.join(",")}
                className="sr-only"
                onChange={(event) => chooseFile(event.target.files?.[0])}
                id="eeg-file"
              />
              <label
                htmlFor="eeg-file"
                className="mt-3 inline-flex cursor-pointer items-center gap-2 rounded border border-border px-3 py-1.5 text-xs text-ink-muted hover:border-cyan-accent/50 hover:text-ink"
              >
                Choose file
              </label>
              {file && (
                <p className="mt-3 font-mono text-xs text-cyan-accent">
                  {file.name} &middot; {formatBytes(file.size)}
                </p>
              )}
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <label className="block text-xs text-ink-muted">
                Dataset source
                <select
                  value={datasetSource}
                  onChange={(event) => setDatasetSource(event.target.value)}
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink"
                >
                  {DATASET_SOURCES.map((source) => (
                    <option key={source.value} value={source.value}>
                      {source.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block text-xs text-ink-muted">
                Subject code (optional)
                <input
                  value={subjectRef}
                  onChange={(event) => setSubjectRef(event.target.value)}
                  placeholder="e.g. chb01"
                  maxLength={64}
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink placeholder:text-ink-dim"
                />
              </label>
              <label className="block text-xs text-ink-muted">
                {isCsv ? "Sampling rate (Hz, required)" : "Sampling rate (CSV only)"}
                <input
                  value={samplingRate}
                  onChange={(event) => setSamplingRate(event.target.value)}
                  inputMode="decimal"
                  disabled={!isCsv}
                  placeholder="e.g. 256"
                  className="mt-1 w-full rounded border border-border bg-navy-900 px-2 py-1.5 text-sm text-ink placeholder:text-ink-dim disabled:opacity-40"
                />
              </label>
            </div>

            <p className="text-xs text-ink-dim">
              Do not type patient names. Use a subject code only. Uploaded files
              are not used for model training.
            </p>

            <div className="flex items-center gap-3">
              <button
                type="submit"
                disabled={!file || progress !== null}
                className="inline-flex items-center gap-2 rounded bg-cyan-accent/15 px-3 py-1.5 text-sm font-medium text-cyan-accent ring-1 ring-cyan-accent/40 hover:bg-cyan-accent/25 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                {progress !== null ? "Uploading" : "Upload recording"}
              </button>
              {progress !== null && (
                <div className="flex flex-1 items-center gap-2">
                  <div className="h-1.5 flex-1 overflow-hidden rounded bg-navy-700">
                    <div
                      className="h-full bg-cyan-accent transition-[width]"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                  <span className="font-mono text-xs text-ink-muted">
                    {progress}%
                  </span>
                </div>
              )}
            </div>

            {error && (
              <p
                role="alert"
                className="flex items-start gap-2 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                {error}
              </p>
            )}
          </form>
        </Card>

        <Card title="What is stored">
          <ul className="space-y-2 text-sm text-ink-muted">
            <li>The file, in a folder named by its random recording id.</li>
            <li>A SHA-256 checksum of the exact bytes.</li>
            <li>Header metadata read by MNE: sampling rate, channels, duration.</li>
            <li>A processing status and an audit entry.</li>
          </ul>
          <p className="mt-3 text-xs text-ink-dim">
            Access control and user sign-in are not built yet, so treat uploads
            on this machine as local research data.
          </p>
        </Card>
      </div>

      {result && (
        <Card
          title="Upload result"
          action={
            <span className="inline-flex items-center gap-1.5 text-xs text-ok">
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              accepted
            </span>
          }
        >
          <dl className="grid gap-x-8 gap-y-3 text-sm md:grid-cols-2 xl:grid-cols-3">
            {[
              ["Recording id", result.id],
              ["File", result.original_filename],
              ["Format", result.file_format],
              ["Sampling frequency", formatHertz(result.sampling_frequency)],
              ["Channels", String(result.channel_count ?? "-")],
              ["Duration", formatDuration(result.duration_seconds)],
              ["Size", formatBytes(result.size_bytes)],
              ["Dataset source", result.dataset_source],
              ["Subject code", result.subject_ref ?? "-"],
              ["Uploaded", formatDateTime(result.uploaded_at)],
              ["Recorded at", formatDateTime(result.recorded_at)],
              ["SHA-256", (result.checksum_sha256 ?? "-").slice(0, 32) + "..."],
            ].map(([label, value]) => (
              <div key={label as string}>
                <dt className="text-[10px] tracking-widest text-ink-dim uppercase">
                  {label}
                </dt>
                <dd className="mt-0.5 break-all font-mono text-xs text-ink">
                  {value}
                </dd>
              </div>
            ))}
          </dl>

          {result.channel_warnings.length > 0 && (
            <ul className="mt-4 space-y-1 rounded border border-warn/30 bg-warn/5 px-3 py-2 text-xs text-warn">
              {result.channel_warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          )}

          {channels && (
            <div className="mt-4 overflow-x-auto rounded border border-border-soft">
              <table className="w-full text-left text-xs">
                <thead className="bg-navy-900 text-ink-dim">
                  <tr>
                    <th className="px-3 py-2 font-medium">Channel</th>
                    <th className="px-3 py-2 font-medium">Type</th>
                    <th className="px-3 py-2 font-medium">Unit</th>
                    <th className="px-3 py-2 font-medium">Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-soft text-ink-muted">
                  {channels.channels.map((channel) => (
                    <tr key={channel.name}>
                      <td className="px-3 py-1.5 font-mono text-ink">{channel.name}</td>
                      <td className="px-3 py-1.5">{channel.kind}</td>
                      <td className="px-3 py-1.5">{channel.unit ?? "-"}</td>
                      <td className="px-3 py-1.5">
                        {channel.sampling_frequency
                          ? formatHertz(channel.sampling_frequency)
                          : "-"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}

      <Card
        title="Stored recordings"
        subtitle="Files on this machine. Delete removes the file and its record."
        padded={false}
      >
        {list.error && (
          <p className="px-4 py-3 text-sm text-danger">{list.error}</p>
        )}
        {list.loading && !list.data && (
          <p className="px-4 py-3 text-sm text-ink-muted">Loading recordings...</p>
        )}
        {list.data && list.data.recordings.length === 0 && (
          <p className="px-4 py-6 text-sm text-ink-muted">
            No recordings are stored yet. Upload one above to start.
          </p>
        )}
        {list.data && list.data.recordings.length > 0 && (
          <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-border-soft bg-navy-900 text-ink-dim">
              <tr>
                <th className="px-4 py-2 font-medium">File</th>
                <th className="px-4 py-2 font-medium">Format</th>
                <th className="px-4 py-2 font-medium">Channels</th>
                <th className="px-4 py-2 font-medium">Rate</th>
                <th className="px-4 py-2 font-medium">Duration</th>
                <th className="px-4 py-2 font-medium">Source</th>
                <th className="px-4 py-2 font-medium">Status</th>
                <th className="px-4 py-2 font-medium">Uploaded</th>
                <th className="px-4 py-2" />
              </tr>
            </thead>
            <tbody className="divide-y divide-border-soft text-ink-muted">
              {list.data.recordings.map((recording) => (
                <tr key={recording.id} className="hover:bg-navy-800/50">
                  <td className="max-w-[220px] truncate px-4 py-2 font-mono text-ink">
                    {recording.original_filename}
                  </td>
                  <td className="px-4 py-2">{recording.file_format}</td>
                  <td className="px-4 py-2">{recording.channel_count ?? "-"}</td>
                  <td className="px-4 py-2">
                    {formatHertz(recording.sampling_frequency)}
                  </td>
                  <td className="px-4 py-2">
                    {formatDuration(recording.duration_seconds)}
                  </td>
                  <td className="px-4 py-2">{recording.dataset_source}</td>
                  <td className="px-4 py-2">
                    <StatusPill status={recording.processing_status} />
                  </td>
                  <td className="px-4 py-2">
                    {formatDateTime(recording.uploaded_at)}
                  </td>
                  <td className="px-4 py-2 text-right">
                    <button
                      type="button"
                      onClick={() => remove(recording)}
                      disabled={busyId === recording.id}
                      aria-label={`Delete ${recording.original_filename}`}
                      className="inline-flex items-center gap-1 rounded border border-border px-2 py-1 text-[11px] text-ink-muted hover:border-danger/50 hover:text-danger disabled:opacity-40"
                    >
                      <Trash2 className="h-3 w-3" aria-hidden="true" />
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
        )}
      </Card>
    </div>
  );
}
