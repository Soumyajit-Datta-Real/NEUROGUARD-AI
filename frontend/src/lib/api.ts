const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000/api/v1";

export type ComponentStatus = {
  name: string;
  status: "available" | "unavailable" | "not_implemented";
  detail?: string | null;
};

export type HealthResponse = {
  status: "ok" | "degraded";
  app: string;
  version: string;
  environment: string;
  database: ComponentStatus;
  components: ComponentStatus[];
};

export type SystemInfo = {
  app: string;
  version: string;
  environment: string;
  python_version: string;
  api_prefix: string;
  max_upload_mb: number;
  paths: Record<string, string>;
  features: Record<string, boolean>;
};

export type ModelRegistryEntry = {
  model_name: string;
  architecture: string;
  version: string;
  training_dataset?: string;
  checkpoint_location?: string;
};

export type ModelRegistry = {
  models: ModelRegistryEntry[];
  active_model_id: string | null;
  note?: string;
};

export type ChannelInfo = {
  name: string;
  kind: string;
  unit: string | null;
  sampling_frequency: number | null;
};

export type RecordingSummary = {
  id: string;
  original_filename: string;
  file_format: string;
  sampling_frequency: number | null;
  channel_count: number | null;
  duration_seconds: number | null;
  dataset_source: string;
  subject_ref: string | null;
  processing_status: string;
  uploaded_at: string;
};

export type RecordingDetail = RecordingSummary & {
  size_bytes: number | null;
  checksum_sha256: string | null;
  recorded_at: string | null;
  channel_warnings: string[];
  storage_location: string;
};

export type RecordingList = {
  recordings: RecordingSummary[];
  total: number;
};

export type ChannelsResponse = {
  recording_id: string;
  channel_count: number;
  channels: ChannelInfo[];
};

export type UploadOptions = {
  datasetSource: string;
  subjectRef?: string;
  samplingRate?: string;
};

export type Normalisation = "none" | "zscore" | "robust";

export type ProcessingSettings = {
  low_cut: number;
  high_cut: number;
  notch_freq: number | null;
  normalisation: Normalisation;
};

export type SignalChannelData = {
  name: string;
  unit: string;
  data: number[];
};

export type SignalWindow = {
  recording_id: string;
  start_seconds: number;
  duration_seconds: number;
  sampling_frequency: number;
  displayed_sampling_frequency: number;
  sample_count: number;
  unit: string;
  channels: SignalChannelData[];
  config: ProcessingSettings;
  warnings: string[];
};

export type SignalQuery = {
  startSeconds: number;
  durationSeconds: number;
  lowCut: number;
  highCut: number;
  notchFreq: number | null;
  normalisation: Normalisation;
  channels?: string[];
  maxPoints?: number;
};

export type WindowFeatures = {
  index: number;
  start_seconds: number;
  end_seconds: number;
  rms: number;
  band_power: Record<string, number>;
  relative_power: Record<string, number>;
  total_power: number;
};

export type SegmentRequest = {
  low_cut: number;
  high_cut: number;
  notch_freq: number | null;
  normalisation: Normalisation;
  window_seconds: number;
  overlap: number;
  channels?: string[];
};

export type SegmentResult = {
  recording_id: string;
  sampling_frequency: number;
  window_seconds: number;
  overlap: number;
  step_seconds: number;
  window_count: number;
  returned_windows: number;
  channels: string[];
  bands: Record<string, number[]>;
  config: ProcessingSettings;
  windows: WindowFeatures[];
  warnings: string[];
};

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return "The request was rejected as invalid.";
  } catch {
    // no JSON body
  }
  return `Request failed with status ${response.status}.`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: { Accept: "application/json", ...(init?.headers ?? {}) },
      ...init,
    });
  } catch {
    throw new ApiError(
      "Cannot reach the analysis backend. Start it on port 8000 and try again.",
    );
  }
  if (!response.ok) {
    throw new ApiError(await readError(response), response.status);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

/** Upload with real progress events; fetch cannot report upload progress. */
export function uploadRecording(
  file: File,
  options: UploadOptions,
  onProgress: (percent: number) => void,
): Promise<RecordingDetail> {
  const form = new FormData();
  form.append("file", file);
  form.append("dataset_source", options.datasetSource);
  if (options.subjectRef) form.append("subject_ref", options.subjectRef);
  if (options.samplingRate) form.append("sampling_rate", options.samplingRate);

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/eeg/upload`);
    xhr.setRequestHeader("Accept", "application/json");

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };
    xhr.onerror = () =>
      reject(new ApiError("Upload failed. Check that the backend is running."));
    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        body = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body as RecordingDetail);
        return;
      }
      const detail =
        body && typeof body === "object" && "detail" in body
          ? (body as { detail: unknown }).detail
          : null;
      reject(
        new ApiError(
          typeof detail === "string"
            ? detail
            : `Upload rejected with status ${xhr.status}.`,
          xhr.status,
        ),
      );
    };
    xhr.send(form);
  });
}

export const api = {
  baseUrl: API_BASE_URL,
  health: () => request<HealthResponse>("/health"),
  systemInfo: () => request<SystemInfo>("/system/info"),
  models: () => request<ModelRegistry>("/models"),
  recordings: {
    list: () => request<RecordingList>("/eeg"),
    get: (id: string) => request<RecordingDetail>(`/eeg/${id}`),
    channels: (id: string) => request<ChannelsResponse>(`/eeg/${id}/channels`),
    remove: (id: string) =>
      request<{ deleted: boolean; recording_id: string }>(`/eeg/${id}`, {
        method: "DELETE",
      }),
    signal: (id: string, query: SignalQuery) => {
      const params = new URLSearchParams({
        start_seconds: String(query.startSeconds),
        duration_seconds: String(query.durationSeconds),
        low_cut: String(query.lowCut),
        high_cut: String(query.highCut),
        normalisation: query.normalisation,
        max_points: String(query.maxPoints ?? 2000),
      });
      if (query.notchFreq != null) params.set("notch_freq", String(query.notchFreq));
      if (query.channels && query.channels.length > 0) {
        params.set("channels", query.channels.join(","));
      }
      return request<SignalWindow>(`/eeg/${id}/signal?${params.toString()}`);
    },
    segment: (id: string, body: SegmentRequest) =>
      request<SegmentResult>(`/eeg/${id}/segment`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
  },
};
