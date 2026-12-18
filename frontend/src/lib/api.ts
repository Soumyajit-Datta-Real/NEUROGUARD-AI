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

export type CalibrationReport = {
  samples: number;
  positives: number;
  brier_score: number;
  ece: number;
};

export type ModelRegistryEntry = {
  model_name: string;
  architecture: string;
  version: string;
  training_dataset?: string;
  checkpoint_location?: string;
  channels?: string[];
  threshold?: number;
  event_config?: Record<string, number>;
  feature_spec?: Record<string, unknown>;
  created_at?: string;
  is_active?: boolean;
  research_status?: "experimental" | "validated" | "unusable";
  research_status_rationale?: string | null;
  evaluation_metadata?: {
    seed?: number | null;
    split_seed?: number | null;
    partition?: string;
    note?: string;
    test?: Record<string, unknown>;
    calibration?: {
      method?: string;
      bins?: Record<string, CalibrationReport>;
    };
  };
};

export type ModelRegistry = {
  models: ModelRegistryEntry[];
  active_model_id: string | null;
  note?: string;
};

export type ChannelContribution = {
  channel: string;
  contribution: number;
  share: number;
};

export type CandidateEvent = {
  id: string;
  start_time: number;
  end_time: number;
  predicted_class: string;
  model_score: number;
  uncertainty: number | null;
  relevant_channels: ChannelContribution[] | null;
};

export type SignalQualitySummary = {
  windows_checked: number;
  flagged_windows: number;
  flat_window_count: number;
  high_amplitude_window_count: number;
  flat_by_channel: Record<string, number>;
  high_amplitude_by_channel: Record<string, number>;
  thresholds: { flat_std_uv: number; high_ptp_uv: number };
  warnings: string[];
};

export type ScoringSummary = {
  threshold: number;
  event_config: Record<string, number>;
  windows_scored: number;
  positive_windows: number;
  max_smoothed_probability: number;
  mean_smoothed_probability: number;
  event_count: number;
  duration_seconds: number;
  hours: number;
  events_per_hour: number | null;
  uncertainty_method?: string;
  attribution_method?: string;
  quality?: SignalQualitySummary;
};

export type AnalysisSummary = {
  id: string;
  recording_id: string;
  recording_filename: string | null;
  model_id: string | null;
  model_name: string | null;
  model_version: string | null;
  research_status: "experimental" | "validated" | "unusable";
  status: string;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  event_count: number;
  scoring: ScoringSummary | null;
  nemotron_summary: string | null;
  nemotron_model: string | null;
  nemotron_generated_at: string | null;
  disclaimer: string;
};

export type AnalysisDetail = AnalysisSummary & {
  events: CandidateEvent[];
};

export type NemotronSummary = {
  summary: string;
  model: string;
  generated_at: string;
};

export type AnalysisList = {
  analyses: AnalysisSummary[];
  total: number;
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

export type InferenceCompatibility = {
  recording_id: string;
  model_name: string;
  model_version: string;
  compatible: boolean;
  sampling_frequency: number | null;
  required_sampling_frequency: number;
  required_channels: string[];
  missing_channels: string[];
  ignored_channels: string[];
  blocking_reasons: string[];
  warnings: string[];
  transformations_applied: string[];
  note: string;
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

export type SignalChannelQuality = {
  name: string;
  std: number;
  peak_to_peak: number;
  flags: string[];
};

export type SignalQualityResponse = {
  thresholds: Record<string, number>;
  flagged_channels: string[];
  channels: SignalChannelQuality[];
  warnings: string[];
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
  quality?: SignalQualityResponse | null;
};

export type RecordingAnnotation = {
  id?: string | null;
  onset: number;
  duration: number;
  end: number;
  description: string;
  source?: string;
};

export type AnnotationsResponse = {
  recording_id: string;
  file_format: string;
  annotation_count: number;
  annotations: RecordingAnnotation[];
  note: string;
};

export type WindowComparison = {
  available: boolean;
  rule: string;
  threshold: number | null;
  window_overlap_fraction: number;
  total_windows: number;
  expert_positive_windows: number;
  predicted_positive_windows: number;
  true_positive: number;
  false_positive: number;
  false_negative: number;
  true_negative: number;
  sensitivity: number | null;
  precision: number | null;
  specificity: number | null;
  f1: number | null;
  accuracy: number | null;
  note: string | null;
};

export type AnnotationComparison = {
  analysis_id: string;
  recording_id: string;
  annotations_available: boolean;
  annotations: RecordingAnnotation[];
  events: CandidateEvent[];
  rule: string;
  match_mode: "any" | "one_to_one";
  min_overlap_seconds: number;
  min_annotation_coverage: number;
  min_event_coverage: number;
  matches: Array<{
    event_index: number;
    annotation_index: number;
    overlap_seconds: number;
    annotation_coverage: number;
    event_coverage: number;
    event_start: number;
    event_end: number;
    annotation_onset: number;
    annotation_end: number;
    description: string;
  }>;
  missed_annotations: RecordingAnnotation[];
  extra_events: CandidateEvent[];
  summary: {
    annotations: number;
    events: number;
    matched_annotations: number;
    missed_annotations: number;
    matched_events: number;
    extra_events: number;
  };
  window_comparison: WindowComparison;
  disclaimer: string;
};

export type ComparisonQuery = {
  minOverlapSeconds?: number;
  minAnnotationCoverage?: number;
  minEventCoverage?: number;
  matchMode?: "any" | "one_to_one";
  windowOverlapFraction?: number;
  includeResearcherAnnotations?: boolean;
};

export type ConfidenceInterval = [number, number] | null;

export type ResearchHeadline = {
  auroc: number | null;
  auprc: number | null;
  specificity: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  accuracy?: number | null;
  balanced_accuracy?: number | null;
  event_sensitivity?: number | null;
  event_precision?: number | null;
  event_f1?: number | null;
  false_alarms?: number;
  false_alarms_per_hour?: number | null;
  processing_seconds?: number;
};

export type ResearchWindowMetrics = {
  samples: number;
  positives: number;
  negatives: number;
  true_positive: number;
  false_positive: number;
  false_negative: number;
  true_negative: number;
  confusion_matrix: number[][];
  confusion_labels: string[];
  threshold: number;
  auroc: number | null;
  auprc: number | null;
  sensitivity: number | null;
  specificity: number | null;
  precision: number | null;
  f1: number | null;
  accuracy: number | null;
  balanced_accuracy: number | null;
  roc_curve: { fpr: number[]; tpr: number[]; thresholds: Array<number | null> };
  precision_recall_curve: {
    recall: number[];
    precision: number[];
    thresholds: Array<number | null>;
  };
};

export type EventMatch = {
  record: string;
  subject: string;
  seizure: [number, number];
  detected: boolean;
  event: [number, number] | null;
  delay_seconds: number | null;
};

export type ResearchEventMetrics = {
  hours: number;
  seizures: number;
  detected: number;
  sensitivity: number | null;
  precision: number | null;
  f1: number | null;
  predicted_events: number;
  false_alarms: number;
  false_alarms_per_hour: number | null;
  detection_delay_seconds: {
    median: number;
    mean: number;
    min: number;
    max: number;
  } | null;
  matches: EventMatch[];
};

export type ResearchCalibration = {
  method: string;
  bin_count: number;
  samples: number;
  positives: number;
  brier_score: number;
  ece: number;
  bins: number;
  reliability: Array<{
    bin_lower: number;
    bin_upper: number;
    count: number;
    mean_probability: number | null;
    observed_rate: number | null;
  }>;
};

export type ResearchConfidenceIntervals = {
  method: string;
  n_boot: number;
  seed: number;
  window_metrics: Record<string, ConfidenceInterval>;
  event_metrics: Record<string, ConfidenceInterval>;
};

export type PerSubjectRow = {
  subject: string;
  records: number;
  hours: number;
  seizures: number;
  detected: number;
  sensitivity: number | null;
  precision: number | null;
  f1: number | null;
  predicted_events: number;
  false_alarms: number;
  false_alarms_per_hour: number | null;
  detection_delay_seconds: { median: number; mean: number; min: number; max: number } | null;
  windows: number;
  seizure_windows: number;
  background_windows: number;
  window_true_positive: number;
  window_false_positive: number;
  window_false_negative: number;
  window_true_negative: number;
  window_precision: number | null;
  window_recall: number | null;
  window_specificity: number | null;
  window_f1: number | null;
  window_accuracy: number | null;
  window_auroc: number | null;
  window_auprc: number | null;
};

export type PerRecordingRow = {
  record: string;
  subject: string;
  hours: number;
  windows: number;
  seizure_windows: number;
  background_windows: number;
  seizures: number;
  detected: number;
  event_sensitivity: number | null;
  event_precision: number | null;
  event_f1: number | null;
  predicted_events: number;
  false_alarms: number;
  false_alarms_per_hour: number | null;
  detection_delay_seconds: { median: number; mean: number; min: number; max: number } | null;
  window_true_positive: number;
  window_false_positive: number;
  window_false_negative: number;
  window_true_negative: number;
  window_precision: number | null;
  window_recall: number | null;
  window_specificity: number | null;
  window_f1: number | null;
  window_accuracy: number | null;
  window_auroc: number | null;
  window_auprc: number | null;
};

export type ErrorWindow = {
  record: string;
  subject: string;
  onset: number;
  end: number;
  probability: number;
  label: string;
};

export type ResearchErrorAnalysis = {
  missed_seizures: EventMatch[];
  false_alarm_count: number;
  false_alarm_events: Array<{
    record: string;
    subject: string;
    start: number;
    stop: number;
    duration_seconds: number;
  }>;
  highest_probability_background_windows: ErrorWindow[];
  lowest_probability_seizure_windows: ErrorWindow[];
};

export type ResearchMetricsPayload = {
  schema_version?: number;
  generated_at?: string;
  dataset?: string;
  partition?: string;
  model?: { name: string; version: string; architecture: string };
  threshold?: number;
  event_config?: {
    smooth_windows: number;
    min_event_seconds: number;
    merge_gap_seconds: number;
  };
  split?: { seed?: number | null; cases?: Record<string, string[]> };
  processing_seconds?: number;
  headline?: ResearchHeadline;
  confidence_intervals?: ResearchConfidenceIntervals;
  window_metrics?: ResearchWindowMetrics;
  event_metrics?: ResearchEventMetrics;
  calibration?: ResearchCalibration;
  per_subject?: PerSubjectRow[];
  per_recording?: PerRecordingRow[];
  error_analysis?: ResearchErrorAnalysis;
};

export type EvaluationSummary = {
  id: string;
  model_name: string;
  model_version: string;
  architecture: string;
  dataset: string;
  partition: string;
  seed: number | null;
  split_seed: number | null;
  threshold: number;
  processing_seconds: number;
  created_at: string;
  headline: ResearchHeadline;
};

export type EvaluationDetail = EvaluationSummary & {
  confidence_intervals: ResearchConfidenceIntervals | null;
  metrics: ResearchMetricsPayload;
};

export type ModelComparisonRow = {
  evaluation_id: string;
  model_name: string;
  model_version: string;
  seed: number | null;
  threshold: number;
  processing_seconds: number;
  created_at: string;
  headline: ResearchHeadline;
};

export type ModelResearchSummary = {
  model_name: string;
  model_version: string;
  dataset: string;
  partition: string;
  evaluation_count: number;
  mean_event_sensitivity: number | null;
  mean_event_f1: number | null;
  mean_false_alarms_per_hour: number | null;
};

export type ResearchMetricsResponse = {
  total: number;
  latest_evaluation_id: string | null;
  evaluations: EvaluationSummary[];
  selected: EvaluationDetail | null;
  comparison: ModelComparisonRow[];
  model_summaries: ModelResearchSummary[];
  note: string | null;
  disclaimer: string;
};

export type ReportSummary = {
  id: string;
  analysis_id: string;
  recording_id: string;
  recording_filename: string | null;
  model_name: string | null;
  model_version: string | null;
  created_at: string;
  download_url: string;
  size_bytes: number | null;
  disclaimer: string;
};

export type ReportList = {
  reports: ReportSummary[];
  total: number;
  disclaimer: string;
};

export type CheckpointFile = {
  name: string;
  size_bytes: number;
};

export type CheckpointSummary = {
  path: string;
  checkpoint_location: string;
  architecture: string;
  description: string;
  dataset: string | null;
  labels: string[];
  channel_count: number | null;
  input_shape: number[] | null;
  threshold: number | null;
  seed: number | null;
  split_seed: number | null;
  best_epoch: number | null;
  epochs_run: number | null;
  generated_at: string | null;
  modified_at: string;
  size_bytes: number;
  files: CheckpointFile[];
  training_config: Record<string, unknown>;
  split: Record<string, unknown> | null;
  validation_metrics: Record<string, unknown> | null;
  test_metrics: Record<string, unknown> | null;
  registered_model_name: string | null;
  registered_version: string | null;
  is_active: boolean;
  inference_compatible: boolean;
};

export type ArchitectureSummary = {
  architecture: string;
  description: string;
  checkpoint_count: number;
  datasets: string[];
  registered_models: string[];
};

export type TrainingRoleStatus = {
  required_role: string;
  header: string;
  configured: boolean;
  authorized: boolean;
};

export type TrainingRecipe = {
  id: string;
  model: string;
  dataset: string;
  label: string;
  available: boolean;
};

export type TrainingJob = {
  id: string;
  recipe: string;
  run_name: string;
  output_folder: string;
  seeds: number[];
  epochs: number | null;
  status: string;
  seeds_done: number;
  current_seed: number | null;
  message: string | null;
  started_at: string;
  finished_at: string | null;
  error: string | null;
};

export type ModelComparisonMetric = {
  mean: number;
  std: number;
  min: number;
  max: number;
  n: number;
};

export type ModelComparisonGroup = {
  architecture: string;
  dataset: string | null;
  checkpoint_count: number;
  seeds: number[];
  checkpoints: string[];
  metrics: Record<string, ModelComparisonMetric>;
};

export type TrainingRequest = {
  recipe: string;
  run_name: string;
  seeds: number[];
  epochs?: number | null;
};

export type ModelLabResponse = {
  architectures: ArchitectureSummary[];
  registered_models: ModelRegistryEntry[];
  active_model_id: string | null;
  checkpoints: CheckpointSummary[];
  comparisons: ModelComparisonGroup[];
  evaluations: EvaluationSummary[];
  training: TrainingRoleStatus;
  training_recipes: TrainingRecipe[];
  training_jobs: TrainingJob[];
  note: string;
  disclaimer: string;
};

export type ModelUnregisterResponse = {
  model_name: string;
  unregistered: boolean;
  was_active: boolean;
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
      ...init,
      headers: { Accept: "application/json", ...(init?.headers ?? {}) },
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
  modelLab: (adminToken?: string) =>
    request<ModelLabResponse>("/models/lab", {
      headers: adminToken ? { "X-Admin-Token": adminToken } : {},
    }),
  startTraining: (payload: TrainingRequest, adminToken: string) =>
    request<TrainingJob>("/models/lab/training", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      },
      body: JSON.stringify(payload),
    }),
  registerModel: (
    payload: {
      model_name: string;
      version: string;
      model_dir: string;
      training_dataset?: string;
      activate?: boolean;
    },
  ) =>
    request<ModelRegistryEntry>("/models/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  activateModel: (modelName: string) =>
    request<ModelRegistryEntry>(
      `/models/${encodeURIComponent(modelName)}/activate`,
      { method: "POST" },
    ),
  setResearchStatus: (
    modelName: string,
    researchStatus: "experimental" | "validated" | "unusable",
    rationale: string,
    adminToken: string,
  ) =>
    request<ModelRegistryEntry>(
      `/models/${encodeURIComponent(modelName)}/research-status`,
      {
        method: "PATCH",
        headers: {
          "Content-Type": "application/json",
          "X-Admin-Token": adminToken,
        },
        body: JSON.stringify({
          research_status: researchStatus,
          rationale,
        }),
      },
    ),
  unregisterModel: (modelName: string) =>
    request<ModelUnregisterResponse>(
      `/models/${encodeURIComponent(modelName)}`,
      { method: "DELETE" },
    ),
  analyses: {
    list: (recordingId?: string) =>
      request<AnalysisList>(
        recordingId
          ? `/analyses?recording_id=${encodeURIComponent(recordingId)}`
          : "/analyses",
      ),
    get: (id: string) => request<AnalysisDetail>(`/analyses/${id}`),
    nemotronSummary: (id: string) =>
      request<NemotronSummary>(`/analyses/${id}/nemotron-summary`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ share_derived_results: true }),
      }),
    comparison: (id: string, query: ComparisonQuery = {}) => {
      const params = new URLSearchParams({
        min_overlap_seconds: String(query.minOverlapSeconds ?? 0),
        min_annotation_coverage: String(query.minAnnotationCoverage ?? 0),
        min_event_coverage: String(query.minEventCoverage ?? 0),
        match_mode: query.matchMode ?? "any",
        window_overlap_fraction: String(query.windowOverlapFraction ?? 0.5),
        include_researcher_annotations: String(
          query.includeResearcherAnnotations ?? false,
        ),
      });
      return request<AnnotationComparison>(
        `/analyses/${id}/comparison?${params.toString()}`,
      );
    },
    create: (
      recordingId: string,
      modelName?: string,
      acknowledgeExperimental = false,
    ) =>
      request<AnalysisDetail>("/analyses", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          recording_id: recordingId,
          ...(modelName ? { model_name: modelName } : {}),
          acknowledge_experimental: acknowledgeExperimental,
        }),
      }),
    createReport: (analysisId: string) =>
      request<ReportSummary>(`/analyses/${analysisId}/report`, {
        method: "POST",
      }),
  },
  researchMetrics: (evaluationId?: string) =>
    request<ResearchMetricsResponse>(
      evaluationId
        ? `/research/metrics?evaluation_id=${encodeURIComponent(evaluationId)}`
        : "/research/metrics",
    ),
  reports: {
    list: () => request<ReportList>("/reports"),
    downloadUrl: (report: ReportSummary) =>
      `${API_BASE_URL.replace(/\/api\/v1$/, "")}${report.download_url}`,
  },
  recordings: {
    list: () => request<RecordingList>("/eeg"),
    get: (id: string) => request<RecordingDetail>(`/eeg/${id}`),
    channels: (id: string) => request<ChannelsResponse>(`/eeg/${id}/channels`),
    compatibility: (id: string, modelName: string) =>
      request<InferenceCompatibility>(
        `/eeg/${id}/compatibility?model_name=${encodeURIComponent(modelName)}`,
      ),
    annotations: (id: string) =>
      request<AnnotationsResponse>(`/eeg/${id}/annotations`),
    addAnnotation: (
      id: string,
      annotation: { onset: number; duration: number; description: string },
    ) =>
      request<AnnotationsResponse>(`/eeg/${id}/annotations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(annotation),
      }),
    removeAnnotation: (recordingId: string, annotationId: string) =>
      request<AnnotationsResponse>(
        `/eeg/${recordingId}/annotations/${encodeURIComponent(annotationId)}`,
        { method: "DELETE" },
      ),
    importAnnotations: (id: string) =>
      request<AnnotationsResponse>(`/eeg/${id}/annotations/import`, {
        method: "POST",
      }),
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
