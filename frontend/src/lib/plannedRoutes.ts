export type PlannedPage = {
  title: string;
  description: string;
  summary: string;
  missing: string[];
};

export type PlannedRoute = {
  path: string;
  page: PlannedPage;
};

export const plannedRoutes: PlannedRoute[] = [
  {
    path: "/workstation",
    page: {
      title: "EEG Workstation",
      description:
        "Multi-channel waveform viewer with time navigation, event overlays and attribution.",
      summary:
        "The workstation needs real EEG data from an uploaded recording. The upload and parsing pipeline comes first.",
      missing: [
        "EDF/EDF+ parsing with MNE and channel mapping",
        "Window and channel API for the viewer",
        "Plotly multi-channel time-series component",
        "Candidate event and annotation overlays",
        "Attribution heat strip under each channel",
      ],
    },
  },
  {
    path: "/upload",
    page: {
      title: "Upload Recordings",
      description:
        "Drag-and-drop EEG upload with validation, metadata preview and provenance.",
      summary:
        "File validation, storage and metadata extraction are the next step in the build.",
      missing: [
        "POST /api/v1/eeg/upload with size and extension checks",
        "SHA-256 checksum and private storage path",
        "MNE metadata extraction: sampling rate, channels, duration",
        "Recording table and processing status",
        "Malformed-file and unsupported-format errors",
      ],
    },
  },
  {
    path: "/analysis",
    page: {
      title: "AI Analysis",
      description:
        "Candidate event intervals, model scores, uncertainty and quality warnings.",
      summary:
        "AI analysis needs a trained checkpoint and a preprocessing pipeline. Until both exist, no analysis output is shown.",
      missing: [
        "Preprocessing and segmentation engine",
        "Trained seizure-event model with a versioned checkpoint",
        "Inference endpoint and background job runner",
        "Uncertainty method with calibration results",
        "Quality warnings from the signal-quality module",
      ],
    },
  },
  {
    path: "/analytics",
    page: {
      title: "Research Analytics",
      description:
        "Patient-independent evaluation: metrics, curves, per-subject results and error analysis.",
      summary:
        "Metrics appear here only after a real evaluation run on the test partition. No example values are displayed.",
      missing: [
        "Prepared CHB-MIT dataset with patient-wise split file",
        "Evaluation script that writes metrics to the database",
        "ROC, precision-recall and confusion matrix charts",
        "Confidence intervals and calibration analysis",
        "Event-level versus window-level comparison",
      ],
    },
  },
  {
    path: "/models",
    page: {
      title: "Model Laboratory",
      description:
        "Architectures, versions, training configuration, checkpoints and split information.",
      summary:
        "Training controls are not exposed to ordinary users. This build has no trained model yet.",
      missing: [
        "Training scripts for the feature baseline, EEGNet and CNN-LSTM",
        "Checkpoint and run metadata storage",
        "Split documentation per run",
        "Role check so training stays restricted",
        "Evaluation history per model version",
      ],
    },
  },
  {
    path: "/reports",
    page: {
      title: "Reports",
      description:
        "Downloadable PDF research reports with metadata, events, explanations and disclaimers.",
      summary:
        "Reports are generated from a completed analysis. No analysis exists yet, so there is nothing to export.",
      missing: [
        "ReportLab template with the mandatory disclaimer",
        "EEG and attribution figures rendered from real data",
        "Model version and configuration section",
        "Limitations section",
        "Report storage and retrieval endpoint",
      ],
    },
  },
];
