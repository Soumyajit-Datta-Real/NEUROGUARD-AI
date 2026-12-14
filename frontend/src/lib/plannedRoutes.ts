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
