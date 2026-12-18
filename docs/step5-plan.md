# Step 5: seizure detection on CHB-MIT

Status: the CHB-MIT data layer, the band-power feature export, a first seizure
model with event-level evaluation, the model registry, the inference endpoint
and the background job queue are built and tested. Frontend AI Analysis and
Model Laboratory pages are planned (Step 7).

## Built

- `backend/app/datasets/chbmit.py`
  - Downloader with SHA-256 verification against the dataset `SHA256SUMS.txt`,
    retries on network errors, and a manifest for records, summaries and index
    files.
  - Summary parser for seizure start and end times, including files with
    several seizures (`Seizure 1 Start Time`, ...). It rejects inconsistent
    summaries.
  - `load_recording`: reads one EDF record at 256 Hz in microvolts, drops
    non-EEG channels (dummy `-`, including MNE-renamed `--0` and `.-0`,
    ECG/EKG, VNS) and attaches its seizure intervals.
  - `EpochConfig`, `labelled_windows`, `build_epochs`: 2 s windows, 1 s stride,
    30 s guard by default. A window whose midpoint is inside a seizure is
    `seizure`; within the guard it is skipped; elsewhere it is `background`.
  - `patient_split`: splits by patient. `chb01` and `chb21` are the same
    patient and stay together.
- `backend/app/ml/chbmit_export.py`: per-case band-power feature files
  (`features.npz`, `meta.json`, `split.json`) filtered with 0.5-45 Hz and a
  60 Hz notch.
- `backend/app/ml/seizure.py`: logistic regression on window band powers,
  patient-wise split, threshold chosen on validation, event-level metrics
  (sensitivity, false alarms per hour, detection delay), per-patient results
  and a 3-seed study.
- `backend/app/inference/registry.py`: file-backed registry
  (`models/registry.json`) plus sync with the `models` table. It validates a
  checkpoint folder before registering it and keeps one active model.
- `backend/app/inference/predictor.py`: EDF-only inference at 256 Hz. It picks
  the 17 model channels by name (case-insensitive), uses the same filter,
  artifact rule, 2 s + 8 s band-power features and per-recording robust
  normalisation as the export, scores windows with the saved checkpoint and
  temperature, and turns smoothed probabilities into candidate events with the
  saved validation-tuned event settings.
- `backend/app/jobs/queue.py` and `backend/app/jobs/worker.py`: one background
  worker thread started by the API lifespan. Jobs live in the `analyses`
  table with statuses `queued`, `running`, `completed`, `failed`. On restart,
  `running` jobs become `failed` and `queued` jobs are submitted again.
  Candidate events are saved in `candidate_events`; the stored signal file is
  never changed.
- API:
  - `GET /api/v1/models`, `GET /api/v1/models/{name}`;
  - `POST /api/v1/models/register`, `POST /api/v1/models/{name}/activate`;
  - `POST /api/v1/analyses` (active model by default, or a named model);
  - `GET /api/v1/analyses`, `GET /api/v1/analyses/{id}`.
- Tests:
  - `backend/tests/test_chbmit.py`: 24 tests. Three use the real downloaded
    record `chb02/chb02_16.edf` and its summary.
  - `backend/tests/test_chbmit_export.py`: 5 tests, 2 on the real record.
  - `backend/tests/test_seizure.py`: 8 tests: smoothing, guard gaps, event
    merging, event matching, missed seizures, channel alignment, and a
    synthetic 10-case training and seed study.
  - `backend/tests/test_inference.py`: 10 tests: registry validation and
    activation, input rejection, queued analysis with candidate events,
    silent-model choice, named-model choice, and failed-job handling.

## Dataset facts (full corpus, Dec 2026)

- Published dataset: 686 EDF records in `RECORDS`; `RECORDS-WITH-SEIZURES`
  lists 141 lines. All 24 summaries parsed with a script give 198 seizures,
  equal to the sum of `Number of Seizures in File`. Ten `chb24` records are not
  named in `chb24-summary.txt`; the loader refuses them.
- Downloaded here: 24 cases, 673 records (3 `chb12` records skipped: 27, 28, 29;
  referential montage, lacking the 17 model channels), 970.632 h, 185 seizures.
- Feature export for all 24 cases: 673 compatible records, 970.632 h,
  3,435,757 kept windows (10,269 seizure + 3,425,488 background), 46,860 rejected
  windows (2,283 flat channel, 44,577 amplitude), 3 skipped records (chb12_27,
  chb12_28, chb12_29; referential montage, lacking model channels).
- Patient split with seed 42 and fractions 0.6 / 0.2 / 0.2:
  - train: 18 patients (12 unique), 34 records, 60.943 h, 21 seizures,
    1,739,078 windows;
  - validation: 5 patients, 13 records, 150.291 h, 23 seizures,
    537,087 windows;
  - test: 4 patients (5 unique, chb01+chb21 same patient), 167 records,
    328.322 h, 22 seizures, 1,159,592 windows.

## Measured model results (full corpus, 3 seeds 42/43/44)

Logistic regression (class weighting none, 3 seeds):

| Seed | Detected | Sensitivity | False alarms / h | Window BA | Test epoch |
|------|----------|-------------|------------------|-----------|------------|
| 42 | 13/22 | 0.591 | 0.338 | 0.6996 | 21 |
| 43 | 15/22 | 0.682 | 0.359 | 0.7375 | 61 |
| 44 | 13/22 | 0.591 | 0.317 | 0.6970 | 25 |
| mean ± std | - | 0.621 ± 0.052 | 0.338 ± 0.021 | 0.711 ± 0.023 | - |

XGBoost (balanced weights, 3 seeds):

| Seed | Detected | Sensitivity | False alarms / h | Window BA | Test epoch |
|------|----------|-------------|------------------|-----------|------------|
| 42 | 14/22 | 0.636 | 1.850 | 0.666 | 67 |
| 43 | 13/20 | 0.650 | 2.289 | 0.689 | 64 |
| 44 | 14/20 | 0.700 | 1.537 | 0.698 | 58 |
| mean ± std | - | 0.663 ± 0.029 | 1.850 ± 0.349 | 0.684 ± 0.027 | - |

## Model registry, inference and job queue

- Registry file: `<model_dir>/registry.json`. One model is active at a time.
  `POST /api/v1/models/register` checks that the folder is inside the model
  directory, loads `model.pt`, and checks labels, channels, feature shape,
  scaler, threshold and event settings. `POST /api/v1/models/{name}/activate`
  sets the active model. The `models` table stays in sync for
  `analysis.model_id`. Re-registering the same name updates the entry.
- Registered metadata: model name, version, architecture
  (`logistic_regression_context_bandpower` for logistic,
  `xgboost_context_bandpower` for XGBoost, legacy
  `logistic_regression_bandpower` for old checkpoints), checkpoint path,
  training dataset, labels, 17 channel names, threshold, event settings,
  feature settings (2 s window, 8 s context, robust per-recording
  normalisation, artifact limits), temperature, saved test metrics and
  calibration report.
- Inference needs a stored EDF or EDF+ recording at 256 Hz with all 17 model
  channels. Channel names compare without case; extra channels are ignored. CSV
  is rejected because its signal unit is unknown. Use
  `GET /api/v1/eeg/{recording_id}/compatibility?model_name=<name>` to see
  blocking requirements, ignored channels and warnings before running. No
  resampling or channel mapping is applied. Incompatible recordings get HTTP
  422 when analysis is created.
- New checkpoints are `experimental` by default. Creating an analysis requires
  `acknowledge_experimental: true` until an administrator changes its research
  status. The Model Laboratory uses `NEUROGUARD_ADMIN_TOKEN` to record a status
  and rationale. Marking a model `validated` requires held-out test-patient,
  record, duration, sensitivity and false-alarms-per-hour evidence. This is a
  research review label only, not clinical validation; no universal clinical
  acceptance threshold is implied. `unusable` checkpoints cannot be activated.
  The API equivalent is
  `PATCH /api/v1/models/{model_name}/research-status` with the admin token in
  `X-Admin-Token` and JSON fields `research_status` and `rationale`.
- Imported EDF+/dataset annotations retain their source. Researcher-added
  annotations are stored separately and excluded from comparisons and PDF
  reports by default; comparison requests can explicitly include them with
  `include_researcher_annotations=true`. Re-importing source annotations does
  not erase researcher-added labels.
- Saved analyses include model status, recording checksum, channel provenance
  and the transformations applied (currently none). Research Analytics
  summarizes stored event metrics by model, dataset and partition; these are
  unweighted means across saved runs.
- The job queue is one background thread in the API process. The analysis row
  is the job record: `queued` -> `running` -> `completed` or `failed` (with
  `error_message`). Jobs left `running` at a restart become `failed`; jobs left
  `queued` run again. The stored recording file is opened read-only.
- Worker steps: read the EDF, pick the 17 channels, filter 0.5-45 Hz with a
  60 Hz notch, cut 2 s windows every 1 s, reject artifact windows with the
  saved rule (0.05 µV flat / 2000 µV peak-to-peak for new checkpoints), compute
  five band powers on the 2 s window and five on the 8 s context window,
  log1p, normalise per recording with a robust z-score, apply the saved
  scaler, score with the checkpoint and its saved temperature, smooth and
  merge with the saved validation-tuned event rule. There is no 30 s seizure
  guard at inference, so every clean window is scored. Old checkpoints without
  feature settings keep the original 2 s band powers, no artifact rejection,
  no per-recording normalisation and temperature 1.
- Each saved candidate event has `start_time`, `end_time`, `predicted_class`
  (`seizure`) and `model_score` (largest smoothed probability inside the
  event). Each analysis response carries the disclaimer: research finding
  only, not a medical diagnosis.
- Step 6 fields on each candidate event: `uncertainty` is the scaled binary
  entropy of the event peak probability (0 firm, 1 near 0.5).
  `relevant_channels` lists the top 5 positive channel contributions
  (`channel`, `contribution`, `share`) from the linear model weights times the
  scaled window features at the peak window. XGBoost checkpoints return an
  empty list with an explanatory summary note because attribution needs linear
  band-power weights. `scoring.quality` counts flat (std below 0.05 µV) and
  high-amplitude (above 500 µV peak-to-peak) windows per channel with plain
  warning strings. These quality checks warn; artifact rejection drops windows
  separately using the checkpoint's saved 2000 µV rule.
- Calibration: `python -m app.ml.calibration --features data/features/chbmit
  --model models/seizure-context-logistic/seed-42` fits temperature scaling on
  validation logits, scores the held-out validation and test windows and
  writes Brier score, ECE, reliability bins, temperature and uncalibrated bins
  into the checkpoint and metrics. The registry shows the report in
  `evaluation_metadata.calibration`. New training runs compute it too.
- Measured calibration on the local exported windows (validation 46,132
  windows, test 112,677 windows). Logistic seed 42: validation ECE 0.0371 ->
  0.0483; test ECE 0.0293 -> 0.0413, test Brier 0.0275. Logistic test ECE after
  temperature scaling: seed 42 0.0413, seed 43 0.0447, seed 44 0.0269 (before
  0.0293, 0.0307, 0.0212). XGBoost test ECE after temperature scaling: seed 42
  0.0710, seed 43 0.0742, seed 44 0.0769 (before 0.0968, 0.1011, 0.1088).
  Temperature scaling improves XGBoost ECE; logistic ECE rises slightly but
  stays below 0.05.
- The AI Analysis page queues jobs, refreshes pending jobs, and shows the
  summary, quality warnings, calibration, candidate-event table with
  uncertainty and top channels, expert annotation comparison, and an opt-in
  Nemotron Ultra explanation for completed results.

## Planned (not built)

- Download the remaining CHB-MIT records (the 80 `RECORDS-WITH-SEIZURES` records
  not yet downloaded) and repeat the measured study.
- A raw-window EEGNet model (XGBoost is built; EEGNet is not).
- Further false-alarm reduction; the model is still a research finding and
  not a medical device.