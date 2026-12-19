# NEUROGUARD AI

**Decoding Brain Signals. Explaining Neural Patterns.**

AI-powered neurological research and EEG analysis platform.

**Project release: 2.0.0**

An experimental research platform for EEG signal analysis, AI-assisted candidate
event detection and explainable model output. The planned core is **QEEI**
(Quality-Aware Explainable EEG Intelligence): event detection, signal-quality
assessment, uncertainty and attribution in one view.

> **Research and education only.** NEUROGUARD AI is not a medical device and does
> not give diagnoses. Its outputs are AI-generated research findings. They must
> not be used on their own for clinical decisions. EEG interpretation needs
> qualified medical expertise.

## Build status

This repository is being built in the order set by the project specification.
Nothing below is claimed until it runs on real data.

| Step | Area | Status |
| --- | --- | --- |
| 1 | Project skeleton, FastAPI app, database layer, React design system | **done** |
| 2 | EEG upload, checksum storage and EDF/EDF+ parsing with MNE | **done** |
| 3 | Signal processing, window segmentation and the workstation viewer | **done** |
| 4 | Dataset preparation, subject-wise splits, model training | **done** |
| 5 | Inference endpoint and background jobs | **done** (CHB-MIT data layer, feature export, seizure model, model registry, inference endpoint and job queue) |
| 6 | Explainability, uncertainty and quality modules | **done** (linear channel attribution, entropy uncertainty with calibration reports, window quality warnings) |
| 7 | EEG workstation and AI analysis pages | **done** (Workstation, AI Analysis, Research Analytics, Model Laboratory and Reports pages built) |
| 8 | PDF research reports | **done** (ReportLab PDF from a completed analysis, stored and downloadable) |
| 9 | Full test suite (upload tests exist now) | planned |
| 10 | Deployment configuration | **done** (Render Blueprint in `render.yaml`) |
| 11 | Full-corpus seizure model study (673 records, 24 cases, XGBoost retrain) | done |

The interface shows a "module not built yet" notice for every page that has no
working backend behind it. There are no sample recordings, example metrics or
placeholder predictions anywhere in the app.

The Step 4 plan is in [`docs/step4-plan.md`](docs/step4-plan.md). It covers the
EEGMMIDB download, the label mapping, the subject-wise split, the model choices
and the scikit-learn decision. The seizure data layer and what remains planned
are in [`docs/step5-plan.md`](docs/step5-plan.md).

## What runs today

- FastAPI service with typed routes, OpenAPI docs at `/api/docs` and a global
  error handler.
- `GET /api/v1/health` - import and database checks that report the real result
  of each check.
- `GET /api/v1/system/info` - runtime, storage paths and feature flags.
- `GET /api/v1/system/runtime` - Python and platform details.
- `GET /api/v1/models` - registered models and the active model.
- `POST /api/v1/models/register` - validate and register a trained checkpoint.
- `POST /api/v1/models/{name}/activate` - set the active model.
- `DELETE /api/v1/models/{name}` - remove a model from the registry. Files stay
  on disk.
- `GET /api/v1/models/lab` - Model Laboratory catalog: architectures, registered
  models, checkpoints with training configuration, split, validation and test
  metrics, per-group checkpoint comparison from stored test metrics, stored
  evaluation history, training role status and persisted training jobs with
  seed progress. Send `X-Admin-Token` to show the authorized role.
- `POST /api/v1/models/lab/training` - start a real training run on exported
  features. Returns 403 until the admin token matches
  `NEUROGUARD_ADMIN_TOKEN`. Job state is stored in the `training_jobs` table,
  so the list survives a restart; a job left running is marked failed on
  startup.
- `POST /api/v1/analyses` - queue inference for a stored EDF recording.
- `GET /api/v1/analyses` and `GET /api/v1/analyses/{id}` - job status, scoring
  summary, quality warnings and candidate events with uncertainty and channel
  attribution.
- `POST /api/v1/analyses/{id}/nemotron-summary` - optionally create a
  Nemotron Ultra explanation for a completed run after explicit consent. The
  provider receives only derived scores, event timing, quality flags and
  channel labels; it never receives the EEG file, filename or subject ID.
- `GET /api/v1/analyses/{id}/comparison` - event-level comparison of candidate
  events against the recording's stored expert annotations, with configurable
  minimum overlap, annotation coverage, event coverage and match mode, plus a
  window-level comparison of stored model window scores against the same
  annotations. `matches` holds the matched event/annotation pairs; missed
  annotations and extra AI flags are returned in separate lists.
- `POST /api/v1/analyses/{id}/report` - generate a PDF research report for a
  completed analysis.
- `GET /api/v1/research/metrics` - stored evaluation metrics, curves,
  confidence intervals, calibration, per-subject, per-recording, error analysis
  and model comparison. Optional `evaluation_id` selects one run.
- `GET /api/v1/reports` and `GET /api/v1/reports/{id}/download` - list generated
  reports and download their PDF files.
- `POST /api/v1/eeg/upload` - validates and stores an EDF, EDF+ or CSV file.
- `GET /api/v1/eeg` - list stored recordings.
- `GET /api/v1/eeg/{id}` - recording metadata.
- `GET /api/v1/eeg/{id}/channels` - channel names, types, units and rates.
- `GET /api/v1/eeg/{id}/signal` - filtered, normalised view for the workstation,
  with per-channel quality flags for the viewed window.
- `GET /api/v1/eeg/{id}/annotations` - expert annotations stored in the
  database for the recording. EDF+ annotations are read into the database on
  upload.
- `POST /api/v1/eeg/{id}/annotations/import` - read annotations and replace the
  stored rows for this recording. Default `source=auto` prefers the EDF+
  annotation channel and falls back to the local CHB-MIT summary file when the
  recording filename is a CHB-MIT record name and the EDF carries no annotation.
  `source=edf` and `source=chbmit_summary` force one source.
- `POST /api/v1/eeg/{id}/segment` - windows with band-power features. It also
  saves the last processing settings on the recording.
- `DELETE /api/v1/eeg/{id}` - remove the file and its record.
- SQLAlchemy schema for users, recordings, expert annotations, analyses,
  window scores, candidate events, models, reports, research evaluations and
  audit logs. SQLite by default, PostgreSQL through one variable.
- React + TypeScript + Tailwind frontend with the nine navigation sections, a
  dark clinical theme and a persistent research disclaimer.
- Upload Recordings page: drag and drop, real upload progress, metadata preview,
  channel table, stored-recording list and delete.
- EEG Workstation page: recording selector, channel list, band-pass and notch
  controls, normalisation, time navigation, a Plotly trace and a segmentation
  table. The viewer also has time zoom buttons, vertical scale buttons, a
  reset control, cyan shading for AI candidate events, dotted amber markers for
  expert annotations, per-channel flat / high-amplitude flags for the viewed
  window, and panels for event uncertainty, channel attribution and the
  AI-vs-annotation comparison. The comparison panel has rule controls, shows
  matched events, missed annotations and extra AI flags, and shows window-level
  counts and metrics beside the event-level result.
- Research Analytics page: evaluation selector, headline metrics with 95%
  confidence intervals, confusion matrix, ROC and precision-recall curves,
  calibration view, per-subject and per-recording tables, error analysis and
  model comparison. When no evaluation is stored it shows the command to run
  and no example values.
- Model Laboratory page: architecture summary, expandable checkpoints with
  training configuration, patient-wise split and validation/test metrics,
  checkpoint comparison cards with mean, sample standard deviation and range
  per architecture and dataset, evaluation history, checkpoint
  register/activate/unregister, and training controls that appear only after
  the backend verifies the admin role. Training jobs show live seed progress
  and refresh every 3 s while a job runs.
- AI Analysis page: opt-in Nemotron Ultra explanations for completed inference
  jobs. The language model explains structured results and does not inspect raw
  signals or perform the EEG classifier's job.
- Reports page: select a completed analysis, generate a PDF research report,
  then list and download stored reports.

Everything else is listed as planned, in the app and in this table.

## EEG ingestion rules

- Accepted files: `.edf` and `.csv`. The extension is checked before the file is
  written.
- The size limit is `NEUROGUARD_MAX_UPLOAD_MB` (512 MB by default). A file over
  the limit is removed at once and nothing is kept.
- The client filename is never used as a path. Files go to
  `backend/data/uploads/<recording-id>/`. The name is cleaned for display only.
- Every byte is hashed with SHA-256 while it is written. The checksum is stored
  and returned.
- Metadata comes from the file itself: MNE reads the EDF/EDF+ header without
  loading the signal. It reports sampling rate, channel count, channel names,
  channel types, units, per-channel rates, duration and start date.
- CSV has no header metadata, so the request must send `sampling_rate` in hertz.
  The first column is read as time when it is named `time`, `timestamp`,
  `seconds` or `sec`.
- Channel warnings are recorded, not hidden: duplicate names, no EEG channel,
  unknown channel types and mixed channel rates.
- A rejected upload leaves no file and no database row.
- The stored file is never changed. Later steps open it read-only.

### Limits of this step

- There is no user sign-in, so every upload is reachable by anyone who can call
  the local API. Treat the folder as local research data.
- Header parsing does not judge signal quality. Quality flags and annotation
  comparison exist as separate steps.

## Expert annotation comparison rules

- EDF+ annotations are read with MNE on upload and stored in the
  `expert_annotations` table. CSV files have no annotation channel. The import
  endpoint reads the EDF+ annotation channel again; when that channel is empty
  and the recording is a CHB-MIT record name, it falls back to
  `data/chbmit/<case>/<case>-summary.txt` via `chbmit.summary_annotations` and
  labels rows with source `chbmit-summary`. CHB-MIT EDF files downloaded here
  carry no annotation channel, so the summary file is the real label source.
  The import endpoint replaces the stored rows for one recording. The stored
  signal file stays read-only.
- Event-level rule: an AI candidate event matches an expert annotation when
  their time intervals overlap by more than `min_overlap_seconds` (0 s by
  default, so any positive overlap counts), the overlap covers at least
  `min_annotation_coverage` of the annotation and at least
  `min_event_coverage` of the event. Both coverages are fractions from 0 to 1
  (0% to 100%). A shared edge with zero overlap does not match.
- Match mode `any`: one interval can match several intervals on the other
  side. Match mode `one_to_one`: each event and each annotation can be used by
  one match only. Pairs are taken in order of largest overlap first, then
  earliest start time.
- The response lists `matches` (each pair with overlap and coverage),
  `missed_annotations` (expert events with no AI match) and `extra_events`
  (AI flags with no expert annotation), plus summary counts. Matched event
  indices are not returned as a second copy; the UI reads them from `matches`.
  The active rule text is returned in `rule`.
- Window-level rule: a window is expert-positive when its overlap with one or
  more annotations covers at least `window_overlap_fraction` of the window
  (0.5 by default, so at least half the window) with positive overlap. A
  window is AI-positive when its smoothed seizure probability reaches the
  analysis threshold. Counts and sensitivity, precision, specificity, F1 and
  accuracy are returned in `window_comparison`. If no annotations exist or an
  older analysis has no stored window scores, the result says it is not
  available instead of inventing values.
- Every comparison response carries the disclaimer "Research finding only.
  Not a medical diagnosis."

## Signal processing rules

- The stored file is opened read-only. Filters, normalisation and segmentation
  work on a copy in memory. No step writes to a stored recording.
- Filters: a Butterworth band-pass of order 4 (low cut 0.5 Hz, high cut 40 Hz by
  default) and an optional notch at 50 or 60 Hz. Both use forward-backward
  filtering, so the phase stays zero.
- A cut-off above the Nyquist frequency is rejected with a message. The Nyquist
  frequency is half the sampling rate.
- Normalisation per channel: none, z-score or robust (median and interquartile
  range). Normalisation is for display and features only. The stored values are
  never changed.
- EDF/EDF+ amplitudes are reported in microvolts. CSV values are reported in
  the recording's own units, because CSV has no unit metadata.
- Segmentation cuts the filtered signal into fixed windows with a stated
  overlap. Each window gets an RMS value and a Welch band power for delta
  (1-4 Hz), theta (4-8 Hz), alpha (8-13 Hz), beta (13-30 Hz) and gamma
  (30-45 Hz). A band at or above the Nyquist frequency is skipped and reported.
- Band power is the mean of the selected channels. It is a feature for later
  model work, not a finding.
- The viewer downsamples to at most 2000 points per channel for display only.
  Segmentation uses every sample.
- The last processing settings and the window count are saved in the recording
  metadata. The file checksum is unchanged.

## EEGMMIDB download and annotations

The Step 4 dataset is EEGMMIDB. The downloader checks every file against the
published `SHA256SUMS.txt` and writes `manifest.json` in the dataset folder.

```bash
cd backend
# A subset for development
./.venv/Scripts/python.exe -m app.datasets.eegmmidb --subjects 1 --runs 4,6
# All 109 subjects, about 3.4 GB
./.venv/Scripts/python.exe -m app.datasets.eegmmidb --all
# Re-check the local files against the manifest
./.venv/Scripts/python.exe -m app.datasets.eegmmidb --verify-only
```

- The folder defaults to `backend/data/eegmmidb` and is git-ignored. No
  recording is committed.
- A file that already matches its checksum is not downloaded again.
- A checksum mismatch deletes the partial file and stops with an error.
- The manifest records path, subject, run, task, size, SHA-256 and the
  verification result.
- Annotation codes come from the EDF+ annotation channel, read with MNE.
  `T1` and `T2` mean different actions in different runs:

| Runs | `T1` | `T2` |
| --- | --- | --- |
| 3, 4, 7, 8, 11, 12 | left fist | right fist |
| 5, 6, 9, 10, 13, 14 | both fists | both feet |

Odd runs are real movement and even runs are imagined movement. Runs 1 and 2 are
baseline recordings and have no task labels.

## Mental-arithmetic EEG (second dataset)

The Kaggle dataset `amananandrai/complete-eeg-dataset` is a CSV copy of
PhysioNet's "EEG During Mental Arithmetic Tasks" (eegmat). It adds a different
task to the project: rest against mental arithmetic.

```bash
cd backend
./.venv/Scripts/python.exe -m app.datasets.eegmat              # download with kagglehub
./.venv/Scripts/python.exe -m app.datasets.eegmat --inspect 0  # one subject
./.venv/Scripts/python.exe -m app.datasets.eegmat --verify-only
```

What the copy holds:

- 36 CSV files, `s00.csv` to `s35.csv`, one per subject, 160 MB in total.
- 19 columns in a fixed order (`Fp1` to `Pz`), no header row, 500 Hz, about 62 s.
- The manifest `data/eegmat/manifest.json` records the SHA-256, size and row
  count of every file. A changed file fails the checksum before it is loaded.

Limits you must know:

- The Kaggle copy has **no label column**. It cannot train a supervised model by
  itself. It can support pretraining, feature statistics or quality work.
- The Kaggle page states **no license**. The original PhysioNet eegmat dataset is
  under the ODC Attribution License 1.0 and has labelled recordings: `_1` is
  rest, `_2` is the mental-arithmetic task. Use those files when labels are
  needed.

## Labelled eegmat files and feature export

The labelled PhysioNet eegmat recordings are downloaded as well: 72 EDF files,
183 MB, one rest file (`_1`) and one task file (`_2`) per subject.

```bash
cd backend
./.venv/Scripts/python.exe -m app.datasets.eegmat_labelled
./.venv/Scripts/python.exe -m app.datasets.eegmat_labelled --verify-only
```

Epoch and feature export:

```bash
./.venv/Scripts/python.exe -m app.ml.export eegmmidb --subjects 1 --runs 4,6
./.venv/Scripts/python.exe -m app.ml.export eegmat
```

Rules:

- The recording is filtered before epoching: band-pass 1-40 Hz for EEGMMIDB and
  0.5-45 Hz for eegmat, with a 60 Hz or 50 Hz notch.
- EEGMMIDB epochs start 0.5 s after each `T1`/`T2` cue and last 3 s.
- eegmat windows are 3 s with 50% overlap, because those files have no cues.
- An epoch is rejected when a channel is flat (below 0.05 µV) or when the
  peak-to-peak amplitude is too high: 500 µV for EEGMMIDB, 150 µV for eegmat.
  Every rejection is counted with its reason in `meta.json`.
- Features are Welch band powers per channel for delta, theta, alpha, beta and
  gamma. EEGMMIDB gives 64 x 5 values per epoch, eegmat 19 x 5.
- Output is `features.npz` (X, y, subjects, groups, onsets, channels, bands) and
  `meta.json`. EEGMMIDB also writes `split.json` with a subject-wise 87/11/11
  split.
- Features are built only from files that match their manifest checksums.

Measured here:

- EEGMMIDB subject S001, runs 4 and 6, gives 25 epochs after 5 rejections, with
  all four labels present (64 channels).
- eegmat gives 5,536 epochs: 4,144 rest and 1,392 task (19 channels). The rest
  class is about three times larger, so training must report balanced accuracy
  or use class weights.

The EDF files store 21 signals. Only the 19 documented EEG channels are loaded;
the `A2-A1` reference and the ECG signal are dropped, because an ECG channel is
not EEG.

## CHB-MIT seizure data layer

CHB-MIT (PhysioNet 1.0.0, ODC-By 1.0) is the seizure dataset. The data layer,
the band-power feature export and a first seizure model with event-level
evaluation are built. See [`docs/step5-plan.md`](docs/step5-plan.md). The model
registry, inference endpoint and job queue are built too (see the section
below).

```bash
cd backend
./.venv/Scripts/python.exe -m app.datasets.chbmit --target data/chbmit --records chb02/chb02_16.edf
./.venv/Scripts/python.exe -m app.datasets.chbmit --target data/chbmit --verify-only
```

Downloader rules:

- Every file is checked against the dataset `SHA256SUMS.txt`. The manifest
  records the record files, the case summaries and the two index files.
- `--records` takes relative paths such as `chb01/chb01_03.edf`. `--cases`
  takes a case list and downloads all its records; one case is about 1.5 GB.
  PhysioNet gives 42.6 GB for the whole dataset.
- A network error is retried 3 times. A checksum mismatch is never retried.
- The summary of each touched case is always downloaded, because the summary
  holds the seizure labels.

Labels:

- Seizure start and end times come from `chbNN/chbNN-summary.txt`, in seconds
  from the start of that file. A file with one seizure uses
  `Seizure Start Time`; a file with several uses `Seizure 1 Start Time`,
  `Seizure 2 Start Time`, and so on.
- A count mismatch, a missing end, an end before the start, or an EDF missing
  from its summary raises an error. The loader does not guess labels.
- Measured from the 24 published summaries with a script: 198 seizures in total,
  equal to the sum of `Number of Seizures in File`. Ten `chb24` records are in
  `RECORDS` but not in `chb24-summary.txt`; the loader refuses them.

Loader and epoching:

- `load_recording` returns microvolts as float32 at 256 Hz and drops non-EEG
  channels: dummy `-`, ECG/EKG and VNS signals. MNE renames duplicate dummy
  names to `--0` or `.-0`; those are dropped too.
- Default windows: 2 s long, 1 s stride, 30 s guard. A window is `seizure` when
  its midpoint is inside a seizure interval. A window whose midpoint is within
  30 s of a seizure is skipped. The other windows are `background`.

Measured on the downloaded real record `chb02/chb02_16.edf` (11,299,328 bytes,
checksum verified, manifest verify 4 of 4 files ok):

- 23 EEG channels, 256 Hz, 959.0 s, 245,504 samples, range -1741.2 to 1677.6 µV.
- One seizure: 130-212 s. With the default window settings this gives 897
  windows: 82 `seizure` and 815 `background`. 61 windows are skipped by the
  guard.

Patient-wise split:

- `patient_split(cases, seed=42)` splits by patient. PhysioNet states that case
  `chb21` is the same patient as `chb01`, recorded 1.5 years later. The two
  cases always stay in the same partition.
- All 24 cases form 23 patients: 18 train, 2 validation, 3 test patients.

Seizure feature export:

```bash
./.venv/Scripts/python.exe -m app.ml.chbmit_export --records chb02/chb02_16.edf
```

- Output goes to `data/features/chbmit/<case>/`: `features.npz` (X = windows x
  channels x 10 features: five bands on the 2 s window and five on an 8 s
  context window, y, subjects, groups, onsets, channels, bands, and per-record
  `norm_groups`, `norm_median`, `norm_scale`), `meta.json` and `split.json`.
- Every window is filtered with a 0.5-45 Hz band-pass and a 60 Hz notch. The
  five bands are delta, theta, alpha, beta and gamma.
- Every candidate window is checked for artifacts on the filtered 2 s window:
  any channel standard deviation below 0.05 µV (`flat_channel`) or any channel
  peak-to-peak value above 2000 µV (`amplitude`). Guard windows are also
  checked so per-recording normalisation matches inference; only labelled
  (non-guard) clean windows are stored.
- `norm_median` and `norm_scale` hold the robust statistics (median, IQR /
  1.349 with standard-deviation and 1.0 fallbacks) of log1p band powers over
  every clean candidate window of each record. Training applies per-recording
  robust z-scoring with these stored statistics and clips to ±10. Raw band
  powers are stored unscaled in X.
- Only records in the verified manifest are used. The channel list and the
  sampling rate must match inside a case.
- Measured on `chb02/chb02_16.edf`: 958 candidate windows, 168 rejected (all
  `amplitude`), 790 clean windows, and 731 labelled windows (`73 seizure`,
  `658 background`) after the 30 s guard. X shape 731 x 23 x 10, float32.

All 20 downloaded cases are exported: 59 records, 98.796 h, 76 labelled
seizures, 344,853 kept windows (4,974 `seizure`, 339,879 `background`). 6,215
candidate windows were rejected (12 `flat_channel`, 6,203 `amplitude`). After
the dummy-channel fix the case channel counts are 23 for 18 cases, 18 for
`chb13` and 32 for `chb15` (it has extra `-Ref` channels). CHB-MIT montages
differ by case. Only 17 channels are shared by all 20 cases; the model loader
keeps the shared channels only.

### Seizure model, feature upgrade and validation tuning

`app/ml/seizure.py` trains logistic regression (default) or XGBoost on the
window features and tunes the threshold and event rule on validation. Measured
runs:

```bash
./.venv/Scripts/python.exe -m app.ml.seizure --features data/features/chbmit --output models/seizure-context-logistic --seeds 42,43,44 --epochs 200 --model logistic --class-weighting none
./.venv/Scripts/python.exe -m app.ml.seizure --features data/features/chbmit --output models/seizure-context-xgboost --seeds 42,43,44 --epochs 200 --model xgboost --class-weighting balanced
```

Rules:

- The patient split is fixed at seed 42 with fractions 0.6 / 0.2 / 0.2 for all
  model seeds. Train: 12 patients (`chb05`, `chb06`, `chb07`, `chb10`,
  `chb11`, `chb13`, `chb14`, `chb15`, `chb16`, `chb18`, `chb19`, `chb20`; 27
  records, 53.639 h, 39 seizures, 186,044 windows). Validation: 4 patients
  `chb02`, `chb03`, `chb12`, `chb17` (14 records, 13.273 h, 17 seizures, 46,132
  windows). Test: 4 patients `chb01`, `chb04`, `chb08`, `chb09` (18 records,
  31.884 h, 20 seizures, 112,677 windows).
- Features per window: 17 shared channels, each with five Welch band powers on
  the 2 s window and five on the 8 s context window centred on the same
  midpoint (170 values). Powers are log1p-compressed and normalised per
  recording with the stored robust median and scale, then clipped to ±10. The
  training scaler uses training windows only.
- Artifact rejection runs on the filtered 2 s window: any channel std below
  0.05 µV (`flat_channel`) or peak-to-peak above 2000 µV (`amplitude`).
  Rejected windows are dropped and counted.
- Logistic regression uses no class weights (`background` 1.0, `seizure` 1.0).
  XGBoost uses balanced training weights (`background` 0.506, `seizure`
  41.270). The no-weight logistic recipe was selected by higher validation
  event F1 and lower validation ECE than the balanced-weight probe.
- Validation picks the best epoch by window balanced accuracy for logistic
  regression (early stopping 30 epochs) and the best boosting round by
  validation AUCPR for XGBoost (early stopping 30 rounds). One temperature
  factor is fitted on validation logits by negative log-likelihood. The event
  threshold (0.05-0.95, step 0.025) and event rule (12 rules: smoothing 1/3/5
  windows, merge gap 1/3 s, minimum duration 4/8 s) are picked together on
  validation by event F1; ties go to fewer false alarms, then the threshold
  closest to 0.5, then the lower threshold, then the earlier rule. Test is
  scored once with the selected checkpoint, temperature, threshold and rule.
- Event rule: centred moving average of window probabilities; a window is
  positive when its smoothed probability reaches the threshold; positive
  windows merge when the gap is at most the merge gap; events shorter than the
  minimum duration are dropped. A seizure is detected when a predicted event
  overlaps it. A false alarm is a predicted event that overlaps no seizure;
  the rate uses all recording hours of the partition. Delay is predicted event
  start minus seizure start; negative means early.

Measured test results (4 held-out patients, 20 seizures, 31.884 h):

| Model | Seed | Detected | Sensitivity | False alarms | False alarms / hour | Window balanced accuracy | Median delay (s) | Best epoch / round |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression (no class weights) | 42 | 14/20 | 0.700 | 40 | 1.25 | 0.650 | 13.0 | 4 |
| Logistic regression (no class weights) | 43 | 14/20 | 0.700 | 36 | 1.13 | 0.643 | 11.0 | 48 |
| Logistic regression (no class weights) | 44 | 14/20 | 0.700 | 32 | 1.00 | 0.648 | 12.0 | 10 |
| Logistic mean ± std | - | - | 0.700 ± 0.000 | - | 1.13 ± 0.13 | 0.647 ± 0.004 | 12.0 ± 1.0 | - |
| XGBoost (balanced weights) | 42 | 14/20 | 0.700 | 59 | 1.85 | 0.697 | 11.5 | 67 |
| XGBoost (balanced weights) | 43 | 13/20 | 0.650 | 73 | 2.29 | 0.689 | 8.0 | 64 |
| XGBoost (balanced weights) | 44 | 14/20 | 0.700 | 65 | 2.04 | 0.701 | 5.5 | 58 |
| XGBoost mean ± std | - | - | 0.683 ± 0.029 | - | 2.06 ± 0.22 | 0.696 ± 0.006 | 8.3 ± 3.0 | - |

Validation tuning and calibration (temperature T fitted on validation; ECE
before -> after T):

| Model | Seed | Threshold | Rule (smooth, min s, gap s) | T | Validation detected | Validation FA / h | Validation window BA | Validation ECE | Test ECE | Test Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 42 | 0.950 | 5, 8, 3 | 1.328 | 11/17 | 0.90 | 0.729 | 0.0371 -> 0.0483 | 0.0293 -> 0.0413 | 0.0275 -> 0.0275 |
| Logistic | 43 | 0.925 | 5, 8, 3 | 1.401 | 11/17 | 0.90 | 0.718 | 0.0367 -> 0.0495 | 0.0307 -> 0.0447 | 0.0307 -> 0.0305 |
| Logistic | 44 | 0.925 | 5, 8, 3 | 1.176 | 11/17 | 0.68 | 0.737 | 0.0306 -> 0.0360 | 0.0212 -> 0.0269 | 0.0210 -> 0.0209 |
| XGBoost | 42 | 0.950 | 5, 8, 3 | 0.797 | 13/17 | 1.81 | 0.824 | 0.1048 -> 0.0818 | 0.0968 -> 0.0710 | 0.0400 -> 0.0385 |
| XGBoost | 43 | 0.950 | 3, 8, 3 | 0.795 | 13/17 | 2.18 | 0.823 | 0.1090 -> 0.0848 | 0.1011 -> 0.0742 | 0.0411 -> 0.0392 |
| XGBoost | 44 | 0.950 | 5, 8, 3 | 0.776 | 13/17 | 1.96 | 0.825 | 0.1170 -> 0.0881 | 0.1088 -> 0.0769 | 0.0421 -> 0.0396 |

- Validation event F1 is 0.550, 0.550 and 0.595 for the logistic seeds and
  0.481, 0.441 and 0.464 for the XGBoost seeds. Every selected rule uses the
  8 s minimum duration and 3 s merge gap; smoothing is 5 windows except
  XGBoost seed 43 (3 windows).
- Temperature scaling improves test ECE for XGBoost (0.097-0.109 to
  0.071-0.077). For the unweighted logistic model the fitted factor slightly
  raises test ECE (0.021-0.031 to 0.027-0.045), though all values are far below
  the earlier baseline.
- Per-patient test false alarms per hour (logistic, seeds 42/43/44): `chb01`
  0.15/0.15/0.15, `chb04` 1.31/1.31/0.38, `chb08` 0.00/0.00/0.00, `chb09`
  2.61/2.19/2.82. For XGBoost: `chb01` 0.15/0.00/0.30, `chb04`
  3.00/3.85/3.57, `chb08` 2.00/2.40/2.00, `chb09` 1.67/2.09/1.57.
- Test window accuracy is 0.980-0.983; the positive-window rate is 1,853 /
  112,677 = 0.0164.
- Compared with the earlier baseline (22 records, 14 cases, legacy 2 s
  features without artifact rejection or normalisation: sensitivity 1.000,
  78.42 ± 1.75 false alarms/h, window balanced accuracy 0.659 ± 0.019, test ECE
  0.279-0.330), false alarms fall by about 70-80 times and ECE falls by about
  6-10 times on the larger corpus. The model still misses 6-7 of 20 test
  seizures and gives roughly 1-2 false alarms per hour; it is a research
  finding, not usable for clinical or unsupervised event detection.

Limits:

- 673 of the 686 CHB-MIT records are downloaded (24 cases; 3 `chb12` records
  skipped: referential montage, lacking the 17 model channels). The `RECORDS-WITH-SEZURES`
  list has 139 unique seizure records; 80 of those are still not downloaded, and
  13 records are not downloaded at all (the 3 skipped chb12 records plus 10 others). 23
  unique patients (chb01+chb21 share one patient).
- The test set has 4 patients (5 unique, chb01+chb21 same patient), 20 seizures
  and 31.884 h (`chb01` 6.646 h, `chb04` 10.655 h, `chb08` 5.000 h, `chb09`
  9.583 h). Sensitivity over 20 events and threshold tuning over 17 validation events
  have wide uncertainty.
- The split is fixed across seeds. Seed spread shows training randomness only,
  not split uncertainty.
- The model keeps 17 shared channels only. Case-specific montages and other
  channels are ignored.
- XGBoost has no linear channel attribution; inference returns an empty
  attribution list with an explanatory note for those checkpoints.
- Scoring uploaded recordings and inference are built; see the next section.

## Model registry, inference and job queue

Built in `app/inference/registry.py`, `app/inference/predictor.py`,
`app/jobs/queue.py`, `app/jobs/worker.py`, `app/api/v1/models.py` and
`app/api/v1/analyses.py`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/models/register \
  -H "Content-Type: application/json" \
  -d "{\"model_name\": \"seizure-context-logistic-seed42\", \"version\": \"0.2.0\", \"model_dir\": \"seizure-context-logistic/seed-42\", \"activate\": true}"
curl -X POST http://127.0.0.1:8000/api/v1/analyses \
  -H "Content-Type: application/json" \
  -d "{\"recording_id\": \"<id>\", \"acknowledge_experimental\": true}"
```

Rules:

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

Measured smoke check on the real record `chb02/chb02_16.edf` with
`models/seizure-context-logistic/seed-42` (pipeline check, not the dev
database):

- Feature check: the inference feature row for onset 10 s matches the exported
  training row exactly (max absolute difference 0.0) after 8 s context features
  and per-recording robust normalisation.
- The file has 23 channels; 17 model channels are used. 958 candidate windows,
  168 rejected as `amplitude`, 790 windows scored.
- 1 candidate event 137.0-212.0 s (score 0.999711, uncertainty 0.003815, top
  channel P8-O2) overlaps the labelled seizure 130-212 s, so the seizure is
  detected. Event rate is 3.75 per hour (all events per hour, true alarms
  included). The summary records temperature 1.328, context 8 s and
  `per_recording_robust_z`.
- This is one record and one model seed. The held-out test result for seed 42
  is 14/20 seizures and 1.25 false alarms per hour; the 3-seed mean is 14/20
  seizures and 1.13 ± 0.13 false alarms per hour. It is not usable for
  clinical or unsupervised detection.

## Metrics, baseline and EEGNet

`app/ml/metrics.py` replaces the blocked scikit-learn metrics with NumPy code:
accuracy, balanced accuracy, per-class precision/recall/F1, macro and weighted
F1, ROC AUC (binary and one-vs-rest), confusion matrix and bootstrap confidence
intervals. The tests check the values by hand.

The baseline is a PyTorch logistic regression on the exported band powers:

```bash
cd backend
./.venv/Scripts/python.exe -m app.ml.baseline --features data/features/eegmat --output models/baseline-eegmat
./.venv/Scripts/python.exe -m app.ml.baseline --features data/features/eegmmidb --output models/baseline-eegmmidb
```

Rules:

- The feature scaler uses training subjects only.
- Validation picks the best epoch. The test partition is scored once, with that
  checkpoint.
- Test metrics come only from held-out subjects.
- The split file lists only the subjects that have epochs in the feature file.
- A run writes `model.pt`, `metrics.json` and `split.json` under
  `backend/models`, which is git-ignored.
- A checkpoint with too few test epochs is a pipeline check, not a result. The
  number of test epochs is in `metrics.json`.

### Measured comparison: baseline and EEGNet

`app/ml/eegnet.py` trains EEGNet (Lawhern et al., 2018) on raw filtered epochs.
The export saves raw epochs when `--raw` is given:

```bash
./.venv/Scripts/python.exe -m app.ml.export eegmat --raw
./.venv/Scripts/python.exe -m app.ml.export eegmmidb --subjects 1-30 --runs 4,6 --raw
./.venv/Scripts/python.exe -m app.ml.eegnet --features data/features/eegmat --output models/eegnet-eegmat --epochs 30
./.venv/Scripts/python.exe -m app.ml.eegnet --features data/features/eegmmidb --output models/eegnet-eegmmidb
```

EEGNet settings: each epoch is resampled to 128 Hz and standardised per channel
and per epoch. It uses the same subject split as the baseline. Validation picks
the best epoch, and the test partition is scored once with that checkpoint.

Measured on this machine, on held-out subjects:

| Dataset | Model | Train / val / test epochs | Test accuracy | Balanced accuracy | Macro F1 | AUC | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eegmat rest vs task | logistic regression | 4,499 / 579 / 458 | 0.854 | 0.843 | 0.812 | 0.911 | 0.823-0.886 |
| eegmat rest vs task | EEGNet | 4,499 / 579 / 458 | 0.773 | 0.767 | 0.725 | 0.845 | 0.736-0.812 |
| EEGMMIDB, 4 classes | logistic regression | 531 / 62 / 54 | 0.370 | 0.363 | 0.366 | 0.610 | 0.241-0.500 |
| EEGMMIDB, 4 classes | EEGNet | 531 / 62 / 54 | 0.370 | 0.361 | 0.355 | 0.625 | 0.241-0.500 |

Notes:

- On eegmat the band-power baseline is better than EEGNet on every listed
  metric. EEGNet stopped at epoch 11 (best validation score) after 23 epochs
  run. Its budget was 30 epochs. No hyperparameter search was done.
- On EEGMMIDB both models sit near chance (0.25 for four classes). The test
  partition has 54 epochs from 3 subjects, so small differences are not
  meaningful.
- The EEGMMIDB split covers 29 of the 30 downloaded subjects. Five files lost
  all 15 cues to the 500 µV amplitude rule, and subject S022 had no epoch left,
  so it is not in the split.
- These are measured results, not tuned results. Neither model is usable for
  motor imagery.

### Seed check (3 seeds)

One seed can be lucky. `app/ml/seed_study.py` repeats a run with seeds 42, 43
and 44:

```bash
./.venv/Scripts/python.exe -m app.ml.seed_study --model baseline --features data/features/eegmat --output models/seeds/baseline-eegmat --seeds 42,43,44
./.venv/Scripts/python.exe -m app.ml.seed_study --model eegnet --features data/features/eegmat --output models/seeds/eegnet-eegmat --seeds 42,43,44 --epochs 30
```

Each seed writes its own `seed-<n>` folder. `summary.json` holds the per-seed
values, mean, sample standard deviation (ddof=1), min and max.

Measured test results over seeds 42, 43, 44:

| Dataset | Model | Accuracy mean ± std (range) | Balanced accuracy mean ± std (range) |
| --- | --- | --- | --- |
| eegmat rest vs task | logistic regression | 0.848 ± 0.020 (0.825-0.865) | 0.838 ± 0.012 (0.824-0.847) |
| eegmat rest vs task | EEGNet | 0.784 ± 0.035 (0.751-0.821) | 0.736 ± 0.113 (0.610-0.828) |
| EEGMMIDB, 4 classes | logistic regression | 0.253 ± 0.102 (0.185-0.370) | 0.254 ± 0.094 (0.194-0.363) |
| EEGMMIDB, 4 classes | EEGNet | 0.364 ± 0.011 (0.352-0.370) | 0.362 ± 0.011 (0.351-0.373) |

Notes:

- On eegmat the baseline stays ahead on the mean and has the smaller spread.
  EEGNet is sensitive to the seed: balanced accuracy moves from 0.610 to 0.828.
- On EEGMMIDB both means stay near chance (0.25 for four classes). EEGNet has
  the higher mean here, but the baseline range (0.185-0.370) and the 54 test
  epochs from 3 subjects do not support a claim that one model is better.
- Epoch budgets: baseline 300 with early stopping (ran 64-109), EEGNet 30 on
  eegmat (ran 18-27) and 50 on EEGMMIDB (ran 24-34).
- The single-seed table above uses seed 42 with the older EEGNet thread setting,
  so its EEGNet row can differ in the third decimal. Quote the seed table.

## Research Analytics evaluation script

The Research Analytics page reads stored runs from `GET /api/v1/research/metrics`.
Real metrics are written by `app.ml.evaluation`, which loads local exported
features and saved checkpoints and measures the held-out partition again:

```bash
cd backend
./.venv/Scripts/python.exe -m app.ml.evaluation \
  --features data/features/chbmit \
  --model-dir seizure-context-logistic/seed-42,seizure-context-logistic/seed-43,seizure-context-logistic/seed-44,seizure-context-xgboost/seed-42,seizure-context-xgboost/seed-43,seizure-context-xgboost/seed-44 \
  --model-name seizure-context-logistic-seed42,seizure-context-logistic-seed43,seizure-context-logistic-seed44,seizure-context-xgboost-seed42,seizure-context-xgboost-seed43,seizure-context-xgboost-seed44
```

Options: `--partition test`, `--dataset chbmit`, `--version 0.1.0`,
`--bootstrap 200` and `--bootstrap-seed 0`.

What the script measures and stores in the `research_evaluations` table:

- Window level at the saved checkpoint threshold: confusion matrix, AUROC,
  AUPRC, sensitivity (recall), specificity, precision, F1 and accuracy.
- Event level: detected seizures, sensitivity, precision, F1, false alarms,
  false alarms per hour and detection delay. Event precision is detected
  seizures divided by predicted events; event sensitivity is detected seizures
  divided by annotated seizures.
- ROC curve and precision-recall curve points (thresholds included).
- Per-subject and per-recording results with event and window metrics.
- 95% percentile bootstrap confidence intervals: windows for window metrics
  (AUROC, AUPRC, precision, recall, specificity, F1, accuracy), records for
  event metrics (sensitivity, precision, F1, false alarms per hour).
- Calibration on temperature-scaled window probabilities: Brier score, ECE
  and reliability bins.
- Error analysis: missed seizures, all false-alarm events, the top 10
  background windows by probability and the lowest 10 seizure windows.
- Model comparison across stored runs, using the latest run per model.
- Processing time measured around feature loading, scoring and metric
  calculation (database writes excluded).

Measured local runs on the held-out test patients `chb01`, `chb04`, `chb08`,
`chb09` (18 records, 31.884 h, 20 seizures, 112,677 windows, bootstrap 200):

| Model | Threshold | AUROC | AUPRC | Seizures detected | False alarms / hour | Processing time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| seizure-context-logistic-seed42 | 0.95 | 0.912 | 0.335 | 14/20 | 1.25 | 9.66 |
| seizure-context-logistic-seed43 | 0.925 | 0.880 | 0.288 | 14/20 | 1.13 | 8.75 |
| seizure-context-logistic-seed44 | 0.925 | 0.942 | 0.419 | 14/20 | 1.00 | 9.70 |
| seizure-context-xgboost-seed42 | 0.95 | 0.943 | 0.379 | 14/20 | 1.85 | 12.81 |
| seizure-context-xgboost-seed43 | 0.95 | 0.941 | 0.318 | 13/20 | 2.29 | 10.03 |
| seizure-context-xgboost-seed44 | 0.95 | 0.944 | 0.395 | 14/20 | 2.04 | 9.36 |

These runs were stored in the local development database. The positive-window
rate is 1,853 / 112,677 = 0.0164. AUPRC is 0.288-0.419 and false alarms are
1.00-2.29 per hour, much improved over the earlier baseline but still far from
clinical use. Every response carries the disclaimer "Research finding only.
Not a medical diagnosis."

## PDF reports

`POST /api/v1/analyses/{id}/report` builds a ReportLab PDF from a completed
analysis and stores it under `backend/reports`. `GET /api/v1/reports` lists
stored reports and `GET /api/v1/reports/{id}/download` returns the PDF.

Report sections:

- Mandatory research-only disclaimer on the first page and in every footer.
- Recording metadata and model version/architecture/training dataset.
- Analysis settings, processing time, decision threshold and event rule.
- Signal-quality counts and warnings.
- Candidate events with score, uncertainty and top channel contributions.
- Expert annotation comparison (event and window level) with the active rules.
- Limitations section.

The Reports page generates reports from completed analyses and downloads stored
PDFs. It never invents an analysis; a missing or non-completed analysis is
rejected.

## Tests

```bash
cd backend
./.venv/Scripts/python.exe -m pytest
```

The upload tests build a small real EDF file with `tests/edf_factory.py`, then
send it through the API. They cover metadata, checksum, channel list, delete,
unsupported type, malformed EDF, size limit, unsafe filename, CSV with and
without a rate, and empty files. Research tests cover the evaluation script on
a real feature export, metric storage and the `/api/v1/research/metrics`
endpoint, plus CHB-MIT summary auto-import and PDF generation/download. Images
are not part of the PDF test; it checks the real PDF bytes and disclaimer. The processing tests cover the signal view,
channel and range selection, filter limits, notch reporting, segmentation with
band powers and the saved processing status. The dataset tests cover checksum
verification, the manifest, re-download rules, mismatch cleanup and the `T1`/`T2`
label mapping. Tests that need real recordings use `backend/data/eegmmidb` and
skip when it is empty. The mental-arithmetic tests cover the CSV import, the
channel order, the missing-label note, the checksum check and the manifest
re-verification against the local copy in `backend/data/eegmat`. The labelled
files, the feature maths, the artifact limits, the subject split and both
feature exports have their own tests. The metric tests use hand-computed values,
and the baseline test trains a small synthetic model, reloads the checkpoint and
reproduces the reported accuracy.

## Architecture

```
Neuroguard AI/
  backend/
    app/
      api/v1/          Routers: system, eeg, models, analyses, research, reports
      core/            Settings and logging
      db/              Engine, session, ORM models
      eeg/             Upload storage, EDF/CSV header reader, service
      datasets/        Downloaders, checksums, annotation and label readers
      ml/              Epoching, band-power features, subject split, export, evaluation
      processing/      Filters, normalisation, Welch features, segmentation
      reports/         ReportLab PDF builder and report storage
      schemas/         Pydantic response models
      main.py          App factory, CORS, lifespan
    tests/             pytest suite and the EDF test-file writer
    data/              Uploaded recordings (git-ignored)
    models/            Checkpoints and registry.json (git-ignored)
    reports/           Generated PDFs (git-ignored)
    requirements*.txt
  frontend/
    src/
      components/      Layout and UI primitives
      lib/             API client, data hook, navigation
      pages/           Nine sections
```

- Backend: Python, FastAPI, Pydantic, SQLAlchemy.
- EEG: MNE-Python, NumPy, SciPy, Pandas.
- AI: PyTorch, XGBoost, scikit-learn.
- Frontend: React, TypeScript, Vite, Tailwind, Lucide. Plotly comes with the
  workstation.
- Reports: ReportLab.

## Install (Windows, VS Code)

Requirements: Python 3.11 or newer, Node 20 or newer, Git Bash.

### Start the whole project

After completing the one-time setup below, double-click
[`Start Neuroguard AI.bat`](./Start%20Neuroguard%20AI.bat) in the repository
root. It starts the backend and frontend in separate terminal windows, waits
for both to respond, and opens the app at <http://127.0.0.1:5173>. Keep both
terminal windows open while using the app. If either service is already
responding on its expected port, the launcher reuses it instead of starting a
duplicate. If the port is occupied by a service that is not responding as
expected, the launcher stops and reports the port conflict.

The launcher expects the backend virtual environment and frontend dependencies
to have already been installed. For a fresh checkout, follow the one-time
backend and frontend setup below first.

### Backend

```bash
cd backend
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
./.venv/Scripts/python.exe -m pip install -r requirements-ml.txt
cp ../.env.example .env
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The backend reads `backend/.env` only. It ignores `VITE_*` variables, and the
frontend never reads this file.

The app runs on a local workstation and on Render.com. The API has no
multi-user authentication for recording and analysis routes. Use the Render
deployment or a trusted local network; do not expose the API to an untrusted
network. Optional Nemotron explanations send only de-identified derived results
after explicit per-analysis consent.

### Enable Nemotron Ultra explanations

The EEG model performs signal scoring locally. Nemotron Ultra is an optional
language-model explanation layer; it does not inspect raw EEG or independently
detect seizures. To enable it:

1. Create an NVIDIA API key for the Nemotron Ultra model at
   <https://build.nvidia.com/nvidia/llama-3_1-nemotron-ultra-253b-v1>.
2. Add the key to `backend/.env`:

   ```
   NEUROGUARD_NVIDIA_API_KEY=your_nvidia_api_key
   ```

3. Restart the backend. On a completed analysis, select the explicit consent
   checkbox in the AI Analysis page and choose **Explain with Nemotron**.

The key stays on the backend and must not be added to frontend settings or
committed. On consent, NVIDIA receives structured analysis results, including
event times and signal-quality values, but not the raw recording, filename or
subject identifier. The explanation is research commentary, can be inaccurate,
and is not a diagnosis.

For local seizure scoring, register and activate a compatible trained checkpoint
through the Model Laboratory/API. The current CHB-MIT checkpoint requires an
EDF/EDF+ recording at 256 Hz with all 17 model channels; other EDF formats and
montages are not automatically resampled or remapped.

Open <http://127.0.0.1:8000/api/docs> for the API reference and
<http://127.0.0.1:8000/api/v1/health> for the health check.

### Frontend

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open <http://127.0.0.1:5173>.

Vite reads `VITE_API_BASE_URL` from `frontend/.env` only. It does not read
`backend/.env`. If `frontend/.env` is missing, the app uses
`http://127.0.0.1:8000/api/v1`. Set this value when the API runs on another
host or port.

### Database

The default is a local SQLite file at `backend/data/neuroguard.db`. To use
PostgreSQL set the URL in `backend/.env`:

```
NEUROGUARD_DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/neuroguard
```

Docker is not required for development.

## Deploy on Render.com

`render.yaml` at the repository root defines the full stack:

- `neuroguard-ai-api` - FastAPI web service (Python 3.12). The start command
  binds `0.0.0.0:$PORT` and has one worker. The job queue and training thread
  run inside that process. Health check: `/api/v1/health`. A 5 GB persistent
  disk is mounted at `/var/data`.
- `neuroguard-ai-web` - static frontend, built with `npm ci && npm run build`,
  with a rewrite of every path to `/index.html`.
- `neuroguard-db` - Render Postgres. Its connection string is passed as
  `NEUROGUARD_DATABASE_URL`.

Steps:

1. Push the repository to GitHub or GitLab.
2. In Render: **New** -> **Blueprint**, then select the repository. Render
   reads `render.yaml` and creates the three services.
3. Add variables in the Render dashboard, then redeploy the service:
   - On `neuroguard-ai-web`: `VITE_API_BASE_URL` =
     `https://<api-service>.onrender.com/api/v1`
   - On `neuroguard-ai-api`: `NEUROGUARD_CORS_ORIGINS` =
     `https://<web-service>.onrender.com`
   - On `neuroguard-ai-api`, optional: `NEUROGUARD_NVIDIA_API_KEY`
     (enables Nemotron explanations).

Render details:

- Render's `DATABASE_URL` is accepted when `NEUROGUARD_DATABASE_URL` is not
  set. `postgres://`, `postgresql://` and `postgresql+psycopg2://` URLs become
  `postgresql+psycopg://`, so the psycopg 3 driver in `requirements.txt` is
  used.
- Uploads, reports, data and model files use the disk paths set in
  `render.yaml` under `/var/data`.
- The app creates missing database tables on startup (`create_all`).
- Small checkpoints and `registry.json` are committed under `backend/models`.
  On a production start, if `/var/data/models` has no `registry.json`, the app
  copies the bundled files into that folder. Later starts keep existing files,
  so training results on the disk are not overwritten.
- The API service uses the `starter` plan because persistent disks are not
  available on free instances. The database uses the paid `0.1c-256mb` plan
  (about $6/month), so it does not expire after 30 days.
- Keep one worker. The analysis job queue and training thread run in that
  process.

## Machine note: Windows Smart App Control

This development machine has Smart App Control enabled. It blocked the compiled
modules of `scikit-learn` (`ImportError: DLL load failed ... blocked by policy`).
The platform's metrics implementation and PyTorch baseline do not use
scikit-learn, so it is not a required health check. Do not disable Windows
security controls to run EEG analysis.

## Datasets

- **EEGMMIDB (EEG Motor Movement/Imagery Dataset)** -
  <https://physionet.org/content/eegmmidb/1.0.0/>. The chosen Step 4 training
  dataset: 109 subjects, 64 channels at 160 Hz, EDF+ with `T0`/`T1`/`T2` task
  annotations, 3.4 GB, ODC Attribution License 1.0. It has no seizures, so a
  model trained on it predicts motor-imagery task classes, not seizures. Not
  downloaded yet.
- **Kaggle complete EEG dataset (eegmat CSV copy)** -
  <https://www.kaggle.com/datasets/amananandrai/complete-eeg-dataset>. 36
  subjects, 19 channels at 500 Hz, 160 MB, no labels in the files, no license
  stated. The original labelled rest/task recordings are on PhysioNet:
  <https://physionet.org/content/eegmat/1.0.0/> (ODC Attribution 1.0).
- **PhysioNet eegmat, labelled EDF files** -
  <https://physionet.org/content/eegmat/1.0.0/>. 72 recordings (rest and task)
  under the ODC Attribution License 1.0. The label source for the second
  dataset.
- **CHB-MIT Scalp EEG** - <https://physionet.org/content/chbmit/1.0.0/>. The
  seizure-event dataset (EEGMMIDB cannot support seizures). 59 verified records
  from 20 cases are local (98.796 h, 76 labelled seizures, 344,853 kept
  windows); 139 unique seizure records are listed in
  `RECORDS-WITH-SEZURES`.
- Future corpora (TUSZ, TUEV, TUAB, TUAR) are listed on the Dataset Information
  page. Each has its own license, montage and annotation protocol. They are never
  merged without documenting the differences.

No recording is committed to this repository. Uploaded files stay under
`backend/data/uploads` and are not used for training without explicit
authorization.

## Method commitments

- Splits are patient-wise. Windows from one subject never cross partitions.
- Training and inference code stay separate, with fixed seeds and recorded
  configurations.
- Metrics are reported only from real evaluation runs, on the test partition,
  with the split file kept next to the checkpoint.
- A recording without an annotation is not treated as neurologically normal.
- A model score is not clinical certainty.

## Limitations

Training controls are disabled until `NEUROGUARD_ADMIN_TOKEN` is set on the
backend; the admin token is a shared secret, not a user account system. The
seizure model (3 seeds, 4 held-out test patients, 20 seizures) detects
0.68-0.70 of test seizures at 1.0-2.3 false alarms per hour with test ECE
0.027-0.077; it is not usable for clinical or unsupervised event detection.
Threshold and event rule are tuned on only 4 validation patients (17 seizures),
and 627 of the 686 CHB-MIT records are not downloaded. XGBoost checkpoints have
no channel attribution. Uncertainty and channel attribution are simple
linear-model measures. Quality checks flag flat and high-amplitude windows, and
model artifact rejection drops flat or above-2000 µV windows. The workstation
shows one stored recording at a time. Reports contain text and tables from
stored results; they do not embed EEG trace images. Segmentation runs inside
the request and loads the whole recording into memory, so very long files take
time and RAM.

## Disclaimer

NEUROGUARD AI is an experimental research and educational platform. Its outputs
are AI-generated research findings and are not medical diagnoses. They must not
be used independently for clinical decision-making. EEG interpretation requires
qualified medical expertise..
