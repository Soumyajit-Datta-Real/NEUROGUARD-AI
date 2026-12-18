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
    silent-model analysis, named-model choice, and failed-job handling.

## Dataset facts at first baseline (measured; before the upgrade below)

- Published dataset: 686 EDF records in `RECORDS`; `RECORDS-WITH-SEIZURES`
  lists 141 lines. All 24 summaries parsed with a script give 198 seizures,
  equal to the sum of `Number of Seizures in File`. Ten `chb24` records are not
  named in `chb24-summary.txt`; the loader refuses them.
- Downloaded here: 14 cases, 22 records, 38 manifest files, 980,860,569 bytes.
  `--verify-only`: 38 files checked, 38 ok.
- Feature export for those 14 cases: 22 records, 20.271 h, 35 labelled seizures,
  70,818 windows (2,694 seizure, 68,124 background).
- Channel counts per case: 23 for 12 cases, 18 for `chb13`, 32 for `chb15`.
  The loader keeps the 17 channels shared by all loaded cases.
- Patient split with seed 42 and fractions 0.6 / 0.2 / 0.2:
  - train: 8 patients (`chb03`, `chb12`, `chb13`, `chb14`, `chb15`, `chb18`,
    `chb19`, `chb20`), 8 records, 7.56 h, 18 seizures, 26,102 windows;
  - validation: 3 patients (`chb08`, `chb11`, `chb16`), 5 records, 4.79 h,
    8 seizures, 16,766 windows;
  - test: 3 patients (`chb01`, `chb02`, `chb17`), 9 records, 7.92 h, 9 seizures,
    27,950 windows.

## Measured model results at first baseline

Model: logistic regression on log1p band powers (17 channels x 5 bands = 85
features), class weights background 0.518 and seizure 14.582, scaler from
training patients only. Validation picks the best epoch by window balanced
accuracy and the threshold by event F1 (grid 0.05-0.95, chosen 0.05 for all
seeds). Event rule: 3-window moving average, merge gap 1 s, minimum event 4 s.

Test patients only (9 seizures, 7.92 h):

| Seed | Detected | Sensitivity | False alarms | False alarms / h | Window balanced accuracy | Median delay (s) | Best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 9/9 | 1.000 | 613 | 77.41 | 0.679 | -1.0 | 39 |
| 43 | 9/9 | 1.000 | 637 | 80.44 | 0.657 | -1.0 | 33 |
| 44 | 9/9 | 1.000 | 613 | 77.41 | 0.641 | -1.0 | 21 |

Mean ± sample std over seeds: sensitivity 1.000 ± 0.000; false alarms per hour
78.42 ± 1.75; window balanced accuracy 0.659 ± 0.019.
Validation (seed 42): 8/8 seizures, 172 false alarms (35.88 / h), window
balanced accuracy 0.545.

Conclusion: high sensitivity on a small test set, about 78 false alarms per
hour. The model is not usable for event detection yet.

## Measured inference smoke check

Real record `chb02/chb02_16.edf` scored through
`POST /api/v1/models/register` + `POST /api/v1/analyses` with the seed-42
checkpoint, in an isolated temporary database:

- 23 channels in the file; 17 model channels used; 959.0 s; 958 windows scored.
- Inference feature row at onset 10 s matches the exported feature row
  (max absolute difference 0.0).
- 25 candidate events; 714 positive windows; event rate 93.85 per hour (all
  events, true alarms included).
- Event 12.0-246.0 s (score 0.999996) overlaps the labelled seizure 130-212 s:
  the seizure is detected.
- Job completed in 1.97 s from create to final status.

Inference scores every window (no 30 s guard), so this is a pipeline check,
not a new held-out metric.

## Model quality upgrade (built)

- CHB-MIT windows drop flat channels (std < 0.05 uV) and high-amplitude
  artifacts (peak-to-peak > 2000 uV). Counts are stored in each case meta.
- Each window has Welch band powers on the 2 s window and on an 8 s context
  window centred on the same midpoint. Features are normalised per recording
  with a robust z-score.
- Training tunes the event rule (smoothing, gap, minimum duration) and the
  threshold on validation cases, then fits temperature scaling on validation
  logits.
- Logistic regression and XGBoost use the same 170 features per window.
- 59 verified records from 20 cases are local (98.8 h, 76 seizures, 344,853
  kept windows). `RECORDS-WITH-SEIZURES` lists 139 seizure records.

## Planned (not built)

- Download the remaining CHB-MIT records and repeat the measured study.
- A raw-window EEGNet model (XGBoost is built; EEGNet is not).
- Further false-alarm reduction; the model is still a research finding and
  not a medical device.
