# NEUROGUARD AI

**Decoding Brain Signals. Explaining Neural Patterns.**

AI-powered neurological research and EEG analysis platform.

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
| 4 | CHB-MIT preparation, patient-wise splits, model training | planned |
| 5 | Inference endpoint and background jobs | planned |
| 6 | Explainability, uncertainty and quality modules | planned |
| 7 | EEG workstation and AI analysis pages | planned |
| 8 | PDF research reports | planned |
| 9 | Full test suite (upload tests exist now) | planned |
| 10 | Deployment configuration | planned |

The interface shows a "module not built yet" notice for every page that has no
working backend behind it. There are no sample recordings, example metrics or
placeholder predictions anywhere in the app.

## What runs today

- FastAPI service with typed routes, OpenAPI docs at `/api/docs` and a global
  error handler.
- `GET /api/v1/health` - import and database checks that report the real result
  of each check.
- `GET /api/v1/system/info` - runtime, storage paths and feature flags.
- `GET /api/v1/system/runtime` - Python and platform details.
- `GET /api/v1/models` - model registry. It is empty until a real checkpoint
  exists.
- `POST /api/v1/eeg/upload` - validates and stores an EDF, EDF+ or CSV file.
- `GET /api/v1/eeg` - list stored recordings.
- `GET /api/v1/eeg/{id}` - recording metadata.
- `GET /api/v1/eeg/{id}/channels` - channel names, types, units and rates.
- `GET /api/v1/eeg/{id}/signal` - filtered, normalised view for the workstation.
- `POST /api/v1/eeg/{id}/segment` - windows with band-power features. It also
  saves the last processing settings on the recording.
- `DELETE /api/v1/eeg/{id}` - remove the file and its record.
- SQLAlchemy schema for users, recordings, analyses, candidate events, models,
  reports and audit logs. SQLite by default, PostgreSQL through one variable.
- React + TypeScript + Tailwind frontend with the nine navigation sections, a
  dark clinical theme and a persistent research disclaimer.
- Upload Recordings page: drag and drop, real upload progress, metadata preview,
  channel table, stored-recording list and delete.
- EEG Workstation page: recording selector, channel list, band-pass and notch
  controls, normalisation, time navigation, a Plotly trace and a segmentation
  table.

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
- Header parsing does not judge signal quality. Flat channels, artifacts and
  annotation comparison come with the quality and workstation steps.
- EDF annotations (seizure markers) are not read into the database yet.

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

## Tests

```bash
cd backend
./.venv/Scripts/python.exe -m pytest
```

The upload tests build a small real EDF file with `tests/edf_factory.py`, then
send it through the API. They cover metadata, checksum, channel list, delete,
unsupported type, malformed EDF, size limit, unsafe filename, CSV with and
without a rate, and empty files. The processing tests cover the signal view,
channel and range selection, filter limits, notch reporting, segmentation with
band powers and the saved processing status.

## Architecture

```
Neuroguard AI/
  backend/
    app/
      api/v1/          Routers: system, eeg, models (analysis next)
      core/            Settings and logging
      db/              Engine, session, ORM models
      eeg/             Upload storage, EDF/CSV header reader, service
      processing/      Filters, normalisation, Welch features, segmentation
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

### Backend

```bash
cd backend
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
./.venv/Scripts/python.exe -m pip install -r requirements-ml.txt
cp ../.env.example .env
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000
```

The backend reads `backend/.env` only. It ignores `VITE_*` variables, and the
frontend never reads this file.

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

## Machine note: Windows Smart App Control

This development machine has Smart App Control enabled. It blocked the compiled
modules of `scikit-learn` (`ImportError: DLL load failed ... blocked by policy`).
PyTorch, XGBoost, MNE, NumPy, SciPy and ReportLab import correctly. The health
endpoint reports blocked packages as `unavailable` with the real error, so the
platform never pretends a component works. If scikit-learn is needed, turn Smart
App Control off in Windows Security (this is a system-wide change and cannot be
reverted without a Windows reset).

## Datasets

- **CHB-MIT Scalp EEG** - <https://physionet.org/content/chbmit/1.0.0/>. The
  planned primary dataset. Not downloaded yet.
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

There is no AI model, explainability output, quality score or report yet. Do
not plan research work that depends on them. The workstation shows one stored
recording at a time and has no event or annotation overlays. Segmentation runs
inside the request and loads the whole recording into memory, so very long
files take time and RAM.

## Disclaimer

NEUROGUARD AI is an experimental research and educational platform. Its outputs
are AI-generated research findings and are not medical diagnoses. They must not
be used independently for clinical decision-making. EEG interpretation requires
qualified medical expertise.
