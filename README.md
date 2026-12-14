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
| 2 | EEG upload and EDF/EDF+ parsing with MNE | next |
| 3 | Signal processing and window segmentation | planned |
| 4 | CHB-MIT preparation, patient-wise splits, model training | planned |
| 5 | Inference endpoint and background jobs | planned |
| 6 | Explainability, uncertainty and quality modules | planned |
| 7 | EEG workstation and AI analysis pages | planned |
| 8 | PDF research reports | planned |
| 9 | Automated tests | planned |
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
- SQLAlchemy schema for users, recordings, analyses, candidate events, models,
  reports and audit logs. SQLite by default, PostgreSQL through one variable.
- React + TypeScript + Tailwind frontend with the nine navigation sections, a
  dark clinical theme and a persistent research disclaimer.

Everything else is listed as planned, in the app and in this table.

## Architecture

```
Neuroguard AI/
  backend/
    app/
      api/v1/          Routers (system, models; eeg/analysis next)
      core/            Settings and logging
      db/              Engine, session, ORM models
      schemas/         Pydantic response models
      main.py          App factory, CORS, lifespan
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

No feature beyond the skeleton is implemented. The AI model, explainability
output, quality scoring and reports do not exist yet. Do not plan research work
that depends on them.

## Disclaimer

NEUROGUARD AI is an experimental research and educational platform. Its outputs
are AI-generated research findings and are not medical diagnoses. They must not
be used independently for clinical decision-making. EEG interpretation requires
qualified medical expertise.
