# Step 4 plan: train on EEGMMIDB

Status: in progress. Downloaders, checksum manifests, annotation readers,
labelled eegmat files, epoching, raw epoch export, features, the subject-wise
split, the NumPy metrics, the logistic-regression baseline and EEGNet are built
and checked on real data. Seizure detection on CHB-MIT or TUSZ is still a later
stage.

Measured so far: EEGMMIDB S001 runs 4 and 6 give 25 epochs after 5 rejections
(64 channels x 5 bands). eegmat gives 5,536 epochs (4,144 rest, 1,392 task;
19 channels x 5 bands). The rest class is about three times larger than the
task class, so balanced accuracy or class weights are required.

Baseline results on held-out subjects: eegmat rest vs task reaches 0.854
accuracy and 0.843 balanced accuracy (458 test epochs, AUC 0.911). EEGMMIDB
four-class motor imagery reaches 0.370 accuracy and 0.363 balanced accuracy
(54 test epochs), close to the 0.25 chance level. The baseline is not usable
for motor imagery. The split covers only the subjects that have epochs in the
feature file: 29 of 30 downloaded EEGMMIDB subjects.

EEGNet on raw epochs (resampled to 128 Hz, standardised per channel and epoch,
same split and selection rule): eegmat reaches 0.773 accuracy and 0.767
balanced accuracy (458 test epochs, AUC 0.845), below the baseline on every
metric. EEGMMIDB reaches 0.370 accuracy and 0.361 balanced accuracy (54 test
epochs, AUC 0.625), the same near-chance level as the baseline. The train
budget was 30 epochs for eegmat (early stopping at epoch 23, best epoch 11) and
50 for EEGMMIDB (run 34, best 22). No hyperparameter search was done.

Seed check with seeds 42, 43 and 44 (mean ± sample standard deviation, ddof=1):
eegmat baseline 0.848 ± 0.020 accuracy and 0.838 ± 0.012 balanced accuracy;
eegmat EEGNet 0.784 ± 0.035 and 0.736 ± 0.113; EEGMMIDB baseline 0.253 ± 0.102
and 0.254 ± 0.094; EEGMMIDB EEGNet 0.364 ± 0.011 and 0.362 ± 0.011. On eegmat
the baseline is ahead and more stable. On EEGMMIDB both stay near chance, and
the small test partition does not support a claim that one model is better.

## Dataset decision

Source: [EEG Motor Movement/Imagery Dataset (EEGMMIDB) 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/),
PhysioNet, Open Data Commons Attribution License v1.0.

| Fact | Value |
| --- | --- |
| Subjects | 109 |
| Channels | 64, international 10-10 montage |
| Sampling rate | 160 Hz |
| Format | EDF+ with an annotation channel and matching `.event` files |
| Runs per subject | 14 (2 baseline of 1 min, then 12 task runs of 2 min) |
| Annotations | `T0` rest, `T1` onset of left fist (or both fists), `T2` onset of right fist (or both feet) |
| Task content | Real and imagined left/right fist; real and imagined both fists/both feet |
| Size | 3.4 GB uncompressed, 1.9 GB zip |
| Access | Open. Download with `wget`, the PhysioNet Python package, the AWS CLI, or the zip. |
| Checksums | `SHA256SUMS.txt` at the dataset root |

### What this dataset can and cannot do

EEGMMIDB has no seizures and no seizure annotations. It is a motor
movement/imagery dataset. If Step 4 trains on it, the AI output is a
**motor-imagery class** per window (for example, imagined left fist against
imagined right fist). That is not seizure detection.

The event data model (analysis, candidate event, score) still fits: each window
gets one predicted class and a score, and a candidate event is a window above a
stated threshold. Seizure-event detection stays a later step and needs a seizure
corpus (CHB-MIT, TUSZ). We must not describe a motor-imagery model as a seizure
detector anywhere in the interface, the reports or the README.

## Second dataset (added): Kaggle mental-arithmetic EEG

Source: `amananandrai/complete-eeg-dataset` on Kaggle, a CSV copy of PhysioNet
"EEG During Mental Arithmetic Tasks" (eegmat 1.0.0).

| Fact | Value |
| --- | --- |
| Files | 36 CSVs, `s00.csv` to `s35.csv`, one per subject |
| Channels | 19, fixed order from `Fp1` to `Pz`, no header row |
| Sampling rate | 500 Hz |
| Length | About 62 s per file (31,000 samples) |
| Size | 160 MB |
| Labels | None in the files |
| Kaggle license | Not stated |
| Original license | ODC Attribution 1.0 (PhysioNet eegmat) |

Role in Step 4:

- The files are **unlabeled**. They can support pretraining, feature statistics
  and quality work, but they cannot train a supervised classifier alone.
- A rest-versus-arithmetic classifier needs the original PhysioNet eegmat files,
  where `_1` is the rest recording and `_2` is the task recording for each
  subject. Those files are small (175 MB for the full dataset).
- A model trained on this dataset would predict a cognitive task class, not a
  seizure and not a diagnosis.

The module `app/datasets/eegmat.py` downloads the Kaggle copy with kagglehub,
checks every file against a manifest and loads one subject with the documented
channel order.

## Task definition

Start with the simpler binary problem, then extend.

1. **Binary (first run):** imagined left fist against imagined right fist,
   runs 4, 8 and 12. Clear labels, fewer classes, fast to check.
2. **Four classes (second run):** left fist, right fist, both fists, both feet,
   runs 4, 6, 8, 10, 12 and 14.

Label mapping depends on the run number, because `T1`/`T2` mean different
actions in different runs:

| Runs | `T1` | `T2` |
| --- | --- | --- |
| 3, 4, 7, 8, 11, 12 | Left fist | Right fist |
| 5, 6, 9, 10, 13, 14 | Both fists | Both feet |

Odd run numbers are real movement, even run numbers are imagined movement. The
first experiments use the imagined runs only, so the model works on imagery.
`T0` (rest) windows are not training windows for the task classes. They stay
available for baseline and quality statistics.

## Split rule

Subject-wise, fixed seed, 87 / 11 / 11 subjects for train / validation / test.
All windows of one subject stay in one partition, and overlapping windows never
cross partitions. The split file, the seed and the class distribution go next to
the checkpoint. This rule already appears on the Dataset Information page.

## Pipeline

1. **Download and verify.** A script downloads the archive or walks the file
   tree, checks each file against `SHA256SUMS.txt`, and writes a manifest
   (subject, run, path, size, checksum). It skips files that already match and
   refuses to start when free disk is below a stated limit. Data stays outside
   the repository, in a folder the user chooses.
2. **Annotation reader.** Read the EDF+ annotation channel with MNE
   (`read_annotations`) and produce `(onset, duration, code)` events. Map the
   codes to task labels with the run number. The upload step keeps header-only
   parsing, so this reader is new code.
3. **Epoching.** Filter with the existing engine (band-pass 1-40 Hz, 60 Hz notch
   for these recordings), then cut 3 s epochs from 0.5 s after the cue onset.
   The 0.5 s skip avoids the visual-evoked response to the cue.
4. **Artifact rejection.** Drop epochs with peak-to-peak amplitude above a fixed
   threshold or with flat channels, and record how many were dropped per subject.
5. **Features.** Per channel and per epoch: Welch band powers for delta, theta,
   alpha, beta and gamma (64 channels x 5 bands = 320 values), plus optional
   channel means. Save as `float32` arrays with an index file that holds subject,
   run, label and epoch time. Normalisation statistics come from the training
   partition only.
6. **Baseline model.** Multinomial logistic regression written in PyTorch on the
   band-power features. This replaces the scikit-learn baseline.
7. **Tree baseline (optional).** XGBoost on the same features, to compare.
8. **Deep model.** EEGNet in PyTorch on raw epochs (64 channels, 480 samples).
   Fixed seeds, early stopping on the validation partition, one checkpoint per
   run.
9. **Metrics.** A small NumPy module: accuracy, balanced accuracy, macro F1,
   one-vs-rest ROC AUC, confusion matrix and bootstrap 95% confidence intervals.
   Unit tests use hand-computed values.
10. **Registry.** Each run writes `models/<run-id>/` with `checkpoint.pt`,
    `config.json`, `split.json`, `metrics.json` and a short `README.md`. A row is
    added to the `models` table and to `models/registry.json`. Metrics appear
    only after a real run finishes.

## Checkpoint discipline

- Training and inference code stay separate.
- Every run records the seed, the filter settings, the epoch length, the split
  file and the resolved package versions.
- Reported numbers come only from the test partition of a completed run.
- A checkpoint is never marked active until its metrics file exists.

## Recommendation for the blocked scikit-learn dependency

**Recommended: do not wait for scikit-learn. Build the small parts we need.**

Measured on this machine:

| Package | State |
| --- | --- |
| `torch` 2.15.0+cpu | works |
| `xgboost` 3.4.1 | works |
| `scipy` 1.18.1, `numpy` 2.5.5, `mne` 1.13.2 | work |
| `sklearn` | blocked: `DLL load failed while importing _isfinite: An Application Control policy has blocked this file.` |

The block is a Windows application-control policy on the compiled files, not a
version or install problem. A reinstall or another version will not fix it.

What Step 4 actually needs from scikit-learn is small:

- Logistic regression: about 40 lines with `torch.nn.Linear` and
  `torch.optim.Adam`.
- Metrics: accuracy, F1, ROC AUC, confusion matrix and bootstrap intervals in
  NumPy. The ROC AUC is a rank calculation, about 15 lines. All of it gets unit
  tests against values computed by hand.
- Splitting: a seeded shuffle of the 109 subject ids, saved to a file.
- Scaling: mean and standard deviation from the training partition.

The alternative is to turn off Smart App Control in Windows Security. That makes
scikit-learn work, but it changes the policy for every application on the
machine and cannot be switched back on without a Windows reset. It is not a
reasonable trade for one library. A separate training machine with the policy
off is a valid option if the team later needs scikit-learn APIs, but it is not
needed for this plan.

Consequence: the health endpoint keeps reporting `sklearn` as unavailable and the
overall status stays `degraded`. That is honest and does not block Step 4.

## Acceptance criteria

- The downloader verifies a real subset against `SHA256SUMS.txt` and writes a
  manifest, and a second run downloads nothing.
- The annotation reader turns a real EEGMMIDB file into `T0`/`T1`/`T2` events
  with the correct label mapping for its run number.
- Epoching produces the expected count for one subject, and the count is
  documented.
- The split file has zero subject overlap between partitions, proven by a test.
- The metrics module passes tests with hand-checked values.
- The baseline and EEGNet each write a checkpoint and a metrics file, and the
  same checkpoint reproduces the same predictions for a fixed input.
- No metric, chart or report value exists before its run completes.

## Order of work and rough effort

| Order | Work | Effort |
| --- | --- | --- |
| 1 | Downloader, checksum verification, manifest | 0.5 day |
| 2 | Annotation reader and label mapping, with tests | 1 day |
| 3 | Epoching, artifact rejection, feature export | 1 day |
| 4 | NumPy metrics module with tests | 0.5 day |
| 5 | PyTorch logistic-regression baseline, XGBoost comparison | 1 day |
| 6 | EEGNet training loop and checkpointing | 1.5 days |
| 7 | Registry, docs, README and Dataset page update | 0.5 day |

## Risks

- **Task difficulty.** Motor-imagery classification is hard. Published four-class
  results on this dataset are often in the 50-70% range. We report only what we
  measure, whatever it is.
- **Leakage.** Windows from one subject must not appear in two partitions. The
  split is fixed before any training run.
- **Disk and time.** 3.4 GB of data plus feature files; CPU training only, since
  this machine has no GPU.
- **Product framing.** A motor-imagery model is not a seizure detector. The
  interface text must say so until a seizure corpus is added.
