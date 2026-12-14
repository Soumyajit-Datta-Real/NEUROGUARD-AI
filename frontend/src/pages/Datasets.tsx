import { Card } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import { Badge } from "../components/ui/Badge";

const CORPORA = [
  {
    name: "CHB-MIT Scalp EEG",
    role: "Primary training and evaluation dataset",
    status: "planned",
    note: "Pediatric scalp EEG with seizure annotations. Used with patient-wise partitioning.",
    link: "https://physionet.org/content/chbmit/1.0.0/",
  },
  {
    name: "TUSZ (Temple University Hospital Seizure Corpus)",
    role: "Future independent evaluation",
    status: "future",
    note: "Different equipment, montage and annotation protocol. Not combined with CHB-MIT without documenting the differences.",
    link: "https://www.isip.piconepress.com/projects/tuh_eeg/",
  },
  {
    name: "TUEV (EEG Event Corpus)",
    role: "Future event classification",
    status: "future",
    note: "Event-level labels differ from seizure interval labels.",
    link: "https://www.isip.piconepress.com/projects/tuh_eeg/",
  },
  {
    name: "TUAB (Abnormal EEG Corpus)",
    role: "Future normality research",
    status: "future",
    note: "Recording-level labels, not interval labels.",
    link: "https://www.isip.piconepress.com/projects/tuh_eeg/",
  },
  {
    name: "TUAR (Artifact Corpus)",
    role: "Future artifact and quality model",
    status: "future",
    note: "Artifact labels, used for the signal quality module.",
    link: "https://www.isip.piconepress.com/projects/tuh_eeg/",
  },
];

export function Datasets() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="Dataset Information"
        description="Provenance of every dataset this platform plans to use. No dataset is bundled with the code. Downloads stay on your machine and remain subject to each dataset's license."
      />

      <Card title="Licensing and use">
        <ul className="space-y-2 text-sm text-ink-muted">
          <li>
            Every dataset is used under its own license and terms. Read them
            before you download.
          </li>
          <li>
            Recordings are never committed to the repository and are never used
            for training without explicit authorization.
          </li>
          <li>
            Patient identifiers stay in the dataset folder. The platform stores
            a subject reference only, never a name or date of birth.
          </li>
          <li>
            A recording without a seizure annotation is not proof that the
            signal is neurologically normal.
          </li>
        </ul>
      </Card>

      <div className="space-y-3">
        {CORPORA.map((c) => (
          <div
            key={c.name}
            className="rounded-lg border border-border bg-navy-850 p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">{c.name}</h2>
              <Badge tone={c.status === "planned" ? "info" : "neutral"}>
                {c.status}
              </Badge>
            </div>
            <p className="mt-1 text-xs text-cyan-accent">{c.role}</p>
            <p className="mt-2 text-sm text-ink-muted">{c.note}</p>
            <a
              href={c.link}
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-block font-mono text-[11px] text-ink-dim hover:text-cyan-accent"
            >
              {c.link}
            </a>
          </div>
        ))}
      </div>

      <Card title="Planned split rule">
        <p className="text-sm text-ink-muted">
          Splits are patient-wise. All windows of one subject stay in one
          partition (training, validation or test). Overlapping windows are
          never split across partitions. The split file, seed and class
          distribution are written next to the model checkpoint.
        </p>
      </Card>
    </div>
  );
}
