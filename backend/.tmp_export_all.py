"""Temporary exporter: export each case as soon as all its records download."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from app.datasets import chbmit
from app.datasets.errors import DatasetError
from app.ml import chbmit_export

ROOT = Path("data/chbmit")
FEATURES = Path("data/features/chbmit")


def expected_records() -> dict[str, list[str]]:
    all_records = [
        line.strip()
        for line in (ROOT / chbmit.RECORDS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_case: dict[str, list[str]] = {}
    for rel in all_records:
        by_case.setdefault(rel.split("/", 1)[0], []).append(rel)
    # chb24 summary names only its seizure records; other chb24 records have
    # no explicit labels, so the loader refuses them. Export only named ones.
    summary_file = ROOT / "chb24" / "chb24-summary.txt"
    if summary_file.is_file():
        text = summary_file.read_text(encoding="utf-8", errors="replace")
        named = {
            f"chb24/{name}"
            for name in re.findall(r"chb24[a-z]?_\d+\+?\.edf", text, re.IGNORECASE)
        }
        by_case["chb24"] = [p for p in by_case.get("chb24", []) if p in named]
    return by_case


def main() -> int:
    worker_index = 0
    worker_count = 1
    skip: set[str] = set()
    only: list[str] = []
    args = sys.argv[1:]
    index = 0
    while index < len(args):
        if args[index] == "--worker":
            worker_index = int(args[index + 1])
            index += 2
        elif args[index] == "--workers":
            worker_count = int(args[index + 1])
            index += 2
        elif args[index] == "--skip":
            skip.update(args[index + 1].split(","))
            index += 2
        elif args[index] == "--only":
            only = [item for item in args[index + 1].split(",") if item]
            index += 2
        else:
            index += 1
    expected = expected_records()
    completed: list[str] = []
    for case_index, case in enumerate(chbmit.CASES):
        if only and case not in only:
            continue
        if case_index % worker_count != worker_index or case in skip:
            continue
        wanted = expected.get(case, [])
        if not wanted:
            continue
        print(f"waiting for {case}: {len(wanted)} records", flush=True)
        while True:
            manifest = chbmit.load_manifest(ROOT)
            done = {
                e["path"]
                for e in manifest.get("files", [])
                if isinstance(e, dict) and e.get("kind") == "record" and e.get("verified")
            }
            missing = [p for p in wanted if p not in done]
            if not missing:
                break
            time.sleep(10)
        try:
            if case == "chb24":
                meta = chbmit_export.export_case(
                    ROOT,
                    FEATURES,
                    case,
                    records=wanted,
                    progress=lambda m: print(f"  {m}", flush=True),
                )
            else:
                meta = chbmit_export.export_case(
                    ROOT,
                    FEATURES,
                    case,
                    progress=lambda m: print(f"  {m}", flush=True),
                )
        except (DatasetError, ValueError) as exc:
            print(f"FAILED {case}: {exc}", flush=True)
            return 1
        counts = meta["label_counts"]
        completed.append(case)
        print(
            f"DONE {case}: {meta['epochs']} windows "
            f"({counts['seizure']} seizure, {counts['background']} background), "
            f"rejected {meta['rejected_windows']}",
            flush=True,
        )
    print(f"ALL DONE: {len(completed)} cases", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
