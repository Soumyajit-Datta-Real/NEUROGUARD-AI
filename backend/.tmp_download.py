"""Temporary parallel CHB-MIT downloader for remaining records.

Uses the project's downloader (redirects, SHA-256 verification, .part cleanup)
and manifest writer. Seizure-listed records are fetched first.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from app.datasets import chbmit
from app.datasets.download import download_file

WORKERS = 12
ROOT = Path("data/chbmit")


def main() -> int:
    target = ROOT.resolve()
    checksums = chbmit.load_checksums(target)
    manifest = chbmit.load_manifest(target)
    entries = {
        e["path"]: e for e in manifest.get("files", []) if isinstance(e, dict) and "path" in e
    }
    all_records = [
        line.strip()
        for line in (target / chbmit.RECORDS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seizure = {
        line.strip()
        for line in (target / chbmit.SEIZURES_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    # Reconcile files already on disk that were not yet saved to the manifest.
    from app.datasets.download import sha256_of

    reconciled = 0
    for rel in all_records:
        if entries.get(rel, {}).get("verified") is True:
            continue
        path = target / rel
        if path.is_file() and checksums.get(rel):
            size, digest = sha256_of(path)
            if digest == checksums[rel]:
                entries[rel] = chbmit._entry(
                    rel,
                    "record",
                    size,
                    digest,
                    case=rel.split("/", 1)[0],
                    in_seizure_list=rel in seizure,
                )
                reconciled += 1
    if reconciled:
        print(f"reconciled {reconciled} existing verified files", flush=True)
        save_manifest() if False else chbmit._write_manifest(target, dict(entries), base_url=chbmit.BASE_URL)
    missing = [p for p in all_records if entries.get(p, {}).get("verified") is not True]
    missing.sort(key=lambda p: (0 if p in seizure else 1, p))
    print(f"missing {len(missing)} records; seizure-listed first: {sum(p in seizure for p in missing)}", flush=True)

    lock = threading.Lock()
    done = 0
    failed: list[tuple[str, str]] = []

    def save_manifest() -> None:
        payload = dict(entries)
        chbmit._write_manifest(target, payload, base_url=chbmit.BASE_URL)

    def fetch(rel: str) -> None:
        expected = checksums.get(rel)
        if expected is None:
            raise RuntimeError(f"{rel} not in checksums")
        size, digest = download_file(
            f"{chbmit.BASE_URL.rstrip('/')}/{rel}",
            target / rel,
            expected_sha256=expected,
            timeout=300,
            attempts=6,
            retry_delay=8.0,
        )
        case = rel.split("/", 1)[0]
        entry = chbmit._entry(
            rel,
            "record",
            size,
            digest,
            case=case,
            in_seizure_list=rel in seizure,
        )
        with lock:
            entries[rel] = entry
            nonlocal done
            done += 1
            if done % 5 == 0:
                save_manifest()
            if done % 25 == 0 or done == len(missing):
                print(f"[{done}/{len(missing)}] last {rel} ({size} bytes)", flush=True)

    started = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch, rel): rel for rel in missing}
        for future in as_completed(futures):
            rel = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - report every failure
                with lock:
                    failed.append((rel, str(exc)))
                print(f"FAILED {rel}: {exc}", flush=True)

    with lock:
        save_manifest()
    elapsed = time.time() - started
    print(
        f"finished done={done} failed={len(failed)} in {elapsed/60:.1f} min",
        flush=True,
    )
    for rel, error in failed:
        print(f"failed {rel}: {error}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
