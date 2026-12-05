"""Check data/raw/*.pdf against the SHA-256 values in corpus/manifest.csv.

    python scripts/verify_raw.py
"""
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = {r["doc_id"]: r for r in csv.DictReader(open(ROOT / "corpus" / "manifest.csv", encoding="utf-8"))}
    files = sorted((ROOT / "data" / "raw").glob("*.pdf"))
    ok = bad = 0
    for f in files:
        row = rows.get(f.stem)
        if row is None:
            print("not in manifest:", f.name)
            bad += 1
        elif hashlib.sha256(f.read_bytes()).hexdigest() == row["sha256"]:
            ok += 1
        else:
            print("hash mismatch:", f.name)
            bad += 1
    missing = [d for d, r in rows.items() if r["type"] == "pdf" and not (ROOT / "data" / "raw" / (d + ".pdf")).exists()]
    print(f"{len(files)} PDFs, {ok} match the manifest, {bad} do not. Manifest PDFs without a file: {missing}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
