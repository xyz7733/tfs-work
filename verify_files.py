"""Check the archive's SHA-256 manifest and the six public source measurements."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_bytes())
    for relative, digest in manifest.items():
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Wrong SHA-256: {relative}")
    sources = json.loads((ROOT / "uiuc_sources.json").read_bytes())
    for record in sources:
        path = ROOT / "research/shared_budget/data/uiuc" / record["filename"]
        if not path.is_file():
            raise SystemExit("Run python fetch_uiuc.py first")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise SystemExit(f"Wrong measurement SHA-256: {path.name}")
    print(f"Verified {len(manifest)} package entries and {len(sources)} original measurements.")
