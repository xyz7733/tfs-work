"""Fetch and verify the six original UIUC measurement files for this study."""

import argparse
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "research/shared_budget/data/uiuc"


def fetch(sources, cache=None):
    TARGET.mkdir(parents=True, exist_ok=True)
    for row in sources:
        filename = row["filename"]
        if Path(filename).name != filename:
            raise ValueError("Unsafe source filename")
        target = TARGET / filename
        if target.exists():
            data = target.read_bytes()
        elif cache is not None:
            data = (cache / filename).read_bytes()
        else:
            url = row["url"]
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    data = response.read()
            except (urllib.error.URLError, TimeoutError):
                alternate = url.replace("m-selig.ae.", "m-selig.web.engr.")
                with urllib.request.urlopen(alternate, timeout=30) as response:
                    data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Source digest mismatch for {filename}")
        if not target.exists():
            target.write_bytes(data)
        print(f"Verified {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Read the six existing UIUC files from a local directory")
    fetch(json.loads((ROOT / "uiuc_sources.json").read_bytes()), parser.parse_args().from_dir)
