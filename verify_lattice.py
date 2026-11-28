"""Recheck the fixed-dictionary minima of the archived rationalized lattice teachers."""

import json
from pathlib import Path

from experiments.certified_suite import verify_result


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "results/uiuc_exact/records"
    paths = sorted(folder.glob("*.json"))
    witnesses = supports = 0
    for path in paths:
        result = verify_result(json.loads(path.read_bytes()))
        if not result["valid"]:
            raise SystemExit(f"{path.name}: {result['errors']}")
        witnesses += result["certificates_verified"]
        supports += result["smaller_supports_independently_checked"]
    if (len(paths), witnesses, supports) != (585, 7020, 2394990):
        raise SystemExit("Mismatch in the fixed-dictionary certificate coverage")
    print(f"Verified {len(paths)} teachers, {witnesses} certificates and {supports} smaller supports.")
