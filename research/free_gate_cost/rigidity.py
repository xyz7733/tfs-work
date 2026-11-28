"""Replay exact shape-difference and consequent-chord tests on saved UIUC free fits."""
import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parents[2] / "results/uiuc_v6/evaluation"
REPORT = Path(__file__).with_name("rigidity_results.json")


def difference(first, second):
    return tuple(a - b for a, b in zip(first, second, strict=True))


def chord_direction(chord):
    pivot = next((value for value in chord if value), None)
    if pivot is None:
        return None
    return tuple(Fraction(value) / pivot for value in chord)


def assess(keys, consequents):
    count = len(keys)
    if count < 1 or len(consequents) != count:
        raise ValueError("Each shape needs one consequent")
    if not keys[0] or not consequents[0]:
        raise ValueError("Shape and consequent vectors must be nonempty")
    # A repeated directed difference is equivalent to a collision of unordered sums.
    differences = {difference(a, b) for a, b in permutations(keys, 2)}
    chords = {chord_direction(difference(a, b)) for a, b in combinations(consequents, 2)}
    return (
        len(set(keys)) == count and len(differences) == count * (count - 1),
        None not in chords and len(chords) == count * (count - 1) // 2,
    )


def audit(directory=ARCHIVE):
    counts = Counter()
    passed = Counter()
    chord_counts = Counter()
    digest = hashlib.sha256()
    ids = set()
    unique_parameters = set()
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No UIUC evaluation archives under {directory}")
    for path in files:
        raw = path.read_bytes()
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(raw).digest())
        archive = json.loads(raw)
        for result in archive["results"]:
            if result["method"] != "free_gaussian_ridge":
                continue
            for fold in result["folds"]:
                model = fold["diagnostics"]["model"]
                if model["kind"] != "gaussian":
                    raise ValueError("Unexpected archived gate family")
                k = result["budget"]
                key = (archive["propeller"], result["run"], fold["fold"], k)
                if key in ids:
                    raise ValueError(f"Duplicate archive entry {key}")
                ids.add(key)
                centers = tuple(map(Fraction, model["centers"]))
                widths = tuple(map(Fraction, model["widths"]))
                coeffs = tuple(tuple(map(Fraction, row)) for row in model["coefficients"])
                if len(widths) != k or len(coeffs) != k or any(w <= 0 for w in widths):
                    raise ValueError(f"Invalid Gaussian rule list in {key}")
                if model["masses"] is not None and (
                    len(model["masses"]) != k or any(m <= 0 for m in model["masses"])
                ):
                    raise ValueError(f"Invalid masses in {key}")
                shapes = tuple(
                    (-1 / (2 * w**2), center / w**2)
                    for center, w in zip(centers, widths, strict=True)
                )
                sidon, distinct_directions = assess(shapes, coeffs)
                counts[k] += 1
                passed[k] += sidon and distinct_directions
                chord_counts[k] += distinct_directions
                unique_parameters.add((shapes, coeffs))
    if not ids:
        raise ValueError("No selected free Gaussian fold models found")
    return {
        "source": "results/uiuc_v6/evaluation/*.json; free_gaussian_ridge; folds[].diagnostics.model",
        "arithmetic": "Exact rationals for restored binary64 centers, widths and consequent vectors",
        "source_files": len(files),
        "sha256_filenames_and_file_digests": digest.hexdigest(),
        "digest_encoding": "Concatenate sorted basenames encoded in UTF-8, each followed by NUL and raw SHA-256 bytes.",
        "distinct_shape_and_consequent_tuples": len(unique_parameters),
        "selected_fold_models": len(ids),
        "by_rule_count": {
            str(k): {
                "models": counts[k],
                "all_chord_directions_distinct": chord_counts[k],
                "all_rigidity_hypotheses_satisfied": passed[k],
            }
            for k in sorted(counts)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true", help="Save the new report.")
    modes.add_argument("--check", action="store_true", help="Compare the replay with the saved report.")
    options = parser.parse_args()
    result = audit()
    if options.check:
        if result != json.loads(REPORT.read_bytes()):
            raise SystemExit("Rigidity audit mismatch")
        print(f"Verified {result['selected_fold_models']} selected fold models")
    elif options.write:
        REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        print(json.dumps(result, indent=2))
