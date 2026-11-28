"""Replay Theorem A's premises on the frozen UIUC archives using the standard library."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).with_name("exact_results.json")
BUDGETS = (2, 3, 4, 6)


def assess(shapes, consequents):
    if not shapes or len(shapes) != len(consequents):
        raise ValueError("Each gate must carry one shape and one consequent")
    if any(len(key) != len(shapes[0]) or not key for key in shapes):
        raise ValueError("Shape coordinates must share a dimension")
    if any(len(v) != len(consequents[0]) or not v for v in consequents):
        raise ValueError("Vector consequents must share an output dimension")
    pair_sums = {
        tuple(a + b for a, b in zip(first, second))
        for first, second in combinations_with_replacement(shapes, 2)
    }
    rules = len(shapes)
    sidon = len(pair_sums) == rules * (rules + 1) // 2
    max_multiplicity = max(Counter(consequents).values())
    return {
        "rules": rules,
        "distinct_pair_sums": len(pair_sums),
        "distinct_consequents": max_multiplicity == 1,
        "sidon": sidon,
        "lower_bound": rules - max_multiplicity + 1 if sidon else None,
        "minimum": rules if sidon and max_multiplicity == 1 else None,
    }


def free_model(model):
    # json restores the archived binary64 parameters, then Fraction is exact.
    centers = list(map(Fraction, model["centers"]))
    widths = list(map(Fraction, model["widths"]))
    if model["kind"] != "gaussian" or len(widths) != len(centers) or any(w <= 0 for w in widths):
        raise ValueError("Expected one positive Gaussian width per center")
    masses = model["masses"]
    if masses is not None and (len(masses) != len(widths) or any(Fraction(m) <= 0 for m in masses)):
        raise ValueError("Expected one positive mass per shape")
    shapes = [(1 / (2 * w**2), mu / w**2) for w, mu in zip(widths, centers)]
    return assess(shapes, [tuple(map(Fraction, v)) for v in model["coefficients"]])


def lattice_teacher(record):
    inputs = record["input"]
    exponents = sorted(map(int, inputs["denominator"]))
    if exponents != inputs["dictionary"]:
        raise ValueError("Expected a teacher with full ordered lattice support")
    denominator = {int(k): Fraction(d) for k, d in inputs["denominator"].items()}
    numerators = [{int(k): Fraction(v) for k, v in row.items()} for row in inputs["numerators"]]
    if any(d <= 0 for d in denominator.values()) or any(row.keys() - denominator.keys() for row in numerators):
        raise ValueError("Invalid positive shared denominator")
    consequents = [tuple(row.get(k, 0) / denominator[k] for row in numerators) for k in exponents]
    return assess([(k,) for k in exponents], consequents)


def summarize(budgets):
    result = {}
    for rules, items in sorted(budgets.items()):
        result[str(rules)] = {
            "models": len(items),
            "unordered_pairs_per_model": rules * (rules + 1) // 2,
            "distinct_pair_sums_histogram": dict(sorted(Counter(str(i["distinct_pair_sums"]) for i in items).items())),
            "all_consequents_distinct": sum(i["distinct_consequents"] for i in items),
            "all_pair_sums_distinct": sum(i["sidon"] for i in items),
            "unrestricted_minimum_equals_rule_count": sum(i["minimum"] == rules for i in items),
        }
    return result


def audit(root=ROOT):
    fingerprint = hashlib.sha256()

    def read(path):
        raw = path.read_bytes()
        relative = path.relative_to(root).as_posix().encode("utf-8")
        fingerprint.update(relative + b"\0" + hashlib.sha256(raw).hexdigest().encode("ascii") + b"\n")
        return json.loads(raw)

    free = defaultdict(list)
    seen = set()
    free_paths = sorted((root / "results/uiuc_v6/evaluation").glob("*.json"))
    for path in free_paths:
        archive = read(path)
        for row in archive["results"]:
            if row["method"] != "free_gaussian_ridge":
                continue
            budget = row["budget"]
            if budget not in BUDGETS:
                raise ValueError(f"Unexpected rule budget in {path.name}: {budget}")
            for fold in row["folds"]:
                identity = (archive["propeller"], row["run"], fold["fold"], budget)
                if identity in seen:
                    raise ValueError(f"Duplicate selected model: {identity}")
                seen.add(identity)
                item = free_model(fold["diagnostics"]["model"])
                if item["rules"] != budget:
                    raise ValueError(f"Gate count disagrees with budget: {identity}")
                free[budget].append(item)

    teachers = defaultdict(list)
    teacher_paths = sorted((root / "results/uiuc_exact/records").glob("*.json"))
    for path in teacher_paths:
        item = lattice_teacher(read(path))
        teachers[item["rules"]].append(item)
    if not free or not teachers:
        raise ValueError("Missing frozen free-model or lattice-teacher archives")

    return {
        "scope": "Exact equality of the mathematical Gaussian TS map defined by each archived parameter set.",
        "free_models": {
            "source": "results/uiuc_v6/evaluation/*.json, free_gaussian_ridge, selected fold diagnostics.model",
            "source_files": len(free_paths),
            "distinct_propellers": len({p for p, _, _, _ in seen}),
            "distinct_runs": len({(p, r) for p, r, _, _ in seen}),
            "distinct_folds": len({(p, r, f) for p, r, f, _ in seen}),
            "by_rule_count": summarize(free),
        },
        "lattice_teachers": {
            "source": "results/uiuc_exact/records/*.json, input lattice tuple",
            "source_files": len(teacher_paths),
            "by_rule_count": summarize(teachers),
        },
        "inputs_sha256": fingerprint.hexdigest(),
        "digest_convention": "Free-model files followed by lattice files, each group sorted by path. For each file hash UTF-8 project-relative POSIX path, NUL, ASCII lowercase SHA-256 of raw file bytes, LF.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Save the replay as exact_results.json")
    mode.add_argument("--check", action="store_true", help="Compare the full replay with exact_results.json")
    args = parser.parse_args()
    result = audit()
    if args.check:
        if result != json.loads(REPORT.read_bytes()):
            raise SystemExit("FAIL: archive results or source fingerprints differ")
        print(f"PASS: archive counts, theorem conditions, and input digest match {REPORT.name}")
        return
    rendered = json.dumps(result, indent=2) + "\n"
    if args.write:
        REPORT.write_text(rendered, encoding="utf-8", newline="\n")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
