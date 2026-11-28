"""Replay dictionary-independent two-rule exclusions for three frozen UIUC teachers."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

from flint import ctx

from research.shared_budget import core
from research.shared_budget.baselines import scalar_problem
from research.shared_budget.verify import verify_record


HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "shared_budget"
FULL = PILOT / "results" / "full"
REPORT = HERE / "three_point_certificates.json"
CASES = (
    ("uiuc_01_ancf_9x5_0884od_4018", "0.05"),
    ("uiuc_03_ancf_9x5_0887od_6010", "0.05"),
    ("uiuc_05_apc29ff_9x5_kt1029_6014", "0.02"),
)
ADDITIONAL = (
    ("uiuc_02_ancf_9x5_0885od_5031", "0.01"),
    ("uiuc_04_apc29ff_9x5_kt1026_4007", "0.01"),
)
POINTS = ("0", "1/2", "1")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometric_lower_bounds(values):
    """Lower enclosures of the joint line-fit and each best constant error.

    Write T for the triangle of three scaled outputs. Twice its optimal
    L-infinity strip radius is the largest r with r [-1,1]^2 in T-T.
    The three pairs of facets of T-T have normals perpendicular to the
    triangle edges. The corresponding margins are |det| / ||edge||_1.
    """
    ab, ac, bc = [(b[0] - a[0], b[1] - a[1])
                  for a, b in itertools.combinations(values, 2)]
    area = abs(ab[0] * ac[1] - ab[1] * ac[0])
    edges = (ab, ac, bc)
    max_edge = max(core.upper(abs(x) + abs(y)) for x, y in edges)
    area_lower = max(Fraction(0), core.lower(area))
    joint = area_lower / (2 * max_edge) if max_edge else Fraction(0)
    scalar = [max(Fraction(0), *(core.lower(abs(edge[j])) / 2 for edge in edges))
              for j in range(2)]
    return joint, scalar


def replay_case(case, tolerance, checkpoint_file):
    checkpoint = json.loads(checkpoint_file.read_bytes())
    case_id = case["id"]
    expected = core.validate_problem(dict(case["problem"], tolerance=tolerance))
    protocol = case["protocol"]
    hashes = case["source_hashes"]
    raw_name = case_id.split("_", 2)[2] + ".txt"
    if (checkpoint["case_id"] != case_id or checkpoint["tolerance"] != tolerance
            or checkpoint["source_hashes"] != hashes
            or hashes[raw_name] != sha256(PILOT / "data" / "uiuc" / raw_name)
            or hashes["frozen_manifest"] != sha256(HERE.parents[1] / "experiments/data/uiuc/manifest.json")
            or core.fingerprint(protocol) != case["protocol_sha256"]
            or checkpoint["protocol_sha256"] != case["protocol_sha256"]
            or core.fingerprint(case["problem"]) != case["problem_sha256"]
            or core.fingerprint(case["problem"]["teacher"]) != protocol["saved_teacher_sha256"]
            or expected != checkpoint["joint"]["problem"]
            or expected["box"] != [["0", "1"]] or len(expected["scales"]) != 2):
        raise ValueError(f"Teacher, domain, response scaling or source binding failed for {case_id}")

    joint_record = checkpoint["joint"]
    independent = checkpoint["independent"]["records"]
    if len(independent) != 2:
        raise ValueError("Expected two scalar upper witnesses")
    records = [joint_record, *independent]
    for j, record in enumerate(records):
        if j and record["problem"] != scalar_problem(expected, j - 1):
            raise ValueError("Scalar witness uses a different teacher or tolerance")
        verify_record(record)  # Rebuild the full-domain partition including all leaf bounds.
    counts = [r["witness"]["rule_count"] for r in records]
    with ctx.workprec(192):
        samples = [[y / core.ball(s) for y, s in zip(
            core.model_value(expected["teacher"], [x]), expected["scales"])] for x in POINTS]
        joint_lower, scalar_lower = geometric_lower_bounds(samples)
        enclosures = [[[str(core.lower(y)), str(core.upper(y))] for y in row] for row in samples]
    if min(joint_lower, *scalar_lower) <= Fraction(tolerance):
        raise ValueError(f"Geometric lower bounds fail to exclude the smaller budgets for {case_id}")
    lower_counts = [3, 2, 2]
    if any(lo > hi for lo, hi in zip(lower_counts, counts)):
        raise ValueError("Geometric exclusion contradicts a full-domain witness")
    row = {
        "case_id": case_id, "tolerance": tolerance, "scales": expected["scales"],
        "problem_sha256": core.fingerprint(expected), "raw_source_sha256": hashes[raw_name],
        "protocol_sha256": core.fingerprint(protocol), "raw_teacher_sha256": protocol["saved_teacher_sha256"],
        "checkpoint": checkpoint_file.name, "checkpoint_sha256": sha256(checkpoint_file),
        "scaled_output_enclosures": enclosures,
        "joint_two_rule_error_lower": str(joint_lower),
        "scalar_one_rule_error_lower": list(map(str, scalar_lower)),
        "full_domain_error_upper_joint_and_scalars": [r["witness"]["certificate"]["upper_bound"] for r in records],
        "free_gaussian_rule_count_intervals_joint_and_scalars": list(map(list, zip(lower_counts, counts))),
    }
    if counts == lower_counts:
        row["unrestricted_zero_order_gaussian_minima_joint_and_scalars"] = counts
    return row


def build_report():
    inventory = FULL / "cases.json"
    cases = {case["id"]: case for case in json.loads(inventory.read_bytes())["cases"]}
    def replay_list(requests):
        return [replay_case(cases[name], eps, FULL / "checkpoints" /
                            f"{name}__eps_{eps.replace('.', 'p')}.json") for name, eps in requests]

    rows = replay_list(CASES)
    if any("unrestricted_zero_order_gaussian_minima_joint_and_scalars" not in row for row in rows):
        raise ValueError("Free Gaussian minima did not close in the three selected cases")
    return {
        "schema_version": 1, "precision_bits": 192, "inputs": list(POINTS),
        "scope": "Componentwise scaled uniform error to each frozen teacher on [0,1].",
        "output_order": ["joint", "C_T", "C_P"], "inventory_sha256": sha256(inventory),
        "cases": rows, "additional_bounds": replay_list(ADDITIONAL),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the regenerated certificate file")
    args = parser.parse_args()
    report = build_report()
    if args.write:
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    elif report != json.loads(REPORT.read_bytes()):
        raise ValueError("Saved three-point certificates differ from complete replay")
    for row in report["cases"] + report["additional_bounds"]:
        print(row["case_id"], row["tolerance"], float(Fraction(row["joint_two_rule_error_lower"])),
              row["free_gaussian_rule_count_intervals_joint_and_scalars"])


if __name__ == "__main__":
    main()
