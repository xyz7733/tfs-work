"""Verify the complete six-curve, three-tolerance UIUC teacher census."""
import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

from flint import ctx

from research.free_gate_cost import lower_B_scalar as scalar, three_point, tri_search
from research.shared_budget import core, verify
from research.shared_budget.baselines import scalar_problem

HERE = Path(__file__).resolve().parent
REPORT = HERE / "census.json"
LEVELS = ("0.01", "0.02", "0.05")


def load_checkpoint(case, eps):
    key = case["id"]
    path = three_point.FULL / "checkpoints" / f"{key}__eps_{eps.replace('.', 'p')}.json"
    data = json.loads(path.read_bytes())
    expected = core.validate_problem(dict(case["problem"], tolerance=eps))
    if (data["case_id"] != key or data["tolerance"] != eps or expected != data["joint"]["problem"]
            or data["source_hashes"] != case["source_hashes"]
            or data["protocol_sha256"] != core.fingerprint(case["protocol"])):
        raise ValueError(f"Checkpoint and frozen protocol differ for {key} at {eps}")
    records = [data["joint"], *data["independent"]["records"]]
    if len(records) != 3 or expected["box"] != [["0", "1"]]:
        raise ValueError("Unexpected domain or output count")
    for channel, record in enumerate(records):
        if channel and record["problem"] != scalar_problem(expected, channel-1):
            raise ValueError("Scalar and joint inputs differ")
        verify.verify_record(record)
    return records, three_point.sha256(path)


def check_case(case):
    key = case["id"]
    base = case["problem"]
    raw = key.split("_",2)[-1]+".txt"
    hashes = case["source_hashes"]
    if (case["problem_sha256"] != core.fingerprint(base)
            or case["protocol_sha256"] != core.fingerprint(case["protocol"])
            or case["protocol"]["saved_teacher_sha256"] != core.fingerprint(base["teacher"])
            or hashes[raw] != three_point.sha256(three_point.PILOT / "data/uiuc" / raw)
            or hashes["frozen_manifest"] != three_point.sha256(three_point.HERE.parents[1] / "experiments/data/uiuc/manifest.json")):
        raise ValueError(f"Teacher, raw data or fold binding differs for {key}")
    samples = [[y/core.ball(s) for y,s in zip(core.model_value(base["teacher"], [x]), base["scales"], strict=True)]
               for x in three_point.POINTS]
    joint_lb, scalar_lbs = three_point.geometric_lower_bounds(samples)
    return joint_lb, scalar_lbs


def scalar_evidence(case, j):
    key = case["id"]
    path = HERE / f"scalar_{key[:7]}_{j}.json"
    data = json.loads(path.read_bytes())
    base = scalar_problem(core.validate_problem(case["problem"]), j)
    if (data["id"] != key or data["coordinate"] != j or data["box"] != base["box"]
            or data["scale"] != base["scales"] or data["teacher_sha256"] != core.fingerprint(base["teacher"])):
        raise ValueError("Free scalar proof uses different target, scale, domain or coordinate")
    uppers, lowers = [], []
    for item in data["upper"]:
        p = core.validate_problem(dict(base, tolerance=item["epsilon"]))
        w = item["witness"]
        if w["rule_count"] != 2:
            raise ValueError("Wrong scalar witness size")
        verify._verify_upper(scalar.on_candidate_bank(p, w["model"]), w)
        uppers.append(Q(w["certificate"]["upper_bound"]))
    for item in data["lower"]:
        p = core.validate_problem(dict(base, tolerance=item["epsilon"]))
        scalar.check_cover(scalar.normalized_envelopes(p), item["leaves"])
        lowers.append(Q(item["epsilon"]))
    return uppers, lowers, three_point.sha256(path)


def census():
    case_path = three_point.FULL / "cases.json"
    cases = [c for c in json.loads(case_path.read_bytes())["cases"] if c["id"].startswith("uiuc_")]
    if sorted(c["id"].split("_")[1] for c in cases) != ["01","02","03","04","05","06"]:
        raise ValueError("Incomplete six-curve census")
    rows = []
    for case in cases:
        case_id = case["id"]
        joint_lb, scalar_lbs = check_case(case)
        scalar_certs = [scalar_evidence(case,j) for j in range(2)]
        free_joint = None
        if case_id in tri_search.CASES:
            record = json.loads((tri_search.HERE / f"triangle_candidates_{case_id}.json").read_bytes())
            tri_search.replay(case_id, record)
            if record["problem_sha256"] != core.fingerprint(core.validate_problem(dict(case["problem"], tolerance="0.01"))):
                raise ValueError("Free joint witness source differs")
            free_joint = Q(record["witness"]["certificate"]["upper_bound"])
        for eps in LEVELS:
            tol = Q(eps)
            records, source_hash = load_checkpoint(case, eps)
            old = [r["U"] for r in records]
            if any(r["L"] != r["U"] for r in records):
                raise ValueError("A declared finite-dictionary minimum is not exact")
            lo = [2 if max(scalar_lbs) > tol else 1, *[2 if e>tol else 1 for e in scalar_lbs]]
            if joint_lb > tol:
                lo[0] = 3
            hi = old.copy()
            if free_joint is not None and free_joint <= tol:
                hi[0] = min(hi[0],3)
            for j, (uppers, lowers, _) in enumerate(scalar_certs,1):
                if any(e <= tol for e in uppers):
                    hi[j] = min(2,hi[j])
                if any(e >= tol for e in lowers):
                    lo[j] = max(3,lo[j])
            lo[0] = max(lo)  # Projection of any joint model keeps each scalar feasible.
            if lo != hi:
                raise ValueError(f"{case_id}/{eps} has unclosed intervals {lo} to {hi}")
            rows.append({"case":case_id,"epsilon":eps,"fixed_minima_joint_thrust_power":old,
                         "free_minima_joint_thrust_power":lo, "shared_surplus":lo[0]-max(lo[1:]),
                         "joint_two_rule_strip_error_lower":str(joint_lb),
                         "scalar_one_rule_error_lower":list(map(str,scalar_lbs)),
                         "checkpoint_sha256":source_hash,
                         "additional_scalar_proof_sha256":[r[2] for r in scalar_certs]})
    return {"schema":1, "inventory_sha256":three_point.sha256(case_path),
            "ordered_outputs":["joint","thrust","power"], "tolerances":list(LEVELS),
            "curve_tolerance_pairs":len(rows),"strict_shared_surplus":sum(r["shared_surplus"]>0 for r in rows),
            "rows":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save recomputed summary")
    with ctx.workprec(192):
        report = census()
    if parser.parse_args().write:
        REPORT.write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")
    elif report != json.loads(REPORT.read_bytes()):
        raise ValueError("Census differs from the saved results")
    for row in report["rows"]:
        print(row["case"], row["epsilon"], row["free_minima_joint_thrust_power"])
    print(report["strict_shared_surplus"], "of", len(report["rows"]), "strict sharing surcharges")
