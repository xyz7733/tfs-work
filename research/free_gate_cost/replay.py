"""Replay both routes and join certificates only when they refer to the same teacher."""

import json
from fractions import Fraction

from flint import ctx

from . import audit_exact, lower_B_scalar, rigidity, three_point, tri_search


def verify_selected_budgets():
    geometry = three_point.build_report()
    if geometry != json.loads(three_point.REPORT.read_bytes()):
        raise ValueError("Three-point evidence differs from the frozen report")
    with ctx.workprec(192):
        lower_B_scalar.execute(build=False)
    scalar_report = json.loads(lower_B_scalar.REPORT.read_bytes())
    scalar_cases = {case["id"]: case for case in scalar_report["cases"]}
    if set(scalar_cases) != set(tri_search.CASES):
        raise ValueError("Free scalar and joint evidence cover different cases")

    for row in sorted(geometry["cases"] + geometry["additional_bounds"], key=lambda r: r["case_id"]):
        name = row["case_id"]
        lo, hi = zip(*row["free_gaussian_rule_count_intervals_joint_and_scalars"])
        joint, thrust, power = hi
        if name in scalar_cases:
            candidate = json.loads((tri_search.HERE / f"triangle_candidates_{name}.json").read_bytes())
            scalar = scalar_cases[name]
            if not candidate["source_sha256"] == scalar["source_sha256"] == row["checkpoint_sha256"]:
                raise ValueError(f"{name}: source checkpoint mismatch")
            if candidate["problem_sha256"] != row["problem_sha256"]:
                raise ValueError(f"{name}: domain, tolerance, teacher or scaling mismatch")
            tri_search.replay(name, candidate)
            joint = candidate["witness"]["rule_count"]
            scalar_minima = []
            for lower, upper, result in zip(lo[1:], hi[1:], scalar["outputs"], strict=True):
                if "witness" in result:
                    upper = min(upper, result["witness"]["rule_count"])
                else:
                    # Replayed full cover excludes every two-rule scalar model.
                    lower = max(lower, 3)
                if lower != upper:
                    raise ValueError(f"{name}: scalar minimum is unresolved")
                scalar_minima.append(lower)
            thrust, power = scalar_minima
        elif tuple(lo) != tuple(hi):
            raise ValueError(f"{name}: original witnesses leave an open budget interval")
        if joint != lo[0] or Fraction(row["joint_two_rule_error_lower"]) <= Fraction(row["tolerance"]):
            raise ValueError(f"{name}: joint minimum is unresolved")
        yield name, row["tolerance"], joint, thrust, power


def main():
    exact = audit_exact.audit()
    if exact != json.loads(audit_exact.REPORT.read_bytes()):
        raise ValueError("Exact model audit differs from its archived result")
    audited = rigidity.audit()
    if audited != json.loads(rigidity.REPORT.read_bytes()):
        raise ValueError("Minimum-representation rigidity audit differs from its archived result")
    for budget, result in exact["free_models"]["by_rule_count"].items():
        if audited["by_rule_count"][budget]["all_rigidity_hypotheses_satisfied"] != result["unrestricted_minimum_equals_rule_count"]:
            raise ValueError(f"Exact rule-count and rigidity results differ at budget {budget}")
    rows = list(verify_selected_budgets())
    print(f"Verified exact rule count and rigidity on {audited['selected_fold_models']} fitted models.")
    print("Teacher / tolerance / free minimum (joint, thrust, power)")
    for name, tolerance, joint, thrust, power in rows:
        print(f"{name}  {tolerance}  ({joint}, {thrust}, {power})")


if __name__ == "__main__":
    main()
