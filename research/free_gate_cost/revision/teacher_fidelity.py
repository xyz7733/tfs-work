"""M5: how well each frozen teacher fits the measurements, and data-level exclusions.

1. Teacher error at every measured row, split into the frozen train/validation/test
   roles, in units of the training standard deviation. Errors are Arb enclosures of
   the exact-decimal teacher at the exact normalized inputs, so the reported maxima
   are rigorous upper bounds.
2. Data-level joint exclusion: the outputs of any two shared rules (any membership
   shapes) lie on a line, so if three measured points are farther than eps from
   every line in the scaled L-infinity sense, no two-rule shared model fits the
   measurements within eps. The strip radius D / (2 L) is computed exactly over all
   triples of rows, and separately over the training rows only.
"""
from __future__ import annotations

import argparse
import itertools
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from flint import ctx

from research.shared_budget import core
from research.free_gate_cost.revision import common


def strip_radius(p1, p2, p3):
    """Exact optimal L-infinity strip half-width of three points in the plane."""
    ab = (p2[0] - p1[0], p2[1] - p1[1])
    ac = (p3[0] - p1[0], p3[1] - p1[1])
    bc = (p3[0] - p2[0], p3[1] - p2[1])
    det = abs(ab[0] * ac[1] - ab[1] * ac[0])
    longest = max(abs(e[0]) + abs(e[1]) for e in (ab, ac, bc))
    return det / (2 * longest) if longest else Q(0)


def best_triple(points, labels):
    best = (Q(-1), None)
    for (i, a), (j, b), (k, c) in itertools.combinations(list(zip(labels, points)), 3):
        r = strip_radius(a, b, c)
        if r > best[0]:
            best = (r, (i, j, k))
    return best


def teacher_errors(case, problem):
    rows = common.raw_rows(case)
    roles = common.splits(case)
    scales = [Q(s) for s in problem["scales"]]
    per_row = []
    with ctx.workprec(192):
        for index, row in enumerate(rows):
            x = common.normalized_input(case, row[0])
            values = core.model_value(problem["teacher"], [x])
            errors = [(v - core.ball(y)) / core.ball(s) for v, y, s in zip(values, row[1:3], scales)]
            per_row.append({"row": index, "J": str(row[0]), "x": float(x),
                            "abs_error_upper": [core.abs_upper(e) for e in errors],
                            "error_mid": [float(e.mid()) for e in errors]})
    role_of = {i: role for role, idx in roles.items() for i in idx}
    summary = {}
    for role in ("train", "validation", "test"):
        chosen = [r for r in per_row if role_of[r["row"]] == role]
        summary[role] = {
            "rows": len(chosen),
            "max_abs_error_upper": [str(max(r["abs_error_upper"][j] for r in chosen)) for j in range(2)],
            "max_abs_error": [float(max(r["abs_error_upper"][j] for r in chosen)) for j in range(2)],
            "rms_error": [float(np.sqrt(np.mean([r["error_mid"][j] ** 2 for r in chosen]))) for j in range(2)]}
    held = [r for r in per_row if role_of[r["row"]] != "train"]
    summary["held_out_max_abs_error"] = [float(max(r["abs_error_upper"][j] for r in held)) for j in range(2)]
    for r in per_row:
        r["role"] = role_of[r["row"]]
        r["abs_error_upper"] = [float(v) for v in r["abs_error_upper"]]
    return summary, per_row


def scale_check(case, problem):
    rows = common.raw_rows(case)
    train = np.array([[float(rows[i][1]), float(rows[i][2])] for i in common.splits(case)["train"]])
    scales = common.scales_of(problem)
    return {"frozen_scales": scales, "train_std_ddof0": train.std(axis=0, ddof=0),
            "train_std_ddof1": train.std(axis=0, ddof=1)}


def data_exclusions(case, problem):
    rows = common.raw_rows(case)
    scales = [Q(s) for s in problem["scales"]]
    points = [(r[1] / scales[0], r[2] / scales[1]) for r in rows]
    labels = list(range(len(rows)))
    train = common.splits(case)["train"]
    all_radius, all_triple = best_triple(points, labels)
    tr_radius, tr_triple = best_triple([points[i] for i in train], train)
    half_range = [(max(p[j] for p in points) - min(p[j] for p in points)) / 2 for j in range(2)]
    out = {"all_rows": {"rows": len(rows), "two_rule_shared_error_lower": str(all_radius),
                        "two_rule_shared_error_lower_float": float(all_radius), "triple": all_triple},
           "training_rows": {"rows": len(train), "two_rule_shared_error_lower": str(tr_radius),
                             "two_rule_shared_error_lower_float": float(tr_radius), "triple": tr_triple},
           "one_rule_scalar_error_lower": [float(v) for v in half_range]}
    out["excludes_two_shared_rules_at"] = {
        eps: {"all_rows": all_radius > Q(eps), "training_rows": tr_radius > Q(eps)} for eps in common.LEVELS}
    return out


def run(out_dir):
    started = time.perf_counter()
    report = {"environment": common.environment(), "cases": []}
    for case in common.load_cases():
        problem = common.problem_at(case, "0.01")
        summary, per_row = teacher_errors(case, problem)
        report["cases"].append({"case": case["id"], "teacher_error": summary,
                                "scale_check": scale_check(case, problem),
                                "data_level": data_exclusions(case, problem), "rows": per_row})
    report["seconds"] = time.perf_counter() - started
    common.write_json(Path(out_dir) / "m5_teacher_fidelity.json", report)
    lines = ["# M5 teacher fidelity and data-level exclusions", "",
             "Errors in training-std units; maxima are Arb upper bounds.", "",
             "| curve | train max (T, P) | val max (T, P) | test max (T, P) | data strip lower, all rows | training rows | excludes 2 shared rules at |",
             "|---|---|---|---|---|---|---|"]
    for row in report["cases"]:
        e, d = row["teacher_error"], row["data_level"]
        fmt = lambda v: f"{v[0]:.4f}, {v[1]:.4f}"
        excl = ", ".join(eps for eps, flags in d["excludes_two_shared_rules_at"].items() if flags["all_rows"]) or "none"
        lines.append(f"| {row['case'][:7]} | {fmt(e['train']['max_abs_error'])} | {fmt(e['validation']['max_abs_error'])}"
                     f" | {fmt(e['test']['max_abs_error'])} | {d['all_rows']['two_rule_shared_error_lower_float']:.4f}"
                     f" | {d['training_rows']['two_rule_shared_error_lower_float']:.4f} | {excl} |")
    (Path(out_dir) / "m5_teacher_fidelity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    run(parser.parse_args().out)
