"""M4: free shared rules with bounded consequents.

The published three-rule witnesses for curves 02 and 04 at 1 % relax two things at
once: the fixed dictionary of antecedents and the consequent bounds of the frozen
problem (the curve-04 witness has third-rule consequents near -122 and -179 training
standard deviations against bounds of 7.9 and 9.0). This experiment separates the
two relaxations. Antecedents (centers, widths, weights) stay free; consequents are
constrained by

* ``frozen_bounds``: |c_j| / s_j <= the frozen problem's bound B_j (the bound used by
  the fixed-dictionary solver), and
* ``training_range``: c_j / s_j inside the range of the measured training outputs,
  a stricter interpretability requirement.

A witness is reported only after a continuous Arb certificate on the whole interval
and an independent replay. A failed search is not a lower bound. The rule count k
of each cell is the certified free minimum from the census, so success at k closes
the minimum for the constrained class as well (the joint lower bounds of the census
hold for unrestricted consequents).
"""
from __future__ import annotations

import argparse
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from flint import ctx

from research.free_gate_cost.revision import common, guard

VARIANTS = ("frozen_bounds", "training_range")
PRIMARY = (("uiuc_02", "0.01"), ("uiuc_04", "0.01"))


def consequent_box(case, problem, variant):
    q = len(problem["scales"])
    if variant == "frozen_bounds":
        b = common.bounds_of(problem) * (1 - 1e-9)      # margin survives 15-digit rounding
        exact = ([-Q(v) for v in problem["consequent_bounds"]], [Q(v) for v in problem["consequent_bounds"]])
        return -b, b, exact
    if variant == "training_range":
        lows, highs = common.training_output_box(case, problem)
        lo, hi = np.array([float(v) for v in lows]), np.array([float(v) for v in highs])
        margin = 1e-9 * (hi - lo)
        return lo + margin, hi - margin, (lows, highs)
    if variant == "unbounded":
        return None, None, None
    raise ValueError(variant)


def inside_exact(model, problem, exact_box):
    if exact_box is None:
        return True
    lows, highs = exact_box
    for row in model["consequents"]:
        for c, s, lo, hi in zip(row, problem["scales"], lows, highs):
            value = Q(c) / Q(s)
            if value < lo or value > hi:
                return False
    return True


def published_witness(case_id):
    path = common.PACKAGE / f"triangle_candidates_{case_id}.json"
    return common.read_json(path)["witness"]["model"] if path.exists() else None


def run_cell(case_id, eps, variant, k, starts, seed, seconds, out_dir, offset=0):
    started = time.perf_counter()
    case = common.case_by_id(case_id)
    problem = common.problem_at(case, eps)
    q = len(problem["scales"])
    lower, upper, exact_box = consequent_box(case, problem, variant)
    y_fit = common.teacher_scaled(problem, common.FIT_GRID)
    y_dense = common.teacher_scaled(problem, common.GRID)
    params, grid_error, trace = common.fit_shared(
        y_fit, y_dense, k, lower=lower, upper=upper, starts=starts, seed=seed, loss="minimax",
        stop_below=0.85 * float(eps))
    record = {"case": case["id"], "epsilon": eps, "variant": variant, "rule_count": k,
              "fit_trace": trace, "fit_grid_error": grid_error,
              "search_failure_is_not_a_lower_bound": True, "rules_offset": offset}
    try:
        model = common.native_model(params, k, q, common.scales_of(problem))
    except (ArithmeticError, ValueError) as exc:
        record.update(status="NATIVE_CONVERSION_FAILED", reason=str(exc))
        return _finish(record, started, out_dir)
    record["model"] = model
    record["native_grid_error"] = common.sup_error(model, problem)
    record["consequents_inside_box_exact"] = inside_exact(model, problem, exact_box)
    data_box = common.training_output_box(case, problem)
    record["indicators"] = common.indicators(model, problem, data_box)
    if not record["consequents_inside_box_exact"]:
        record["status"] = "OUTSIDE_CONSEQUENT_BOX"
    elif record["native_grid_error"] > float(eps):
        record["status"] = "NOT_FOUND"
    else:
        bounds = problem["consequent_bounds"] if variant == "frozen_bounds" else None
        with ctx.workprec(192):
            summary, cert = common.certify(problem, model, consequent_bounds=bounds, seconds=seconds)
            record["certificate_at_tolerance"] = summary
            if summary["status"] == "CERTIFIED":
                record["status"] = "CERTIFIED"
                record["certificate"] = cert
                tight = common.tight_tolerance(record["native_grid_error"], eps)
                if tight < Q(eps):
                    s2, c2 = common.certify(problem, model, consequent_bounds=bounds, tolerance=tight,
                                            seconds=seconds)
                    record["certificate_tight"] = s2
                    if s2["status"] == "CERTIFIED":
                        record["certificate"] = c2
            else:
                record["status"] = "CERTIFICATE_" + summary["status"]
    return _finish(record, started, out_dir)


def _finish(record, started, out_dir):
    record["seconds"] = time.perf_counter() - started
    suffix = f"_k{record['rule_count']}" if record.get("rules_offset") else ""
    name = f"m4_{record['case'][:7]}_{record['epsilon']}_{record['variant']}{suffix}.json"
    common.write_json(Path(out_dir) / "m4" / name, record)
    keep = ("case", "epsilon", "variant", "rule_count", "rules_offset", "status", "native_grid_error", "seconds")
    out = {key: record.get(key) for key in keep}
    out["certified_upper"] = (record.get("certificate") or {}).get("upper_bound")
    out["indicators"] = (record.get("indicators") or {}).get("summary")
    return out


def cells(selection, offset=0):
    census = common.census_rows()
    if selection == "primary":
        wanted = PRIMARY
    else:
        wanted = [(c[:7], e) for (c, e) in census]
    out = []
    for prefix, eps in wanted:
        case_id = next(c for (c, e) in census if c.startswith(prefix) and e == eps)
        k = census[(case_id, eps)]["free_minima_joint_thrust_power"][0]
        out.append((case_id, eps, k + offset))
    return out


def summarize(results, out_dir, name="m4_summary"):
    rows = sorted((r for r in results.values() if "error" not in r),
                  key=lambda r: (r["case"], r["epsilon"], r["variant"], r["rule_count"]))
    published = {}
    for prefix, eps in PRIMARY:
        case = common.case_by_id(prefix)
        model = published_witness(case["id"])
        if model is not None:
            problem = common.problem_at(case, eps)
            published[case["id"]] = common.indicators(model, problem,
                                                      common.training_output_box(case, problem))["summary"]
    failures = {str(k): v["error"] for k, v in results.items() if "error" in v}
    common.write_json(Path(out_dir) / f"{name}.json",
                      {"environment": common.environment(), "rows": rows,
                       "published_unbounded_witness_indicators": published, "failures": failures})
    lines = ["# M4 bounded-consequent free-shape search", "",
             "| curve | eps | consequents | k | status | sampled err | certified upper | max abs c/B | min peak firing | never dominant |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ind = r.get("indicators") or {}
        lines.append(f"| {r['case'][:7]} | {r['epsilon']} | {r['variant']} | {r['rule_count']} | {r['status']} | "
                     f"{(r.get('native_grid_error') or float('nan')):.5f} | "
                     f"{(float(Q(r['certified_upper'])) if r.get('certified_upper') else float('nan')):.6f} | "
                     f"{ind.get('max_consequent_over_frozen_bound', float('nan')):.2f} | "
                     f"{ind.get('min_peak_normalized_firing', float('nan')):.3f} | {ind.get('rules_never_dominant', '')} |")
    lines += ["", "Published (unbounded) witnesses:"]
    for case_id, s in published.items():
        lines.append(f"- {case_id[:7]}: max |c|/B = {s['max_consequent_over_frozen_bound']:.2f}, "
                     f"min peak firing = {s['min_peak_normalized_firing']:.3f}, "
                     f"rules never dominant = {s['rules_never_dominant']}")
    if failures:
        lines += ["", "Task failures:"] + [f"- {k}: {v.splitlines()[0]}" for k, v in failures.items()]
    (Path(out_dir) / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cells", choices=("primary", "all"), default="primary")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        choices=VARIANTS + ("unbounded",))
    parser.add_argument("--starts", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--seconds", type=float, default=1800.0, help="certificate time limit")
    parser.add_argument("--workers", type=int, default=0, help="0 = from host headroom")
    parser.add_argument("--rules-offset", type=int, nargs="+", default=[0],
                        help="search k = census free minimum + offset (one task per offset)")
    parser.add_argument("--summary-name", default="m4_summary")
    args = parser.parse_args()
    tasks = [((case_id, eps, variant, k), (case_id, eps, variant, k, args.starts, args.seed, args.seconds,
                                           args.out, offset))
             for offset in args.rules_offset
             for case_id, eps, k in cells(args.cells, offset) for variant in args.variants]
    workers = args.workers or guard.default_workers(per_task_mib=600)
    print(f"{len(tasks)} tasks on {workers} workers", flush=True)
    results = guard.run_parallel(run_cell, tasks, workers, per_task_mib=600,
                                 log=lambda m: print(m, flush=True))
    summarize(results, args.out, args.summary_name)


if __name__ == "__main__":
    main()
