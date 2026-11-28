"""M6: rule-reduction heuristics against the certified minima.

Each heuristic reduces or fits a shared (two-output) Gaussian TS model to the frozen
teacher. For every tolerance the smallest rule count whose sampled error meets the
tolerance is certified on the whole interval with the same Arb procedure as the
paper's witnesses, and compared with the certified free minimum and the
fixed-dictionary minimum of the census. A heuristic can only bound the minimum from
above; the table shows by how much each one overshoots.

Methods
  forward_teacher   greedy forward selection among the teacher's six antecedents,
                    least-squares consequents of the renormalized subset
                    (OLS-type selection, cf. Wang and Mendel 1992)
  backward_teacher  greedy backward elimination from the six teacher rules
  forward_pool      greedy forward selection from a 33-shape pool
                    (centers 0, 0.1, ..., 1; precisions 9/4, 9, 36), up to 8 rules
  merge             similarity-based merging of the most similar pair (Jaccard
                    similarity of the membership functions, cf. Setnes et al. 1998),
                    support-preserving Gaussian merge, least-squares consequents
  merge_tuned       merge, then least-squares tuning of all antecedent and consequent
                    parameters (gradient tuning in place of the genetic tuning of
                    Roubos and Setnes 2001)
  l2_free           k free Gaussian rules trained by multi-start least squares, the
                    usual TS training objective
  svd_rank          rank of a truncated SVD of the sampled firing-strength matrix
                    (cf. Yam et al. 1999); reference only, its basis functions are
                    neither Gaussian nor certified
"""
from __future__ import annotations

import argparse
import itertools
import math
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from flint import ctx

from research.free_gate_cost.revision import common, guard

METHODS = ("forward_teacher", "backward_teacher", "forward_pool", "merge", "merge_tuned",
           "l2_free", "svd_rank")
MAX_RULES = 8


def fmt(v):
    return format(float(v), ".15g")


def shape(center, precision):
    return {"center": [center if isinstance(center, str) else fmt(center)],
            "precision": [[precision if isinstance(precision, str) else fmt(precision)]]}


def membership(shapes, weights, x=common.GRID):
    c = np.array([float(Q(s["center"][0])) for s in shapes])
    p = np.array([float(Q(s["precision"][0][0])) for s in shapes])
    w = np.array([float(Q(v)) for v in weights])
    return w[None, :] * np.exp(-p[None, :] * (x[:, None] - c[None, :]) ** 2 / 2)


def ls_subset(shapes, weights, y):
    """Least-squares consequents of the renormalized subset model; returns (C, sup, l2)."""
    mu = membership(shapes, weights)
    phi = mu / mu.sum(axis=1, keepdims=True)
    cons = np.linalg.lstsq(phi, y, rcond=None)[0]
    resid = phi @ cons - y
    return cons, float(np.max(np.abs(resid))), float(np.sqrt(np.mean(resid ** 2)))


def greedy_forward(pool, y, max_rules):
    chosen, path = [], []
    while len(chosen) < min(max_rules, len(pool)):
        best = None
        for i in range(len(pool)):
            if i in chosen:
                continue
            trial = chosen + [i]
            cons, sup, l2 = ls_subset([pool[j] for j in trial], ["1"] * len(trial), y)
            if best is None or l2 < best[0]:
                best = (l2, i, cons, sup)
        chosen.append(best[1])
        path.append({"indices": list(chosen), "shapes": [pool[j] for j in chosen],
                     "weights": ["1"] * len(chosen), "consequents": best[2], "sup": best[3], "l2": best[0]})
    return path


def greedy_backward(shapes, weights, y):
    current = list(range(len(shapes)))
    cons, sup, l2 = ls_subset(shapes, weights, y)
    path = [{"indices": list(current), "shapes": list(shapes), "weights": list(weights),
             "consequents": cons, "sup": sup, "l2": l2}]
    while len(current) > 1:
        best = None
        for i in current:
            trial = [j for j in current if j != i]
            c, s, l = ls_subset([shapes[j] for j in trial], [weights[j] for j in trial], y)
            if best is None or l < best[0]:
                best = (l, trial, c, s)
        current = best[1]
        path.append({"indices": list(current), "shapes": [shapes[j] for j in current],
                     "weights": [weights[j] for j in current], "consequents": best[2],
                     "sup": best[3], "l2": best[0]})
    return path[::-1]


def similarity_merge(shapes, y):
    """Merge the most similar pair until one rule is left (support-preserving merge)."""
    c = [float(Q(s["center"][0])) for s in shapes]
    sig = [1 / math.sqrt(float(Q(s["precision"][0][0]))) for s in shapes]
    path = []
    while True:
        current = [shape(ci, 1 / si ** 2) for ci, si in zip(c, sig)]
        cons, sup, l2 = ls_subset(current, ["1"] * len(current), y)
        path.append({"shapes": current, "weights": ["1"] * len(current), "consequents": cons,
                     "sup": sup, "l2": l2})
        if len(c) == 1:
            break
        mu = membership(current, ["1"] * len(current))
        best = None
        for i, j in itertools.combinations(range(len(c)), 2):
            s = np.minimum(mu[:, i], mu[:, j]).sum() / np.maximum(mu[:, i], mu[:, j]).sum()
            if best is None or s > best[0]:
                best = (s, i, j)
        _, i, j = best
        lo = min(c[i] - 2 * sig[i], c[j] - 2 * sig[j])
        hi = max(c[i] + 2 * sig[i], c[j] + 2 * sig[j])
        merged_c, merged_s = (lo + hi) / 2, (hi - lo) / 4
        c = [v for t, v in enumerate(c) if t not in (i, j)] + [merged_c]
        sig = [v for t, v in enumerate(sig) if t not in (i, j)] + [merged_s]
        order = np.argsort(c)
        c, sig = [c[t] for t in order], [sig[t] for t in order]
    return path[::-1]


def gate_from_native(shapes, weights):
    """Scores in t = 2x - 1 of log w_i - P_i (x - c_i)^2 / 2, relative to the last rule."""
    c = np.array([float(Q(s["center"][0])) for s in shapes])
    p = np.array([float(Q(s["precision"][0][0])) for s in shapes])
    lw = np.log([float(Q(v)) for v in weights])
    d = 1 - 2 * c
    scores = np.column_stack((-p / 8, -p * d / 4, -p * d ** 2 / 8 + lw))
    return scores[:-1] - scores[-1]


def tuned(entry, y_fit, y_dense, q, scales, seed):
    k = len(entry["shapes"])
    if k == 1:
        return entry
    init = np.r_[gate_from_native(entry["shapes"], entry["weights"]).ravel(), np.ravel(entry["consequents"])]
    params, sup, _ = common.fit_shared(y_fit, y_dense, k, starts=0, seed=seed, loss="l2", init_params=init)
    model = common.native_model(params, k, q, scales)
    return {"model": model, "sup": sup}


def svd_rank_errors(problem, y):
    teacher = problem["teacher"]
    phi = common.firing(teacher, common.GRID)
    cons = common.model_arrays(teacher)[3] / common.scales_of(problem)[None, :]
    u, s, vt = np.linalg.svd(phi, full_matrices=False)
    errors = []
    for r in range(1, len(s) + 1):
        approx = (u[:, :r] * s[:r]) @ vt[:r] @ cons
        errors.append(float(np.max(np.abs(approx - y))))
    return errors


def pool_shapes():
    return [shape(f"{i}/10", p) for i in range(11) for p in ("9/4", "9", "36")]


def method_models(method, problem, seed, starts):
    """Return [(k, model or None, sampled sup error)] in increasing k."""
    scales = common.scales_of(problem)
    q = len(scales)
    y = common.teacher_scaled(problem, common.GRID)
    y_fit = common.teacher_scaled(problem, common.FIT_GRID)
    teacher = problem["teacher"]
    build = lambda e: common.model_from_parts(e["shapes"], e["weights"], e["consequents"], scales)
    if method == "forward_teacher":
        return [(len(e["shapes"]), build(e), e["sup"]) for e in greedy_forward(teacher["shapes"], y, 6)]
    if method == "backward_teacher":
        return [(len(e["shapes"]), build(e), e["sup"])
                for e in greedy_backward(teacher["shapes"], teacher["weights"], y)]
    if method == "forward_pool":
        return [(len(e["shapes"]), build(e), e["sup"]) for e in greedy_forward(pool_shapes(), y, MAX_RULES)]
    if method == "merge":
        return [(len(e["shapes"]), build(e), e["sup"]) for e in similarity_merge(teacher["shapes"], y)]
    if method == "merge_tuned":
        out = []
        for e in similarity_merge(teacher["shapes"], y):
            k = len(e["shapes"])
            if k == 1:
                out.append((1, build(e), e["sup"]))
                continue
            t = tuned(e, y_fit, y, q, scales, seed)
            model = t["model"]
            out.append((k, model, common.sup_error(model, problem)))
        return out
    if method == "l2_free":
        out = []
        for k in range(2, 7):
            params, _, _ = common.fit_shared(y_fit, y, k, starts=starts, seed=seed + k, loss="l2")
            model = common.native_model(params, k, q, scales)
            out.append((k, model, common.sup_error(model, problem)))
        return out
    if method == "svd_rank":
        return [(r, None, e) for r, e in enumerate(svd_rank_errors(problem, y), 1)]
    raise ValueError(method)


def run_curve(case_id, method, seed, starts, seconds, out_dir):
    started = time.perf_counter()
    case = common.case_by_id(case_id)
    census = common.census_rows()
    base = common.problem_at(case, common.LEVELS[0])
    models = method_models(method, base, seed, starts)
    record = {"case": case["id"], "method": method,
              "sampled_error_by_rules": [{"rules": k, "sup": e} for k, _, e in models], "tolerances": {}}
    for eps in common.LEVELS:
        problem = common.problem_at(case, eps)
        row = census[(case["id"], eps)]
        entry = {"certified_free_minimum": row["free_minima_joint_thrust_power"][0],
                 "fixed_dictionary_minimum": row["fixed_minima_joint_thrust_power"][0]}
        feasible = [(k, m, e) for k, m, e in models if e <= float(eps)]
        if not feasible:
            entry.update(status="NO_COUNT_MEETS_TOLERANCE", rules=None)
        elif method == "svd_rank":
            entry.update(status="SAMPLED_ONLY", rules=feasible[0][0], sampled_error=feasible[0][2])
        else:
            entry["status"] = "UNCERTIFIED"
            for k, model, err in feasible[:3]:
                with ctx.workprec(192):
                    summary, _ = common.certify(problem, model, seconds=seconds, replay=False)
                attempt = {"rules": k, "sampled_error": err, "certificate": summary,
                           "indicators": common.indicators(model, problem)["summary"]}
                entry.setdefault("attempts", []).append(attempt)
                if summary["status"] == "CERTIFIED":
                    entry.update(status="CERTIFIED", rules=k, certified_upper=summary["upper_bound"],
                                 model=model, indicators=attempt["indicators"])
                    break
        if entry.get("rules") is not None:
            entry["excess_over_certified_minimum"] = entry["rules"] - entry["certified_free_minimum"]
        record["tolerances"][eps] = entry
    record["seconds"] = time.perf_counter() - started
    common.write_json(Path(out_dir) / "m6" / f"m6_{case['id'][:7]}_{method}.json", record)
    return {"case": case["id"], "method": method,
            "tolerances": {eps: {k: v for k, v in e.items() if k not in ("model", "attempts")}
                           for eps, e in record["tolerances"].items()},
            "seconds": record["seconds"]}


def summarize(results, out_dir):
    rows = [r for r in results.values() if "error" not in r]
    failures = {str(k): v["error"] for k, v in results.items() if "error" in v}
    common.write_json(Path(out_dir) / "m6_summary.json",
                      {"environment": common.environment(), "rows": rows, "failures": failures})
    lines = ["# M6 rule-reduction heuristics vs certified minima", "",
             "Entries: rules reached by the method (certified unless marked s = sampled only); "
             "'-' = no count up to the method's maximum meets the tolerance.", ""]
    header = "| curve | eps | free min | fixed min | " + " | ".join(METHODS) + " |"
    lines += [header, "|" + "---|" * (4 + len(METHODS))]
    table = {(r["case"], r["method"]): r for r in rows}
    for case in common.load_cases():
        for eps in common.LEVELS:
            cells, ref = [], None
            for method in METHODS:
                r = table.get((case["id"], method))
                if r is None:
                    cells.append("fail")
                    continue
                e = r["tolerances"][eps]
                ref = e
                if e.get("rules") is None:
                    cells.append("-")
                elif e["status"] == "CERTIFIED":
                    cells.append(str(e["rules"]))
                elif e["status"] == "SAMPLED_ONLY":
                    cells.append(f"{e['rules']}s")
                else:
                    cells.append(f"{e['rules']}?")
            if ref is None:
                continue
            lines.append(f"| {case['id'][:7]} | {eps} | {ref['certified_free_minimum']} | "
                         f"{ref['fixed_dictionary_minimum']} | " + " | ".join(cells) + " |")
    if failures:
        lines += ["", "Task failures:"] + [f"- {k}: {v.splitlines()[0]}" for k, v in failures.items()]
    (Path(out_dir) / "m6_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--seconds", type=float, default=900.0, help="certificate time limit")
    parser.add_argument("--workers", type=int, default=0, help="0 = from host headroom")
    args = parser.parse_args()
    tasks = [((case["id"], method), (case["id"], method, args.seed, args.starts, args.seconds, args.out))
             for case in common.load_cases() for method in args.methods]
    workers = args.workers or guard.default_workers(per_task_mib=600)
    print(f"{len(tasks)} tasks on {workers} workers", flush=True)
    results = guard.run_parallel(run_curve, tasks, workers, per_task_mib=600,
                                 log=lambda m: print(m, flush=True))
    summarize(results, args.out)


if __name__ == "__main__":
    main()
