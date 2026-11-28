"""Pilot for merging Gaussian TS rules while preserving grouped firing strengths.

The floating-point LP proposes a fit and a dual. Exact rational identities and
outward-rounded Arb evaluations certify the bounds logged in the result.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

import numpy as np
from flint import arb, ctx
from scipy.optimize import linprog
from scipy.special import logsumexp, softmax

from research.free_gate_cost.revision import baselines_rr, common
from research.shared_budget.core import abs_upper, ball, fingerprint, lower, upper

INTERVALS = 128
POINTS = tuple(Q(i, INTERVALS) for i in range(INTERVALS + 1))
GRID = np.linspace(0.0, 1.0, INTERVALS + 1)
FEATURES = common.basis(GRID)
ABS_TOL = Q(1, 50)
OUTPUT_TOL = Q(1, 100)


def score_rules(model):
    """Each native score in t=2x-1 is a quadratic plus log(weight)."""
    rules = []
    for shape, w in zip(model["shapes"], model["weights"]):
        offset = 1 - 2 * Q(shape["center"][0])
        p = Q(shape["precision"][0][0])
        rules.append(((-p / 8, -p * offset / 4, -p * offset**2 / 8), Q(w)))
    return rules


def grouped_logs(rules, groups):
    coefficients, weights = zip(*rules)
    scores = FEATURES @ np.array(coefficients, float).T + np.log(np.array(weights, float))
    return np.column_stack([logsumexp(scores[:, group], axis=1) for group in groups])


def logs_at(rules, groups, x):
    t = 2 * x - 1
    masses = [ball(w) * ball((a * t + b) * t + c).exp() for (a, b, c), w in rules]
    return [sum((masses[j] for j in group), arb(0)).log() for group in groups]


def propose_fit(logs, pairs):
    """Sampled minimax fit of all pairwise log ratios using a common score vector."""
    groups = logs.shape[1]
    design = np.zeros((len(POINTS), len(pairs), groups, 3))
    for k, (g, h) in enumerate(pairs):
        design[:, k, g, :] = FEATURES
        design[:, k, h, :] = -FEATURES
    design = design[:, :, :-1, :].reshape(len(POINTS) * len(pairs), -1)
    target = (logs[:, [g for g, _ in pairs]] - logs[:, [h for _, h in pairs]]).ravel()
    objective = np.r_[np.zeros(design.shape[1]), 1.0]
    lp = linprog(
        objective, A_ub=np.column_stack((np.vstack((design, -design)), -np.ones(2 * len(target)))),
        b_ub=np.r_[target, -target], bounds=[(None, None)] * design.shape[1] + [(0, None)],
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    first, second = np.split(lp.ineqlin.marginals, 2)
    dual = {}
    for row in np.flatnonzero(first - second):
        j, k = divmod(int(row), len(pairs))
        dual[(j, *pairs[k])] = Q(format(first[row] - second[row], ".12g"))
    scores = [[Q(format(v, ".15g")) for v in row] for row in lp.x[:-1].reshape(-1, 3)]
    return scores + [[Q(0)] * 3], dual


def dual_bound(dual, logs):
    """Repair floating-point stationarity at -1, 0 and 1, then certify it exactly."""
    groups = len(logs[0])

    def moments():
        result = [[Q(0)] * 3 for _ in range(groups)]
        for (j, g, h), v in dual.items():
            t = 2 * POINTS[j] - 1
            for k, feat in enumerate((t*t, t, Q(1))):
                result[g][k] += v * feat
                result[h][k] -= v * feat
        return result

    for g, (a, b, c) in enumerate(moments()[:-1]):
        for j, fix in ((0, (b-a)/2), (INTERVALS//2, a-c), (INTERVALS, (-a-b)/2)):
            key = (j, g, groups - 1)
            dual[key] = dual.get(key, Q(0)) + fix
    if any(v for row in moments() for v in row):
        raise ArithmeticError("The repaired dual must annihilate all quadratic scores")
    norm = max(Q(1), sum(map(abs, dual.values())))
    dual = {k: v/norm for k, v in dual.items() if v}
    value = sum((ball(v) * (logs[j][g] - logs[j][h]) for (j, g, h), v in dual.items()), arb(0))
    return max(Q(0), lower(value)), [[j, g, h, str(v)] for (j, g, h), v in sorted(dual.items())]


def upper_bound(rules, groups, scores, logs, pairs):
    """Combine certified point residuals and the quadratic interpolation remainder."""
    curvature = []
    for group in groups:
        gs = [rules[i][0] for i in group]
        slope_endpoints = [b + sign*2*a for a, b, _ in gs for sign in (-1, 1)]
        spread = max(slope_endpoints) - min(slope_endpoints)
        second = [2*a for a, _, _ in gs]
        curvature.append((min(second), max(second) + spread**2/4))
    # A singleton has no variance of slopes, even if its slope varies with t.
    for g, group in enumerate(groups):
        if len(group) == 1:
            second = 2 * rules[group[0]][0][0]
            curvature[g] = (second, second)
    result = Q(0)
    for g, h in pairs:
        a, b, c = [u-v for u, v in zip(scores[g], scores[h])]
        lo = curvature[g][0] - curvature[h][1] - 2*a
        hi = curvature[g][1] - curvature[h][0] - 2*a
        point_max = Q(0)
        for x, log in zip(POINTS, logs):
            t = 2*x - 1
            point_max = max(point_max, abs_upper(log[g] - log[h] - ball((a*t+b)*t+c)))
        result = max(result, point_max + max(abs(lo), abs(hi)) / (2 * INTERVALS**2))
    return result


def absolute_exclusion(logs_float, logs, pairs, eps):
    """Search four-point contrasts and verify one using absolute activation bands."""
    grades = softmax(logs_float, axis=1)
    step = np.arange(1, INTERVALS // 3 + 1)
    starts, gaps = np.where(np.arange(INTERVALS + 1)[:, None] + 3 * step <= INTERVALS)
    stencils = starts[:, None] + step[gaps, None] * np.arange(4)
    weights = np.array([-1, 3, -3, 1])
    best = (0.0, None)
    epsilon = float(eps)
    for g, h in pairs:
        p, q = grades[:, g], grades[:, h]
        log_lo = np.full(len(p), -np.inf)
        log_hi = np.full(len(p), np.inf)
        good_g, good_h = p > epsilon, q > epsilon
        log_lo[good_g] = np.log(p[good_g] - epsilon) - np.log(q[good_g] + epsilon)
        log_hi[good_h] = np.log(p[good_h] + epsilon) - np.log(q[good_h] - epsilon)
        for sign in (-1, 1):
            signed = sign * weights
            bands = np.where(signed > 0, log_lo[stencils], log_hi[stencils])
            margins = bands @ signed
            j = int(np.argmax(margins))
            if margins[j] > best[0]:
                best = (margins[j], (g, h, list(map(int, stencils[j])), list(map(int, signed))))
    if best[1] is None:
        return None
    g, h, points, coeffs = best[1]
    if any(sum(c * POINTS[j]**degree for j, c in zip(points, coeffs)) != 0 for degree in range(3)):
        raise ArithmeticError("Invalid four-point contrast")
    margin = arb(0)
    for j, c in zip(points, coeffs):
        masses = [v.exp() for v in logs[j]]
        denom = sum(masses, arb(0))
        p, q = masses[g]/denom, masses[h]/denom
        a, b = (p-ball(eps), q+ball(eps)) if c > 0 else (p+ball(eps), q-ball(eps))
        if not a > 0 or not b > 0:
            return None
        margin += c * (a/b).log()
    if lower(margin) <= 0:
        return None
    return {"tolerance": str(eps), "blocks": [g, h], "grid_indices": points,
            "coefficients": coeffs, "margin_lower": str(lower(margin))}


def assess(rules, groups):
    pairs = list(combinations(range(len(groups)), 2))
    logs_float = grouped_logs(rules, groups)
    logs = [logs_at(rules, groups, x) for x in POINTS]
    scores, dual = propose_fit(logs_float, pairs)
    lb, dual = dual_bound(dual, logs)
    ub = upper_bound(rules, groups, scores, logs, pairs)
    if lb > ub:
        raise ArithmeticError("Inconsistent certified bounds")
    return {
        "blocks": groups,
        "projective_lower": str(lb), "projective_upper": str(ub),
        "fit_scores": [[str(c) for c in row] for row in scores], "dual": dual,
        "absolute_exclusion": absolute_exclusion(logs_float, logs, pairs, ABS_TOL),
    }


def output_witness(problem, groups, result):
    """Fit the same number of rules to the reference output and certify its error."""
    k, q = len(groups), len(problem["scales"])
    scales = common.scales_of(problem)
    gate = np.array([[float(Q(v)) for v in row] for row in result["fit_scores"][:-1]])
    target_fit = common.teacher_scaled(problem, common.FIT_GRID)
    target_dense = common.teacher_scaled(problem, common.GRID)
    firing = common.gate_weights(gate, common.basis(common.FIT_GRID))
    cons = np.linalg.lstsq(firing, target_fit, rcond=None)[0]
    fixed_gate = common.native_model(np.r_[gate.ravel(), cons.ravel()], k, q, scales)
    native = score_rules(fixed_gate)
    residuals = []
    for (coef, w), score in zip(native, result["fit_scores"]):
        a, b, c = (v - Q(s) for v, s in zip(coef, score))
        residuals.append((a, b, ball(c) + ball(w).log()))
    # A uniform bound on the log-ratio change caused by native parameter rounding.
    roundtrip = max(
        abs(a - d) + abs(b - e) + abs_upper(c - f)
        for (a, b, c), (d, e, f) in combinations(residuals, 2)
    )
    native_projective_upper = Q(result["projective_upper"]) + roundtrip
    native_activation_upper = upper((ball(native_projective_upper) / 4).tanh())
    fixed_summary, fixed_cert = common.certify(problem, fixed_gate, tolerance=OUTPUT_TOL, seconds=5)
    if fixed_cert is None or fixed_cert["status"] != "CERTIFIED":
        fixed_cert = None
    params, _, _ = common.fit_shared(
        target_fit, target_dense, k, starts=0, loss="minimax",
        init_params=np.r_[gate.ravel(), cons.ravel()], max_nfev=400, minimax_iter=150,
    )
    model = common.native_model(params, k, q, scales)
    summary, certificate = common.certify(problem, model, tolerance=OUTPUT_TOL, seconds=5)
    return {
        "partition_fit_output": fixed_summary,
        "partition_fit_projective_upper": str(native_projective_upper),
        "partition_fit_activation_upper": str(native_activation_upper),
        "partition_fit_model": fixed_gate, "partition_fit_output_certificate": fixed_cert,
        "output_only": summary, "output_only_model": model, "output_only_certificate": certificate,
    }


def run():
    # Two outer Gaussians versus the middle. Also test a translated-support
    # positive control with exp(t)-shifted copies of a two-component aggregate.
    outer = [((Q(-1), Q(b), Q(0)), Q(w)) for b, w in [(-4, 1), (0, 2), (4, 1)]]
    translated = [((Q(-1), Q(b), Q(0)), Q(w)) for b, w in [(-2, 1), (2, 2), (-1, 3), (3, 6)]]
    controls = {
        "outer_versus_middle": assess(outer, [[0, 2], [1]]),
        "translated_supports": assess(translated, [[0, 1], [2, 3]]),
    }
    controls["outer_versus_middle"]["reference_rules"] = outer
    controls["translated_supports"]["reference_rules"] = translated
    cases = []
    for case in common.load_cases():
        problem = case["problem"]
        teacher = problem["teacher"]
        rules = score_rules(teacher)
        memberships = baselines_rr.membership(teacher["shapes"], teacher["weights"], x=common.GRID)
        merges = []
        for g, h in combinations(range(len(rules)), 2):
            groups = [[g, h], *[[j] for j in range(len(rules)) if j not in (g, h)]]
            result = assess(rules, groups)
            similarities = memberships[:, [g, h]]
            result["similarity"] = float(similarities.min(axis=1).sum() / similarities.max(axis=1).sum())
            merges.append(result)
        highest = max(range(len(merges)), key=lambda i: merges[i]["similarity"])
        selected = merges[highest]
        cases.append({
            "case": case["id"], "problem_sha256": case["problem_sha256"],
            "merges": merges, "selected_merge": highest,
            "output_witness": output_witness(problem, selected["blocks"], selected),
        })
        print(case["id"], flush=True)
    return {"schema": 1, "grid_intervals": INTERVALS,
            "control_inputs_sha256": fingerprint(common.jsonable([outer, translated])),
            "absolute_tolerance": str(ABS_TOL), "output_tolerance": str(OUTPUT_TOL),
            "controls": controls, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    ctx.prec = 192
    common.write_json(args.out, run())


if __name__ == "__main__":
    main()
