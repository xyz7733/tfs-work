"""Small-support search; solver statuses are proposals, never certificates."""
from __future__ import annotations

import itertools
import math
import time
from fractions import Fraction as Q

import numpy as np
from scipy.optimize import linprog

from . import core


DEFAULTS = {"max_seconds": 180., "max_supports": 256, "initial_grid": None,
            "max_points": None, "precision_bits": 192, "max_precision_bits": 384,
            "continuous_seconds": None, "lp_seconds": 2., "max_leaves": 8192,
            "max_refinements": 6, "candidate_tolerance_ratio": "9/10"}


def _slack_lp(system, seconds):
    nv = len(system["E"][0])
    A = np.array([row + [Q(-1) if i < system["sample_rows"] else Q(0)]
                  for i, row in enumerate(system["A"])], dtype=float)
    return linprog([0.] * nv + [1.], A_ub=A, b_ub=np.zeros(len(A)),
        A_eq=np.array([system["E"][0] + [Q(0)]], dtype=float), b_eq=[1.],
        bounds=[(None, None)] * (nv + 1), method="highs",
        options={"time_limit": max(0.001, seconds),
                 "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})


def _rational_solve(matrix, rhs):
    """Exact RREF, with free coordinates fixed to zero."""
    if not matrix:
        return []
    rows, columns = len(matrix), len(matrix[0])
    a = [list(row) + [value] for row, value in zip(matrix, rhs)]
    pivot_columns, pivot_row = [], 0
    for column in range(columns):
        index = next((i for i in range(pivot_row, rows) if a[i][column]), None)
        if index is None:
            continue
        a[index], a[pivot_row] = a[pivot_row], a[index]
        scale = a[pivot_row][column]
        a[pivot_row] = [v / scale for v in a[pivot_row]]
        for i in range(rows):
            if i != pivot_row and a[i][column]:
                scale = a[i][column]
                a[i] = [v - scale * w for v, w in zip(a[i], a[pivot_row])]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == rows:
            break
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in a):
        raise ValueError("Inconsistent exact reconstruction")
    answer = [Q(0)] * columns
    for i, column in enumerate(pivot_columns):
        answer[column] = a[i][-1]
    return answer


def _exclusion(system, solution, support, points, precision):
    """Reconstruct an exact Farkas witness from a positive slack LP dual."""
    A, E = system["A"], system["E"][0]
    nvars = len(E)
    for threshold in (1e-8, 1e-11, 1e-14):
        indices = [i for i, value in enumerate(solution.ineqlin.marginals) if value < -threshold]
        columns = [A[i] + [Q(-1) if i < system["sample_rows"] else Q(0)] for i in indices]
        columns.append(E + [Q(0)])
        matrix = [[column[j] for column in columns] for j in range(nvars + 1)]
        rhs = [Q(0)] * nvars + [Q(1)]
        try:
            dual = _rational_solve(matrix, rhs)
        except (ValueError, ZeroDivisionError):
            continue
        if (not dual or any(v > 0 for v in dual[:-1]) or dual[-1] <= 0 or
                any(sum(a * b for a, b in zip(row, dual)) != target
                    for row, target in zip(matrix, rhs))):
            continue
        return {"support": list(support), "points": [list(p) for p in points],
                "precision_bits": int(precision), "kind": "sample_outer_farkas",
                "inequality_multipliers": {str(i): str(-v) for i, v in zip(indices, dual[:-1]) if v},
                "equality_multipliers": [str(-dual[-1])], "contradiction": str(-dual[-1])}
    return None


def _candidate(problem, support, values):
    n, q = len(support), len(problem["scales"])
    kept = [i for i in range(n) if values[i] > 1e-12]
    if not kept:
        return None
    masses = [Q(float(values[i])).limit_denominator(10**9) for i in kept]
    if any(v <= 0 for v in masses):
        return None
    total = sum(masses)
    masses = [v / total for v in masses]
    constants = []
    for k in kept:
        row = []
        for j in range(q):
            value = Q(float(values[n * (j + 1) + k]) / float(values[k])).limit_denominator(10**9)
            bound = core.rational(problem["consequent_bounds"][j])
            value = min(bound, max(-bound, value))
            row.append(str(value * core.rational(problem["scales"][j])))
        constants.append(row)
    return {"dimension": problem["teacher"]["dimension"],
            "shapes": [problem["dictionary"][support[k]] for k in kept],
            "weights": list(map(str, masses)), "consequents": constants}


def _teacher_fallback(problem):
    mapping = {core.fingerprint(shape): i for i, shape in enumerate(problem["dictionary"])}
    accumulated = {}
    for shape, weight, row in zip(problem["teacher"]["shapes"], problem["teacher"]["weights"],
                                  problem["teacher"]["consequents"]):
        index = mapping.get(core.fingerprint(shape))
        if index is None:
            return None
        weight = core.rational(weight)
        bucket = accumulated.setdefault(index, [Q(0)] + [Q(0)] * len(row))
        bucket[0] += weight
        for j, value in enumerate(row):
            bucket[j + 1] += weight * core.rational(value)
    indices = sorted(accumulated)
    candidate = {"dimension": problem["teacher"]["dimension"],
                 "shapes": [problem["dictionary"][i] for i in indices],
                 "weights": [str(accumulated[i][0]) for i in indices],
                 "consequents": [[str(v / accumulated[i][0]) for v in accumulated[i][1:]] for i in indices]}
    try:
        return core.check_candidate_class(problem, candidate)
    except ValueError:
        return None


def _options(problem, options):
    opts = dict(DEFAULTS)
    unknown = set(options or {}) - set(opts)
    if unknown:
        raise ValueError("Unknown solver options: " + ", ".join(sorted(unknown)))
    opts.update(options or {})
    d = problem["teacher"]["dimension"]
    for key, value in (("initial_grid", 17 if d == 1 else 5),
                       ("max_points", 129 if d == 1 else 289),
                       ("continuous_seconds", 10. if d == 1 else 20.)):
        if opts[key] is None:
            opts[key] = value
    if any(type(opts[k]) is not int for k in ("initial_grid", "max_points", "precision_bits",
            "max_precision_bits", "max_supports", "max_refinements", "max_leaves")):
        raise ValueError("Grid, precision, and count limits must be integers")
    if int(opts["initial_grid"]) < 2 or int(opts["initial_grid"]) ** d > int(opts["max_points"]):
        raise ValueError("Grid requires at least two points per axis and must fit max_points")
    if any(not math.isfinite(float(opts[k])) or float(opts[k]) < 0
           for k in ("max_seconds", "lp_seconds", "continuous_seconds")):
        raise ValueError("Time limits must be finite and nonnegative")
    if int(opts["precision_bits"]) < 64 or int(opts["max_precision_bits"]) < int(opts["precision_bits"]):
        raise ValueError("Invalid Arb precision limits")
    if any(int(opts[k]) < 0 for k in ("max_supports", "max_refinements", "max_leaves")):
        raise ValueError("Count limits must be nonnegative")
    if not 0 < core.rational(opts["candidate_tolerance_ratio"]) <= 1:
        raise ValueError("Candidate tolerance ratio must lie in (0,1]")
    return opts


def solve(problem, options=None):
    problem = core.validate_problem(problem)
    opts = _options(problem, options)
    started = time.monotonic()
    deadline = started + float(opts["max_seconds"])
    witness = None
    fallback = _teacher_fallback(problem)
    if fallback is not None:
        certificate = core.certify_candidate(problem, fallback, seconds=float(opts["continuous_seconds"]),
                                               precision_bits=int(opts["precision_bits"]), max_leaves=int(opts["max_leaves"]))
        if certificate["status"] == "CERTIFIED":
            witness = {"model": fallback, "rule_count": len(fallback["shapes"]), "certificate": certificate}
    exclusions, unresolved, attempted = [], [], []
    size = len(problem["dictionary"])
    termination = "SEARCH_COMPLETE"
    global_points = core.initial_points(problem, int(opts["initial_grid"]))
    stop = False
    for budget in range(1, size + 1):
        if witness and budget >= witness["rule_count"]:
            break
        for support in itertools.combinations(range(size), budget):
            if time.monotonic() >= deadline:
                termination, stop = "TIME_LIMIT", True
                break
            if len(attempted) >= int(opts["max_supports"]):
                termination, stop = "SUPPORT_LIMIT", True
                break
            attempted.append(list(support))
            points = list(global_points)
            precision = int(opts["precision_bits"])
            reason = "refinement_limit"
            for refinement in range(int(opts["max_refinements"]) + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason, termination = "time_limit", "TIME_LIMIT"
                    break
                try:
                    system = core.sample_system(problem, support, points, precision)
                    result = _slack_lp(system, min(float(opts["lp_seconds"]), remaining))
                except (ValueError, ArithmeticError, OverflowError) as error:
                    reason = "sample_or_lp_error:" + type(error).__name__
                    break
                if not result.success:
                    reason = "lp_limit_or_failure"
                    break
                if result.fun > 1e-10:
                    exclusion = _exclusion(system, result, support, points, precision)
                    if exclusion is not None:
                        exclusions.append(exclusion)
                        reason = None
                        break
                    reason = "dual_reconstruction_failed"
                    if precision < int(opts["max_precision_bits"]):
                        precision = min(int(opts["max_precision_bits"]), 2 * precision)
                        continue
                    break
                candidate_result = result
                # A strict fitting target makes full-domain upper certification easier.
                # It is used ONLY to propose candidates, never to exclude a support.
                if (core.rational(opts["candidate_tolerance_ratio"]) < 1 and
                        deadline - time.monotonic() > 0):
                    tighter = dict(problem, tolerance=str(core.rational(problem["tolerance"]) *
                                                         core.rational(opts["candidate_tolerance_ratio"])))
                    try:
                        fit_system = core.sample_system(tighter, support, points, precision)
                        fit = _slack_lp(fit_system, min(float(opts["lp_seconds"]), deadline - time.monotonic()))
                        if fit.success and fit.fun <= 0:
                            candidate_result = fit
                    except (ValueError, ArithmeticError, OverflowError):
                        pass
                candidate = _candidate(problem, support, candidate_result.x[:-1])
                if candidate is None:
                    reason = "candidate_reconstruction_failed"
                    break
                try:
                    core.check_candidate_class(problem, candidate)
                    certificate = core.certify_candidate(problem, candidate,
                        seconds=max(0., min(float(opts["continuous_seconds"]), deadline - time.monotonic())),
                        precision_bits=precision, max_leaves=int(opts["max_leaves"]))
                except (ValueError, ArithmeticError, OverflowError):
                    certificate = {"status": "UNRESOLVED", "reason": "continuous_arithmetic"}
                if certificate["status"] == "CERTIFIED":
                    if witness is None or len(candidate["shapes"]) < witness["rule_count"]:
                        witness = {"model": candidate, "rule_count": len(candidate["shapes"]),
                                   "certificate": certificate}
                    reason = None
                    break
                if certificate["status"] == "VIOLATED" and len(points) < int(opts["max_points"]):
                    point = certificate["point"]
                    if point not in points:
                        points.append(point)
                        if len(global_points) < int(opts["max_points"]) and point not in global_points:
                            global_points.append(point)
                        reason = "candidate_violation"
                        continue
                reason = "continuous_unresolved" if certificate["status"] != "VIOLATED" else "point_limit"
                break
            if reason:
                unresolved.append({"support": list(support), "reason": reason})
            if witness and witness["rule_count"] <= budget:
                break
        if stop:
            break
    upper = witness["rule_count"] if witness else None
    covered = {tuple(item["support"]) for item in exclusions}
    lower = 1
    for budget in range(1, (upper if upper else size + 1)):
        if all(s in covered for s in itertools.combinations(range(size), budget)):
            lower = budget + 1
        else:
            break
    if upper is not None and lower > upper:
        raise RuntimeError("Inconsistent independently checkable bounds")
    status = "OPTIMAL" if upper is not None and lower == upper else "BOUNDED" if upper is not None else "UNKNOWN"
    return {"schema_version": 1, "problem": problem, "problem_sha256": core.fingerprint(problem),
            "L": lower, "U": upper, "status": status, "termination_reason": termination,
            "witness": witness, "certificates": exclusions,
            "coverage": {"dictionary_size": size, "attempted_supports": attempted,
                         "excluded_supports": len(covered), "unresolved_supports": unresolved,
                         "complete_below_lower_bound": True},
            "options": opts, "elapsed_seconds": time.monotonic() - started,
            "guarantee": "Declared finite native-Gaussian dictionary; bounded constant consequents; scaled full-box error."}
