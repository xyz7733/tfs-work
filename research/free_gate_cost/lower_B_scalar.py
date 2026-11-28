"""Certify unrestricted scalar Gaussian rule budgets for UIUC 02 and 04."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

import numpy as np
from flint import ctx

from research.shared_budget import core, verify
from research.shared_budget.baselines import scalar_problem
from .tri_search import ARCHIVE, CASES, archived_problem

HERE = Path(__file__).resolve().parent
REPORT = HERE / "lower_B_scalar.json"
SUBDIVISIONS = 24
# Discovered by least-squares followed by sampled uniform-error SLSQP.
# Scores are u*t^2+v*t+w, t=2*x-1. Each output is b+(a-b)*logistic(score)
# in units of its frozen training scale. All stored native decimals are replayed.
COEFFICIENTS = (
    (-0.0796485, -0.78306929, 1.0397596, 5.05620819, -4.77761999),
    (0.161895778, -2.45704202, 2.54976681, 5.35752342, -1.25550263),
)


def native_two_rules(params, scale):
    u, v, w, a, b = params
    alpha, beta, gamma = 4*u, 2*v-4*u, u-v+w
    # The difference of the two Gaussian log firing strengths is the score.
    curvature = max(0, alpha) + 2
    precision = [2*(curvature-alpha), 2*curvature]
    centers = [beta/precision[0], 0.0]
    log_mass = gamma + precision[0]*centers[0]**2/2
    weights = [math.exp(min(0, log_mass)), math.exp(min(0, -log_mass))]
    decimal = lambda value: format(value, ".16g")
    return core.validate_model({
        "dimension": 1, "weights": list(map(decimal, weights)),
        "shapes": [{"center": [decimal(c)], "precision": [[decimal(p)]]}
                   for c, p in zip(centers, precision)],
        "consequents": [[decimal(y * float(Q(scale)))] for y in (a, b)],
    })


def on_candidate_bank(problem, model):
    bound = max(abs(Q(row[0]) / Q(problem["scales"][0])) for row in model["consequents"])
    return core.validate_problem(dict(problem, dictionary=model["shapes"], consequent_bounds=[str(bound)]))


def sample_envelopes(problem):
    """Round outwards to rationals and include the original allowed error."""
    values = []
    eps = Q(problem["tolerance"])
    for i in range(SUBDIVISIONS + 1):
        value = core.model_value(problem["teacher"], [Q(i, SUBDIVISIONS)])[0] / core.ball(problem["scales"][0])
        values.append((Q(math.floor(core.lower(value)*10**9), 10**9) - eps,
                       Q(math.ceil(core.upper(value)*10**9), 10**9) + eps))
    return values


def normalized_envelopes(problem):
    envelopes = sample_envelopes(problem)
    # A two-vertex prediction places its smaller consequent below every value
    # and its larger consequent above every value.
    left = min(hi for lo, hi in envelopes)
    right = max(lo for lo, hi in envelopes)
    if left >= right:
        raise ValueError("Sample envelopes do not rule out a constant")
    mid, scale = (left + right)/2, (right - left)/2
    return [[(value-mid)/scale for value in pair] for pair in envelopes]


def float_transform(z, p, q):
    if p + q == 0:
        return z
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.log(np.maximum(0, 1+p*z)) - np.log(np.maximum(0, 1-q*z))) / (p+q)


def circuit_weights(indices):
    # The third divided difference of a quadratic is identically zero.
    return tuple(Q(1, math.prod(i - j for j in indices if j != i)) for i in indices)


def split(box, depth):
    pl, ph, ql, qh = box
    if depth % 2 == 0:
        mid = (pl+ph)/2
        return ((pl, mid, ql, qh), (mid, ph, ql, qh))
    mid = (ql+qh)/2
    return ((pl, ph, ql, mid), (pl, ph, mid, qh))


def search_cover(envelopes):
    indices = np.asarray(list(itertools.combinations(range(len(envelopes)), 4)))
    weights = np.asarray([list(map(float, circuit_weights(tuple(map(int, ii))))) for ii in indices])
    weights /= np.sum(abs(weights), axis=1)[:, None]
    values = np.array(envelopes, dtype=float)
    stack, leaves = [("", (0., 1., 0., 1.))], []
    while stack:
        path, (pl, ph, ql, qh) = stack.pop()
        low = float_transform(values[:, 0], ph, ql)[indices]
        high = float_transform(values[:, 1], pl, qh)[indices]
        # Pick the most decisive 4-point circuit and its orientation.
        with np.errstate(invalid="ignore"):
            lower = np.sum(weights * np.where(weights > 0, low, high), axis=1)
            upper = np.sum(weights * np.where(weights < 0, low, high), axis=1)
            margins = np.nan_to_num(np.maximum(lower, -upper), nan=-np.inf)
        i = int(np.argmax(margins))
        if margins[i] > 1e-8:
            leaves.append([path, indices[i].tolist(), 1 if lower[i] > 0 else -1])
            continue
        if len(path) >= 40:
            raise ValueError(f"No strict four-point separation at {path}.")
        children = split((pl, ph, ql, qh), len(path))
        stack.extend(((path+"1", children[1]), (path+"0", children[0])))
    return leaves


def check_cover(envelopes, leaves):
    @lru_cache(maxsize=8192)
    def transform(z, p, q):
        if p + q == 0:
            return core.ball(z)
        if 1+p*z <= 0 or 1-q*z <= 0:
            raise ValueError("Selected separating bound contains an infinite endpoint")
        return (core.ball(1+p*z).log() - core.ball(1-q*z).log()) / core.ball(p+q)

    occupied = set()
    for path, indices, sign in leaves:
        if (not isinstance(path, str) or set(path)-set("01") or sign not in (1,-1)
                or len(indices) != 4 or sorted(set(indices)) != indices
                or indices[0] < 0 or indices[-1] >= len(envelopes) or path in occupied):
            raise ValueError("Malformed four-point exclusion leaf")
        occupied.add(path)
        box = Q(0), Q(1), Q(0), Q(1)
        for depth, bit in enumerate(path):
            box = split(box, depth)[int(bit)]
        pl, ph, ql, qh = box
        total = core.ball(0)
        for i, coeff in zip(indices, circuit_weights(indices)):
            coeff *= sign
            corner = (envelopes[i][0], ph, ql) if coeff > 0 else (envelopes[i][1], pl, qh)
            total += core.ball(coeff) * transform(*corner)
        if core.lower(total) <= 0:
            raise ValueError("The chosen rectangle fails rigorous strict separation")
    if (any(path[:i] in occupied for path in occupied for i in range(len(path)))
            or sum(Q(1, 2**len(path)) for path in occupied) != 1):
        raise ValueError("Exclusion leaves do not cover the compactified parameter square")


def execute(build):
    report = {"schema": 1, "subdivisions": SUBDIVISIONS, "cases": []} if build else json.loads(REPORT.read_bytes())
    if report["schema"] != 1 or report["subdivisions"] != SUBDIVISIONS:
        raise ValueError("Unexpected scalar certificate format")
    for i, case_id in enumerate(CASES):
        problem, sha = archived_problem(case_id)
        case = {"id": case_id, "source_sha256": sha, "outputs": []} if build else report["cases"][i]
        if case["id"] != case_id or case["source_sha256"] != sha:
            raise ValueError("Source binding differs")
        for j in range(2):
            p = scalar_problem(problem, j)
            envelopes = normalized_envelopes(p)  # also excludes one constant rule
            if i == 0:
                if build:
                    model = native_two_rules(COEFFICIENTS[j], p["scales"][0])
                    cert = core.certify_candidate(on_candidate_bank(p, model), model, seconds=180)
                    result = {"witness": {"rule_count": 2, "model": model, "certificate": cert}}
                else:
                    result = case["outputs"][j]
                witness = result["witness"]
                if witness["rule_count"] != 2:
                    raise ValueError("Expected a two-rule witness")
                verify._verify_upper(on_candidate_bank(p, witness["model"]), witness)
                print(case_id, j, "two-rule upper", float(Q(witness["certificate"]["upper_bound"])), flush=True)
            else:
                result = {"exclusion_leaves": search_cover(envelopes)} if build else case["outputs"][j]
                check_cover(envelopes, result["exclusion_leaves"])
                source = ARCHIVE / f"{case_id}__eps_0p01.json"
                record = json.loads(source.read_bytes())["independent"]["records"][j]
                if record["problem"] != p or record["witness"]["rule_count"] != 3:
                    raise ValueError("Scalar upper witness is on another teacher or budget")
                verify._verify_upper(p, record["witness"])
                print(case_id, j, "two-rule exclusion rectangles", len(result["exclusion_leaves"]), flush=True)
            if build:
                case["outputs"].append(result)
        if build:
            report["cases"].append(case)
    if build:
        REPORT.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate all certificates")
    with ctx.workprec(192):
        execute(parser.parse_args().write)
