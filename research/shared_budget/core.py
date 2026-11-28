"""Native Gaussian arithmetic and certificate primitives for a small pilot.

Saved decimal strings denote exact rationals.  Transcendental evaluations use
outward-rounded Arb balls; no rational replacement of a teacher is made.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from fractions import Fraction as Q

from flint import arb, ctx, fmpq


def rational(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a rational parameter")
    return Q(str(value)) if isinstance(value, float) else Q(value)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def ball(value):
    value = rational(value)
    return arb(fmpq(value.numerator, value.denominator))


def lower(value):
    item = value.lower().fmpq()
    return Q(int(item.p), int(item.q))


def upper(value):
    item = value.upper().fmpq()
    return Q(int(item.p), int(item.q))


def abs_upper(value):
    return max(abs(lower(value)), abs(upper(value)))


def _shape(shape, dimension):
    center = [rational(v) for v in shape["center"]]
    precision = [[rational(v) for v in row] for row in shape["precision"]]
    if len(center) != dimension or len(precision) != dimension or any(
            len(row) != dimension for row in precision):
        raise ValueError("Shape dimension mismatch")
    if any(precision[i][j] != precision[j][i]
           for i in range(dimension) for j in range(dimension)):
        raise ValueError("Precision must be symmetric")
    # Exact LDL test; the pilot deliberately limits the input dimension.
    diagonal, factors = [], [[Q(0)] * dimension for _ in range(dimension)]
    for i in range(dimension):
        for j in range(i):
            factors[i][j] = (precision[i][j] - sum(
                factors[i][k] * factors[j][k] * diagonal[k]
                for k in range(j))) / diagonal[j]
        pivot = precision[i][i] - sum(factors[i][k] ** 2 * diagonal[k]
                                     for k in range(i))
        if pivot <= 0:
            raise ValueError("Precision must be positive definite")
        diagonal.append(pivot)
    return {"center": list(map(str, center)),
            "precision": [list(map(str, row)) for row in precision]}


def validate_model(model):
    d = model["dimension"]
    if not isinstance(d, int) or isinstance(d, bool):
        raise ValueError("Input dimension must be an integer")
    if d not in (1, 2):
        raise ValueError("The pilot supports one or two input dimensions")
    shapes = [_shape(item, d) for item in model["shapes"]]
    weights = [rational(v) for v in model["weights"]]
    constants = [[rational(v) for v in row] for row in model["consequents"]]
    if not shapes or len(shapes) != len(weights) or len(weights) != len(constants):
        raise ValueError("Nonempty, matching model arrays are required")
    q = len(constants[0])
    if not q or any(len(row) != q for row in constants) or any(w <= 0 for w in weights):
        raise ValueError("Positive weights and matching output coordinates are required")
    return {"dimension": d, "shapes": shapes, "weights": list(map(str, weights)),
            "consequents": [list(map(str, row)) for row in constants]}


def validate_problem(problem):
    if type(problem.get("schema_version")) is not int or problem["schema_version"] != 1:
        raise ValueError("Unsupported problem schema")
    teacher = validate_model(problem["teacher"])
    d, q = teacher["dimension"], len(teacher["consequents"][0])
    dictionary = [_shape(item, d) for item in problem["dictionary"]]
    if not dictionary or len(dictionary) > 8:
        raise ValueError("The enumeration pilot requires one to eight shapes")
    if len({fingerprint(shape) for shape in dictionary}) != len(dictionary):
        raise ValueError("Dictionary shapes must be distinct")
    box = [[rational(v) for v in row] for row in problem["box"]]
    if len(box) != d or any(len(row) != 2 or row[0] >= row[1] for row in box):
        raise ValueError("A nondegenerate box of matching dimension is required")
    scales = [rational(v) for v in problem["scales"]]
    eps = rational(problem["tolerance"])
    if len(scales) != q or any(v <= 0 for v in scales) or eps <= 0:
        raise ValueError("Positive scales and tolerance are required")
    defaults = [max(Q(1), max(abs(rational(row[j]) / scales[j])
                            for row in teacher["consequents"])) for j in range(q)]
    bounds = [rational(v) for v in problem.get("consequent_bounds", defaults)]
    if len(bounds) != q or any(v <= 0 for v in bounds):
        raise ValueError("Positive, output-wise consequent bounds are required")
    return {"schema_version": 1, "teacher": teacher, "dictionary": dictionary,
            "box": [list(map(str, row)) for row in box], "scales": list(map(str, scales)),
            "tolerance": str(eps), "consequent_bounds": list(map(str, bounds))}


def canonical_shape(shape):
    c = tuple(map(rational, shape["center"]))
    p = tuple(tuple(map(rational, row)) for row in shape["precision"])
    b = tuple(sum(p[i][j] * c[j] for j in range(len(c))) for i in range(len(c)))
    h = -sum(c[i] * b[i] for i in range(len(c))) / 2
    return p, b, h


def _quadratic(key, x):
    p, b, h = key
    return ball(h) + sum((ball(b[i]) * x[i] for i in range(len(b))), arb(0)) - sum(
        (ball(p[i][j]) * x[i] * x[j] / 2 for i in range(len(b))
         for j in range(len(b))), arb(0))


def _point_quadratic(key, point):
    p, b, h = key
    return h + sum(b[i] * point[i] for i in range(len(b))) - sum(
        p[i][j] * point[i] * point[j] / 2
        for i in range(len(b)) for j in range(len(b)))


def shape_value(shape, point):
    return ball(_point_quadratic(canonical_shape(shape), tuple(map(rational, point)))).exp()


def model_value(model, point):
    values = [shape_value(shape, point) * ball(w)
              for shape, w in zip(model["shapes"], model["weights"])]
    den = sum(values, arb(0))
    return [sum((value * ball(row[j]) for value, row in zip(values, model["consequents"])),
                arb(0)) / den for j in range(len(model["consequents"][0]))]


def evaluate(model, points, precision_bits=192):
    model = validate_model(model)
    previous = ctx.prec
    ctx.prec = int(precision_bits)
    try:
        return [[float(v.mid()) for v in model_value(model, point)] for point in points]
    finally:
        ctx.prec = previous


def initial_points(problem, count):
    axes = [[rational(l) + (rational(u) - rational(l)) * Q(k, count - 1)
             for k in range(count)] for l, u in problem["box"]]
    return [list(map(str, point)) for point in itertools.product(*axes)]


def sample_system(problem, support, points, precision_bits=192):
    """A rational OUTER relaxation of necessary sample constraints."""
    previous = ctx.prec
    ctx.prec = int(precision_bits)
    try:
        n, q = len(support), len(problem["scales"])
        nv, eps = n * (q + 1), rational(problem["tolerance"])
        bounds = list(map(rational, problem["consequent_bounds"]))
        rows, labels = [], []
        for point in points:
            f = [value / ball(scale) for value, scale in zip(
                model_value(problem["teacher"], point), problem["scales"])]
            phis = [shape_value(problem["dictionary"][s], point) for s in support]
            for j in range(q):
                for sign in (1, -1):
                    row = [Q(0)] * nv
                    for k, phi in enumerate(phis):
                        lo, hi = lower(phi), upper(phi)
                        midpoint, radius = (lo + hi) / 2, (hi - lo) / 2
                        coefficient = (-f[j] - ball(eps)) * phi if sign == 1 else (
                            f[j] - ball(eps)) * phi
                        row[k] = lower(coefficient) - bounds[j] * radius
                        row[n * (j + 1) + k] = sign * midpoint
                    rows.append(row)
                    labels.append(["sample", list(point), j, sign])
        sample_rows = len(rows)
        for j in range(q):
            for k in range(n):
                for sign in (1, -1):
                    row = [Q(0)] * nv
                    row[k], row[n * (j + 1) + k] = -bounds[j], Q(sign)
                    rows.append(row)
                    labels.append(["consequent_bound", j, k, sign])
        for k in range(n):
            row = [Q(0)] * nv
            row[k] = Q(-1)
            rows.append(row)
            labels.append(["nonnegative_mass", k])
        return {"A": rows, "b": [Q(0)] * len(rows),
                "E": [[Q(1)] * n + [Q(0)] * (nv - n)], "e": [Q(1)],
                "sample_rows": sample_rows, "labels": labels}
    finally:
        ctx.prec = previous


def residual_terms(teacher, candidate, scales):
    q = len(scales)
    terms = {}
    for ts, tw, tc in zip(teacher["shapes"], teacher["weights"], teacher["consequents"]):
        p, b, h = canonical_shape(ts)
        for cs, cw, cc in zip(candidate["shapes"], candidate["weights"], candidate["consequents"]):
            r, e, k = canonical_shape(cs)
            key = (tuple(tuple(p[i][j] + r[i][j] for j in range(len(b)))
                         for i in range(len(b))), tuple(b[i] + e[i] for i in range(len(b))), h + k)
            coeff = terms.setdefault(key, [Q(0)] * q)
            for j in range(q):
                coeff[j] += rational(tw) * rational(cw) * (
                    rational(cc[j]) - rational(tc[j])) / rational(scales[j])
    return {key: values for key, values in terms.items() if any(values)}


def split_box(box):
    box = [tuple(map(rational, row)) for row in box]
    axis = max(range(len(box)), key=lambda i: (box[i][1] - box[i][0], -i))
    mid = sum(box[axis]) / 2
    left, right = list(box), list(box)
    left[axis], right[axis] = (box[axis][0], mid), (mid, box[axis][1])
    return left, right


def path_box(box, path):
    box = [tuple(map(rational, row)) for row in box]
    for bit in path:
        if bit not in "01":
            raise ValueError("Invalid binary partition path")
        box = split_box(box)[int(bit)]
    return box


def _denominator_lower(model, box):
    vertices = list(itertools.product(*[(l, u) for l, u in box]))
    return lower(sum((ball(w) * ball(min(_point_quadratic(canonical_shape(shape), v)
                                        for v in vertices)).exp()
                      for shape, w in zip(model["shapes"], model["weights"])), arb(0)))


def leaf_bound(problem, candidate, box):
    """Taylor enclosure of the native cross residual, with no import error."""
    box = [tuple(map(rational, row)) for row in box]
    d, q = len(box), len(problem["scales"])
    center = [sum(row) / 2 for row in box]
    radius = [(u - l) / 2 for l, u in box]
    point = [ball(v) for v in center]
    intervals = [arb(ball(c), ball(r)) for c, r in zip(center, radius)]
    value, gradient = [arb(0) for _ in range(q)], [[arb(0) for _ in range(d)] for _ in range(q)]
    hess = [[[arb(0) for _ in range(d)] for _ in range(d)] for _ in range(q)]
    for key, coefficients in residual_terms(problem["teacher"], candidate, problem["scales"]).items():
        p, b, _ = key
        exponential = _quadratic(key, point).exp()
        interval_exp = _quadratic(key, intervals).exp()
        v = [ball(b[i]) - sum((ball(p[i][k]) * point[k] for k in range(d)), arb(0)) for i in range(d)]
        iv = [ball(b[i]) - sum((ball(p[i][k]) * intervals[k] for k in range(d)), arb(0)) for i in range(d)]
        for j, coefficient in enumerate(coefficients):
            factor = ball(coefficient)
            value[j] += factor * exponential
            for a in range(d):
                gradient[j][a] += factor * exponential * v[a]
                for k in range(d):
                    hess[j][a][k] += factor * interval_exp * (iv[a] * iv[k] - ball(p[a][k]))
    numer = max(abs_upper(value[j]) + sum(radius[a] * abs_upper(gradient[j][a]) for a in range(d))
                + sum(radius[a] * radius[k] * abs_upper(hess[j][a][k]) / 2
                      for a in range(d) for k in range(d)) for j in range(q))
    denom = _denominator_lower(problem["teacher"], box) * _denominator_lower(candidate, box)
    if denom <= 0:
        raise ArithmeticError("Insufficient precision for a positive denominator enclosure")
    return upper(ball(numer) / ball(denom))


def certify_candidate(problem, candidate, seconds=10., precision_bits=192, max_leaves=8192):
    problem = validate_problem(problem)
    candidate = check_candidate_class(problem, candidate)
    previous, started = ctx.prec, time.monotonic()
    ctx.prec = int(precision_bits)
    try:
        if not residual_terms(problem["teacher"], candidate, problem["scales"]):
            return {"status": "CERTIFIED", "kind": "identity", "precision_bits": int(precision_bits),
                    "upper_bound": "0", "leaves": []}
        pending, leaves = [("", problem["box"])], []
        eps = rational(problem["tolerance"])
        while pending:
            if time.monotonic() - started >= seconds or len(leaves) + len(pending) > max_leaves:
                return {"status": "UNRESOLVED", "reason": "continuous_limit"}
            path, box = pending.pop()
            midpoint = [sum(map(rational, row)) / 2 for row in box]
            errors = [(g - f) / ball(s) for g, f, s in zip(
                model_value(candidate, midpoint), model_value(problem["teacher"], midpoint), problem["scales"])]
            if any(lower(v) > eps or upper(v) < -eps for v in errors):
                return {"status": "VIOLATED", "point": list(map(str, midpoint))}
            bound = leaf_bound(problem, candidate, box)
            if bound <= eps:
                leaves.append({"path": path, "bound": str(bound)})
            else:
                left, right = split_box(box)
                pending.extend([(path + "1", right), (path + "0", left)])
        return {"status": "CERTIFIED", "kind": "partition", "precision_bits": int(precision_bits),
                "upper_bound": str(max(rational(item["bound"]) for item in leaves)), "leaves": leaves}
    finally:
        ctx.prec = previous


def check_candidate_class(problem, candidate):
    candidate = validate_model(candidate)
    dictionary = {fingerprint(s) for s in problem["dictionary"]}
    if candidate["dimension"] != problem["teacher"]["dimension"] or len(candidate["consequents"][0]) != len(problem["scales"]):
        raise ValueError("Candidate dimensions differ")
    keys = [fingerprint(s) for s in candidate["shapes"]]
    if len(set(keys)) != len(keys) or not set(keys) <= dictionary:
        raise ValueError("Candidate must use distinct dictionary shapes")
    for row in candidate["consequents"]:
        for c, scale, bound in zip(row, problem["scales"], problem["consequent_bounds"]):
            if abs(rational(c) / rational(scale)) > rational(bound):
                raise ValueError("Candidate consequent exceeds declared bound")
    return candidate
