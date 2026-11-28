"""Shared helpers for the revision experiments.

Floating point is used only to search for models and to describe them. Every
rule budget that is reported as certified comes from ``core.certify_candidate``
(outward-rounded Arb enclosures on a dyadic partition of the whole input
interval) or from exact rational arithmetic.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import softmax

from research.shared_budget import core

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent                                   # research/free_gate_cost
PILOT = PACKAGE.parent / "shared_budget"
FULL = PILOT / "results" / "full"
RAW = PILOT / "data" / "uiuc"
CENSUS = PACKAGE / "submission" / "extended" / "census.json"
LEVELS = ("0.01", "0.02", "0.05")
FIT_GRID = np.linspace(0.0, 1.0, 129)
GRID = np.linspace(0.0, 1.0, 2049)


# --------------------------------------------------------------------------- I/O

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(value):
    """Convert numpy scalars/arrays and non-finite floats into strict JSON values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Q):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(value), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def environment():
    import scipy
    import flint
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "python_flint": flint.__version__, "platform": platform.platform(),
            "host": socket.gethostname(), "cpu_count": os.cpu_count(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# ------------------------------------------------------------------ frozen cases

def load_cases():
    """The six frozen UIUC teachers, with their fingerprints re-checked."""
    inventory = read_json(FULL / "cases.json")
    cases = []
    for case in inventory["cases"]:
        if not case["id"].startswith("uiuc_"):
            continue
        if (core.fingerprint(case["problem"]) != case["problem_sha256"]
                or core.fingerprint(case["protocol"]) != case["protocol_sha256"]
                or core.fingerprint(case["problem"]["teacher"]) != case["protocol"]["saved_teacher_sha256"]):
            raise ValueError(f"Frozen case binding failed for {case['id']}")
        cases.append(case)
    cases.sort(key=lambda c: c["id"])
    if [c["id"][5:7] for c in cases] != ["01", "02", "03", "04", "05", "06"]:
        raise ValueError("Expected the six frozen UIUC curves")
    return cases


def case_by_id(case_id):
    for case in load_cases():
        if case["id"] == case_id or case["id"].startswith(case_id):
            return case
    raise KeyError(case_id)


def problem_at(case, eps):
    return core.validate_problem(dict(case["problem"], tolerance=str(eps)))


def census_rows():
    data = read_json(CENSUS)
    return {(r["case"], r["epsilon"]): r for r in data["rows"]}


def scales_of(problem):
    return np.array([float(Q(s)) for s in problem["scales"]])


def bounds_of(problem):
    return np.array([float(Q(b)) for b in problem["consequent_bounds"]])


# ------------------------------------------------------------------- raw data

def raw_rows(case):
    """Measured rows (J, C_T, C_P, eta) as exact decimals, sorted by J."""
    name = case["id"].split("_", 2)[2] + ".txt"
    raw = (RAW / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != case["source_hashes"][name]:
        raise ValueError(f"Raw UIUC file differs from the frozen hash: {name}")
    rows = [[Q(v) for v in line.split()] for line in raw.decode("utf-8").splitlines()[1:] if line.strip()]
    if any(len(r) != 4 for r in rows) or len({r[0] for r in rows}) != len(rows):
        raise ValueError(f"Malformed UIUC table: {name}")
    rows.sort(key=lambda r: r[0])
    return rows


def splits(case):
    """Row indices of the frozen train/validation/test roles."""
    roles = case["protocol"]["indices"]
    n = len(raw_rows(case))
    allidx = sorted(roles["train"] + roles["validation"] + roles["test"])
    if allidx != list(range(n)):
        raise ValueError(f"Fold roles do not partition the rows of {case['id']}")
    return {k: list(v) for k, v in roles.items()}


def normalized_input(case, j_value):
    """Exact x = (J - offset) / span with the frozen decimal offset and span."""
    offset = Q(str(case["protocol"]["input_offset"][0]))
    span = Q(str(case["protocol"]["input_span"][0]))
    return (Q(j_value) - offset) / span


def training_output_box(case, problem):
    """Exact per-output [min, max] of the measured training outputs, in scaled units."""
    rows = raw_rows(case)
    train = [rows[i] for i in splits(case)["train"]]
    scales = [Q(s) for s in problem["scales"]]
    lows = [min(r[1 + j] for r in train) / scales[j] for j in range(len(scales))]
    highs = [max(r[1 + j] for r in train) / scales[j] for j in range(len(scales))]
    return lows, highs


# --------------------------------------------------------- float model evaluation

def model_arrays(model):
    if model["dimension"] != 1:
        raise ValueError("One input dimension expected")
    centers = np.array([float(Q(s["center"][0])) for s in model["shapes"]])
    prec = np.array([float(Q(s["precision"][0][0])) for s in model["shapes"]])
    log_w = np.log([float(Q(w)) for w in model["weights"]])
    cons = np.array([[float(Q(c)) for c in row] for row in model["consequents"]])
    return centers, prec, log_w, cons


def firing(model, x):
    """Normalized firing strengths, one column per rule."""
    centers, prec, log_w, _ = model_arrays(model)
    x = np.asarray(x, dtype=float)
    return softmax(log_w - prec * (x[:, None] - centers) ** 2 / 2, axis=1)


def outputs(model, x, scales):
    """Model outputs divided by the frozen training scales."""
    return firing(model, x) @ model_arrays(model)[3] / np.asarray(scales)


def teacher_scaled(problem, x):
    return outputs(problem["teacher"], x, scales_of(problem))


def sup_error(model, problem, x=GRID):
    return float(np.max(np.abs(outputs(model, x, scales_of(problem)) - teacher_scaled(problem, x))))


# ------------------------------------------------------ k-rule shared-gate model
# Scores s_i(t) = a_i t^2 + b_i t + c_i, t = 2x - 1, with the last rule as the
# reference (s_k = 0). Softmax of quadratic scores is exactly the class of
# normalized one-dimensional Gaussian firing strengths.

def basis(x):
    t = 2 * np.asarray(x, dtype=float) - 1
    return np.column_stack((t * t, t, np.ones_like(t)))


def unpack(params, k, q):
    gate = params[:3 * (k - 1)].reshape(k - 1, 3)
    out = params[3 * (k - 1):].reshape(k, q)
    return gate, out


def gate_weights(gate, features):
    return softmax(np.column_stack((features @ gate.T, np.zeros(len(features)))), axis=1)


def predict(params, features, k, q, with_jacobian=False):
    gate, out = unpack(params, k, q)
    w = gate_weights(gate, features)
    y = w @ out
    if not with_jacobian:
        return y
    n = len(features)
    slope = w[:, :k - 1, None] * (out[None, :k - 1, :] - y[:, None, :])          # n, r, s
    gate_jac = np.einsum("nrs,nm->nsrm", slope, features).reshape(n * q, 3 * (k - 1))
    out_jac = np.einsum("ni,st->nsit", w, np.eye(q)).reshape(n * q, k * q)
    return np.column_stack((gate_jac, out_jac))


def gaussian_gate(t_centers, magnitudes):
    """Gate scores of Gaussians exp(-m_i (t - t_i)^2) relative to the last one."""
    t = np.asarray(t_centers, dtype=float)
    m = np.asarray(magnitudes, dtype=float)
    a = m[-1] - m[:-1]
    b = 2 * m[:-1] * t[:-1] - 2 * m[-1] * t[-1]
    c = m[-1] * t[-1] ** 2 - m[:-1] * t[:-1] ** 2
    return np.column_stack((a, b, c))


def starting_gates(k, starts, seed):
    """Deterministic equal-spacing starts first, then random centers and widths."""
    gates = [gaussian_gate(np.linspace(-1, 1, k), np.full(k, m)) for m in (1, 2, 0.5, 4, 8)]
    rng = np.random.default_rng(seed)
    while len(gates) < starts:
        t = np.sort(rng.uniform(-1.1, 1.1, k))
        m = np.exp(rng.uniform(np.log(0.3), np.log(12), k))
        gates.append(gaussian_gate(t, m))
    return gates[:starts]


def _clip_inside(values, lower, upper):
    if lower is None:
        return values
    margin = 1e-9 * np.maximum(1.0, upper - lower)
    return np.clip(values, lower + margin, upper - margin)


def fit_shared(target_fit, target_dense, k, *, lower=None, upper=None, starts=12, seed=0,
               loss="minimax", stop_below=None, max_nfev=1600, minimax_iter=500,
               init_params=None):
    """Multi-start fit of k shared Gaussian rules (constant consequents) to scaled targets.

    ``lower``/``upper`` bound every consequent per output (scaled units) or are None.
    ``loss="l2"`` is plain least squares, as in standard TS training; ``"minimax"`` adds a
    sampled Chebyshev refinement. Returns (params, dense sup error, trace).
    """
    q = target_fit.shape[1]
    feats, dense = basis(FIT_GRID), basis(GRID)
    n_gate, n_out = 3 * (k - 1), k * q
    if lower is not None:
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        lb = np.r_[np.full(n_gate, -np.inf), np.tile(lower, k)]
        ub = np.r_[np.full(n_gate, np.inf), np.tile(upper, k)]
    else:
        lb, ub = -np.inf, np.inf

    def residual(z):
        return (predict(z, feats, k, q) - target_fit).ravel()

    def jac(z):
        return predict(z, feats, k, q, True)

    def dense_error(z):
        return float(np.max(np.abs(predict(z, dense, k, q) - target_dense)))

    seeds = []
    if init_params is not None:
        seeds.append(np.asarray(init_params, float))
    for gate in starting_gates(k, starts, seed):
        w = gate_weights(gate, feats)
        out = np.linalg.lstsq(w, target_fit, rcond=None)[0]
        if lower is not None:
            out = _clip_inside(out, lower[None, :], upper[None, :])
        seeds.append(np.r_[gate.ravel(), out.ravel()])

    best, trace = None, []
    for index, p0 in enumerate(seeds):
        if lower is not None:
            p0 = p0.copy()
            p0[n_gate:] = _clip_inside(p0[n_gate:], np.tile(lower, k), np.tile(upper, k))
        try:
            result = least_squares(residual, p0, jac=jac, bounds=(lb, ub), max_nfev=max_nfev,
                                   ftol=1e-11, xtol=1e-11, gtol=1e-11)
        except (ValueError, np.linalg.LinAlgError) as exc:
            trace.append({"start": index, "error": f"least_squares: {exc}"})
            continue
        params, err = result.x, dense_error(result.x)
        refined = False
        if loss == "minimax":
            proposal = _minimax(params, feats, target_fit, k, q, lower, upper, minimax_iter)
            if proposal is not None:
                trial = dense_error(proposal)
                if trial < err:
                    params, err, refined = proposal, trial, True
        trace.append({"start": index, "function_calls": int(result.nfev), "minimax_refined": refined,
                      "grid_error": err})
        if math.isfinite(err) and (best is None or err < best[0]):
            best = (err, params)
        if stop_below is not None and best is not None and best[0] < stop_below:
            break
    if best is None:
        raise RuntimeError("No start produced a finite fit")
    return best[1], best[0], trace


def _minimax(params, feats, target, k, q, lower, upper, maxiter):
    def inequalities(z):
        r = (predict(z[:-1], feats, k, q) - target).ravel()
        return np.r_[z[-1] - r, z[-1] + r]

    def derivative(z):
        j = predict(z[:-1], feats, k, q, True)
        return np.column_stack((np.vstack((-j, j)), np.ones(2 * len(j))))

    t0 = np.max(np.abs(predict(params, feats, k, q) - target))
    z0 = np.r_[params, t0]
    grad = np.zeros_like(z0)
    grad[-1] = 1
    n_gate = 3 * (k - 1)
    bounds = [(None, None)] * n_gate
    if lower is not None:
        bounds += [(float(lower[s]), float(upper[s])) for _ in range(k) for s in range(q)]
    else:
        bounds += [(None, None)] * (k * q)
    bounds += [(0, None)]
    try:
        result = minimize(lambda z: z[-1], z0, jac=lambda z: grad, method="SLSQP", bounds=bounds,
                          constraints={"type": "ineq", "fun": inequalities, "jac": derivative},
                          options={"ftol": 1e-11, "maxiter": maxiter})
    except (ValueError, np.linalg.LinAlgError):
        return None
    x = result.x[:-1]
    return x if np.all(np.isfinite(x)) else None


def native_model(params, k, q, scales, digits=15):
    """Exact-decimal Gaussian TS model with the same normalized firing strengths.

    Softmax is invariant under a common quadratic, linear and constant shift; the
    shift is chosen so that every precision is at least 12 and the centers are
    centred on the input interval on average.
    """
    gate, out = unpack(np.asarray(params, float), k, q)
    a, b, c = np.vstack((gate, np.zeros(3))).T
    quad, linear, constant = 4 * a, 2 * b - 4 * a, a - b + c
    prec = 2 * (np.max(quad) + 6 - quad)
    linear = linear + np.mean(prec * 0.5 - linear)
    centers = linear / prec
    log_w = constant + prec * centers ** 2 / 2
    weights = np.exp(log_w - np.max(log_w))
    if not np.all(weights > 0) or not np.all(np.isfinite(centers)):
        raise ArithmeticError("Rule weight underflow in the native representation")
    fmt = lambda v: format(float(v), f".{digits}g")
    native_y = out * np.asarray(scales)[None, :]
    return core.validate_model({
        "dimension": 1, "weights": [fmt(w) for w in weights],
        "shapes": [{"center": [fmt(m)], "precision": [[fmt(p)]]} for m, p in zip(centers, prec)],
        "consequents": [[fmt(v) for v in row] for row in native_y]})


def model_from_parts(shapes, weights, consequents_scaled, scales, digits=15):
    fmt = lambda v: format(float(v), f".{digits}g")
    return core.validate_model({
        "dimension": 1, "weights": [w if isinstance(w, str) else fmt(w) for w in weights],
        "shapes": shapes,
        "consequents": [[fmt(v * s) for v, s in zip(row, scales)] for row in consequents_scaled]})


# ------------------------------------------------------------- certification

def lenient_bounds(problem, model):
    return [str(max(Q(1), *(abs(Q(row[j]) / Q(s)) for row in model["consequents"])))
            for j, s in enumerate(problem["scales"])]


def certify(problem, model, *, consequent_bounds=None, tolerance=None, seconds=900.0,
            max_leaves=8192, replay=True):
    """Continuous upper bound of the componentwise scaled error on the whole box.

    ``consequent_bounds=None`` admits the model's own consequents; passing the frozen
    problem's bounds makes a bound violation an explicit failure.
    """
    from research.shared_budget import verify
    eps = Q(tolerance if tolerance is not None else problem["tolerance"])
    try:
        candidate = core.validate_problem(dict(
            problem, dictionary=model["shapes"], tolerance=str(eps),
            consequent_bounds=list(map(str, consequent_bounds or lenient_bounds(problem, model)))))
        core.check_candidate_class(candidate, model)
    except ValueError as exc:
        return {"status": "CLASS_VIOLATION", "reason": str(exc), "seconds": 0.0}, None
    started = time.perf_counter()
    cert = core.certify_candidate(candidate, model, seconds=seconds, max_leaves=max_leaves)
    elapsed = time.perf_counter() - started
    summary = {"status": cert["status"], "seconds": elapsed, "tolerance": str(eps)}
    if cert["status"] == "CERTIFIED":
        summary["upper_bound"] = cert["upper_bound"]
        summary["leaves"] = len(cert["leaves"])
        if replay:
            witness = {"rule_count": len(model["shapes"]), "model": model, "certificate": cert}
            started = time.perf_counter()
            verify._verify_upper(candidate, witness)
            summary["replay_seconds"] = time.perf_counter() - started
    elif cert["status"] == "VIOLATED":
        summary["point"] = cert["point"]
    else:
        summary["reason"] = cert.get("reason")
    return summary, cert


def tight_tolerance(grid_error, eps):
    """Next thousandth above a sampled error, never above the target tolerance."""
    return min(Q(eps), Q(int(1000 * grid_error) + 1, 1000))


# ---------------------------------------------------------- interpretability

def indicators(model, problem, data_box=None):
    """Descriptive (sampled) interpretability indicators of a 1-D Gaussian TS model.

    Indicators on normalized firing strengths do not depend on the non-unique Gaussian
    representation; centers and widths describe the saved representation.
    """
    scales = scales_of(problem)
    bounds = bounds_of(problem)
    centers, prec, _, cons = model_arrays(model)
    phi = firing(model, GRID)
    scaled = cons / scales[None, :]
    k = len(centers)
    peak = phi.max(axis=0)
    dominant = np.bincount(phi.argmax(axis=1), minlength=k) / len(GRID)
    rules = []
    for i in range(k):
        entry = {"center": centers[i], "sigma": 1 / math.sqrt(prec[i]),
                 "center_in_domain": bool(0 <= centers[i] <= 1),
                 "peak_normalized_firing": peak[i], "peak_location": GRID[int(phi[:, i].argmax())],
                 "dominance_fraction": dominant[i], "consequent_scaled": scaled[i],
                 "consequent_over_frozen_bound": np.abs(scaled[i]) / bounds}
        if data_box is not None:
            lo = np.array([float(v) for v in data_box[0]])
            hi = np.array([float(v) for v in data_box[1]])
            entry["outside_training_range_std"] = np.maximum(0, np.maximum(lo - scaled[i], scaled[i] - hi))
        rules.append(entry)
    summary = {"rules": k, "min_peak_normalized_firing": float(peak.min()),
               "rules_never_dominant": int((dominant == 0).sum()),
               "max_consequent_over_frozen_bound": float(np.max(np.abs(scaled) / bounds[None, :])),
               "centers_outside_domain": int(sum(not r["center_in_domain"] for r in rules))}
    if data_box is not None:
        summary["max_outside_training_range_std"] = float(max(np.max(r["outside_training_range_std"])
                                                              for r in rules))
    return {"summary": summary, "rules": rules}
