"""Independent-output control and explicit cached-shape cost measurements.

These timings are empirical diagnostics, never error or budget certificates.
"""
from __future__ import annotations

import copy
import platform
import statistics
import time
from fractions import Fraction

import numpy as np

from .core import fingerprint, validate_model, validate_problem


def scalar_problem(problem, output):
    p = validate_problem(problem)
    if not 0 <= output < len(p["scales"]):
        raise ValueError("Output index out of range")
    p = copy.deepcopy(p)
    p["teacher"]["consequents"] = [[row[output]] for row in p["teacher"]["consequents"]]
    p["scales"] = [p["scales"][output]]
    p["consequent_bounds"] = [p["consequent_bounds"][output]]
    return validate_problem(p)


def run_independent_baseline(problem, options=None):
    from .solver import solve
    from .verify import verify_record

    p = validate_problem(problem)
    records = []
    for j in range(len(p["scales"])):
        record = solve(scalar_problem(p, j), options)
        verify_record(record)
        records.append(record)
    bounds = [r["U"] for r in records]
    return {"records": records, "L_max": max(r["L"] for r in records),
            "U_max": max(bounds) if all(v is not None for v in bounds) else None,
            "U_sum": sum(bounds) if all(v is not None for v in bounds) else None,
            "comparison_scope": "same domain, tolerance, dictionary and per-output bounds"}


def certified_conflict(joint_record, scalar_records):
    """A joint lower bound must exceed every independently attained budget."""
    from .verify import verify_record

    verify_record(joint_record)
    p = joint_record["problem"]
    if len(scalar_records) != len(p["scales"]):
        raise ValueError("One scalar certificate per output is required")
    for j, record in enumerate(scalar_records):
        verify_record(record)
        if fingerprint(validate_problem(record["problem"])) != fingerprint(scalar_problem(p, j)):
            raise ValueError("Scalar problem does not match the joint problem")
    upper = [r["U"] for r in scalar_records]
    if any(u is None for u in upper):
        return {"status": "UNRESOLVED", "reason": "missing scalar feasible bound"}
    maximum = max(upper)
    return {"status": "CERTIFIED" if joint_record["L"] > maximum else "NOT_ESTABLISHED",
            "joint_lower": joint_record["L"], "joint_upper": joint_record["U"],
            "independent_upper_max": maximum, "independent_upper_sum": sum(upper)}


def _number(value):
    return float(Fraction(value))


def _compile_cached(models, bank=None):
    models = [validate_model(m) for m in models]
    if not models or len({m["dimension"] for m in models}) != 1:
        raise ValueError("Matching, nonempty models required")
    ordered = {}
    for shape in ([] if bank is None else bank):
        ordered.setdefault(fingerprint(shape), shape)
    for model in models:
        for shape in model["shapes"]:
            ordered.setdefault(fingerprint(shape), shape)
    keys = list(ordered)
    index = {key: i for i, key in enumerate(keys)}
    shapes = []
    for shape in ordered.values():
        center = np.array([_number(v) for v in shape["center"]])
        precision = np.array([[_number(v) for v in row] for row in shape["precision"]])
        shapes.append((center, precision))
    parameters = []
    for model in models:
        indices = [index[fingerprint(s)] for s in model["shapes"]]
        weights = np.array([_number(v) for v in model["weights"]])
        constants = np.array([[_number(v) for v in row] for row in model["consequents"]])
        parameters.append((indices, weights, constants))

    def evaluate_prepared(points):
        x = np.asarray(points, dtype=float)
        if x.ndim != 2 or x.shape[1] != models[0]["dimension"]:
            raise ValueError("Point dimension mismatch")
        exponents = []
        for center, precision in shapes:
            delta = x - center
            exponents.append(-0.5 * np.einsum("ni,ij,nj->n", delta, precision, delta))
        logs = np.stack(exponents, axis=1)
        phi = np.exp(logs - logs.max(axis=1, keepdims=True))
        outputs = []
        for indices, weights, constants in parameters:
            weighted = phi[:, indices] * weights
            denominator = weighted.sum(axis=1, keepdims=True)
            if np.any(denominator <= 0):
                raise ArithmeticError("Floating evaluation underflow; timing is unresolved")
            outputs.append((weighted @ constants) / denominator)
        result = np.concatenate(outputs, axis=1)
        if not np.all(np.isfinite(result)):
            raise ArithmeticError("Non-finite timing evaluation")
        return result

    return evaluate_prepared


def evaluate_cached(models, points, bank=None):
    """Compute each shape once per batch, shared by all model denominators."""
    return _compile_cached(models, bank)(points)


def architecture_cost(models):
    models = [validate_model(m) for m in models]
    unique = {fingerprint(s) for m in models for s in m["shapes"]}
    return {"rule_entries": sum(len(m["shapes"]) for m in models),
            "unique_gaussian_shapes": len(unique),
            "normalization_denominators": len(models),
            "stored_mass_coefficients": sum(len(m["weights"]) for m in models),
            "stored_consequent_coefficients": sum(
                len(row) for m in models for row in m["consequents"]),
            "numerator_divisions_per_point": sum(len(m["consequents"][0]) for m in models),
            "storage_scope": "coefficient slots; shared shape bank counted separately"}


def _benchmark_cost(problem, joint_record, scalar_records, repeats=7):
    p = validate_problem(problem)
    if not joint_record.get("witness") or any(not r.get("witness") for r in scalar_records):
        return {"status": "UNRESOLVED", "reason": "missing certified models"}
    joint = [joint_record["witness"]["model"]]
    independent = [r["witness"]["model"] for r in scalar_records]
    axes = [np.linspace(_number(lo), _number(hi), 513 if len(p["box"]) == 1 else 23)
            for lo, hi in p["box"]]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    measurements = {}
    for bank_name, bank in (("native_cached", None), ("common_bank", p["dictionary"])):
        times = {"joint": [], "independent": []}
        evaluators = {"joint": _compile_cached(joint, bank),
                      "independent": _compile_cached(independent, bank)}
        for evaluator in evaluators.values():
            evaluator(points)
        # Alternate ordering to reduce systematic warm-up/order effects.
        for repetition in range(repeats):
            order = ("joint", "independent")
            if repetition % 2:
                order = tuple(reversed(order))
            for label in order:
                start = time.perf_counter()
                evaluators[label](points)
                times[label].append(time.perf_counter() - start)
        measurements[bank_name] = {label: {
            "median_batch_seconds": statistics.median(values),
            "batch_seconds": values} for label, values in times.items()}
    return {"status": "MEASURED", "point_count": len(points), "repeats": repeats,
            "joint": architecture_cost(joint), "independent": architecture_cost(independent),
            "timing": measurements, "platform": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__,
            "timing_scope": "prepared NumPy batch evaluation; Gaussian exp recalculated each batch; validation/parameter parsing excluded",
            "conclusion": "Rule counts alone do not establish runtime superiority"}


def benchmark_cost(problem, joint_record, scalar_records, repeats=7):
    try:
        return _benchmark_cost(problem, joint_record, scalar_records, repeats)
    except (ValueError, ArithmeticError, FloatingPointError, OverflowError) as error:
        return {"status": "UNRESOLVED", "reason": f"{type(error).__name__}: {error}",
                "scope": "timing only; previously checked mathematical bounds remain valid"}


def expand_dictionary(problem, maximum=8):
    """Add deterministic midpoint shapes; never remove the original dictionary."""
    p = validate_problem(problem)
    p = copy.deepcopy(p)
    original = list(p["dictionary"])
    keys = {fingerprint(s) for s in original}
    for i, first in enumerate(original):
        for second in original[i + 1:]:
            if len(p["dictionary"]) >= maximum:
                return p
            shape = {"center": [str((Fraction(a) + Fraction(b)) / 2)
                                 for a, b in zip(first["center"], second["center"])],
                     "precision": [[str((Fraction(a) + Fraction(b)) / 2)
                                    for a, b in zip(arow, brow)]
                                   for arow, brow in zip(first["precision"], second["precision"])]}
            key = fingerprint(shape)
            if key not in keys:
                p["dictionary"].append(shape)
                keys.add(key)
    return validate_problem(p)
