"""Find three free Gaussian rules and certify them on the original teacher domain.

Run from the TFS_v7 directory with python -B -m research.free_gate_cost.tri_search.
The default replays the saved certificates. --search fits and certifies anew.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import softmax

from research.shared_budget import core, verify


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "shared_budget" / "results" / "full" / "checkpoints"
CASES = (
    "uiuc_02_ancf_9x5_0885od_5031",
    "uiuc_04_apc29ff_9x5_kt1026_4007",
)


def archived_problem(case_id):
    path = ARCHIVE / f"{case_id}__eps_0p01.json"
    data = path.read_bytes()
    record = json.loads(data)["joint"]
    problem = core.validate_problem(record["problem"])
    if core.fingerprint(problem) != record["problem_sha256"] or problem["tolerance"] != "1/100":
        raise ValueError("Frozen source fingerprint or tolerance differs")
    return problem, hashlib.sha256(data).hexdigest()


def basis(x):
    t = 2 * x - 1
    return np.column_stack((t * t, t, np.ones_like(t)))


def teacher_values(problem, x):
    model = problem["teacher"]
    real = lambda value: float(Fraction(value))
    centers = np.array([real(s["center"][0]) for s in model["shapes"]])
    prec = np.array([real(s["precision"][0][0]) for s in model["shapes"]])
    log_w = np.log([real(w) for w in model["weights"]])
    phi = softmax(log_w - prec * (x[:, None] - centers) ** 2 / 2, axis=1)
    return (phi @ np.array([[real(c) for c in row] for row in model["consequents"]])
            / [real(scale) for scale in problem["scales"]])


def fitted_values(parameters, features, with_jacobian=False):
    gate = parameters[:6].reshape(2, 3)
    outputs = parameters[6:].reshape(3, 2)
    weights = softmax(np.column_stack((features @ gate.T, np.zeros(len(features)))), axis=1)
    y = weights @ outputs
    if not with_jacobian:
        return y
    # Softmax derivative with respect to each non-reference score.
    slope = weights[:, :2, None] * (outputs[None, :2, :] - y[:, None, :])
    gate_jac = np.einsum("nir,nk->nrik", slope, features).reshape(-1, 6)
    output_jac = np.einsum("ni,rs->nris", weights, np.eye(2)).reshape(-1, 6)
    return np.column_stack((gate_jac, output_jac))


def initial_guess(magnitude, y, features):
    # Equal-width Gaussians centered at t=-1,0,1 with the last score as reference.
    gate = np.array([[0, -4 * magnitude, 0], [0, -2 * magnitude, magnitude]])
    weights = softmax(np.column_stack((features @ gate.T, np.zeros(len(y)))), axis=1)
    outputs = np.linalg.lstsq(weights, y, rcond=None)[0]
    return np.concatenate((gate.ravel(), outputs.ravel()))


def native_model(parameters, scales):
    """Softmax is invariant under a common quadratic, linear or constant shift."""
    coeff = np.vstack((parameters[:6].reshape(2, 3), np.zeros(3)))
    # Convert score a*t^2+b*t+c to x with t=2*x-1.
    a, b, c = coeff.T
    quad = 4 * a
    linear = 2 * b - 4 * a
    constant = a - b + c
    # Make all quadratic coefficients strictly negative; use a common linear
    # shift so that the three native Gaussian centers are reasonably local.
    prec = 2 * (max(quad) + 6 - quad)
    linear += np.mean(prec * 0.5 - linear)
    centers = linear / prec
    log_weights = constant + prec * centers ** 2 / 2
    weights = np.exp(log_weights - max(log_weights))
    native_y = parameters[6:].reshape(3, 2) * [float(Fraction(s)) for s in scales]
    decimal = lambda x: format(x, ".15g")
    return core.validate_model({
        "dimension": 1, "weights": [decimal(w) for w in weights],
        "shapes": [{"center": [decimal(mu)], "precision": [[decimal(p)]]}
                   for mu, p in zip(centers, prec)],
        "consequents": [[decimal(c) for c in row] for row in native_y],
    })


def minimax(parameters, features, y):
    """Solve the sampled Chebyshev epigraph from a least-squares initializer."""
    def inequalities(z):
        residual = (fitted_values(z[:-1], features) - y).ravel()
        return np.r_[z[-1] - residual, z[-1] + residual]

    def derivative(z):
        jac = fitted_values(z[:-1], features, True)
        return np.column_stack((np.vstack((-jac, jac)), np.ones(2 * len(jac))))

    p0 = np.r_[parameters, np.max(np.abs(fitted_values(parameters, features) - y))]
    objective_gradient = np.zeros_like(p0)
    objective_gradient[-1] = 1
    result = minimize(lambda z: z[-1], p0, jac=lambda z: objective_gradient,
                      method="SLSQP", constraints={"type": "ineq", "fun": inequalities,
                                                   "jac": derivative},
                      options={"ftol": 1e-11, "maxiter": 500})
    return result.x[:-1]


def fit(problem):
    x = np.linspace(0, 1, 129)
    features, y = basis(x), teacher_values(problem, x)
    xd = np.linspace(0, 1, 2049)
    dense, yd = basis(xd), teacher_values(problem, xd)
    best, trace = None, []
    for magnitude in (1, 2, 0.5, 4, 8):
        p = initial_guess(magnitude, y, features)
        result = least_squares(lambda z: (fitted_values(z, features) - y).ravel(), p,
                               jac=lambda z: fitted_values(z, features, True),
                               max_nfev=1600, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        parameters = result.x
        error = float(np.max(np.abs(fitted_values(parameters, dense) - yd)))
        refined = False
        if error >= 0.008:
            proposal = minimax(parameters, features, y)
            trial_error = float(np.max(np.abs(fitted_values(proposal, dense) - yd)))
            if trial_error < error:
                parameters, error, refined = proposal, trial_error, True
        trace.append({"initial_magnitude": magnitude, "function_calls": result.nfev,
                      "minimax_refined": refined, "grid_error": error})
        if best is None or error < best[0]:
            best = (error, parameters)
        if error < 0.0098:
            break
    return native_model(best[1], problem["scales"]), trace


def candidate_problem(problem, model):
    """Select this legal free bank solely to replay its continuous upper bound."""
    model = core.validate_model(model)
    if model["dimension"] != 1 or len(model["shapes"]) != 3 or len(model["consequents"][0]) != 2:
        raise ValueError("Expected three one-dimensional gates and two constant outputs")
    bounds = [max(Fraction(1), *(abs(Fraction(row[j]) / Fraction(scale))
                                 for row in model["consequents"]))
              for j, scale in enumerate(problem["scales"])]
    return core.validate_problem({**problem, "dictionary": model["shapes"],
                                  "consequent_bounds": list(map(str, bounds))})


def search(case_id):
    problem, source_hash = archived_problem(case_id)
    model, trace = fit(problem)
    print(case_id, trace, flush=True)
    native_problem = candidate_problem(problem, model)
    # Resolve the bound to the next thousandth above the sampled error. Only
    # the continuous proof is used to decide whether the original 1% target holds.
    certificate_tolerance = min(Fraction(problem["tolerance"]),
                                Fraction(int(1000 * min(t["grid_error"] for t in trace)) + 1, 1000))
    cert = core.certify_candidate({**native_problem, "tolerance": str(certificate_tolerance)},
                                  model, seconds=240)
    if cert["status"] != "CERTIFIED":
        raise RuntimeError(f"No continuous upper certificate: {cert}")
    return {"case_id": case_id, "source_sha256": source_hash,
            "problem_sha256": core.fingerprint(problem), "fit_trace": trace,
            "witness": {"rule_count": 3, "model": model, "certificate": cert}}


def replay(case_id, record):
    problem, source_hash = archived_problem(case_id)
    if (record["case_id"] != case_id or record["source_sha256"] != source_hash
            or record["problem_sha256"] != core.fingerprint(problem)):
        raise ValueError("Certificate and source differ")
    witness = record["witness"]
    verify._verify_upper(candidate_problem(problem, witness["model"]), witness)
    return float(Fraction(witness["certificate"]["upper_bound"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    for case_id in CASES:
        path = HERE / f"triangle_candidates_{case_id}.json"
        record = search(case_id) if args.search else json.loads(path.read_bytes())
        upper = replay(case_id, record)
        if args.search:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            temp.replace(path)
        print(f"{case_id}: continuous upper {upper:.10f} <= 0.01", flush=True)


if __name__ == "__main__":
    main()
