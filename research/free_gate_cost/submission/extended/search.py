"""Generate small, independently replayable scalar witnesses for the six-curve census."""
import json
from pathlib import Path

import numpy as np
from flint import ctx
from scipy.optimize import least_squares, minimize
from scipy.special import expit

from research.free_gate_cost import lower_B_scalar as scalar, three_point, tri_search
from research.shared_budget import core
from research.shared_budget.baselines import scalar_problem

HERE = Path(__file__).resolve().parent
LEVELS = ("0.01", "0.02", "0.05")


def fit(problem):
    x = np.linspace(0, 1, 129)
    design = tri_search.basis(x)
    y = tri_search.teacher_values(problem, x).ravel()

    def value_and_jac(v):
        s = expit(design @ v[:3])
        weight = s*(1-s)*(v[3]-v[4])
        return v[4]+(v[3]-v[4])*s, np.column_stack((weight[:, None]*design, s, 1-s))

    def inequalities(z):
        residual = value_and_jac(z[:-1])[0]-y
        return np.r_[z[-1]+residual, z[-1]-residual]

    def derivatives(z):
        jac = value_and_jac(z[:-1])[1]
        return np.column_stack((np.vstack((jac, -jac)), np.ones(2*len(x))))

    best = (np.inf, None)
    for scale in (1., 2., 5.):
        lo, hi = min(y), max(y)
        seed = [0, -2., 0, hi+scale*(hi-lo), lo-scale*(hi-lo)]
        ls = least_squares(lambda z: value_and_jac(z)[0]-y, seed,
                           jac=lambda z: value_and_jac(z)[1], max_nfev=400)
        seed = np.r_[ls.x, np.max(np.abs(ls.fun))]
        opt = minimize(lambda z:z[-1], seed, method="SLSQP",
                       jac=lambda z: np.array([0.,0.,0.,0.,0.,1.]),
                       constraints={"type":"ineq","fun":inequalities,"jac":derivatives},
                       options={"ftol":1e-11,"maxiter":180})
        for v in [ls.x, opt.x[:-1]]:
            err = np.max(np.abs(value_and_jac(v)[0]-y))
            if err < best[0]:
                best = (err, v)
    return best


def generate():
    cases = json.loads((three_point.FULL / "cases.json").read_bytes())["cases"]
    for case in cases:
        if not case["id"].startswith("uiuc_"):
            continue
        for j in range(2):
            base = scalar_problem(core.validate_problem(case["problem"]), j)
            error, params = fit(base)
            entries = {"id":case["id"],"coordinate":j,"teacher_sha256":core.fingerprint(base["teacher"]),
                       "box":base["box"],"scale":base["scales"],"upper":[],"lower":[]}
            for eps in LEVELS:
                p = core.validate_problem(dict(base, tolerance=eps))
                if error < float(eps):
                    model = scalar.native_two_rules(params, p["scales"][0])
                    witness_bank = scalar.on_candidate_bank(p, model)
                    cert = core.certify_candidate(witness_bank, model, seconds=45)
                    if cert["status"] == "CERTIFIED":
                        entries["upper"].append({"epsilon":eps,"witness":{"rule_count":2,
                                              "model":model,"certificate":cert}})
                        break
            for eps in reversed(LEVELS):
                if error <= float(eps):
                    continue
                p = core.validate_problem(dict(base, tolerance=eps))
                try:
                    outer = scalar.normalized_envelopes(p)
                    leaves = scalar.search_cover(outer)
                    scalar.check_cover(outer, leaves)
                except ValueError:
                    continue
                entries["lower"].append({"epsilon":eps,"leaves":leaves})
                break
            path = HERE / f"scalar_{case['id'][:7]}_{j}.json"
            path.write_text(json.dumps(entries,indent=1)+"\n",encoding="utf8")
            print(path.name, "sampled", round(error,6), "upper", [r["epsilon"] for r in entries["upper"]],
                  "lower", [r["epsilon"] for r in entries["lower"]], flush=True)


if __name__ == "__main__":
    with ctx.workprec(192):
        generate()
