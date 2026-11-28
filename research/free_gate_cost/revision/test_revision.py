"""Quick checks of the revision helpers (python -m pytest -q research/free_gate_cost/revision)."""
from fractions import Fraction as Q

import numpy as np
from flint import ctx

from research.free_gate_cost import three_point
from research.free_gate_cost.revision import common, teacher_fidelity
from research.shared_budget import core


def test_cases_and_raw_rows_are_bound():
    cases = common.load_cases()
    assert len(cases) == 6
    for case in cases:
        rows = common.raw_rows(case)
        roles = common.splits(case)          # raises unless the roles partition the rows
        assert sum(map(len, roles.values())) == len(rows)


def test_strip_radius_matches_paper_bound():
    points = [(Q(0), Q(0)), (Q(1), Q(0)), (Q(0), Q(1))]
    assert teacher_fidelity.strip_radius(*points) == Q(1, 4)
    with ctx.workprec(192):
        joint, _ = three_point.geometric_lower_bounds([[core.ball(a), core.ball(b)] for a, b in points])
    assert joint == Q(1, 4)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(1)
    k, q = 3, 2
    feats = common.basis(np.linspace(0, 1, 7))
    p = rng.normal(size=3 * (k - 1) + k * q)
    jac = common.predict(p, feats, k, q, True)
    num = np.empty_like(jac)
    for i in range(len(p)):
        d = np.zeros_like(p)
        d[i] = 1e-6
        num[:, i] = ((common.predict(p + d, feats, k, q) - common.predict(p - d, feats, k, q)) / 2e-6).ravel()
    assert np.allclose(jac, num, atol=1e-6)


def test_gaussian_gate_and_native_model_preserve_firing():
    t = np.array([-0.8, 0.1, 0.9])
    m = np.array([2.0, 5.0, 1.5])
    x = np.linspace(0, 1, 11)
    gate = common.gaussian_gate(t, m)
    direct = np.exp(-m * ((2 * x[:, None] - 1) - t) ** 2)
    assert np.allclose(common.gate_weights(gate, common.basis(x)), direct / direct.sum(1, keepdims=True))
    out = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25]])
    params = np.r_[gate.ravel(), out.ravel()]
    scales = np.array([0.03, 0.008])
    model = common.native_model(params, 3, 2, scales)
    assert np.allclose(common.outputs(model, x, scales), common.predict(params, common.basis(x), 3, 2), atol=1e-10)


def test_teacher_certifies_against_itself():
    case = common.load_cases()[0]
    problem = common.problem_at(case, "0.01")
    summary, cert = common.certify(problem, problem["teacher"], seconds=30)
    assert summary["status"] == "CERTIFIED" and cert["kind"] == "identity"


def test_published_witness_replays_through_common_certify():
    case = common.case_by_id("uiuc_02")
    problem = common.problem_at(case, "0.01")
    record = common.read_json(common.PACKAGE / f"triangle_candidates_{case['id']}.json")
    model = record["witness"]["model"]
    assert common.sup_error(model, problem) < 0.01
    summary, _ = common.certify(problem, model, seconds=300)
    assert summary["status"] == "CERTIFIED"
    bounded, _ = common.certify(problem, model, consequent_bounds=problem["consequent_bounds"], seconds=30)
    assert bounded["status"] == "CLASS_VIOLATION"
