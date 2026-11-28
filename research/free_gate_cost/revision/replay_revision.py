"""Replay the stored M4 certificates without rerunning any search.

For every CERTIFIED record in ``results/<stamp>/m4`` and ``results/<stamp>/m4b`` this
rebuilds the candidate problem from the frozen case inventory, checks the consequent
class exactly (the fixed-dictionary bound for ``frozen_bounds`` records, the
training-output range for ``training_range`` records) and replays the stored dyadic
certificate with ``verify._verify_upper``.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from fractions import Fraction as Q
from pathlib import Path

from flint import ctx

from research.free_gate_cost.revision import common
from research.shared_budget import core, verify

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "results" / "20261120T112754Z"


def replay(record):
    case = common.case_by_id(record["case"])
    problem = common.problem_at(case, record["epsilon"])
    model = record["model"]
    if record["variant"] == "frozen_bounds":
        bounds = problem["consequent_bounds"]
    else:
        bounds = common.lenient_bounds(problem, model)
    candidate = core.validate_problem(dict(problem, dictionary=model["shapes"],
                                           tolerance=str(Q(record["epsilon"])),
                                           consequent_bounds=list(map(str, bounds))))
    core.check_candidate_class(candidate, model)
    if record["variant"] == "training_range":
        lows, highs = common.training_output_box(case, problem)
        scales = [Q(s) for s in problem["scales"]]
        for row in model["consequents"]:
            for value, s, lo, hi in zip(row, scales, lows, highs):
                if not Q(lo) <= Q(value) / s <= Q(hi):
                    raise ValueError("consequent outside the training-output range")
    witness = {"rule_count": len(model["shapes"]), "model": model, "certificate": record["certificate"]}
    verify._verify_upper(candidate, witness)
    return Q(record["certificate"]["upper_bound"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    args = parser.parse_args()
    paths = sorted(glob.glob(str(args.results / "m4" / "*.json")) + glob.glob(str(args.results / "m4b" / "*.json")))
    counts = {}
    with ctx.workprec(192):
        for path in paths:
            record = json.loads(Path(path).read_bytes())
            if record.get("status") != "CERTIFIED":
                continue
            started = time.perf_counter()
            upper = replay(record)
            if upper > Q(record["epsilon"]):
                raise ValueError(f"{path}: upper bound above the tolerance")
            key = record["variant"]
            counts[key] = counts.get(key, 0) + 1
            print(f"OK {Path(path).name}: rules={len(record['model']['shapes'])} "
                  f"upper={float(upper):.6f} leaves={len(record['certificate']['leaves'])} "
                  f"({time.perf_counter() - started:.2f} s)")
    print("REPLAYED", json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
