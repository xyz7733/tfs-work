"""Wall-clock cost of every certificate in the census, on one host.

Replay (default) re-verifies every archived certificate from its stored data:
  * the three-point joint and scalar bounds of each curve;
  * per curve and tolerance, the fixed-dictionary records (continuous upper
    certificate of the witness plus every support exclusion), joint and scalar;
  * the scalar four-point exclusion covers and two-rule scalar witnesses;
  * the two free three-rule joint witnesses.
Generation (``--generate``) recomputes them from scratch: the fixed-dictionary
solver with the archived options, the continuous certificates of the free
witnesses, and the four-point exclusion covers.

Times are single-threaded wall-clock seconds; the per-task child processes run
side by side on separate cores.
"""
from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction as Q
from pathlib import Path

from flint import ctx

from research.free_gate_cost import lower_B_scalar as scalar, three_point, tri_search
from research.free_gate_cost.revision import common, guard
from research.free_gate_cost.submission.extended import census
from research.shared_budget import core, solver, verify
from research.shared_budget.baselines import scalar_problem

CHANNELS = ("joint", "thrust", "power")


def clock(fn, *args):
    started = time.perf_counter()
    value = fn(*args)
    return value, time.perf_counter() - started


def checkpoint_path(case_id, eps):
    return three_point.FULL / "checkpoints" / f"{case_id}__eps_{eps.replace('.', 'p')}.json"


def replay_curve(case_id):
    case = common.case_by_id(case_id)
    out = {"case": case_id, "tolerances": {}}
    with ctx.workprec(192):
        (joint_lb, scalar_lb), seconds = clock(census.check_case, case)
        out["three_point"] = {"seconds": seconds, "joint_lower": float(joint_lb),
                              "scalar_lower": [float(v) for v in scalar_lb]}
        for eps in common.LEVELS:
            data = json.loads(checkpoint_path(case_id, eps).read_bytes())
            records = [data["joint"], *data["independent"]["records"]]
            rows = []
            for channel, record in zip(CHANNELS, records):
                _, seconds = clock(verify.verify_record, record)
                witness = record["witness"] or {}
                cert = witness.get("certificate") or {}
                rows.append({"channel": channel, "replay_seconds": seconds,
                             "original_solve_seconds": record.get("elapsed_seconds"),
                             "rules": record["U"], "upper_leaves": len(cert.get("leaves", [])),
                             "support_exclusions": len(record["certificates"]),
                             "dictionary_size": record["coverage"]["dictionary_size"]})
            out["tolerances"][eps] = {"fixed_dictionary": rows,
                                      "original_worker": data.get("worker")}
        out["scalar_proofs"] = []
        for j in range(2):
            source = json.loads((census.HERE / f"scalar_{case_id[:7]}_{j}.json").read_bytes())
            _, seconds = clock(census.scalar_evidence, case, j)
            out["scalar_proofs"].append({
                "coordinate": j, "replay_seconds": seconds,
                "two_rule_witnesses": [{"epsilon": u["epsilon"],
                                        "leaves": len(u["witness"]["certificate"]["leaves"])}
                                       for u in source["upper"]],
                "four_point_covers": [{"epsilon": l["epsilon"], "rectangles": len(l["leaves"])}
                                      for l in source["lower"]]})
        if case_id in tri_search.CASES:
            record = common.read_json(common.PACKAGE / f"triangle_candidates_{case_id}.json")
            upper, seconds = clock(tri_search.replay, case_id, record)
            out["free_joint_witness"] = {"replay_seconds": seconds, "upper_bound": upper,
                                         "leaves": len(record["witness"]["certificate"]["leaves"])}
    return out


def generate_fixed(case_id, eps, channel):
    data = json.loads(checkpoint_path(case_id, eps).read_bytes())
    record = [data["joint"], *data["independent"]["records"]][CHANNELS.index(channel)]
    with ctx.workprec(192):
        fresh, seconds = clock(solver.solve, record["problem"], record["options"])
    return {"case": case_id, "epsilon": eps, "channel": channel, "seconds": seconds,
            "archived_seconds": record.get("elapsed_seconds"),
            "L": fresh["L"], "U": fresh["U"], "archived_L": record["L"], "archived_U": record["U"],
            "status": fresh["status"], "agrees_with_archive": [fresh["L"], fresh["U"]] == [record["L"], record["U"]]}


def generate_free_witness(case_id):
    record = common.read_json(common.PACKAGE / f"triangle_candidates_{case_id}.json")
    problem, _ = tri_search.archived_problem(case_id)
    candidate = tri_search.candidate_problem(problem, record["witness"]["model"])
    tolerance = Q(problem["tolerance"])
    cert, seconds = clock(core.certify_candidate, dict(candidate, tolerance=str(tolerance)),
                          record["witness"]["model"], 1800.0)
    return {"case": case_id, "tolerance": str(tolerance), "seconds": seconds, "status": cert["status"],
            "leaves": len(cert.get("leaves", [])), "upper_bound": cert.get("upper_bound")}


def generate_cover(case_id, j, eps):
    case = common.case_by_id(case_id)
    base = scalar_problem(core.validate_problem(case["problem"]), j)
    problem = core.validate_problem(dict(base, tolerance=eps))
    with ctx.workprec(192):
        envelopes, env_seconds = clock(scalar.normalized_envelopes, problem)
        leaves, seconds = clock(scalar.search_cover, envelopes)
        _, check_seconds = clock(scalar.check_cover, envelopes, leaves)
    return {"case": case_id, "coordinate": j, "epsilon": eps, "envelope_seconds": env_seconds,
            "search_seconds": seconds, "check_seconds": check_seconds, "rectangles": len(leaves)}


def generation_tasks():
    tasks = []
    for case in common.load_cases():
        for eps in common.LEVELS:
            for channel in CHANNELS:
                tasks.append((("fixed", case["id"], eps, channel), generate_fixed, (case["id"], eps, channel)))
        for j in range(2):
            source = json.loads((census.HERE / f"scalar_{case['id'][:7]}_{j}.json").read_bytes())
            for item in source["lower"]:
                tasks.append((("cover", case["id"], j, item["epsilon"]), generate_cover,
                              (case["id"], j, item["epsilon"])))
    for case_id in tri_search.CASES:
        tasks.append((("free_witness", case_id), generate_free_witness, (case_id,)))
    return tasks


def _call(fn, args):
    return fn(*args)


def host():
    info = common.environment()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return info


def summarize(report, out_dir):
    lines = ["# Certificate runtimes", "", f"Host: {report['host'].get('cpu_model', '?')}, "
             f"{report['host']['cpu_count']} logical CPUs, Python {report['host']['python']}, "
             f"python-flint {report['host']['python_flint']}", "",
             "## Replay (seconds, single thread)", "",
             "| curve | three-point | fixed dict. joint 1/2/5 % | fixed dict. scalars (sum) | scalar proofs | free witness |",
             "|---|---|---|---|---|---|"]
    for row in report.get("replay", []):
        if "error" in row:
            lines.append(f"| {row.get('case', '?')} | error | | | | |")
            continue
        joint = "/".join(f"{row['tolerances'][e]['fixed_dictionary'][0]['replay_seconds']:.2f}" for e in common.LEVELS)
        scal = sum(r["replay_seconds"] for e in common.LEVELS for r in row["tolerances"][e]["fixed_dictionary"][1:])
        sp = sum(p["replay_seconds"] for p in row["scalar_proofs"])
        fw = row.get("free_joint_witness")
        lines.append(f"| {row['case'][:7]} | {row['three_point']['seconds']:.4f} | {joint} | {scal:.2f} | {sp:.2f} | "
                     f"{fw['replay_seconds']:.2f} ({fw['leaves']} leaves)" if fw else
                     f"| {row['case'][:7]} | {row['three_point']['seconds']:.4f} | {joint} | {scal:.2f} | {sp:.2f} | - |")
    if report.get("generate"):
        lines += ["", "## Generation from scratch (seconds, single thread)", "",
                  "| task | seconds | detail |", "|---|---|---|"]
        for key, row in sorted(report["generate"].items()):
            if "error" in row:
                lines.append(f"| {key} | error | {row['error'].splitlines()[0]} |")
            elif key.startswith("('fixed'"):
                lines.append(f"| {key} | {row['seconds']:.2f} | L=U={row['U']} ({'agrees' if row['agrees_with_archive'] else 'DIFFERS'}); archived {row['archived_seconds']:.2f} s |")
            elif key.startswith("('cover'"):
                lines.append(f"| {key} | {row['search_seconds']:.2f} | {row['rectangles']} rectangles, check {row['check_seconds']:.2f} s |")
            else:
                lines.append(f"| {key} | {row['seconds']:.2f} | {row['status']}, {row['leaves']} leaves |")
    (Path(out_dir) / "runtimes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    workers = args.workers or guard.default_workers(per_task_mib=800)
    log = lambda m: print(m, flush=True)
    replay = guard.run_parallel(replay_curve, [(c["id"], (c["id"],)) for c in common.load_cases()],
                                workers, per_task_mib=800, log=log)
    report = {"host": host(), "replay": [dict(v, case=k) if "error" in v else v for k, v in sorted(replay.items())]}
    if args.generate:
        tasks = [(key, (fn, a)) for key, fn, a in generation_tasks()]
        generated = guard.run_parallel(_call, tasks, workers, per_task_mib=800, log=log)
        report["generate"] = {str(k): v for k, v in generated.items()}
    common.write_json(Path(args.out) / "runtimes.json", report)
    summarize(report, args.out)


if __name__ == "__main__":
    main()
