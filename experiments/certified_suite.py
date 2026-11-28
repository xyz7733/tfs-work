"""Frozen synthetic jobs and an independent Fraction-only certificate verifier.

The --verify-dir path does not import certified.py, NumPy, or SciPy. It rebuilds
the primitive tuple, convolution constraints and support-cover clauses itself.
One job writes one reviewable JSON record, including failures and UNKNOWNs.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import sys
import time
import traceback
from fractions import Fraction as F
from pathlib import Path


def _read_poly(obj):
    return {int(e): F(v) for e, v in (obj.items() if isinstance(obj, dict) else enumerate(obj)) if F(v)}


def _encode(poly):
    return {str(e): str(v) for e, v in sorted(poly.items()) if v}


def _product(left, right):
    answer = {}
    for a, x in left.items():
        for b, y in right.items():
            answer[a + b] = answer.get(a + b, F(0)) + x * y
    return {e: v for e, v in answer.items() if v}


def _ordinary_remainder(a, b):
    rem = dict(a)
    while rem and max(rem) >= max(b):
        exponent = max(rem) - max(b)
        ratio = rem[max(rem)] / b[max(b)]
        for e, v in b.items():
            index = e + exponent
            rem[index] = rem.get(index, F(0)) - ratio * v
            if not rem[index]:
                del rem[index]
    return rem


def _common_gcd(polys):
    shift = min(e for p in polys for e in p)
    ps = [{e - shift: v for e, v in p.items()} for p in polys]
    current = ps[0]
    for item in ps[1:]:
        other = item
        while other:
            current, other = other, _ordinary_remainder(current, other)
    lead = current[max(current)]
    return {e: v / lead for e, v in current.items()}


def _instance(size, category, seed):
    rng = random.Random(1000003 * size + 10007 * seed + {"planted_factor": 11, "signed_core": 23, "irreducible": 37}[category])
    dictionary = list(range(size))
    if category == "planted_factor":
        core_degree = max(1, size // 2 - 1)
        d = {e: F(rng.randrange(1, 8)) for e in range(core_degree + 1)}
        ns = [{0: F(rng.randrange(1, 6))},
              {e: F(rng.randrange(-5, 6), rng.randrange(1, 5)) for e in range(core_degree + 1)}]
        factor = {e: F(rng.randrange(1, 6)) for e in range(size - core_degree)}
        d, ns = _product(d, factor), [_product(n, factor) for n in ns]
        known = None
    elif category == "signed_core":
        m = 2 * ((size - 1) // 4)
        ratio = F(rng.randrange(1, 5), rng.randrange(1, 5))
        q = {e: (-ratio) ** e for e in range(m + 1)}
        h = {e: F(2 if e in (0, m) else 3) * ratio ** e for e in range(m + 1)}
        d = _product(q, h)
        ns = [h, {e + m: v * ratio ** m for e, v in h.items()}]
        extra_degree = size - 1 - 2 * m
        factor = {e: F(rng.randrange(1, 5)) for e in range(extra_degree + 1)}
        d, ns = _product(d, factor), [_product(n, factor) for n in ns]
        known = 2 * m + 1
    else:
        d = {e: F(rng.randrange(1, 8)) for e in dictionary}
        ns = [{0: F(1)}, {e: F(rng.randrange(-5, 6), rng.randrange(1, 5)) for e in dictionary}]
        known = size
    return {"denominator": _encode(d), "numerators": [_encode(n) for n in ns], "dictionary": dictionary}, known


def build_jobs():
    """The frozen 345-job matrix; IDs and generation rules are deterministic."""
    jobs = []

    def add(identifier, group, category, size, seed, inp, known=None, bits=None, smoke=False):
        digest = hashlib.sha256(json.dumps(inp, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        jobs.append({"id": identifier, "group": group, "class": category, "dictionary_size": size,
                     "seed": seed, "coefficient_bits": bits, "time_limit_seconds": 300.,
                     "smoke": smoke, "input": inp, "input_sha256": digest,
                     "known_rule_count": known, "generation_version": "certified_synthetic_v1"})

    for size in (6, 8, 10):
        for category in ("planted_factor", "signed_core", "irreducible"):
            for seed in range(20):
                inp, known = _instance(size, category, seed)
                add(f"main_n{size}_{category}_s{seed:02d}", "main", category, size, seed, inp, known,
                    smoke=size == 6 and seed == 0 and category in ("planted_factor", "signed_core"))
    for category in ("hole_dictionary", "negative_indices"):
        for seed in range(10):
            inp, known = _instance(8, "planted_factor", seed)
            transform = (lambda e: 2 * e) if category == "hole_dictionary" else (lambda e: e - 4)
            inp = {"denominator": {str(transform(int(e))): v for e, v in inp["denominator"].items()},
                   "numerators": [{str(transform(int(e))): v for e, v in n.items()} for n in inp["numerators"]],
                   "dictionary": [transform(e) for e in inp["dictionary"]]}
            add(f"adversarial_{category}_s{seed:02d}", "adversarial", category, 8, seed, inp, known)
    for bits in (8, 16, 24, 32, 48):
        for seed in range(20):
            inp, _ = _instance(6, "irreducible", seed)
            inp["denominator"][str(seed % 6)] = str(F(1, 2 ** bits))
            add(f"pressure_b{bits}_s{seed:02d}", "coefficient_pressure", "tiny_positive", 6, seed,
                inp, 6, bits=bits, smoke=bits == 48 and seed == 0)
    for size in (12, 16, 20):
        for category in ("planted_factor", "signed_core", "irreducible"):
            for seed in range(5):
                inp, known = _instance(size, category, seed)
                add(f"scaling_n{size}_{category}_s{seed:02d}", "scaling", category, size, seed, inp, known)
    return jobs


def verify_result(result):
    """Independently verify model witnesses, exclusions, and minimum claims.

    Only Python standard-library integer/Fraction operations are used. No
    solver status, solver matrix, or solver verification helper is trusted.
    """
    if "result" in result:
        result = result["result"]
    errors = []
    try:
        inp = result["input"]
        original = [_read_poly(inp["denominator"])] + [_read_poly(n) for n in inp["numerators"]]
        reduced = [_read_poly(result["reduced"]["denominator"])] + [_read_poly(n) for n in result["reduced"]["numerators"]]
        dictionary = sorted(set(int(e) for e in inp["dictionary"]))
        if not dictionary or not original[0] or not reduced[0] or len(original) != len(reduced):
            raise ValueError("invalid model tuple")
        if min(reduced[0]) != 0:
            raise ValueError("reduced denominator is not monomial-normalized")
        if any(_product(original[q], reduced[0]) != _product(reduced[q], original[0])
               for q in range(1, len(original))):
            raise ValueError("primitive tuple does not represent the input mapping")
        if len(_common_gcd(reduced)) != 1:
            raise ValueError("reduced tuple is not jointly coprime")
        minimum = min(e for p in reduced for e in p)
        maximum = max(e for p in reduced for e in p)
        h_indices = list(range(min(dictionary) - minimum, max(dictionary) - maximum + 1))
        if result["reduced"]["multiplier_indices"] != h_indices:
            raise ValueError("invalid multiplier bounds")
        labels = {}
        drows = {}
        normalize = [F(0)] * len(h_indices)
        for q, poly in enumerate(reduced):
            for e in range(min(dictionary), max(dictionary) + 1):
                row = [poly.get(e - j, F(0)) for j in h_indices]
                labels[f"D:{e}" if q == 0 else f"N:{q-1}:{e}"] = row
                if q == 0:
                    drows[e] = row
                    normalize = [a + b for a, b in zip(normalize, row)]
        labels["NORMALIZE"] = normalize
        bit = {e: 1 << j for j, e in enumerate(dictionary)}
        covers = []
        for index, cert in enumerate(result["support_certificates"]):
            y = {label: F(v) for label, v in cert["equation_multipliers"].items() if F(v)}
            lhs = [F(0)] * len(h_indices)
            for label, v in y.items():
                if label not in labels:
                    raise ValueError(f"certificate {index}: unknown equality")
                lhs = [a + v * b for a, b in zip(lhs, labels[label])]
            constant = y.get("NORMALIZE", F(0))
            alpha = {int(e): F(v) for e, v in cert.get("weights", {}).items() if F(v)}
            if cert["kind"] == "linear_inconsistency":
                if any(lhs) or constant == 0 or F(cert["contradiction"]) != constant or alpha:
                    raise ValueError(f"certificate {index}: invalid equality contradiction")
            elif cert["kind"] == "strict_farkas":
                if not alpha or any(v < 0 for v in alpha.values()) or not set(alpha) <= set(dictionary):
                    raise ValueError(f"certificate {index}: invalid nonnegative weights")
                right = [F(0)] * len(h_indices)
                for e, v in alpha.items():
                    right = [a + v * b for a, b in zip(right, drows[e])]
                if lhs != right or constant > 0 or F(cert["bound"]) != constant:
                    raise ValueError(f"certificate {index}: invalid strict Farkas identity/bound")
            else:
                raise ValueError(f"certificate {index}: unknown kind")
            absent = sorted({int(label.rsplit(":", 1)[1]) for label in y if label != "NORMALIZE"})
            active = sorted(e for e, v in alpha.items() if v > 0)
            if cert["required_absent"] != absent or cert["required_active"] != active:
                raise ValueError(f"certificate {index}: clause requirements are incorrect")
            absent_mask = sum(bit.get(e, 0) for e in absent)
            active_mask = sum(bit[e] for e in active)
            covers.append((absent_mask, active_mask))

        candidate = result.get("candidate")
        if candidate:
            d = _read_poly(candidate["denominator"])
            ns = [_read_poly(n) for n in candidate["numerators"]]
            if not d or any(v <= 0 for v in d.values()) or not set(d) <= set(dictionary):
                raise ValueError("candidate denominator is not a legal positive dictionary support")
            if sum(d.values()) != 1 or candidate["support"] != sorted(d) or candidate["rule_count"] != len(d):
                raise ValueError("candidate normalization or reported support is invalid")
            if len(ns) != len(original) - 1 or any(not set(n) <= set(d) for n in ns):
                raise ValueError("candidate numerator leaks beyond denominator support")
            if F(candidate["positive_margin"]) != min(d.values()):
                raise ValueError("candidate positive margin is incorrect")
            h = _read_poly(candidate["multiplier"])
            if not set(h) <= set(h_indices) or _product(reduced[0], h) != d:
                raise ValueError("candidate multiplier does not reconstruct denominator")
            for q, n in enumerate(ns):
                if _product(original[q + 1], d) != _product(n, original[0]) or _product(reduced[q + 1], h) != n:
                    raise ValueError("candidate fails exact cross products")
                consequences = {int(e): F(v) for e, v in candidate["consequents"][q].items()}
                if consequences != {e: n.get(e, F(0)) / d[e] for e in d}:
                    raise ValueError("candidate consequent decoding is incorrect")
        status = result["optimality_status"]
        if status not in ("OPTIMAL", "UNKNOWN", "INFEASIBLE"):
            raise ValueError("unknown optimality status")
        if status == "OPTIMAL" and not candidate:
            raise ValueError("OPTIMAL has no exact feasible candidate")
        if status == "INFEASIBLE" and candidate:
            raise ValueError("INFEASIBLE contains a feasible candidate")
        checked = 0
        if status in ("OPTIMAL", "INFEASIBLE"):
            bound = candidate["rule_count"] if candidate else len(dictionary) + 1
            for size in range(1, bound):
                for support in itertools.combinations(dictionary, size):
                    mask = sum(bit[e] for e in support)
                    if not any(mask & absent == 0 and mask & active == active for absent, active in covers):
                        raise ValueError(f"uncertified smaller support: {support}")
                    checked += 1
            reported = result["coverage"]
            if not reported["complete_smaller_supports"] or reported["smaller_supports_total"] != checked:
                raise ValueError("complete-coverage totals disagree with independent enumeration")
        return {"valid": True, "optimality_status": status, "candidate_verified": bool(candidate),
                "certificates_verified": len(covers), "smaller_supports_independently_checked": checked,
                "checker": "independent standard-library Fraction algebra and support enumeration", "errors": []}
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        return {"valid": False, "errors": errors,
                "checker": "independent standard-library Fraction algebra and support enumeration"}


def run_job(job, time_limit=None):
    started = time.monotonic()
    record = {"suite": "certified", "job": job,
              "environment": {"python": sys.version, "platform": platform.platform()}, "execution_status": "SUCCESS"}
    try:
        try:
            from .certified import solve_realization
        except ImportError:
            from certified import solve_realization
        import numpy
        import scipy
        record["environment"].update({"numpy": numpy.__version__, "scipy": scipy.__version__})
        inp = job["input"]
        record["result"] = solve_realization(inp["denominator"], inp["numerators"], inp["dictionary"],
                                             time_limit=job["time_limit_seconds"] if time_limit is None else time_limit)
        record["verification"] = verify_result(record["result"])
        if not record["verification"]["valid"]:
            record["execution_status"] = "CERTIFICATE_RECHECK_FAILED"
    except Exception as exc:
        record["execution_status"] = "FAILED"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["wall_seconds"] = time.monotonic() - started
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print frozen jobs as a JSON list")
    parser.add_argument("--smoke", action="store_true", help="select the three representative frozen jobs")
    parser.add_argument("--job-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--time-limit", type=float, help="explicit recorded override; frozen default is 300s")
    parser.add_argument("--verify-dir", type=Path, help="independently recheck every JSON job record")
    args = parser.parse_args()
    if args.verify_dir:
        reports = []
        for path in sorted(args.verify_dir.glob("*.json")):
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
                if obj.get("execution_status") in ("FAILED", "CERTIFICATE_RECHECK_FAILED"):
                    report = {"valid": False, "errors": [f"preserved execution status: {obj['execution_status']}"]}
                else:
                    report = verify_result(obj)
            except Exception as exc:
                report = {"valid": False, "errors": [f"{type(exc).__name__}: {exc}"]}
            reports.append({"file": str(path), **report})
        payload = {"files_checked": len(reports), "valid": bool(reports) and all(r["valid"] for r in reports),
                   "reports": reports}
        print(json.dumps(payload, indent=2))
        return 0 if payload["valid"] else 1
    jobs = build_jobs()
    if args.smoke:
        jobs = [job for job in jobs if job["smoke"]]
    if args.list:
        print(json.dumps(jobs, indent=2))
        return 0
    if not args.job_id or args.output is None:
        parser.error("choose --list, --verify-dir, or --job-id ID --output PATH")
    job = next((job for job in jobs if job["id"] == args.job_id), None)
    if job is None:
        parser.error(f"unknown job ID: {args.job_id}")
    record = run_job(job, args.time_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"job_id": job["id"], "execution_status": record["execution_status"],
                      "optimality_status": record.get("result", {}).get("optimality_status"),
                      "wall_seconds": record["wall_seconds"], "output": str(args.output)}))
    return 0 if record["execution_status"] == "SUCCESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
