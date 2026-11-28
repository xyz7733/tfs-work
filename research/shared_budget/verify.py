"""Certificate replay: no LP call and no trust in search coverage counters."""
from __future__ import annotations

import itertools
from fractions import Fraction as Q

from flint import ctx

from . import core


def _verify_upper(problem, witness):
    candidate = core.check_candidate_class(problem, witness["model"])
    if witness["rule_count"] != len(candidate["shapes"]):
        raise ValueError("Incorrect candidate rule count")
    certificate = witness["certificate"]
    if certificate.get("status") != "CERTIFIED":
        raise ValueError("An unverified candidate is not an upper bound")
    previous = ctx.prec
    precision = int(certificate["precision_bits"])
    if precision < 64:
        raise ValueError("Invalid certificate precision")
    ctx.prec = precision
    try:
        claimed = core.rational(certificate["upper_bound"])
        if not 0 <= claimed <= core.rational(problem["tolerance"]):
            raise ValueError("Claimed upper bound exceeds tolerance")
        if certificate["kind"] == "identity":
            if certificate["leaves"] or claimed != 0 or core.residual_terms(
                    problem["teacher"], candidate, problem["scales"]):
                raise ValueError("Invalid native identity certificate")
            return
        if certificate["kind"] != "partition":
            raise ValueError("Unknown upper certificate")
        leaves = certificate["leaves"]
        paths = [item["path"] for item in leaves]
        if not paths or len(set(paths)) != len(paths) or any(
                any(bit not in "01" for bit in path) for path in paths):
            raise ValueError("Invalid partition paths")
        if any(a != b and b.startswith(a) for a in paths for b in paths):
            raise ValueError("Partition is not prefix-free")
        if sum((Q(1, 2 ** len(path)) for path in paths), Q(0)) != 1:
            raise ValueError("Partition does not cover the full domain")
        max_bound = Q(0)
        for leaf in leaves:
            recorded = core.rational(leaf["bound"])
            if recorded < 0 or recorded > claimed:
                raise ValueError("Invalid recorded leaf bound")
            rebuilt = core.leaf_bound(problem, candidate, core.path_box(problem["box"], leaf["path"]))
            if rebuilt > recorded:
                raise ValueError("Leaf bound is smaller than its rigorous replay")
            max_bound = max(max_bound, recorded)
        if max_bound != claimed:
            raise ValueError("Upper bound does not match recorded partition")
    finally:
        ctx.prec = previous


def _verify_exclusion(problem, certificate):
    support = certificate["support"]
    if (not support or any(not isinstance(i, int) or isinstance(i, bool) for i in support)
            or support != sorted(set(support)) or min(support) < 0
            or max(support) >= len(problem["dictionary"])):
        raise ValueError("Invalid support")
    if certificate["kind"] != "sample_outer_farkas":
        raise ValueError("Unknown exclusion certificate")
    points = certificate["points"]
    if not points:
        raise ValueError("Empty sample set")
    for point in points:
        if len(point) != len(problem["box"]) or any(
                not core.rational(lo) <= core.rational(v) <= core.rational(hi)
                for v, (lo, hi) in zip(point, problem["box"])):
            raise ValueError("An exclusion sample lies outside the domain")
    precision = int(certificate["precision_bits"])
    if precision < 64:
        raise ValueError("Invalid exclusion precision")
    system = core.sample_system(problem, support, points, precision)
    lambdas = [Q(0)] * len(system["A"])
    for key, value in certificate["inequality_multipliers"].items():
        i, value = int(key), core.rational(value)
        if str(i) != key or i < 0 or i >= len(lambdas) or value < 0:
            raise ValueError("Invalid inequality multiplier")
        lambdas[i] = value
    mus = list(map(core.rational, certificate["equality_multipliers"]))
    if len(mus) != len(system["E"]):
        raise ValueError("Invalid equality multipliers")
    nv = len(system["E"][0])
    for k in range(nv):
        if sum((v * row[k] for v, row in zip(lambdas, system["A"])), Q(0)) + sum(
                (v * row[k] for v, row in zip(mus, system["E"])), Q(0)) != 0:
            raise ValueError("Farkas stationarity does not hold exactly")
    contradiction = sum((v * b for v, b in zip(lambdas, system["b"])), Q(0)) + sum(
        (v * e for v, e in zip(mus, system["e"])), Q(0))
    if contradiction >= 0 or contradiction != core.rational(certificate["contradiction"]):
        raise ValueError("No strict exact Farkas contradiction")
    return tuple(support)


def verify_record(record):
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported record schema")
    problem = core.validate_problem(record["problem"])
    if problem != record["problem"] or core.fingerprint(problem) != record["problem_sha256"]:
        raise ValueError("Problem is not canonical or its fingerprint changed")
    witness = record["witness"]
    if witness is not None:
        _verify_upper(problem, witness)
    upper = witness["rule_count"] if witness else None
    supports = [_verify_exclusion(problem, item) for item in record["certificates"]]
    if len(set(supports)) != len(supports):
        raise ValueError("Duplicate support exclusions")
    covered, n = set(supports), len(problem["dictionary"])
    coverage = record["coverage"]
    if coverage["dictionary_size"] != n or coverage["excluded_supports"] != len(covered):
        raise ValueError("Reported support counters disagree with replay")
    lower = 1
    for size in range(1, upper if upper else n + 1):
        # Rebuild every smaller support, ignoring solver coverage reports.
        if all(s in covered for s in itertools.combinations(range(n), size)):
            lower = size + 1
        else:
            break
    if upper is not None and lower > upper:
        raise ValueError("Contradictory lower and upper bounds")
    expected = "OPTIMAL" if upper is not None and lower == upper else "BOUNDED" if upper is not None else "UNKNOWN"
    if (type(record["L"]) is not int or (record["U"] is not None and type(record["U"]) is not int)
            or record["L"] != lower or record["U"] != upper or record["status"] != expected
            or coverage.get("complete_below_lower_bound") is not True):
        raise ValueError("Claimed budget/status does not follow from the certificates")
    return True
