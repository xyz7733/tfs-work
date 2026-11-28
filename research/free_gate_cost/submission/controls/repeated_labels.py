"""Exhaustive free-shape checks on three five-rule polynomial-consequent examples.

Run without arguments to replay the stored counts. Only the standard library is
required. --write regenerates the JSON report.
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, permutations
import json
from pathlib import Path


REPORT = Path(__file__).with_suffix(".json")
KEYS = (0, 1, 3, 7, 15)
# Tuple entries are coefficients in increasing power order.
P, Q, S = (1, 1), (0, 0, 1), (-1,)
CASES = {
    "four_plus_one": (P, P, P, P, Q),
    "three_plus_two": (P, P, P, Q, Q),
    "three_plus_one_plus_one": (P, P, P, Q, S),
}


def value(poly, x):
    return sum(coefficient * x**i for i, coefficient in enumerate(poly))


def connected_patterns(teacher, maximum_size):
    """List all connected candidate-key sets, modulo common translation."""
    differences = {a - b for a, b in permutations(teacher, 2)}
    layer = {(0,)}
    for size in range(1, maximum_size + 1):
        yield size, layer
        if size == maximum_size:
            return
        extended = set()
        for pattern in layer:
            neighbors = {b + delta for b in pattern for delta in differences}
            for new_key in neighbors.difference(pattern):
                keys = sorted((*pattern, new_key))
                extended.add(tuple(key - keys[0] for key in keys))
        layer = extended


def groups(teacher, candidate):
    by_exponent = defaultdict(list)
    for i, key in enumerate(teacher):
        for s, new in enumerate(candidate):
            by_exponent[key + new].append((i, s))
    return by_exponent


def exclusion(teacher, labels, candidate):
    by_exponent = groups(teacher, candidate)
    forced = [set() for _ in candidate]
    for cells in by_exponent.values():
        if len(cells) == 1:
            i, s = cells[0]
            forced[s].add(labels[i])
    if any(len(choices) > 1 for choices in forced):
        return "inconsistent_singletons"
    if not all(forced):
        return "undecided"
    competing = [next(iter(choices)) for choices in forced]
    # Each exponent coefficient is a polynomial identity. At x=2 the
    # differences have computable signs and each mass factor is positive.
    for cells in by_exponent.values():
        residuals = [value(competing[s], 2) - value(labels[i], 2) for i, s in cells]
        if (min(residuals) >= 0 and max(residuals) > 0) or (
            max(residuals) <= 0 and min(residuals) < 0
        ):
            return "incompatible_positive_masses"
    return "undecided"


def identity_for_unit_masses(teacher, labels, candidate, competing):
    # Coefficient-by-coefficient verification of a legal upper witness.
    degree_count = max(map(len, (*labels, *competing)))
    for cells in groups(teacher, candidate).values():
        for power in range(degree_count):
            residual = 0
            for i, s in cells:
                residual += competing[s][power] if power < len(competing[s]) else 0
                residual -= labels[i][power] if power < len(labels[i]) else 0
            if residual:
                return False
    return True


def audit():
    sums = [a + b for a, b in combinations_with_replacement(KEYS, 2)]
    if len(set(sums)) != 15:
        raise ValueError("The chosen teacher does not satisfy the pair-sum condition")
    report = {"one_dimensional_shapes": "exp(-x^2 + b*x)", "b": KEYS,
              "effective_amplitudes": [1] * len(KEYS), "cases": {}}
    for name, labels in CASES.items():
        budgets = {}
        for k, candidates in connected_patterns(KEYS, len(KEYS) - 1):
            outcomes = Counter(exclusion(KEYS, labels, keys) for keys in candidates)
            if outcomes["undecided"]:
                raise ValueError(f"{name}: unresolved {k}-rule patterns")
            budgets[str(k)] = {"connected_patterns": len(candidates), **dict(sorted(outcomes.items()))}
        if not identity_for_unit_masses(KEYS, labels, KEYS, labels):
            raise ValueError("Teacher fails its own upper witness")
        report["cases"][name] = {"consequent_coefficients": labels, "smaller_budgets": budgets,
                                 "certified_minimum": len(KEYS)}

    # Multiplying the two-rule numerator and denominator by 1+exp(2*x)
    # gives this non-Sidon model with four rules and the same two-rule output.
    witness = identity_for_unit_masses((0, 1, 2, 3), (P, Q, P, Q), (0, 1), (P, Q))
    if not witness:
        raise ValueError("Expected two-rule positive control failed")
    report["non_sidon_control"] = {"teacher_b": [0, 1, 2, 3], "smaller_b": [0, 1],
                                  "verified_two_rule_identity": witness}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    output = json.dumps(audit(), indent=2) + "\n"
    if cli.parse_args().write:
        REPORT.write_text(output, encoding="utf-8", newline="\n")
    elif json.loads(REPORT.read_bytes()) != json.loads(output):
        raise SystemExit("Stored repeated-consequent audit differs from the replay")
    print("Verified three exact five-rule minima and one reducible four-rule control.")
