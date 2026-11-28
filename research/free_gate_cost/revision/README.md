# Revision experiments (2026-11-20)

Added for the review items M4, M5, M6 and the runtime question. All modules read
the frozen inventory (`shared_budget/results/full/cases.json`), re-check its
fingerprints, and never modify archived files.

| module | item | output |
|---|---|---|
| `teacher_fidelity.py` | M5 | teacher error at the measured rows (train/validation/test, Arb upper bounds); exact data-level two-rule exclusion from triples of measured rows |
| `bounded_free.py` | M4 | free antecedents with consequents inside the frozen bounds, inside the training-output range, or unbounded; continuous certificate + replay; interpretability indicators |
| `baselines_rr.py` | M6 | greedy selection, backward elimination, similarity merging, merging + tuning, L2-trained free rules, SVD rank; certified rule counts against the census minima |
| `runtimes.py` | runtime | replay times of every archived certificate; with `--generate`, regeneration times (fixed-dictionary solver, free witnesses, four-point covers) |
| `guard.py` | | child-process pool that keeps >= 10 % RAM and CPU free |
| `common.py` | | frozen-case loading, shared-gate fitting, exact native conversion, certification, indicators |

Floating point only searches. A rule count is reported as certified only after
`core.certify_candidate` (outward-rounded Arb bounds on a dyadic partition of
[0, 1]) and, for M4, an independent replay with `verify._verify_upper`. A failed
search is not a lower bound; all lower bounds come from the census.

## Run

```bash
cd <root containing research/ and experiments/data/uiuc/manifest.json>
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q research/free_gate_cost/revision/test_revision.py
python -m research.free_gate_cost.revision.teacher_fidelity --out runs/x
python -m research.free_gate_cost.revision.runtimes --out runs/x [--generate]
python -m research.free_gate_cost.revision.bounded_free --out runs/x [--cells all] [--variants ...]
python -m research.free_gate_cost.revision.baselines_rr --out runs/x
```

`replay_revision.py` replays the stored certificates in `results/20261120T112754Z/m4`
(and `m4b`) without rerunning any search. `results/20261120T112754Z/` holds the
records reported in the supplementary material.

Environment used: Python 3.14, numpy 2.5, scipy 1.18, python-flint 0.9.
