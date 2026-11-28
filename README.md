# Reproducing the Gaussian TS rule counts

This reviewer archive supplies the trained rule bases, exact certificates, continuous-domain witnesses and code for the numerical results. The unit of replication is a stored model. Its parameters, training scales, input interval and accuracy tolerance identify the function being certified.

## Run from the extracted archive root

Use a fresh environment with Python 3.12 or later. The six small measurement files are retrieved directly from the University of Illinois. The source check accepts only bytes matching the hashes in `uiuc_sources.json`. When the files are already available locally, run `python fetch_uiuc.py --from-dir PATH` in place of the network download.

```text
python -m pip install -r requirements.txt
python fetch_uiuc.py
python verify_files.py
python -B -m research.free_gate_cost.replay
python -B -m research.free_gate_cost.submission.extended.census
python -B research/free_gate_cost/submission/controls/repeated_labels.py
python -B -m pytest -q -p no:cacheprovider research/free_gate_cost
python -B -m research.free_gate_cost.revision.replay_revision
```

The first scientific replay checks 1,740 exact minimality and rigidity cases, the shape-sum exception on 585 lattice teachers, and the five detailed positive-tolerance comparisons. The census checks all six prespecified curves at 1%, 2% and 5% scaled uniform error and closes all 18 sets of joint, thrust-only and power-only minima. Sharing costs one additional rule in 14 of the 18 conditions. In the 1% condition, curve 02 yields (3,2,2), while curve 04 yields (3,3,3). These are properties of specific fitted teacher functions over the full advance-ratio interval.

The repeated-label controls exhaust the connected competitor-shape patterns for the supplied three synthetic examples. For the separate inherited finite-dictionary claim, run `python -B verify_lattice.py`. This enumerates coverage of the 2,394,990 smaller supports underlying the 585 canonical twelve-rule minima. The retained optimizer search code also permits regeneration of witness proposals. The documented replay commands verify the saved witnesses independently of optimizer convergence and require no GPU or network access after the initial download.

The last command replays the 65 stored certificates of the free-antecedent models with bounded, in-range and unbounded consequents (supplementary Section S7), in about 7 min on one core. The records of supplementary Sections S6 to S9 are in `research/free_gate_cost/revision/results/20261120T112754Z/`, and `research/free_gate_cost/revision/README.md` lists the commands that regenerate them from scratch.

## Evidence mapping

| Result | Inputs and output |
|---|---|
| Exact minimum and minimum-representation rigidity | The 30 JSON files in `results/uiuc_v6/evaluation/` contain the identifiers and full fitted-model parameters required by `audit_exact.py` and `rigidity.py`. This export omits unrelated baselines and the observed response rows. During packaging, both audits are executed on the complete source archives and then the projected files. Every scientific field must agree exactly. The distributed reports carry checksums of these projected inputs. Original archive and report input hashes are recorded separately in `source_archives.json`. |
| Equally spaced teacher exception and fixed-dictionary minima | All 585 original rational model and certificate records in `results/uiuc_exact/records/`. |
| Full-domain bounds and smaller-budget exclusions | The original case inventory, all 18 UIUC checkpoint files, source manifest, exact-rational bounds, interval partitions and solver-independent verification code. The `research/free_gate_cost/submission/extended/` directory contains the 18-condition report, scalar proofs and census code. |
| Original measurement provenance | `uiuc_sources.json` supplies the source URL and raw SHA-256 for each of the six runs. `SHA256SUMS.json` covers every distributed file except itself. |

The script reads the original UIUC text files to verify the source identities associated with the archived fits. The interval error certificates concern preservation of those fitted teachers. Source data credit follows the [UIUC Propeller Database](https://m-selig.web.engr.illinois.edu/props/propDB.html), J. B. Brandt, R. W. Deters, G. K. Ananda, O. D. Dantsker and M. S. Selig, University of Illinois at Urbana–Champaign. The six source files are downloaded by the reader under the terms of the original site.
