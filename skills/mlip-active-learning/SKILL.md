---
name: mlip-active-learning
description: "Select atomistic configurations for DFT labels in MLIP active learning. Rank saved force predictions, balance domain and parent quotas, or compare acquisition strategies on matched budgets."
---

# MLIP active learning

## Define what each strategy may see

Freeze a common initial training set D0, eligible pool, parent groups, domains, seeds, budgets, and independent evaluation panels. Keep related configurations (e.g. a relaxed SQS and its strains) together when separating holdouts. Count how many pool parents already occur in D0. If they all do, a comparison measures selection *within* known families. Check for geometrically equivalent structures under permutations and periodic images before assigning roles.

Separate checkpoint selection (V_fit), uncertainty calibration (V_cal), and final tests. For a retrospective replay, hide pool labels behind a lookup that releases only requested IDs. For fresh DFT, register each strategy's ordered queries before revealing results. Share identical calculations by geometry and DFT protocol, but update each strategy only with its own accepted requests. Record failed attempts, retries, and any replacement rule separately.

For new DPA4 predictions, follow [mlip-deployment](../mlip-deployment/SKILL.md). Set `DP_TRITON_INFER=2` during freeze, verify energy, forces and stress against the checkpoint, then actually consume each validated `.pt2` and log its hash. Reserve `.pt` for training, restart and explicit reference diagnostics. Stop on failed acceptance without switching to eager or Triton0. Before launching any new UMT batch, ask the user to select an account from their personal `AGENTS.md` unless already specified for that batch.

## Select one batch from saved predictions

Run `python scripts/select_batch.py pool.json` from this skill's directory. The [offline helper](scripts/select_batch.py) uses Python 3.9+ standard library and writes JSON to stdout. Minimal input follows.

```json
{
  "method": "PAIR", "models": ["A", "B"], "unit": "eV/angstrom",
  "quotas": {"solid": 1}, "parent_cap": 1,
  "frames": [
    {"id": "s1", "role": "pool", "parent": "p1", "domain": "solid", "natoms": 1,
     "predictions": {
       "A": {"ordered_id": "s1", "forces": [[0, 0, 0]]},
       "B": {"ordered_id": "s1", "forces": [[0.03, 0.04, 0]]}
     }}
  ]
}
```

Expect `s1` with a score of 0.05 eV/Å. In production, use model artifact IDs and a fingerprint of the cell, PBC, ordered species and coordinates as the frame ID. Bind each prediction's `ordered_id` at prediction time. The helper checks IDs, shapes and finiteness. It cannot verify geometry, panel isolation or calibration provenance from a prediction packet alone. Pass only unattempted pool rows with the fields shown.

- **PAIR** takes the largest Euclidean force difference between two models over atoms. Do not divide by √3.
- **C4** uses four committee members. At each atom take the square root of the mean squared Euclidean deviation from their mean force, then the maximum over atoms.
- **HET3** uses three models. Add a top-level `calibration_rmse` object keyed by model ID with component RMSEs on V_cal in the same units. Take each model's maximum deviation from the unweighted mean force across atoms, then combine the three peaks by weighted RMS. Weights are proportional to the inverse RMSE floored at 1e−12 before inversion. Inspect the unweighted result too. Peaks may occur on different atoms.

The helper sorts scores descending, breaking ties by ID. It accepts the highest remaining candidate that still permits filling all domain quotas under the shared parent cap. This gives lexicographic priority to high ranks. It checks feasibility for one batch only. For a multi-round design, reserve future capacity across all remaining (round, domain, parent) counts before locking a choice. State any random exploration fraction, seed and sampling probabilities separately.

For a geometry-only comparator, score local SOAP environments against same-species references from the strategy's training set. One option is the frame mean of `-log sum_j exp(-||x-x_j||²/(2 h²))` on normalized descriptors. Use stable log-sum-exp, estimate positive species widths from D0, lock them, and refresh references after each pick to reduce redundancy. Flag species without reference support. This adaptive score requires recomputation outside the static helper.

## Compare outcomes

Keep student architecture, fitting effort and checkpoint rule comparable. Track requests, unique DFT jobs, atoms, accepted labels by type and actual compute cost separately. Inspect whether high maxima merely select larger cells. Compare strategies at common budgets on the same frames and report endpoint error and normalized area under the learning curve (AULC). Integrate by trapezoids on actual budget increments and divide by the budget span. Lower is better for an error curve.

State the averaging unit. For equal parent weight, pool squared component errors over frames within each parent before taking its RMSE. Average parents within domains and report domain weights. For paired intervals, resample whole independent parents within domains, reusing identical draws across strategies and budgets. Keep training-seed variation separate. Report conclusions based on V_fit as validation findings and reserve independent tests for the locked comparison.
