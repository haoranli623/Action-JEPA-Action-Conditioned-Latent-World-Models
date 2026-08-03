# MPC v2.1 findings

Status: fixed three-model GPU diagnostic complete; outcome gate failed; full
rerun locked.

## Fixed comparison

Capacity GRU, capacity Transformer, and research Transformer seed 101 used the
same first eight `val_planning` episodes, 64-step cap, population 512, three CEM
iterations, and five action chunks.

| Condition | Success | Collision rate | Mean final distance | True progress | Near-zero action fraction |
|---|---:|---:|---:|---:|---:|
| H20, observed collision, weight 2 | 0.000 | 0.3001 | 0.4280 | -0.0559 | 0.6673 |
| H10, observed collision, weight 2 | 0.000 | 0.0384 | 0.3809 | -0.0088 | 0.9583 |
| H10, recurrent collision, weight 2 | 0.000 | 0.0000 | 0.3721 | 0.0000 | 1.0000 |
| H10, recurrent collision, weight 1 | 0.000 | 0.0000 | 0.3721 | 0.0000 | 1.0000 |

The selected H10/recurrent/weight-1 condition produced zero action for all
three models on all 1,536 steps. Its zero collision rate is conservative-policy
collapse, not successful planning.

## What was ruled out

- True-dynamics CEM solves 7/8 identical episodes with zero collision, so CEM
  mechanics and closed-loop execution are sufficient.
- H10 does not recover useful motion.
- Recurrent-source probe fitting does not recover useful motion.
- Reducing collision weight from 2 to 1 changes neither action nor outcome.
- CEM retains nonzero elite diversity; zero action wins the learned cost rather
  than arising from an absence of sampled nonzero candidates.

## Final interpretation

The recurrent coordinate heads remain inaccurate relative to the 0.08 success
radius, while recurrent collision heads predict no positive collisions at the
0.5 threshold. More fundamentally, fixed candidate costs remain effectively
uncorrelated with true costs. Further tuning of the frozen models is therefore
not justified.

The next model iteration should add explicit action/state/geometry or
planning-ranking supervision and must pass a held-out candidate-ranking gate
before another full MPC study.
