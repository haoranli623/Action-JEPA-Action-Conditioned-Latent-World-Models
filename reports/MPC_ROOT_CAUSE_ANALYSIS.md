# Learned-model MPC root-cause analysis

Status: final CPU/evidence audit and fixed GPU MPC v2.1 comparison complete.
No world-model checkpoint or MPC v1/v2 artifact was modified. The v2.1 outcome
gate failed and the full planning rerun remains locked.

## Decision

Further MPC weight tuning is not justified for the three frozen seed-101
models. On the same first eight `val_planning` episodes and the same 128 fixed
H20 candidate sequences, learned cost has essentially no useful relationship
to true cost:

| Model | Spearman | Kendall | Top-10 overlap | Top-1 regret | Predicted-safe candidates that collide |
|---|---:|---:|---:|---:|---:|
| capacity GRU | -0.0581 | -0.0395 | 0.0875 | 0.9524 | 0.5095 |
| capacity Transformer | -0.0695 | -0.0474 | 0.1250 | 0.1751 | 0.6206 |
| research Transformer | 0.0054 | 0.0030 | 0.1625 | 0.1751 | 0.4209 |

Random top-10 overlap is about `10/128 = 0.0781`; the measured overlaps are
only marginally above that floor. The exact structured artifact is
`reports/baseline_execution/mpc_root_cause_diagnostic_v2_1.json`.

The planner itself is capable of solving these episodes. True-dynamics CEM
with the fixed v2.1 search settings (512 candidates, three iterations, H10,
five chunks) achieves:

- success `0.875` (7/8);
- collision rate `0.0`;
- mean/median final distance `0.07765 / 0.06449`;
- mean true goal progress `0.29445`;
- mean action norm `0.04408`;
- near-zero action fraction `0.06475`.

That evidence is in
`reports/baseline_execution/mpc_true_dynamics_cem_v2_1.json`. It rules out CEM
candidate generation, minimization direction, first-action execution, and
receding-horizon bookkeeping as the primary failure.

## Ranked causes

### Primary: action-conditioned recurrent predictions do not rank controls

The models respond numerically to actions, but not with the correct,
action-dependent motion law. At the same eight states, changing among zero,
axis-aligned, and diagonal actions produces mean pairwise latent separations
of only `0.0888`, `0.0455`, and `0.0228` for GRU, capacity Transformer, and
research Transformer. Their much larger action-independent one-step latent
changes are approximately `1.39`, `3.16`, and `5.75`.

The decoded one-step displacement is nonzero even for a zero action:

| Model | Decoded displacement for zero action | Mean pairwise latent separation |
|---|---:|---:|
| capacity GRU | 0.1542 | 0.0888 |
| capacity Transformer | 0.08183 | 0.04553 |
| research Transformer | 0.10194 | 0.02285 |

Directional cosine agreement is weak and often negative. For example,
capacity-Transformer agreement ranges from `-0.046` to `0.087`; the research
Transformer ranges from `-0.233` to `0.147`. The candidate-ranking results
above are the planning-level consequence. The models have not learned a
usable basic action-conditioned motion law.

### Primary: absolute-coordinate decoding is too inaccurate for the geometry

Probe-only evaluation on real, simulator-generated observations separates
decoding from recurrent rollout:

| Model | Observed-latent coordinate error | Near-wall error | Near-doorway error |
|---|---:|---:|---:|
| capacity GRU | 0.3819 | 0.3464 | 0.09794 |
| capacity Transformer | 0.2804 | 0.2821 | 0.1448 |
| research Transformer | 0.3550 | 0.3874 | 0.1793 |

The success radius is `0.08` and doorway width is `0.14–0.26`. Thus even
perfect recurrent propagation into the observed feature distribution would
not make the current coordinate objective reliable. This is a downstream
decoder limitation, but it also indicates that the online representation
does not expose absolute position accurately enough to the selected frozen
head.

### Secondary: recurrent rollout becomes inaccurate or off-source

On the fixed true trajectories, recurrent coordinate errors are:

| Model | H1 | H5 | H10 | H20 |
|---|---:|---:|---:|---:|
| capacity GRU | 0.4320 | 0.3953 | 0.3867 | 2.6454 |
| capacity Transformer | 0.3161 | 0.2544 | 0.2869 | 0.2866 |
| research Transformer | 0.3087 | 0.2716 | 0.3024 | 0.5882 |

The recurrent distribution shift is catastrophic for GRU at H20 and material
for the research Transformer. It is not the sole Transformer problem:
capacity Transformer remains temporally stable but has a roughly 0.28–0.32
coordinate-error floor and still has negative candidate-rank correlation.

### Secondary: collision scores are not useful candidate probabilities

The original collision head was fitted on online-observed latents with
positive weighting but consumed recurrent-predicted latents during planning.
On true observed trajectories:

| Model | AUROC | AUPRC | ECE | FNR |
|---|---:|---:|---:|---:|
| capacity GRU | 0.7465 | 0.5960 | 0.1856 | 0.25 |
| capacity Transformer | 0.8755 | 0.9091 | 0.1178 | 0.75 |
| research Transformer | 0.4375 | 0.5806 | 0.3096 | 0.75 |

Observed-feature quality is already inconsistent. On recurrent candidates the
mean risk remains close to `0.40–0.49`, while 42–62% of candidates classified
safe actually collide. Recurrent-source, unweighted-BCE calibration is a valid
diagnostic fix, but cannot repair action-insensitive trajectories.

### Minor: zero-centered CEM exposes Transformer cost indifference

CEM includes its current mean as candidate zero, starts at a zero mean, and
correctly minimizes cost. For both Transformers, action changes barely alter
decoded motion or collision risk. Collision risk around `0.48`, weighted by
`2.0`, contributes roughly `0.96` almost uniformly. Zero action then wins the
small action-magnitude and smoothness terms without losing credible predicted
progress. This explains stopping, but is a consequence of flat/incorrect
learned costs rather than a CEM sign bug.

### Ruled out

- **Action convention mismatch:** environment, effective checkpoint training,
  and MPC all use raw commanded actions with norm limit `0.08`.
- **Environment or CEM clipping:** both enforce the same norm limit.
- **Chunk expansion:** five chunks expand deterministically over the requested
  horizon and are covered by regression tests.
- **Objective direction/elite selection:** lower cost is selected.
- **Online/target encoder mix-up:** planning starts from the online encoding of
  the current observation; the target encoder is training-only and frozen.
- **Teacher forcing/future leakage:** planning uses recurrent rollout only.
- **GRU reset:** hidden state is initialized from the current latent once per
  rollout and is not shared across episodes/candidates.
- **Transformer causality/position index:** causal prefix recomputation and
  position indices are deterministic and tested.
- **Dropout/gradient state:** planning uses `model.eval()` and `no_grad`.
- **Coordinate target semantics:** the probe target is absolute world `(x,y)`,
  not displacement; axes match environment coordinates.
- **Collision label shift:** the label is the transition ending at the
  represented predicted state.
- **Closed-loop accounting:** true state determines success and environment
  results determine collision; only the first planned action is executed
  before replanning.

## Why the observed policies fail

The GRU moves because it has the largest measurable action-pair separation,
but its coordinate rollout becomes unstable and its collision scores cannot
rank safety. Its predicted-best candidates incur a mean true regret of
`0.9524`, and 51% of predicted-safe candidates collide. Replanning therefore
repeats actions into walls.

The Transformers stop because their candidate trajectories and decoded costs
are nearly action-invariant. With a roughly constant collision term and a
zero-centered CEM mean, zero action has the lowest magnitude/smoothness cost.
The identical no-motion final distances in MPC v2 are therefore expected, not
an execution bug.

## Can planning succeed without world-model retraining?

Not reliably with these frozen world models. Recurrent-source probes and H10
are still worth running as the predeclared small v2.1 confirmation, but the
candidate-ranking gate has already failed for all three models. If v2.1 does
not reverse that negative result, further weight, horizon, or CEM tuning must
stop.

A credible next model iteration needs an objective that makes action-dependent
state change and geometry explicit—for example supervised state/displacement
auxiliary losses, collision-transition supervision, action-contrastive
separation, or a planning-oriented ranking loss—followed by candidate-ranking
validation before closed-loop MPC.

## Final MPC v2.1 confirmation

The host diagnostic tested the three seed-101 models under four fixed
conditions: H20/observed collision, H10/observed collision, H10/recurrent
collision at weight 2, and the preselected H10/recurrent collision at weight 1.
All conditions had zero planning success. The selected condition produced zero
action on every one of 1,536 environment steps, zero true progress, and no
doorway traversal. Shortening the horizon, calibrating recurrent probes, and
halving collision weight therefore do not resolve the frozen models' candidate
ranking failure.

The gate passed determinism, collision reduction, and no-oracle-leakage checks,
but failed success preservation, nontrivial progress, and nonzero-motion checks.
The apparent zero collision rate is entirely explained by no motion.

## Bugs and fixes

1. The action-sensitivity evaluator sampled random controls in `[-1,1]`,
   more than 12 times the environment limit. It now samples a bounded disk
   using the empirical batch action limit and reports that limit.
2. CEM previously exposed only best costs. It now records mean action norm,
   per-dimension standard deviation, and elite diversity per iteration.
3. MPC v2.1 output now records wall-crossing attempts, doorway traversals,
   median final distance, objective-term distributions, and CEM telemetry.
4. The training runner loads declared normalization metadata but does not
   apply it to windows. Existing checkpoints were consequently trained on raw
   actions. This was documented rather than changed because changing it would
   make resumed/new behavior incompatible with the 16 frozen runs.

## Verification

Focused regression command:

```bash
PYTHONPATH=src python -m unittest -v \
  tests.test_mpc_v2 tests.test_experiment_system tests.test_mpc_v2_1_workflow
```

The focused suite passes 21/21 tests. The final non-multi-worker suite passes
84/84 tests. Together with the 13 data-pipeline tests already observed passing,
97 tests are verified; the remaining multi-worker test is blocked only by
sandbox socket permissions.
