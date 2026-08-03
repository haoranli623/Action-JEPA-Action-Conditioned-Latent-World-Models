# Action-JEPA

[![CI](https://github.com/haoranli623/Action-JEPA-Action-Conditioned-Latent-World-Models/actions/workflows/ci.yml/badge.svg)](https://github.com/haoranli623/Action-JEPA-Action-Conditioned-Latent-World-Models/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-6f42c1)

**Action-Conditioned Joint-Embedding Predictive World Models for long-horizon
prediction, OOD generalization, representation probing, and latent-space
control.**

Action-JEPA is a reproducible PyTorch research framework for learning visual
dynamics entirely in latent space. It combines deterministic environment and
data generation, MLP/GRU/causal-Transformer dynamics, EMA target encoders,
VICReg-style anti-collapse objectives, frozen representation probes, structured
evaluation, and random-shooting/CEM model-predictive control.

The repository also demonstrates an important negative result: low latent
prediction loss is not sufficient for planning when action-conditioned
candidate ranking is weak. That failure is captured by explicit outcome gates
rather than hidden behind post-hoc MPC tuning.

<p align="center">
  <img src="assets/two_rooms.png" width="620" alt="Two-room Action-JEPA environment layouts">
</p>

## Highlights

- **JEPA-native objective:** future observations are encoded into stop-gradient
  latent targets; the main model never reconstructs pixels.
- **Three dynamics families:** action-conditioned/agnostic MLPs, recurrent GRU,
  and fused-token causal Transformers through one rollout interface.
- **Safe target lifecycle:** frozen EMA target encoder, explicit buffer policy,
  scheduled momentum, and optimizer exclusion tests.
- **Deterministic simulator:** continuous two-room geometry, swept-disk collision
  detection, doorway traversal, semantic rendering, and seeded layouts.
- **Research data system:** eight ID/OOD/planning splits, compressed NPZ shards,
  lazy loading, deterministic windows, balanced sampling, and trajectory-level
  geometric augmentation.
- **Evaluation stack:** multi-horizon latent metrics, action perturbation tests,
  online/target/recurrent/teacher-forced feature sources, coordinate and
  collision probes, OOD evaluation, latency, and aggregation.
- **Planning stack:** random shooting, collision-aware CEM, warm starts,
  receding-horizon execution, oracle controls, candidate-ranking diagnostics,
  and conservative-policy gates.
- **Reproducibility:** typed resolved configs, deterministic IDs, manifest and
  checkpoint checksums, JSON/JSONL/CSV artifacts, checkpoint resume, and local
  operation without mandatory experiment trackers.
- **98 CPU-focused tests** covering geometry, data alignment, augmentation,
  causality, EMA, objectives, resume, probes, aggregation, and MPC semantics.

## Architecture

```mermaid
flowchart LR
    O[Current observation] --> E[Online visual encoder]
    E --> Z[Current latent]
    A[Proposed actions] --> D[MLP / GRU / causal Transformer]
    Z --> D
    D --> P[Predicted future latents]
    F[Future observations<br/>training only] --> T[Frozen EMA target encoder]
    T --> Y[Target future latents]
    P --> L[Masked multi-horizon<br/>JEPA + VICReg loss]
    Y --> L
    P --> Q[Frozen coordinate / collision probes]
    Q --> M[Random shooting / CEM MPC]
```

At inference time, the model consumes only current/past observations and a
proposed action sequence. Future observations never enter recurrent rollout.

## Research snapshot

The implemented pipeline was exercised on a 204,800-transition training set
plus seven 10,240-transition validation/OOD/planning splits. A reduced baseline
matrix completed 16 frozen runs across MLP, GRU, and Transformer families,
including three matched seeds for the primary capacity baselines.

The strongest conclusion is diagnostic rather than promotional:

| Fixed 8-episode diagnostic | Success | Collision rate | Mean final distance | Mean true progress |
|---|---:|---:|---:|---:|
| True-dynamics CEM upper bound | 0.875 | 0.000 | 0.0776 | 0.2945 |
| Learned MPC v2.1 selected condition | 0.000 | 0.000 | 0.3721 | 0.0000 |

The learned controller's zero collision rate came from selecting zero action,
not from solving the task. Fixed candidate-ranking tests showed Spearman
correlations of `-0.058`, `-0.069`, and `0.005` for the GRU, capacity
Transformer, and research Transformer. The outcome gate therefore blocked the
expensive full planning rerun.

See the [public result artifact](reports/public_results.json),
[root-cause analysis](reports/MPC_ROOT_CAUSE_ANALYSIS.md), and
[MPC v2.1 findings](reports/MPC_V2_1_FINDINGS.md). No checkpoint, dataset, or
large generated output is stored in Git.

## Quick start

Requirements: Python 3.10+ and PyTorch 2.1+.

```bash
git clone https://github.com/haoranli623/Action-JEPA-Action-Conditioned-Latent-World-Models.git
cd Action-JEPA-Action-Conditioned-Latent-World-Models
python -m pip install -e '.[dev,visualization]'
PYTHONPATH=src python -m unittest discover -s tests -v
```

Generate and validate a tiny deterministic fixture:

```bash
python scripts/generate_dataset.py \
  --config configs/data/tiny_fixture.json \
  --output-dir /tmp/action_jepa_m5_fixture

python scripts/validate_dataset.py \
  --dataset-root /tmp/action_jepa_m5_fixture \
  --fit-normalization /tmp/action_jepa_m5_fixture/normalization.json
```

Run the two-step CPU training smoke workflow:

```bash
PYTHONPATH=src python scripts/train_experiment.py \
  --config configs/experiments/cpu_smoke_mlp.json
```

The run writes resolved configuration, provenance, structured metrics, best and
last checkpoints, and a completion marker under `/tmp/action_jepa_m5_outputs/`.

## Repository map

```text
src/action_jepa/
  data/             sharded trajectories, windows, normalization, augmentation
  envs/             deterministic continuous two-room simulator
  models/           visual encoder, JEPA wrapper, MLP/GRU/Transformer dynamics
  losses/           masked prediction, VICReg, collapse diagnostics
  training/         trainer, EMA, checkpointing, structured logging
  probes/           feature extraction, coordinate/collision calibration
  evaluation/       rollout, causality, OOD metrics, aggregation
  planning/         random shooting, CEM, scoring, correctness gates
  experiment/       typed configs, provenance, identity, compatibility

configs/            portable data/model/train/experiment definitions
scripts/            generation, training, evaluation, planning, aggregation
tests/              deterministic CPU-first regression suite
docs/               architecture and reproducibility documentation
reports/            curated findings and lightweight result artifacts
legacy/             provenance for the original course baseline
```

## Experiment design

The controlled matrix isolates action conditioning, architecture, rollout
horizon, teacher forcing versus recurrence, EMA, VICReg, latent capacity,
augmentation, OOD layout shifts, and planner choice. Confirmatory comparisons
use matched seeds and retain failed runs rather than silently excluding them.

- [Research specification](PROJECT_SPEC.md)
- [Experiment matrix](EXPERIMENTS.md)
- [Milestones](MILESTONES.md)
- [Configuration contracts](docs/CONFIGURATION.md)
- [Reproducibility and artifacts](docs/REPRODUCIBILITY.md)
- [Results schema](docs/RESULTS_SCHEMA.md)

## Current limitations

- The environment is intentionally compact and procedural; conclusions should
  not be generalized to natural video without further study.
- Frozen probes expose substantial absolute-coordinate error relative to the
  doorway and success tolerances.
- The completed world models do not learn a sufficiently accurate
  action-conditioned ranking of candidate trajectories for reliable MPC.
- Large datasets, checkpoints, full logs, and bulky per-step execution outputs
  are intentionally excluded from the public repository.
- The next model iteration needs explicit action/state/geometry or
  planning-ranking supervision before further MPC tuning is justified.

## Project history

The project began as an NYU course prototype and was rebuilt into the modular
research system under `src/action_jepa/`. The original root-level baseline is
preserved for provenance at Git commit `f5b0f3b`; new work does not depend on
those legacy modules.
