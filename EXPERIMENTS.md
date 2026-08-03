# Experiment Matrix

Status: infrastructure and reduced-study execution complete. The predeclared reduced baseline matrix completed 16 runs; fixed learned-planning diagnostics were executed through v2.1, whose outcome gate failed because all selected learned controllers collapsed to zero action. Large run artifacts remain local, while portable configs and curated evidence are published under `configs/` and `reports/`.

## Controlled comparison groups

| Group | Variants | Fixed controls | Primary metrics | Compute |
|---|---|---|---|---|
| Action | agnostic MLP; conditioned MLP | encoder, latent size, horizon, budget | rollout error, action sensitivity/shuffle | low |
| Dynamics | conditioned MLP; GRU; Transformer | encoder, latent size or matched parameter report, data/budget | 1/5/10/20 error, throughput | medium/high |
| Horizon | one-step; multi-step short; multi-step long | conditioned architecture, optimizer budget | error-by-horizon, collapse diagnostics | medium |
| Rollout training | teacher forced; recurrent | model/data/horizon weights | long-horizon and OOD error | medium |
| EMA | disabled/shared target; fixed EMA; scheduled EMA | remaining objective | latent/probe error, variance/effective rank | medium |
| VICReg | none; variance only; covariance only; full | prediction loss and EMA | collapse indicators, probe/rollout error | medium |
| Latent size | 64; 128; 256; 512 | architecture/data/budget | quality, parameters, latency | medium |
| Augmentation | none; action-consistent geometry | model/data seeds | ID/OOD error | medium |
| Layout | ID; unseen wall; unseen door position; unseen width | checkpoint/evaluator | split-specific metrics | evaluation only |
| Planning | random actions; random shooting; CEM-MPC; oracle MPC | tasks/horizon/action bounds | success, distance, collision, steps, latency | medium |

The primary confirmatory comparisons use at least three declared seeds after smoke validation. Any one-seed exploratory result is labelled exploratory. Training-budget matching uses optimizer steps and observed transitions; architecture comparisons also report parameters and throughput rather than pretending exact capacity equality.

## Canonical planned configs

- `data/two_rooms_v1.yaml`: split supports, 64x64 rendering, action scale, trajectory lengths, generator seeds.
- `model/{mlp_agnostic,mlp_action,gru_action,jepa_one_step,jepa_multistep,transformer_jepa}.yaml`.
- `train/{cpu_smoke,one_step,multistep_short,multistep_long,teacher_forced,recurrent}.yaml`.
- `eval/{cpu_smoke,full_prediction,ood,representation,efficiency}.yaml`.
- `planning/{cpu_smoke,random_shooting,cem_mpc,oracle_mpc}.yaml`.

Exact filenames may be refined when typed schemas land; renames must update this file. Each resolved run config is copied into its output directory, so the resolved artifact—not this plan—is authoritative.

Implemented window inputs use `configs/data/windows_{tiny,smoke,standard,long,collision,evaluation}.json`, covering split, temporal window, augmentation, normalization, sampler, and DataLoader behavior.

Implemented Milestone 4 baseline inputs use `configs/model/{encoder_small,mlp_action_agnostic,mlp_action_conditioned,gru_action_conditioned}.json` and resolved smoke/local training configurations under `configs/train/`. These define infrastructure validation runs only and contain no performance claims.

Milestone 5 adds the strict composed experiment schema and canonical smoke source at `configs/experiments/cpu_smoke_mlp.json`. `configs/experiments/baseline_matrix.json` expands the five required MLP/GRU one-step/multi-step variants over seeds 101, 102, and 103. Dry-run expansion is implemented; research execution remains opt-in and every output row must satisfy result schema version 1.

Milestone 5.5 adds `configs/experiments/transformer_tiny_smoke.json` plus Transformer local/research, one-step/multi-step, no-VICReg, and momentum-zero target overlays. Fair multi-step comparisons hold encoder/data/normalization/horizons/loss/EMA/optimizer/evaluation/probe protocols fixed and report natural parameter, throughput, memory, and latency differences. Research-scale Transformer runs were included in the reduced execution and planning diagnostics.

## Executed reduced study

- 16 completed frozen baseline runs across action-agnostic/action-conditioned MLP, capacity MLP, GRU, capacity Transformer, and research Transformer variants.
- Primary capacity comparisons use matched seeds 101, 202, and 303; the large research Transformer is explicitly one-seed exploratory evidence.
- Seven evaluation splits cover normal, wall-collision, long-horizon, unseen wall position, unseen door position, unseen door width, and planning conditions.
- The fixed v2.1 planning study used only the three seed-101 diagnostic models and four predeclared conditions. Its multi-criterion gate rejected the zero-action outcome and locked the full rerun.

Portable headline values are recorded in `reports/public_results.json`; detailed interpretation is in `reports/MPC_ROOT_CAUSE_ANALYSIS.md`.

## Required result schema

Each run records `run_id`, experiment/model/data/config identifiers, all seeds, Git revision, timestamps, environment/hardware, checkpoint path/hash, status, and structured loss components. Evaluation rows add split, horizon, metric name/value/unit, sample count, probe type, and latency methodology. Planning rows add planner, task seed, goal, success, final distance, collisions, steps, and latency. Failed/interrupted runs retain status and error metadata.

## Claim policy

No “improves,” “outperforms,” or generalization claim is allowed until paired runs pass schema validation and aggregation scripts reproduce the reported table. Oracle MPC is an environment-model upper reference, not evidence that the learned representation plans well. Nonlinear and linear probes are never merged into one metric.
