# Changelog

## Public research release

- Published the complete modular Action-JEPA environment, data, model, training, probe, evaluation, and MPC stacks.
- Added a public model card, CI workflow, curated result artifact, evidence-linked README, and finalized milestones.
- Completed the fixed three-model MPC v2.1 diagnostic. Recurrent probe calibration and shorter horizons did not recover learned planning; the outcome gate correctly rejected zero-action collapse and locked the full rerun.
- Added candidate-ranking, action-law, probe-only, recurrent-rollout, and true-dynamics CEM diagnostics that isolate the remaining bottleneck to learned action-conditioned prediction and downstream decoding rather than CEM mechanics.

## External baseline execution preparation

- Added streaming, split-specific research dataset generation without changing the stored trajectory schema.
- Added two-GPU host preflight, sanity/development/core/ablation queues, resume/skip/log/PID manifests, evaluation, and aggregation wrappers.
- Added exact external execution, monitoring, interruption, restart, and completion instructions.

## Milestone 5.5

- Added provenance-carrying online, target, recurrent-predicted, and diagnostic teacher-forced feature extraction and per-source/horizon probes.
- Added fused transition-token causal Transformer dynamics through the common JEPA interface and trainer.
- Added tiny/local/research/one-step/multi-step/ablation Transformer configs, causal tests, smoke resume, evaluation, and reports.

## Milestone 5

- Added strict typed experiment configuration, deterministic identity, provenance, checksum, and compatibility validation.
- Hardened optimization with gradient accumulation, explicit invalid-step policy, scheduler/EMA update semantics, and canonical best/last artifacts.
- Added frozen coordinate/collision probes, standardized multi-horizon/OOD/action evaluation, versioned result aggregation, and matrix dry runs.

## Milestone 4

- Added a compact visual encoder and common MLP/GRU causal dynamics interfaces.
- Added frozen target-encoder lifecycle, safe parameter/buffer EMA, masked prediction and VICReg losses.
- Added structured baseline training, versioned checkpoints, JSONL metrics, causal evaluation, CPU smoke configs, and correctness tests.

## Unreleased

- Established the Action-JEPA Phase 0 package, configuration, and test skeleton.
- Documented the original course implementation as the recoverable legacy baseline at commit `f5b0f3b`.
- Added the repository audit, research specification, milestones, experiment matrix, contributor rules, and truthful project README.
- No model training, benchmark generation, or performance claims were performed.
- Implemented the deterministic continuous two-room simulator with swept disk collisions, semantic rendering, seeded layout sampling, and typed results.
- Added eight split-aware trajectory generators, four policies, compressed NPZ shard storage, manifests, lazy loading, portable generation configs, and exhaustive CPU tests.
- Added deterministic sequence windows, whole-window augmentation, train-only normalization, variable-horizon collation, PyTorch loaders, and balanced samplers.
- Added validation, deterministic diagnostics, optional comparison montages, DataLoader benchmarks, window configs, and data-contract documentation.
