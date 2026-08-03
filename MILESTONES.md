# Milestones

Each milestone is independently mergeable and starts with CPU tests.

1. **Foundation (complete).** Preserve/audit baseline; add package boundaries, specification, experiment matrix, and import/config smoke tests. Pass: full tracked-source audit and dependency-free smoke tests. No training.
2. **Procedural environment (complete).** Implement geometry, rendering, seeding, trajectory schema, collision tests, split-aware generation, NPZ sharding, manifests, and lazy loading. Pass: deterministic trajectory regeneration and swept disk collision edge cases.
3. **Data pipeline completion (complete).** Add deterministic windows, trajectory-consistent augmentation, train-only normalization, PyTorch loading/sampling, diagnostics, inspection, validation, and benchmarking. Pass: temporal, augmentation, worker, and reproducible diagnostic tests.
4. **Common models and losses (complete).** Add encoder, MLP/GRU baselines, online/target lifecycle, VICReg components, causal rollout interface, structured CPU trainer/checkpoints, and smoke evaluation. Pass: shape/gradient/EMA/collapse/causality/resume tests and parameter reports.
5. **Training and baseline experiment system (complete).** Add strict typed resolved configs, provenance/identity, hardened accumulation-aware training, compatibility checks, frozen linear probes, standardized baseline/OOD evaluation, aggregation, orchestration, and an end-to-end CPU smoke workflow. Pass: resumed tiny runs, probe/evaluation schemas, and deterministic aggregation are CPU-tested.
5.5. **Latent-source probes and causal Transformer foundation (complete).** Add online/target/recurrent/teacher-forced feature workflows, horizon-aligned probes, fused-token causal Transformer dynamics, typed configurations, common-trainer integration, and CPU smoke/resume gates.
6. **Transformer JEPA (complete).** Added causal fused-token action-conditioned Transformer dynamics, horizon discounting, teacher-forced and recurrent modes, mask/leakage tests, and local/research-scale configurations.
7. **Evaluation and probes (complete).** Added frozen linear/nonlinear probes, four latent feature sources, rollout/collision/action tests, full OOD suite, aggregation, progress artifacts, and efficiency measurement.
8. **Planning and diagnosis (complete; learned outcome gate failed).** Added random actions, random shooting, collision-aware CEM-MPC, true-dynamics/oracle controls, probe scoring, receding-horizon execution, search telemetry, candidate-ranking tests, and conservative-policy gates. True-dynamics CEM passed; frozen learned models did not.
9. **Reduced experiment execution (complete).** Completed sanity/development stages and a predeclared 16-run reduced baseline matrix, followed by fixed v1/v2/v2.1 planning diagnostics. The full planning rerun was correctly blocked after the learned outcome gate failed.
10. **Public research presentation (complete).** Added an evidence-linked README, model card, limitations, curated machine-readable result summary, root-cause report, and CI workflow. Large datasets, checkpoints, and logs remain external by policy.

The next research milestone is a new model objective with explicit action/state/geometry or planning-ranking supervision. Further MPC tuning of the frozen completed models is not justified by the fixed candidate-ranking evidence.
