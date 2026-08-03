# Command-line workflows

All commands accept explicit config and artifact paths. The most useful entry
points are:

- `generate_dataset.py`, `inspect_dataset.py`, `validate_dataset.py`: create and audit deterministic sharded data;
- `train_experiment.py`: run a typed, provenance-carrying training job with checkpoint resume;
- `evaluate_experiment.py`, `run_probes.py`: full-split prediction and representation evaluation;
- `launch_experiments.py`, `run_external_jobs.py`: deterministic matrix expansion and bounded workers;
- `run_mpc_evaluation.py`, `run_mpc_v2_evaluation.py`: random-shooting and collision-aware CEM;
- `run_mpc_root_cause_diagnostics.py`, `run_true_dynamics_cem_diagnostic.py`: fixed planning isolation tests;
- `aggregate_results.py`: schema-validated cross-seed summaries.

Start with the CPU workflow in the repository README. Research-scale launchers
are opt-in and preserve partial/failure artifacts for diagnosis.
