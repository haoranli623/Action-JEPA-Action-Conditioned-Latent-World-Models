# Experiment execution

Typed baseline runs use `scripts/train_experiment.py`. It verifies the dataset schema, split, observation shape, action dimension, context/horizon, train-derived normalization, and optional normalization checksum before model construction. It saves best/last checkpoints and exact provenance.

`scripts/launch_experiments.py --matrix configs/experiments/baseline_matrix.json --dry-run` expands five MLP/GRU variants over three seeds and writes a manifest. Research-scale execution is intentionally not automatic; model-specific overlays must be selected explicitly. Completed compatible runs are skipped by the trainer unless overwrite is authorized; incomplete runs accept `--resume`.

The matrix shares encoder, latent size, data, normalization, optimizer family, batch size, horizons, and probe protocol. Natural dynamics parameter-count differences are recorded in `derived.json`.
