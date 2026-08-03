# Baseline training

The lightweight trainer supports CPU/GPU tensors, float32 smoke operation, deterministic caller seeding, zero-grad/backward/update, optional clipping, post-step EMA, optional schedulers, validation, finite-loss checks, and structured JSONL metrics. Data workers remain CPU-only; device transfer happens in the trainer.

Each metric row includes step, epoch, split, total/prediction/VICReg losses, per-horizon losses, collapse diagnostics, learning rate, EMA momentum, gradient norm, valid-target count, and wall time.

```bash
python scripts/generate_dataset.py --config configs/data/tiny_fixture.json --output-dir /tmp/action_jepa_m4_fixture
python scripts/train_baseline.py --config configs/train/cpu_smoke_mlp_multi_step.json --output-dir /tmp/action_jepa_mlp
python scripts/train_baseline.py --config configs/train/cpu_smoke_gru_multi_step.json --output-dir /tmp/action_jepa_gru
python scripts/evaluate_baseline.py --checkpoint /tmp/action_jepa_gru/last.pt --dataset-root /tmp/action_jepa_m4_fixture
```

Teacher forcing is a diagnostic training/evaluation mode. MLP, GRU, and Transformer dynamics use this same trainer; coordinate/collision probing and latent evaluation are separate frozen workflows. Planning and performance claims remain out of scope.
