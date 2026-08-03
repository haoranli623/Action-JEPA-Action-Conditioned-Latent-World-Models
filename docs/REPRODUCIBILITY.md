# Reproducibility contract

Each typed run records original config source, resolved canonical JSON, derived parameter/window counts, experiment/run IDs, command, UTC timestamp, seed, Git commit and dirty state, Python/PyTorch/CUDA versions, platform, dataset-manifest checksum, normalization checksum/reference, checkpoints, and structured metrics.

Python, NumPy, and PyTorch seeds are set together. Deterministic algorithms are optional and enabled in CPU smoke. Gradient accumulation divides each micro-batch loss, performs clipping/optimizer/scheduler/EMA exactly once per optimizer update, and records micro/optimizer steps. Invalid loss policy is explicit (`fail` or `skip`). Checkpoints restore model, optimizer, scheduler, EMA, trainer counters, and RNG. Mid-accumulation gradient tensors and DataLoader sampler cursor are not checkpointed; resume guarantees apply at optimizer-update boundaries.

CPU smoke commands:

```bash
python scripts/generate_dataset.py --config configs/data/tiny_fixture.json --output-dir /tmp/action_jepa_m5_fixture
python scripts/validate_dataset.py --dataset-root /tmp/action_jepa_m5_fixture --fit-normalization /tmp/action_jepa_m5_fixture/normalization.json
python scripts/train_experiment.py --config configs/experiments/cpu_smoke_mlp.json
python scripts/evaluate_experiment.py --config configs/experiments/cpu_smoke_mlp.json --checkpoint CHECKPOINT --output-dir /tmp/action_jepa_m5_eval
python scripts/run_probes.py --config configs/experiments/cpu_smoke_mlp.json --checkpoint CHECKPOINT --output-dir /tmp/action_jepa_m5_probes
python scripts/aggregate_results.py /tmp/action_jepa_m5_eval/*.json --output-dir /tmp/action_jepa_m5_report
```
