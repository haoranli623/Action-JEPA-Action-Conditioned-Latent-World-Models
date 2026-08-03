# PyTorch Data Loading

For context `C` and horizon `H`, samples contain full observations/states `[C+H,...]`, transitions `[C+H-1,...]`, context frames/states `[C,...]`, target frames/states `[H,...]`, context actions `[C-1,2]`, prediction actions `[H,2]`, goal, layout, identifiers, selected transform/horizon, and boolean masks. Dataset tensors stay on CPU.

Random horizons are pure functions of `(seed,index)`. Collation pads temporal suffixes to the batch maximum and masks padding. Fixed indexing enumerates valid starts at the stride; random-start mode chooses one deterministic valid start per trajectory. Validation defaults to retaining incomplete batches.

Workers open NPZ shards lazily, copy arrays before archive close, seed NumPy/Python from PyTorch, and never transfer devices. Uniform-window sampling gives each indexed window equal probability. Uniform-trajectory sampling uses inverse-window-count weights so each trajectory has equal total probability; `random_start` is a separate option that reduces the index to one deterministic window per trajectory. Collision-balanced and doorway-balanced modes use weighted replacement. Balance is in expectation across the sampler, not guaranteed per batch; diagnostics report realized composition.

The sharded trajectory reader caches the most recently accessed decompressed shard. Sequential indexing therefore decompresses each shard once instead of once per trajectory/window. Metadata validation reads NPY headers inside NPZ files without materializing observation arrays; exhaustive full validation remains explicit.

Normalization can only be fit on `train_in_distribution`. Per-axis state/action/displacement/finite-goal mean and standard deviation persist to JSON; near-constant scales become one. Semantic binary observations remain unchanged. The same immutable statistics apply to validation/OOD and support inversion.

```bash
python scripts/validate_dataset.py --dataset-root /tmp/action_jepa_data --fit-normalization /tmp/action_jepa_data/normalization.json
python scripts/inspect_dataset.py --config configs/data/windows_tiny.json --dataset-root /tmp/action_jepa_data --output-dir /tmp/action_jepa_diagnostics
python scripts/benchmark_dataloader.py --config configs/data/windows_tiny.json --dataset-root /tmp/action_jepa_data --workers 0 2
```
