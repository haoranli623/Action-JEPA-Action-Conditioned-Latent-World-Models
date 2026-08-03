# Checkpoints

Schema version 1 stores online encoder, target encoder, dynamics, optimizer, optional scheduler, EMA schedule, epoch/step/best validation state, Python/NumPy/PyTorch RNG states, resolved config, Git revision, normalization reference, and metric-log reference. Loading validates the schema, restores all requested state, re-freezes the target encoder, and optionally restores RNG state.

Use `python scripts/inspect_checkpoint.py CHECKPOINT` to validate and summarize a checkpoint. Compatibility errors identify the unsupported schema version rather than partially loading state.
