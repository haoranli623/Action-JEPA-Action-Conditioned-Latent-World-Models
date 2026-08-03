# Typed configuration

`ExperimentConfig` contains strict typed groups for experiment, data, model, encoder, dynamics, loss, EMA, optimizer, scheduler, training, validation, evaluation, probes, checkpointing, logging, and runtime. Unknown keys, invalid scalar types, invalid horizons, target-encoder optimizer membership, invalid EMA values, validation tail dropping, and unlabeled teacher forcing fail during resolution.

Resolution precedence is base config, model overlay, experiment overlay, then CLI overrides. `resolve_config_layers` implements deterministic recursive merging and `apply_overrides` accepts explicit `group.field=<JSON value>` paths. The fully resolved object—not a partial source file—is authoritative.

Canonical JSON produces a stable experiment ID after excluding the run seed. Run IDs append the seed. Completed run directories are not overwritten without `--overwrite`.

Transformer dynamics add strictly typed width, layer, head, feed-forward multiplier, dropout, positional-horizon, and action-embedding fields. Width must divide evenly by attention heads and the configured prediction horizon cannot exceed the positional horizon. Model overlays provide tiny, local, research, one-step, multi-step, no-VICReg, and momentum-zero/hard-copy-target ablations.

```text
outputs/<experiment>/<run-id>/
  resolved_config.json  environment.json  dataset_reference.json  derived.json
  checkpoints/ metrics/ evaluations/ probes/ artifacts/ logs/ COMPLETED
```
