# Repository Working Agreement

## Scope and truthfulness

- Keep Action-JEPA a latent JEPA world model. A pixel decoder may exist only as an explicitly labelled diagnostic baseline.
- Never report a quantitative result unless it is traceable to a committed config and a structured output artifact.
- Separate verified observations, hypotheses, and planned work in documentation and reports.
- Do not modify the historical root-level baseline modules except for a documented, narrowly scoped compatibility fix. The immutable snapshot is Git commit `f5b0f3b`; see `legacy/README.md`.

## Architecture

- Put new code under `src/action_jepa/`; keep environments, data, models, losses, training, evaluation, probes, planning, and visualization separate.
- Use common typed interfaces for model families and planners. Configuration belongs in `configs/`, not module constants.
- At inference, models may consume only the current/past observation latents and the proposed action sequence. Future observations are targets during training only.
- Apply geometric augmentation once per trajectory and transform observations, actions, coordinates, goals, geometry metadata, and collision labels consistently.

## Reproducibility and safety

- Support Python 3.10+, deterministic seeds, saved resolved configs, checkpoint resume, and structured JSON/CSV metrics.
- Use repository-relative paths or explicit CLI/config inputs. Never add machine-specific absolute paths.
- Run CPU smoke tests before GPU experiments. Do not launch large training jobs by default.
- Preserve user changes; do not use destructive Git operations or push without explicit instruction.
- Gracefully degrade when optional integrations such as Weights & Biases are unavailable.

## Definition of done

- Add focused tests for every important behavior, including geometry/collision, augmentation equivariance, rollout causality, EMA updates, loss components, checkpoint resume, metrics, and planners.
- Run the smallest relevant tests, then the full feasible suite. Record commands and unresolved environmental blockers.
- Store generated artifacts only in configured data/output locations; do not commit large datasets or checkpoints.
