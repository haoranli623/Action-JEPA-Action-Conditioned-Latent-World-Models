# Action-JEPA model card

## Model family

Action-JEPA is a family of visual latent world models with a compact CNN
encoder and action-agnostic MLP, action-conditioned MLP, GRU, or causal
Transformer dynamics. A frozen EMA encoder supplies future latent targets.

## Intended use

- research on action-conditioned joint-embedding prediction;
- controlled studies of recurrent latent rollout and representation collapse;
- OOD layout evaluation and frozen representation probing;
- diagnosis of when latent predictions are or are not sufficient for MPC.

The repository is a research prototype, not a production controller.

## Inputs and outputs

The model consumes semantic two-channel observations and continuous 2D
commanded actions. It produces predicted future latent states. Coordinate and
collision quantities are obtained only through separately trained frozen
probes.

At inference, no future observation, executed displacement, collision label,
or simulator state is available to the learned dynamics.

## Training objective

The configured objective is a discounted masked latent prediction loss plus
VICReg variance/covariance regularization. The online encoder and dynamics are
optimized; the target encoder is frozen and updated by EMA.

## Evaluation

The evaluation suite covers latent error, cosine similarity, recurrent drift,
action sensitivity, coordinate/collision probe metrics, layout OOD splits,
efficiency, random-shooting MPC, collision-aware CEM, and oracle controls.

## Limitations

The completed checkpoints show that strong-looking latent metrics do not imply
useful candidate ranking. Coordinate errors remain large relative to the
success radius and doorway geometry, while learned MPC collapses to zero action
or repeatedly collides. See `reports/MPC_ROOT_CAUSE_ANALYSIS.md` for the fixed,
predeclared diagnostic.

No checkpoint is distributed in this repository. Users must train models from
the committed configurations or provide an explicitly compatible checkpoint.
