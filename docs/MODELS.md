# Baseline model interfaces

`SmallConvEncoder` accepts `[B,2,64,64]` or `[B,T,2,64,64]` and returns `[B,D]` or `[B,T,D]`. It uses four stride-two convolution blocks and a projection with configurable GroupNorm, BatchNorm, or no convolution normalization. It never moves tensors between devices.

All dynamics implement `predict_next(latent, commanded_action, hidden_state)` and `rollout(initial_latent, commanded_actions, mode, teacher_latents, valid_mask)`. Outputs are named `DynamicsOutput` objects. `MLPDynamics` supports action-conditioned and action-agnostic forms; `GRUDynamics` initializes a fresh hidden state from each sample's initial latent and never carries it between batches.

`JEPA` owns an online encoder, frozen target encoder, and dynamics model. Its named output contains `[B,H,D]` predictions and targets, `[B,H]` mask, optional hidden/online latents, mode, and horizon. Only continuous commanded actions are accepted as controls. Executed displacement is never a model argument.

The JSON smoke configurations share encoder/latent dimensions, window data, loss rules, and update counts where relevant. Parameter counts are reported because natural MLP and GRU parameterizations are not forced to match exactly.

`TransformerDynamics` is the third action-conditioned baseline and shares this interface. Its fused latent/action/time tokens and strict causal mask are specified in [`TRANSFORMER_JEPA.md`](TRANSFORMER_JEPA.md).
