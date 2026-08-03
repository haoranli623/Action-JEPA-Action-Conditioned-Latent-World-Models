# Causal Transformer JEPA

`TransformerDynamics` implements the same `predict_next` and `rollout` interface as MLP/GRU dynamics. For transition `t`, one token is the sum of projected current latent `z_t`, an MLP projection of commanded action `a_t`, and a learned temporal embedding. A pre-norm Transformer encoder with an upper-triangular attention mask maps each transition prefix to its next-latent prediction.

Recurrent mode appends `(predicted latent, next commanded action)` and recomputes the causal prefix. Teacher-forced diagnostic mode substitutes the detached target latent as the following state-token input. Only recurrent mode is inference-valid. Future observations never enter recurrent tokens, future actions cannot alter earlier tokens, and key-padding masks prevent padded tokens from influencing active predictions. No cache or pixel decoder is used.

Tiny smoke uses latent 16, width 32, 2 layers, 4 heads, 2x feed-forward expansion, no dropout, and 18,792 dynamics parameters. The local overlay uses latent/width 128/256 with 4 layers; research overlay uses latent/width 256/512 with 8 layers (intended approximately research scale; exact counts must be recorded by the resolved run). These are protocols, not performance claims.

Fair comparisons share the compact encoder, commanded-action inputs, data windows, normalization, loss/EMA/optimizer settings, evaluation splits/horizons, seeds, and probe protocols. Natural parameter and throughput differences remain explicitly reported.
