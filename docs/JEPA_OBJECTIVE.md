# JEPA objective and causality

For context endpoint `t`, the target at horizon `k` is observation `t+k` and uses commanded action `a[t+k-1]`. Recurrent rollout is

`z_hat[t+k] = g(z_hat[t+k-1], a[t+k-1])`, with `z_hat[t]=encoder_online(o[t])`.

Teacher-forced diagnostic rollout replaces the predictor input with the detached target latent from the preceding horizon. It must never be used as recurrent inference. Future observations are encoded only by the frozen target encoder and cannot enter recurrent predictions.

Transformer transition tokens obey the same recurrence. Causal attention sees only transition tokens through the current action; target latents enter only the explicitly teacher-forced path.

Masked prediction loss averages each active horizon then applies `gamma^(k-1)`. MSE, normalized MSE, and cosine objectives are available. Padding has zero weight and empty horizons remain finite.

VICReg variance penalizes standard deviation below a configured threshold. Covariance penalizes squared off-diagonal covariance over valid online/predicted representations. Fewer than two effective samples produce a zero covariance term. Diagnostics report average variance, low-variance fraction, pairwise cosine similarity, and entropy-based effective rank; these diagnose collapse but are not downstream-quality claims.
