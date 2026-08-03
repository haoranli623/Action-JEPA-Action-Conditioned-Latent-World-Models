# Standardized evaluation

Evaluation writes one versioned result per model, split, seed, and requested horizon 1/5/10/20. Unsupported horizons receive `status=unavailable` and empty metric groups. Available horizons report latent MSE, normalized latent MSE, cosine similarity, cumulative recurrent drift, and measured batch inference latency.

Action sensitivity evaluates correct, shuffled, zero, sign-flipped, and seeded random commanded actions. Values are latent-MSE degradation relative to correct controls. Action-agnostic invariance is tested. Executed displacement never enters inference. Teacher forcing remains diagnostic-only.

The requested splits are normal, wall-collision, long-horizon, unseen wall position, unseen door position, and unseen door width. Smoke outputs validate plumbing only and are not comparative findings.

Probe rows additionally carry `feature_source`, `probe_train_source`, `probe_eval_source`, `rollout_mode`, `inference_valid`, horizon, coordinate/collision metrics, latent norm/variance, and effective sample count. Teacher-forced rows always set `inference_valid=false`.
