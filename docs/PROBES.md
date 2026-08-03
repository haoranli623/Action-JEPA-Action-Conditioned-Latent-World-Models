# Frozen representation probes

The coordinate probe freezes the trained JEPA and fits one linear layer on observed online-encoder latents from `train_in_distribution` to world `(x,y)`. Validation reports x/y/mean MSE and mean Euclidean world-position error across normal, collision, long-horizon, and three layout-OOD splits. Coordinates are already in world units; no normalized target is silently substituted.

The collision probe uses the latent of the observation immediately after a transition and predicts whether that immediately preceding transition collided. This retrospective target is intentionally unambiguous. It receives no executed displacement and no future observation/action. Training uses train-only features and positive-class weighting; reports include accuracy, precision, recall, F1, class balance, and confusion matrix.

Four typed feature sources are executable: `online_observed`, `target_observed`, `recurrent_predicted`, and diagnostic-only `teacher_forced_predicted`. Every feature artifact records source, checkpoint, split, horizon, rollout mode, model, seed, latent dimension, sample count, target-observation use, and inference validity. Target extraction is no-grad/eval and asserts encoder state immutability.

Predicted horizon `k` starts at the final online context latent and recursively consumes only the first `k` commanded future actions. Its coordinate label is target state `t+k`; its collision label is the transition ending at that state. Padding is filtered before features or labels are returned. Separate probes are fit per source/horizon by default; explicit `cross_source=true` evaluates each trained probe across configured feature sources to distinguish within-source quality, source alignment, and rollout degradation.
