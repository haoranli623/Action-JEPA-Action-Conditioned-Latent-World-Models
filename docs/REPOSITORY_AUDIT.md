# Repository Audit

Audit date: 2026-07-12. Baseline: Git commit `f5b0f3b`. This document distinguishes verified code facts from proposed work. No original dataset, checkpoint, or benchmark output was present.

## Scope inspected

Every tracked text/source file was read: `README.md`, `configs.py`, `dataset.py`, `evaluator.py`, `main.py`, `models.py`, `normalizer.py`, `requirements.txt`, `schedulers.py`, and `train.py`. The five tracked PNG assets were inventoried as documentation images. Git history, branches, tags, tracked files, absolute paths, imports, and Python syntax were checked. There were no tests, configs directory, package metadata, checkpoints, result files, or generated datasets in the baseline.

## Verified baseline architecture

`WallDataset` loads complete trajectory arrays (`states.npy`, `actions.npy`, and optionally `locations.npy`). `JEPA_Model` uses a modified torchvision ResNet-50 online encoder, a two-layer action-conditioned MLP predictor, and an identically initialized frozen target encoder. Its forward pass encodes only the first frame and recursively predicts one latent per action. Training encodes every second-view frame with the target encoder and minimizes a combined invariance/variance/covariance loss. The target encoder is updated after each optimizer step with fixed-momentum EMA. Evaluation freezes the world model, trains a nonlinear two-hidden-layer coordinate prober on recurrent predicted latents, and reports location loss for normal and wall splits.

Useful components to preserve as historical references are the trajectory array contract, explicit action conditioning, recurrent latent rollout, target encoder, coordinate-probing concept, and two-channel semantic input. They require reimplementation and tests rather than direct promotion.

## Data and external dependencies

The implementation requires unavailable course-owned files under:

- `/scratch/DL24FA/train/{states,actions}.npy`
- `/scratch/DL24FA/probe_normal/train/{states,actions,locations}.npy`
- `/scratch/DL24FA/probe_normal/val/{states,actions,locations}.npy`
- `/scratch/DL24FA/probe_wall/val/{states,actions,locations}.npy`

The README describes hidden long-horizon and OOD-wall evaluation sets but supplies neither data nor generators. `model_weights.pth` is required by `main.py` but absent. `requirements.txt` pins NumPy, OmegaConf, tqdm, and matplotlib, but omits required PyTorch, torchvision, and Pillow and supplies no supported Python/CUDA matrix. The active environment during audit had Python 3.12.11, no pytest, and no OmegaConf.

## Concrete defects and risks

### Critical correctness

1. **Augmentation violates dynamics semantics.** `dataset.py:61-77` samples random resized crop/flips/color jitter independently for each frame and independently for each view. Actions and locations are never transformed. A trajectory can therefore change coordinate frames at every timestep, while target and prediction views can represent different geometry. Random crops alter scale/translation, flips require sign/coordinate transforms, and color jitter is inappropriate for binary semantic channels.
2. **Evaluation crashes while unnormalizing.** `evaluator.py:171-173` converts batch losses to a NumPy scalar with `np.mean`, then `Normalizer.unnormalize_mse` accesses `mse.device`. A NumPy scalar has no `device`. Even if made tensor-valued, the function returns a two-element per-axis value while `main.py:94` formats it as a scalar.
3. **Probe target/prediction length is only accidentally aligned.** The model ignores `T_state` and uses `actions.shape[1] + 1`; the evaluator flattens all `locations`. Malformed or differently sliced inputs fail late in MSE rather than at a validated boundary.
4. **VICReg regularization is applied across mixed time and batch.** Flattening `[T,B,D]` makes temporal samples from the same trajectory count as independent examples and includes the copied initial online encoding in prediction loss. This is not necessarily invalid, but it changes the statistical objective and is undocumented. Covariance divides by `T*B-1`, which fails for a one-sample smoke batch.

### High severity engineering and methodology

5. **The target encoder remains in train mode.** `model.train()` recursively sets it to train mode, so ResNet BatchNorm running statistics update during no-grad target forwards. Those buffers are neither frozen nor EMA-updated by the parameter-only loops. Online and target buffer behavior therefore diverges outside the stated EMA rule.
6. **Optimizer includes frozen target parameters.** `optim.Adam(model.parameters())` includes target parameters with `requires_grad=False`. They do not step, but this obscures intended optimization and wastes bookkeeping.
7. **Unsafe EMA implementation.** `.data` assignment bypasses autograd safety and updates only parameters, not buffers. It should use `torch.no_grad()`, in-place arithmetic, explicit buffer policy, and a tested schedule.
8. **DataLoader/device design is unsafe and inefficient.** The dataset moves samples to `self.device` inside `__getitem__`, incompatible with CUDA worker processes in common configurations. `create_wall_dataloader` always uses four workers and pinned memory, ignores `MainConfig.num_workers`, and drops validation tail samples (`drop_last=True`). Actions and locations are loaded fully into RAM while only states use mmap.
9. **No deterministic seeding.** Python/NumPy/PyTorch RNGs, DataLoader workers, and augmentations are unseeded; resolved configs and seeds are not saved.
10. **Configuration utilities are incomplete.** `configs.py` calls undefined `omegaconf_parse` and `DataclassArgParser`; `main.py` defines an unrelated empty `ConfigBase`; training uses mutable class constants rather than serialized configs.
11. **No resume or structured artifacts.** Training overwrites one checkpoint, saves no optimizer/scheduler/epoch/RNG state, metrics, resolved config, Git hash, or per-loss components.
12. **Evaluation is statistically incomplete.** It reports a nonlinear probe only, averages per-batch means equally (biasing a partial batch if enabled), has no horizon breakdown or confidence/seed protocol, and uses hard-coded normalization statistics without provenance. `sample_timesteps`, `schedule`, `probe_targets`, and `prefix` are unused.

### Leakage and rollout audit

The baseline recurrent inference path itself encodes only `states[:,0]` and consumes actions, so no direct future-observation leakage was found in `JEPA_Model.forward`. Future frames are correctly confined to target encoding during training. Risks remain: there is no causality test or common interface, evaluator comments/interfaces permit arbitrary model implementations, and teacher-forcing is not implemented despite README discussion. The recursive rollout uses the predicted latent after every step and includes the observed initial latent in output; this convention must be explicit so horizon metrics do not shift by one.

### Other issues

- ResNet-50 is disproportionate for 64x64 semantic inputs and uses deprecated `pretrained=False` API.
- `self.device` inside the model can disagree with actual parameter placement after `.to(...)`.
- BatchNorm in the predictor fails or behaves poorly for batch size one and couples candidate trajectories during planning if accidentally left in train mode.
- Training instantiates unused `Normalizer`; several imports across files are unused.
- Scheduler helper compares a string-annotated input to enum values, assumes `data_loader.config`, can divide by zero for tiny runs, and is unused.
- No explicit shape/dtype/range validation, collision labels, layout metadata, goals, planners, OOD split generator, or visualization scripts exist.

## Reproducibility status

The original project is not runnable in this workspace because data, checkpoint, and declared dependencies are missing. Static byte-compilation passed. `python -m pytest -q` could not start because pytest is absent. Importing all modules stopped at missing OmegaConf. No GPU command was run.

## Proposed architecture (not yet implemented)

New work will live under `src/action_jepa/` with separate modules for environment, trajectory data/augmentation, models, losses, training, evaluation, probes, planning, and visualization. A procedural simulator will be the authoritative source for observations and labels. Models will share encode/step/rollout interfaces; targets will be stop-gradient EMA latents; recurrent rollout will be causally tested. JSON/YAML configs will resolve into typed schemas, and every run will store config, seed, Git revision, checkpoint state, and structured metrics.

## Phase 0 disposition

The root implementation remains untouched as the historical baseline and is exactly recoverable at `f5b0f3b`; `legacy/README.md` documents that contract. The new package skeleton deliberately contains no premature model claims or generated fixture. Later milestones must close the defects above with behavior-first tests.
