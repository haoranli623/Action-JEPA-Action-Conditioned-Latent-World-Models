#!/usr/bin/env python3
"""Strict typed baseline experiment runner."""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from action_jepa.data import LoaderConfig, SequenceWindowDataset, ShardedTrajectoryDataset, WindowConfig, make_dataloader
from action_jepa.experiment import (load_experiment_config, experiment_id, run_id, write_run_metadata,
                                    validate_checkpoint_compatibility, validate_dataset_compatibility)
from action_jepa.models import GRUDynamics, JEPA, MLPDynamics, SmallConvEncoder, TransformerDynamics, parameter_count
from action_jepa.evaluation import action_sensitivity, horizon_metrics
from action_jepa.training import EMASchedule, JSONLLogger, LossConfig, Trainer, load_checkpoint, save_checkpoint
from action_jepa.data.normalization import NormalizationStats
from action_jepa.experiment import sha256_file
from action_jepa.experiment import apply_overrides
from action_jepa.experiment.configuration import ExperimentConfig, _construct


def build(config):
    encoder = SmallConvEncoder(config.encoder.input_channels, config.model.latent_dim, config.encoder.base_channels,
                               config.encoder.normalization, config.runtime.seed)
    if config.dynamics.kind == "transformer":
        dynamics = TransformerDynamics(config.model.latent_dim, config.model.action_dim,
            config.dynamics.model_width, config.dynamics.action_embedding_dim, config.dynamics.num_layers,
            config.dynamics.num_heads, config.dynamics.feedforward_multiplier, config.dynamics.dropout,
            config.dynamics.max_horizon, config.runtime.seed + 1)
    elif config.dynamics.kind == "gru":
        dynamics = GRUDynamics(config.model.latent_dim, config.model.action_dim, config.dynamics.hidden_dim,
                               config.dynamics.action_embedding_dim, config.runtime.seed + 1)
    else:
        dynamics = MLPDynamics(config.model.latent_dim, config.model.action_dim, config.dynamics.hidden_dim,
                              config.dynamics.kind == "mlp_action_conditioned",
                              config.dynamics.action_embedding_dim, config.runtime.seed + 1)
    return JEPA(encoder, dynamics)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path); parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.override:
        raw = apply_overrides(json.loads(args.config.read_text()), args.override)
        config = _construct(ExperimentConfig, raw, "config")
    else:
        config = load_experiment_config(args.config)
    random.seed(config.runtime.seed); np.random.seed(config.runtime.seed); torch.manual_seed(config.runtime.seed)
    torch.use_deterministic_algorithms(config.runtime.deterministic_algorithms)
    root = Path(config.data.dataset_root); trajectories = ShardedTrajectoryDataset(root, config.data.split, validation_mode="metadata")
    validate_dataset_compatibility(config, trajectories.manifest)
    if config.data.normalization_path:
        normalization = NormalizationStats.load(config.data.normalization_path)
        if normalization.source_split != "train_in_distribution":
            raise ValueError("normalization statistics must come from train_in_distribution")
        if config.data.normalization_checksum and sha256_file(config.data.normalization_path) != config.data.normalization_checksum:
            raise ValueError("normalization checksum mismatch")
    output = Path(config.checkpointing.output_root) / config.experiment.name / run_id(config)
    completed = output / "COMPLETED"
    if completed.exists() and not (args.overwrite or config.checkpointing.overwrite):
        raise FileExistsError(f"completed run exists: {output}; pass --overwrite explicitly")
    for child in ("checkpoints", "metrics", "evaluations", "probes", "artifacts", "logs"):
        (output / child).mkdir(parents=True, exist_ok=True)
    provenance = write_run_metadata(output, config, str(args.config), sys.argv, root / "manifest.json",
                                    config.data.normalization_path)
    (output / "dataset_reference.json").write_text(json.dumps({"manifest": str(root / "manifest.json"),
        "manifest_checksum": provenance["dataset_manifest_checksum"], "normalization": config.data.normalization_path,
        "normalization_checksum": provenance["normalization_checksum"]}, indent=2, sort_keys=True) + "\n")
    window = WindowConfig(config.data.context_length, config.data.prediction_horizon, config.data.stride,
                          horizon_mode="fixed", allowed_horizons=config.data.allowed_horizons, seed=config.runtime.seed)
    dataset = SequenceWindowDataset(trajectories, window)
    loader = make_dataloader(dataset, LoaderConfig(config.data.batch_size, config.data.num_workers,
        config.runtime.seed, True, config.data.drop_last, False, False, config.data.sampling_strategy))
    model = build(config); optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=config.optimizer.learning_rate,
                                                          weight_decay=config.optimizer.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.scheduler.total_steps)
                 if config.scheduler.kind == "cosine" else None)
    ema = EMASchedule(config.ema.base_momentum, config.ema.final_momentum, config.ema.total_steps)
    loss = LossConfig(**config.loss.__dict__)
    trainer = Trainer(model, optimizer, ema, loss, scheduler, config.training.gradient_clip,
                      config.runtime.device, config.training.gradient_accumulation_steps,
                      config.training.invalid_step_policy)
    if args.resume:
        trainer.state, payload = load_checkpoint(args.resume, model, optimizer, scheduler, ema)
        validate_checkpoint_compatibility(config, payload)
        if payload.get("resolved_config") != config.to_dict():
            raise ValueError("checkpoint resolved config does not exactly match the requested resume config")
    metric_path=output/"metrics"/"train.jsonl";logger = JSONLLogger(metric_path); iterator = iter(loader)
    validation_trajectories = ShardedTrajectoryDataset(root, config.validation.split, validation_mode="metadata")
    validation_episode_length = int(validation_trajectories.manifest["splits"][config.validation.split]["episode_length"])
    if config.data.context_length + config.data.prediction_horizon - 1 > validation_episode_length:
        raise ValueError(f"validation window exceeds {config.validation.split} episode length")
    validation_dataset = SequenceWindowDataset(validation_trajectories, window)
    validation = make_dataloader(validation_dataset, LoaderConfig(config.data.batch_size, config.data.num_workers,
        config.runtime.seed, False, False, False, False, "uniform_windows"))
    if trainer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(trainer.device)
    existing_rows=[json.loads(line) for line in metric_path.read_text().splitlines() if line.strip()] if metric_path.exists() else []
    validation_round=max((int(row.get("validation_round",0)) for row in existing_rows),default=0)
    def validate_and_save() -> None:
        nonlocal validation_round
        previous = trainer.state.best_validation_loss
        validation_round += 1; rows=[]; first_batch=None
        for validation_batch in validation:
            first_batch = validation_batch if first_batch is None else first_batch
            row=trainer.validate_batch(validation_batch, config.training.rollout_mode)
            row.update({"validation_split":config.validation.split,"validation_round":validation_round,"aggregation":"batch"})
            logger.log(row);rows.append(row)
        if not rows:raise ValueError(f"empty validation loader for {config.validation.split}")
        weights=[max(1,int(row["effective_valid_targets"])) for row in rows];total_weight=sum(weights)
        aggregate={key:sum(float(row[key])*weight for row,weight in zip(rows,weights))/total_weight
                   for key in ("total_loss","prediction_loss","vicreg_variance_loss","vicreg_covariance_loss")}
        summary={"step":trainer.state.step,"epoch":trainer.state.epoch,"split":"validation",
                 "validation_split":config.validation.split,"validation_round":validation_round,
                 "aggregation":"dataset_mean","num_batches":len(rows),"effective_valid_targets":total_weight,**aggregate}
        moved={key:value.to(trainer.device) for key,value in first_batch.items()}
        with torch.no_grad():
            model_output=model(moved["context_observations"],moved["target_observations"],moved["prediction_actions"],moved["target_valid_mask"],config.training.rollout_mode)
            summary["latent_prediction_metrics"]={str(key):value for key,value in horizon_metrics(
                model_output.predicted_latents,model_output.target_latents,model_output.valid_mask,tuple(config.data.allowed_horizons)).items()}
            summary["action_sensitivity"]=action_sensitivity(model,moved["context_observations"],moved["target_observations"],
                moved["prediction_actions"],moved["target_valid_mask"],config.runtime.seed+validation_round)
        logger.log(summary)
        trainer.state.best_validation_loss=min(previous,float(summary["total_loss"]))
        common = (model, optimizer, scheduler, ema, trainer.state, config.to_dict(), provenance["git_commit"],
                  config.data.normalization_path, "metrics/train.jsonl")
        if config.checkpointing.save_last: save_checkpoint(output / "checkpoints" / "last.pt", *common)
        if config.checkpointing.save_best and trainer.state.best_validation_loss < previous:
            save_checkpoint(output / "checkpoints" / "best.pt", *common)
    remaining_updates=max(0,config.training.max_steps-trainer.state.optimizer_steps)
    for _ in range(remaining_updates * config.training.gradient_accumulation_steps):
        try: batch = next(iterator)
        except StopIteration: trainer.state.epoch += 1; iterator = iter(loader); batch = next(iterator)
        metrics=trainer.step(batch, config.training.rollout_mode);logger.log(metrics)
        if metrics.get("optimizer_updated") and trainer.state.optimizer_steps % config.validation.every_steps == 0:
            validate_and_save()
    validate_and_save()
    (output / "derived.json").write_text(json.dumps({"experiment_id": experiment_id(config), "run_id": run_id(config),
        "online_parameters": parameter_count(model.online_encoder), "dynamics_parameters": parameter_count(model.dynamics),
        "num_windows": len(dataset)}, indent=2, sort_keys=True) + "\n")
    rows=[json.loads(line) for line in metric_path.read_text().splitlines() if line.strip()]
    train_rows=[row for row in rows if row.get("split")=="train" and not row.get("skipped")]
    validation_rows=[row for row in rows if row.get("split")=="validation" and row.get("aggregation")=="dataset_mean"]
    elapsed=sum(float(row.get("wall_clock_seconds",0.0)) for row in train_rows)
    summary={"schema_version":1,"status":"complete","training_split":config.data.split,
        "validation_split":config.validation.split,"selection_eligible":config.validation.split=="val_normal",
        "nan_or_inf_detected":False,"training_loss":{"last":train_rows[-1]["total_loss"] if train_rows else None,
        "minimum":min((row["total_loss"] for row in train_rows),default=None)},
        "validation_loss":{"last":validation_rows[-1]["total_loss"] if validation_rows else None,
        "minimum":min((row["total_loss"] for row in validation_rows),default=None)},
        "latent_prediction_metrics":validation_rows[-1].get("latent_prediction_metrics") if validation_rows else None,
        "action_sensitivity":validation_rows[-1].get("action_sensitivity") if validation_rows else None,
        "throughput_samples_per_second":(len(train_rows)*config.data.batch_size/max(elapsed,1e-12)) if train_rows else None,
        "peak_gpu_memory_bytes":torch.cuda.max_memory_allocated(trainer.device) if trainer.device.type=="cuda" else 0,
        "checkpoint_path":str(output/"checkpoints/best.pt"),"last_checkpoint_path":str(output/"checkpoints/last.pt")}
    (output/"run_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
    completed.write_text("ok\n"); print(output)


if __name__ == "__main__": main()
