from __future__ import annotations
import copy, json, tempfile, unittest
from pathlib import Path
import torch
from action_jepa.experiment import (apply_overrides, experiment_id, load_experiment_config, resolve_config_layers,
                                    validate_dataset_compatibility, validate_checkpoint_compatibility)
from action_jepa.evaluation import (ResultRow, action_sensitivity, aggregate_results,
                                    horizon_metrics, validate_result, write_aggregation)
from action_jepa.probes import collision_metrics, coordinate_metrics, fit_collision_probe, fit_coordinate_probe
from action_jepa.models import JEPA, MLPDynamics, SmallConvEncoder
from action_jepa.training import EMASchedule, LossConfig, Trainer

ROOT = Path(__file__).resolve().parents[1]


class TypedConfigTest(unittest.TestCase):
    def test_parse_identity_roundtrip_and_overrides(self):
        config = load_experiment_config(ROOT / "configs/experiments/cpu_smoke_mlp.json")
        self.assertEqual(config.model.latent_dim, 16); self.assertEqual(experiment_id(config), experiment_id(config))
        raw = config.to_dict(); changed = apply_overrides(raw, ["runtime.seed=999", "training.max_steps=3"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"; path.write_text(json.dumps(changed))
            parsed = load_experiment_config(path); self.assertEqual(parsed.runtime.seed, 999)
            self.assertEqual(parsed.training.max_steps, 3)
        layered = resolve_config_layers(raw, {"model": {"latent_dim": 24}},
                                        {"model": {"latent_dim": 32}}, ["model.latent_dim=48"])
        self.assertEqual(layered.model.latent_dim, 48)

    def test_unknown_type_and_cross_field_rejection(self):
        raw = json.loads((ROOT / "configs/experiments/cpu_smoke_mlp.json").read_text())
        cases = []
        unknown = copy.deepcopy(raw); unknown["encoder"]["typo"] = 1; cases.append(unknown)
        wrong = copy.deepcopy(raw); wrong["model"]["latent_dim"] = "16"; cases.append(wrong)
        target = copy.deepcopy(raw); target["optimizer"]["parameter_groups"].append("target_encoder"); cases.append(target)
        agnostic = copy.deepcopy(raw); agnostic["dynamics"]["kind"] = "mlp_action_agnostic"; cases.append(agnostic)
        for value in cases:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"; path.write_text(json.dumps(value))
                with self.assertRaises((ValueError, TypeError)): load_experiment_config(path)

    def test_compatibility_errors(self):
        config = load_experiment_config(ROOT / "configs/experiments/cpu_smoke_mlp.json")
        manifest = {"schema_version": 1, "config": {"environment": {"resolution": [32,32]}},
                    "splits": {"train_in_distribution": {"episode_length": 6}}}
        validate_dataset_compatibility(config, manifest)
        bad = copy.deepcopy(manifest); bad["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "schema"): validate_dataset_compatibility(config, bad)
        with self.assertRaisesRegex(ValueError, "checkpoint schema"):
            validate_checkpoint_compatibility(config, {"schema_version": 99})


def batch(seed=3):
    g=torch.Generator().manual_seed(seed)
    return {"context_observations":torch.rand(2,2,2,32,32,generator=g),"target_observations":torch.rand(2,2,2,32,32,generator=g),
            "prediction_actions":torch.rand(2,2,2,generator=g),"target_valid_mask":torch.ones(2,2,dtype=torch.bool)}


class HardenedTrainerTest(unittest.TestCase):
    def test_accumulation_updates_optimizer_ema_scheduler_once(self):
        model=JEPA(SmallConvEncoder(latent_dim=4,base_channels=2,seed=1),MLPDynamics(4,hidden_dim=8,seed=2))
        optimizer=torch.optim.SGD(model.trainable_parameters(),lr=.01); scheduler=torch.optim.lr_scheduler.StepLR(optimizer,1,.5)
        ema=EMASchedule(.9,.9,10); trainer=Trainer(model,optimizer,ema,LossConfig(variance_weight=0,covariance_weight=0),scheduler,
                                                   gradient_accumulation_steps=2)
        target=copy.deepcopy(model.target_encoder.state_dict()); first=trainer.step(batch()); self.assertFalse(first["optimizer_updated"])
        self.assertEqual(ema.step,0); self.assertEqual(scheduler.last_epoch,0)
        for k,v in target.items(): torch.testing.assert_close(v,model.target_encoder.state_dict()[k])
        second=trainer.step(batch()); self.assertTrue(second["optimizer_updated"]); self.assertEqual(ema.step,1)
        self.assertEqual(scheduler.last_epoch,1); self.assertEqual(trainer.state.optimizer_steps,1)

    def test_invalid_step_skip(self):
        model=JEPA(SmallConvEncoder(latent_dim=4,base_channels=2,seed=1),MLPDynamics(4,hidden_dim=8,seed=2))
        trainer=Trainer(model,torch.optim.SGD(model.trainable_parameters(),lr=.01),EMASchedule(),
                        invalid_step_policy="skip"); value=batch(); value["target_observations"].fill_(float("nan"))
        result=trainer.step(value); self.assertTrue(result["skipped"]); self.assertEqual(trainer.state.optimizer_steps,0)


class ProbeEvaluationAggregationTest(unittest.TestCase):
    def test_action_sensitivity_random_controls_respect_batch_action_limit(self):
        model = JEPA(SmallConvEncoder(latent_dim=4, base_channels=2, seed=1),
                     MLPDynamics(4, hidden_dim=8, seed=2))
        value = batch()
        value["prediction_actions"] = (value["prediction_actions"] - 0.5) * 0.16
        seen = []
        handle = model.dynamics.action_encoder[0].register_forward_pre_hook(
            lambda module, inputs: seen.append(inputs[0].detach().clone())
        )
        try:
            metrics = action_sensitivity(
                model, value["context_observations"], value["target_observations"],
                value["prediction_actions"], value["target_valid_mask"], seed=7
            )
        finally:
            handle.remove()
        expected_limit = float(value["prediction_actions"].norm(dim=-1).max())
        self.assertAlmostEqual(metrics["action_limit"], expected_limit)
        self.assertLessEqual(max(float(item.norm(dim=-1).max()) for item in seen),
                             expected_limit + 1e-6)

    def test_coordinate_probe_and_encoder_frozen(self):
        torch.manual_seed(1); features=torch.randn(64,3); weights=torch.tensor([[2.,0.,1.],[-1.,3.,0.]])
        targets=features@weights.T; fit=fit_coordinate_probe(features,targets,epochs=250,learning_rate=.05,seed=4)
        self.assertLess(coordinate_metrics(fit.model,features,targets)["mean_coordinate_mse"],1e-4)

    def test_collision_metrics_and_imbalance(self):
        features=torch.tensor([[-2.],[-1.],[1.],[2.]]); labels=torch.tensor([0,0,1,1])
        fit=fit_collision_probe(features,labels,epochs=150,learning_rate=.1,seed=2)
        metrics=collision_metrics(fit.model,features,labels); self.assertEqual(metrics["confusion_matrix"],[[2,0],[0,2]])
        self.assertEqual(metrics["f1"],1.0)

    def test_horizons_schema_aggregation_missing_and_std(self):
        pred=torch.zeros(2,2,3); target=torch.ones_like(pred); mask=torch.ones(2,2,dtype=torch.bool)
        metrics=horizon_metrics(pred,target,mask,(1,5)); self.assertAlmostEqual(metrics[1]["latent_mse"],1.0); self.assertIsNone(metrics[5])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); paths=[]
            for seed,value in ((1,1.0),(2,3.0)):
                row=ResultRow("exp",f"run{seed}","mlp",seed,"val_normal",2,1,rollout={"latent_mse":value})
                path=root/f"{seed}.json"; path.write_text(json.dumps(row.to_dict())); paths.append(path)
            unavailable=ResultRow("exp","run1","mlp",1,"val_normal",2,5,status="unavailable")
            path=root/"missing.json"; path.write_text(json.dumps(unavailable.to_dict())); paths.append(path)
            summary=aggregate_results(paths); self.assertEqual(summary["summaries"][0]["latent_mse_mean"],2.0)
            self.assertIsNotNone(summary["summaries"][0]["latent_mse_std"]); self.assertTrue(summary["missing"])
            write_aggregation(summary,root/"out.csv",root/"report.md"); self.assertIn("not research claims",(root/"report.md").read_text())
            bad=json.loads(paths[0].read_text()); bad["schema_version"]=2
            with self.assertRaisesRegex(ValueError,"schema"): validate_result(bad)


if __name__=="__main__": unittest.main()
