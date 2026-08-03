#!/usr/bin/env python3
"""Materialize frozen typed configs and stage manifests for host execution."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from action_jepa.experiment.configuration import ExperimentConfig,_construct
from action_jepa.experiment import run_id

ARCH={
 "agnostic_mlp_1step":{"kind":"mlp_action_agnostic","hidden_dim":256,"action_embedding_dim":0,"horizon":1,"family":"mlp"},
 "action_mlp_1step":{"kind":"mlp_action_conditioned","hidden_dim":256,"action_embedding_dim":32,"horizon":1,"family":"mlp"},
 "action_mlp_multi":{"kind":"mlp_action_conditioned","hidden_dim":256,"action_embedding_dim":32,"horizon":20,"family":"mlp"},
 "tier_a_gru":{"kind":"gru","hidden_dim":128,"action_embedding_dim":32,"horizon":20,"family":"gru"},
 "tier_a_transformer":{"kind":"transformer","hidden_dim":128,"action_embedding_dim":16,"model_width":64,"num_layers":1,"num_heads":4,"horizon":20,"family":"transformer"},
 "capacity_mlp":{"kind":"mlp_action_conditioned","hidden_dim":1536,"action_embedding_dim":32,"horizon":20,"family":"mlp"},
 "capacity_gru":{"kind":"gru","hidden_dim":256,"action_embedding_dim":32,"horizon":20,"family":"gru"},
 "capacity_transformer":{"kind":"transformer","hidden_dim":128,"action_embedding_dim":32,"model_width":128,"num_layers":2,"num_heads":4,"horizon":20,"family":"transformer"},
 "research_transformer":{"kind":"transformer","hidden_dim":512,"action_embedding_dim":64,"model_width":512,"num_layers":8,"num_heads":8,"latent":256,"batch":8,"accum":16,"horizon":20,"family":"research_transformer"}}

DEV_GROUPS=("mlp","gru","transformer","research_transformer")
LR_GRID=(1e-4,3e-4,1e-3)

def make(name,seed,steps,lr,ablation=None):
 raw=json.loads((ROOT/"configs/experiments/transformer_tiny_smoke.json").read_text());spec=ARCH[name]
 raw["experiment"]={"name":name+(f"_{ablation}" if ablation else ""),"seeds":[seed],"tags":["baseline_research"]}
 raw["data"].update({"dataset_root":"data/research/baseline_research_v1","context_length":4,"prediction_horizon":spec["horizon"],"allowed_horizons":[1] if spec["horizon"]==1 else [1,5,10,20],"batch_size":spec.get("batch",32),"num_workers":4,"normalization_path":"data/research/baseline_research_v1/normalization.json"})
 latent=spec.get("latent",128);raw["model"]={"name":name,"action_dim":2,"latent_dim":latent};raw["encoder"].update({"image_resolution":[64,64],"base_channels":16})
 raw["dynamics"].update({"kind":spec["kind"],"hidden_dim":spec["hidden_dim"],"action_embedding_dim":spec["action_embedding_dim"],"model_width":spec.get("model_width",256),"num_layers":spec.get("num_layers",4),"num_heads":spec.get("num_heads",4),"feedforward_multiplier":4,"dropout":0.1 if spec["kind"]=="transformer" else 0.0,"max_horizon":32})
 raw["loss"].update({"temporal_discount":0.95,"variance_weight":1.0,"covariance_weight":0.04});raw["ema"]={"base_momentum":0.99,"final_momentum":0.999,"total_steps":steps}
 raw["optimizer"].update({"learning_rate":lr,"weight_decay":1e-4});raw["scheduler"]={"kind":"cosine","granularity":"optimizer_step","total_steps":steps}
 raw["training"].update({"max_steps":steps,"gradient_accumulation_steps":spec.get("accum",4),"gradient_clip":1.0});raw["validation"].update({"split":"val_normal","every_steps":500})
 raw["probes"].update({"epochs":50,"cross_source":True,"train_sources":["online_observed","target_observed","recurrent_predicted"]})
 raw["checkpointing"].update({"output_root":"outputs/baselines","overwrite":False});raw["runtime"].update({"device":"cuda","deterministic_algorithms":False,"seed":seed})
 if ablation=="no_vicreg":raw["loss"].update({"variance_weight":0.0,"covariance_weight":0.0})
 if ablation=="hard_copy_target":raw["ema"].update({"base_momentum":0.0,"final_momentum":0.0})
 if ablation=="one_step":raw["data"].update({"prediction_horizon":1,"allowed_horizons":[1]})
 return raw,spec["family"]

def main():
 p=argparse.ArgumentParser();p.add_argument("--stage",choices=["sanity","dev","core","reduced_core","ablations"],required=True);p.add_argument("--selected-learning-rates",type=Path);args=p.parse_args()
 selected={}
 if args.selected_learning_rates:
  payload=json.loads(args.selected_learning_rates.read_text())
  if args.stage in {"core","reduced_core","ablations"}:
   if payload.get("selection_complete") is not True or payload.get("ood_metrics_used") is not False:
    raise ValueError("core/ablation configs require a complete ID-only selection artifact")
  selected=payload.get("selected",payload)
  missing=set(DEV_GROUPS)-set(selected)
  if missing:raise ValueError(f"selected learning rates missing required groups: {sorted(missing)}")
 if args.stage in {"core","reduced_core"} and not selected:
  raise ValueError("core configs require a complete --selected-learning-rates artifact")
 requests=[]
 if args.stage=="sanity":requests=[(name,101,10,3e-4,None) for name in ARCH if name!="action_mlp_1step"]
 elif args.stage=="dev":requests=[(name,101,1000,lr,None) for name in ("action_mlp_multi","tier_a_gru","tier_a_transformer","research_transformer") for lr in LR_GRID]
 elif args.stage=="core":requests=[(name,seed,20000,None,None) for name in ARCH for seed in (101,202,303)]
 elif args.stage=="reduced_core":requests=[(name,seed,20000,None,None)
  for name in ("agnostic_mlp_1step","action_mlp_1step","capacity_mlp","capacity_gru","capacity_transformer")
  for seed in (101,202,303)]+[("research_transformer",101,20000,None,None)]
 else:requests=[("research_transformer",101,20000,None,item) for item in ("no_vicreg","hard_copy_target","one_step")]
 stage_name="dev_trials" if args.stage=="dev" else args.stage
 directory=ROOT/"configs/generated/baselines"/stage_name;directory.mkdir(parents=True,exist_ok=True);jobs=[]
 for index,(name,seed,steps,lr,ablation) in enumerate(requests):
  family=ARCH[name]["family"];learning_rate=lr or float(selected.get(family,3e-4));raw,_=make(name,seed,steps,learning_rate,ablation)
  if args.stage in {"core","reduced_core"}:raw["experiment"]["tags"] += ["lr_frozen",f"lr_group={family}",f"lr={learning_rate:g}"]
  if args.stage=="reduced_core":
   raw["experiment"]["tags"].append("reduced_core")
   expanded=name in {"capacity_gru","capacity_transformer","research_transformer"}
   raw["evaluation"]["splits"]=["val_normal","val_wall_collision","val_long_horizon","val_unseen_wall_position"]
   if expanded:raw["evaluation"]["splits"] += ["val_unseen_door_position","val_unseen_door_width","val_planning"]
   raw["probes"].update({"cross_source":False,"train_sources":["online_observed"]})
   raw["experiment"]["tags"].append("expanded_evaluation" if expanded else "essential_evaluation")
  suffix=f"-lr{learning_rate:g}" if args.stage=="dev" else "";path=directory/f"{raw['experiment']['name']}-s{seed}{suffix}.json";path.write_text(json.dumps(raw,indent=2,sort_keys=True)+"\n")
  config=_construct(ExperimentConfig,raw,"config");jobs.append({"index":index,"name":raw["experiment"]["name"],"family":family,"seed":seed,"config":str(path.relative_to(ROOT)),"run_id":run_id(config),"status":"planned"})
 out=ROOT/f"reports/baseline_execution/{stage_name}_manifest.json";out.parent.mkdir(parents=True,exist_ok=True)
 previous={}
 if out.exists():
  previous={item["run_id"]:item for item in json.loads(out.read_text()).get("jobs",[])}
 jobs=[{**job,**{key:value for key,value in previous.get(job["run_id"],{}).items() if key not in {"index","name","family","seed","config","run_id"}}} for job in jobs]
 manifest={"schema_version":1,"stage":stage_name,"jobs":jobs};out.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n");print(out)
 if args.stage in {"core","reduced_core"}:
  source=args.selected_learning_rates
  selection_bytes=json.dumps(selected,sort_keys=True,separators=(",",":")).encode()
  freeze={"schema_version":1,"selection_artifact":str(source),"selected_mapping_sha256":hashlib.sha256(selection_bytes).hexdigest(),
          "selected":selected,"configs":[job["config"] for job in jobs]}
  (directory/"learning_rate_freeze.json").write_text(json.dumps(freeze,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
