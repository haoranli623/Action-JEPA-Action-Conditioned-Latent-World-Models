#!/usr/bin/env python3
"""Expand, dry-run, execute, skip, and resume local baseline matrices."""
from __future__ import annotations
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from action_jepa.experiment.configuration import ExperimentConfig, _construct
from action_jepa.experiment import run_id

parser=argparse.ArgumentParser();parser.add_argument("--matrix",type=Path,required=True);parser.add_argument("--dry-run",action="store_true")
parser.add_argument("--model",action="append");parser.add_argument("--resume-incomplete",action="store_true");parser.add_argument("--manifest",type=Path)
args=parser.parse_args();matrix=json.loads(args.matrix.read_text());base_path=ROOT/matrix["base_config"];base=json.loads(base_path.read_text())
selected=set(args.model or matrix["models"]);runs=[]
for model_name in matrix["models"]:
    if model_name not in selected:continue
    for seed in matrix["seeds"]:
        raw=json.loads(json.dumps(base));raw["experiment"]["name"]=model_name;raw["experiment"]["seeds"]=[seed];raw["runtime"]["seed"]=seed
        recurrent="multi_step" in model_name;raw["data"]["prediction_horizon"]=3 if recurrent else 1;raw["data"]["allowed_horizons"]=[1,2,3] if recurrent else [1]
        if model_name.startswith("gru"):
            raw["model"]["name"]="gru_action_conditioned";raw["dynamics"].update({"kind":"gru","hidden_dim":20,"action_embedding_dim":8})
        elif "agnostic" in model_name:
            raw["model"]["name"]="mlp_action_agnostic";raw["dynamics"].update({"kind":"mlp_action_agnostic","action_embedding_dim":0})
        else:
            raw["model"]["name"]="mlp_action_conditioned";raw["dynamics"].update({"kind":"mlp_action_conditioned","action_embedding_dim":8})
        config=_construct(ExperimentConfig,raw,"config")
        output=Path(config.checkpointing.output_root)/config.experiment.name/run_id(config);completed=output/"COMPLETED";last=output/"checkpoints"/"last.pt"
        run={"model":model_name,"seed":seed,"run_id":run_id(config),"output":str(output),"status":"planned"}
        if not args.dry_run:
            if completed.exists():run["status"]="skipped_completed"
            else:
                generated=(args.manifest.parent if args.manifest else Path(tempfile.gettempdir()))/f"action-jepa-{run_id(config)}.json";generated.parent.mkdir(parents=True,exist_ok=True);generated.write_text(json.dumps(raw,indent=2,sort_keys=True)+"\n")
                command=[sys.executable,str(ROOT/"scripts/train_experiment.py"),"--config",str(generated)]
                if args.resume_incomplete and last.exists():command += ["--resume",str(last)]
                process=subprocess.run(command,cwd=ROOT);run["exit_code"]=process.returncode;run["status"]="completed" if process.returncode==0 else "failed"
        runs.append(run)
manifest={"schema_version":1,"base_config":matrix["base_config"],"runs":runs};encoded=json.dumps(manifest,indent=2,sort_keys=True)+"\n"
if args.manifest:args.manifest.parent.mkdir(parents=True,exist_ok=True);args.manifest.write_text(encoded)
print(encoded,end="")
