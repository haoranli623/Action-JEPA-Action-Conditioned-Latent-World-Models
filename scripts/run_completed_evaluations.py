#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument("--manifests",nargs="+",type=Path,required=True);p.add_argument("--resume",action="store_true");args=p.parse_args();index=0
 for manifest_path in args.manifests:
  if not manifest_path.exists():continue
  data=json.loads(manifest_path.read_text())
  for job in data["jobs"]:
   if job.get("status") not in ("completed","skipped_completed"):continue
   config=ROOT/job["config"];run=ROOT/job.get("output","") if job.get("output") else None
   if run is None or not run.exists():
    sys.path.insert(0,str(ROOT/"src"));from action_jepa.experiment import load_experiment_config,run_id
    resolved=load_experiment_config(config);run=ROOT/resolved.checkpointing.output_root/resolved.experiment.name/run_id(resolved)
   checkpoint=run/"checkpoints/best.pt";evaluation=run/"evaluations";probes=run/"probes";env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]=str(index%2);index+=1
   commands=[[sys.executable,str(ROOT/"scripts/evaluate_experiment.py"),"--config",str(config),"--checkpoint",str(checkpoint),"--output-dir",str(evaluation)],
             [sys.executable,str(ROOT/"scripts/run_probes.py"),"--config",str(config),"--checkpoint",str(checkpoint),"--output-dir",str(probes)]]
   for command in commands:
    marker=Path(command[-1])/"metrics.json" if command[1].endswith("run_probes.py") else Path(command[-1])/"val_normal-h20.json"
    if args.resume and marker.exists():continue
    subprocess.run(command,cwd=ROOT,env=env,check=True)
if __name__=="__main__":main()
