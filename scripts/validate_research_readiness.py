#!/usr/bin/env python3
"""Research readiness validation with explicit fast and exhaustive modes."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from action_jepa.data import ShardedTrajectoryDataset,WindowConfig,summarize_dataset,write_summary

HORIZONS=(1,5,10,20);CONTEXT=4
def distribution(values):
 if not len(values):return {key:0.0 for key in ("min","mean","std","p50","p95","max")}
 values=np.asarray(values);return {"min":float(values.min()),"mean":float(values.mean()),"std":float(values.std()),"p50":float(np.percentile(values,50)),"p95":float(np.percentile(values,95)),"max":float(values.max())}

def fast_summary(dataset,manifest_info,sample_count):
 indices=np.linspace(0,len(dataset)-1,min(sample_count,len(dataset)),dtype=int).tolist();actions=[];executed=[];lengths=[];layouts=[]
 for index in indices:
  record=dataset[index];record.validate();actions.extend(np.linalg.norm(record.commanded_actions,axis=-1));executed.extend(np.linalg.norm(record.executed_displacements,axis=-1));lengths.append(len(record.commanded_actions));layouts.append(record.layout)
 layout=np.asarray(layouts);transitions=int(manifest_info["num_transitions"]);crossings=int(manifest_info["room_crossings"])
 windows=[];episode_length=int(manifest_info["episode_length"]);trajectories=int(manifest_info["num_trajectories"])
 for horizon in HORIZONS:
  per_episode=max(0,episode_length-(CONTEXT+horizon-1)+1);windows.append({"context_length":CONTEXT,"maximum_horizon":horizon,"stride":1,"num_valid_windows":trajectories*per_episode,"discarded_trajectory_percentage":0.0 if per_episode else 100.0,"discarded_window_percentage":0.0,"padded_target_percentage":0.0,"collision_window_rate":None,"doorway_crossing_window_rate":None})
 return {"split":dataset.split,"validation_mode":"fast","sampled_trajectories":len(indices),"num_trajectories":trajectories,"num_transitions":transitions,"collision_rate":float(manifest_info["collision_rate"]),"room_transition_rate":crossings/transitions,"doorway_crossing_rate":crossings/transitions,"action_magnitude":distribution(actions),"executed_displacement_magnitude":distribution(executed),"episode_length":distribution(lengths),"layout":{"wall_position":distribution(layout[:,1]),"doorway_center":distribution(layout[:,3]),"doorway_width":distribution(layout[:,4])},"manifest_ranges":dataset.manifest["config"]["ranges"],"windows":windows,"padded_sample_percentage":0.0,"shard_open_count":dataset.shard_open_count}

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--dataset-root",type=Path,required=True);parser.add_argument("--output-dir",type=Path,required=True);parser.add_argument("--mode",choices=("fast","full"),default="fast");parser.add_argument("--sample-trajectories",type=int,default=32);args=parser.parse_args()
 args.output_dir.mkdir(parents=True,exist_ok=True);manifest=json.loads((args.dataset_root/"manifest.json").read_text());all_rows={};timing=args.output_dir/"timing.jsonl"
 (args.output_dir/"status.json").write_text(json.dumps({"status":"running","mode":args.mode,"started_unix":time.time(),"completed_splits":[]},indent=2)+"\n")
 for split,info in manifest["splits"].items():
  started=time.perf_counter();print(f"[{args.mode}] validating {split}",flush=True)
  dataset=ShardedTrajectoryDataset(args.dataset_root,split,validation_mode="metadata" if args.mode=="fast" else "full")
  if args.mode=="fast":summary=fast_summary(dataset,info,args.sample_trajectories)
  else:
   summary=summarize_dataset(dataset,[WindowConfig(CONTEXT,horizon) for horizon in HORIZONS]);summary["validation_mode"]="full";summary["sampled_trajectories"]=len(dataset);summary["shard_open_count"]=dataset.shard_open_count
  all_rows[split]=summary;write_summary(summary,args.output_dir/f"{split}.json",args.output_dir/f"{split}.md")
  with timing.open("a") as handle:handle.write(json.dumps({"split":split,"mode":args.mode,"seconds":time.perf_counter()-started,"shard_open_count":dataset.shard_open_count})+"\n")
  (args.output_dir/"status.json").write_text(json.dumps({"status":"running","mode":args.mode,"completed_splits":list(all_rows)},indent=2)+"\n")
 expected={"train_in_distribution":204800,"val_normal":10240,"val_wall_collision":10240,"val_long_horizon":10240,"val_unseen_wall_position":10240,"val_unseen_door_position":10240,"val_unseen_door_width":10240,"val_planning":10240};actual={key:value["num_transitions"] for key,value in all_rows.items()}
 # Exact scale is enforced only for the named research dataset; tiny fixtures remain valid test inputs.
 if manifest.get("name")=="two_rooms_baseline_research_v1" and actual!=expected:raise ValueError(f"research dataset scale mismatch: expected={expected}, actual={actual}")
 if manifest.get("name")=="two_rooms_baseline_research_v1" and any(item["num_valid_windows"]<=0 for row in all_rows.values() for item in row["windows"]):raise ValueError("one or more required horizons has no valid windows")
 result={"ready":True,"mode":args.mode,"transitions":actual,"splits":all_rows};(args.output_dir/"readiness.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");(args.output_dir/"status.json").write_text(json.dumps({"status":"complete","mode":args.mode,"completed_splits":list(all_rows)},indent=2)+"\n");print(args.output_dir/"readiness.json")
if __name__=="__main__":main()
