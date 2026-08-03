#!/usr/bin/env python3
"""Fit/evaluate frozen probes for every explicit latent feature source."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from action_jepa.data import LoaderConfig,SequenceWindowDataset,ShardedTrajectoryDataset,WindowConfig,make_dataloader
from action_jepa.experiment import load_experiment_config,run_id,sha256_file
from action_jepa.probes import (FeatureBatch,FeatureSource,collision_metrics,coordinate_metrics,
    extract_window_features,fit_collision_probe,fit_coordinate_probe)
from action_jepa.training import EMASchedule,load_checkpoint
from train_experiment import build


def collect(model,config,split,source,horizon,checkpoint):
    trajectories=ShardedTrajectoryDataset(config.data.dataset_root,split,validation_mode="metadata")
    needed=config.data.context_length+horizon-1
    if trajectories.manifest["splits"][split]["episode_length"]<needed:return None
    dataset=SequenceWindowDataset(trajectories,WindowConfig(config.data.context_length,horizon,stride=config.data.stride,seed=config.runtime.seed))
    loader=make_dataloader(dataset,LoaderConfig(config.data.batch_size,0,config.runtime.seed,False,False))
    chunks=[]
    for batch in loader:
        device=next(model.parameters()).device;batch={key:value.to(device) for key,value in batch.items()}
        item=extract_window_features(model,batch,source,(horizon,),checkpoint=str(checkpoint),split=split,
                                     model_name=config.model.name,seed=config.runtime.seed)[horizon]
        if item is not None:chunks.append(item)
    if not chunks:return None
    first=chunks[0];metadata=first.metadata.__class__(**{**first.metadata.to_dict(),"sample_count":sum(len(x.features) for x in chunks)})
    return FeatureBatch(torch.cat([x.features for x in chunks]),torch.cat([x.coordinates for x in chunks]),
                        torch.cat([x.collisions for x in chunks]),metadata)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",type=Path,required=True);parser.add_argument("--checkpoint",type=Path,required=True);parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args();config=load_experiment_config(args.config);model=build(config).to(config.runtime.device);load_checkpoint(args.checkpoint,model,ema_schedule=EMASchedule(),restore_rng=False);model.to(config.runtime.device);args.output_dir.mkdir(parents=True,exist_ok=True)
    sources=tuple(FeatureSource(value) for value in config.probes.train_sources);results={"schema_version":1,"run_id":run_id(config),"checkpoint":str(args.checkpoint),"checkpoint_checksum":sha256_file(args.checkpoint),"collision_target":"transition_ending_at_represented_state","executed_displacement_input":False,"probes":[]}
    for train_source in sources:
      for horizon in config.evaluation.horizons:
        train=collect(model,config,"train_in_distribution",train_source,horizon,args.checkpoint)
        if train is None:
            results["probes"].append({"probe_train_source":train_source.value,"horizon":horizon,"status":"unavailable"});continue
        coordinate=fit_coordinate_probe(train.features,train.coordinates,epochs=config.probes.epochs,learning_rate=config.probes.learning_rate,seed=config.runtime.seed)
        collision=fit_collision_probe(train.features,train.collisions,epochs=config.probes.epochs,learning_rate=config.probes.learning_rate,seed=config.runtime.seed)
        stem=f"{train_source.value}-h{horizon}";torch.save(coordinate.model.state_dict(),args.output_dir/f"coordinate-{stem}.pt");torch.save(collision.model.state_dict(),args.output_dir/f"collision-{stem}.pt")
        eval_sources=sources if config.probes.cross_source else (train_source,)
        for eval_source in eval_sources:
          for split in config.evaluation.splits:
            value=collect(model,config,split,eval_source,horizon,args.checkpoint)
            row={"probe_train_source":train_source.value,"probe_eval_source":eval_source.value,"feature_source":eval_source.value,"split":split,"horizon":horizon,"rollout_mode":value.metadata.rollout_mode if value else None,"inference_valid":value.metadata.inference_valid if value else eval_source!=FeatureSource.TEACHER_FORCED_PREDICTED,"status":"available" if value else "unavailable"}
            if value:
                row.update({"feature_metadata":value.metadata.to_dict(),"coordinate":coordinate_metrics(coordinate.model,value.features,value.coordinates),"collision":collision_metrics(collision.model,value.features,value.collisions),"latent_norm":float(value.features.norm(dim=-1).mean()),"latent_variance":float(value.features.var(dim=0,unbiased=False).mean()),"effective_sample_count":len(value.features)})
            results["probes"].append(row)
    (args.output_dir/"metrics.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n");print(args.output_dir/"metrics.json")


if __name__=="__main__":main()
