#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from action_jepa.evaluation import aggregate_results, write_aggregation
parser=argparse.ArgumentParser(); parser.add_argument("results", nargs="+", type=Path); parser.add_argument("--output-dir",type=Path,required=True)
args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True); summary=aggregate_results(args.results)
(args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
write_aggregation(summary,args.output_dir/"results.csv",args.output_dir/"report.md")
