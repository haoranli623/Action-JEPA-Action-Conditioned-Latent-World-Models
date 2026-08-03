#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from action_jepa.evaluation import aggregate_results,write_aggregation
def main():
 p=argparse.ArgumentParser();p.add_argument("--run-root",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--report",type=Path,required=True);args=p.parse_args();paths=sorted(args.run_root.glob("*/**/evaluations/*.json"));
 if not paths:raise ValueError("no evaluation result files found")
 summary=aggregate_results(paths);args.output_dir.mkdir(parents=True,exist_ok=True);(args.output_dir/"aggregate.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n");write_aggregation(summary,args.output_dir/"results.csv",args.report)
if __name__=="__main__":main()
