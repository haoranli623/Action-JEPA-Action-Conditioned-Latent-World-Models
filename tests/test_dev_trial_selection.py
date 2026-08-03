from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.experiment import load_experiment_config, run_id
from select_dev_learning_rates import REQUIRED_GROUPS, select_learning_rates


class DevelopmentSelectionTest(unittest.TestCase):
    def fixture(self, losses_by_group, statuses=None):
        temporary=tempfile.TemporaryDirectory();root=Path(temporary.name);jobs=[]
        template=json.loads((ROOT/"configs/experiments/transformer_tiny_smoke.json").read_text())
        for group in REQUIRED_GROUPS:
            for index,(lr,loss) in enumerate(losses_by_group.get(group, [])):
                raw=copy.deepcopy(template);raw["experiment"]["name"]=f"{group}_{index}";raw["experiment"]["seeds"]=[101]
                raw["runtime"]["seed"]=101;raw["optimizer"]["learning_rate"]=lr;raw["checkpointing"]["output_root"]=str(root/"outputs")
                raw.setdefault("validation",{})["split"]="val_normal"
                config_path=root/f"{group}-{index}.json";config_path.write_text(json.dumps(raw));config=load_experiment_config(config_path)
                identifier=run_id(config);status=(statuses or {}).get((group,index),"completed")
                job={"config":config_path.name,"family":group,"run_id":identifier,"status":status,"exit_code":0,"seed":101}
                if status in {"completed","skipped_completed"}:
                    output=Path(config.checkpointing.output_root)/config.experiment.name/identifier
                    (output/"metrics").mkdir(parents=True);(output/"COMPLETED").write_text("ok\n")
                    (output/"metrics/train.jsonl").write_text(json.dumps({"split":"validation","validation_split":"val_normal",
                        "aggregation":"dataset_mean","total_loss":loss,"step":100})+"\n")
                    (output/"run_summary.json").write_text(json.dumps({"validation_split":"val_normal","selection_eligible":True,
                        "nan_or_inf_detected":False,"checkpoint_path":str(output/"checkpoints/best.pt")})+"\n")
                jobs.append(job)
        return temporary,root,{"schema_version":1,"stage":"dev_trials","jobs":jobs}

    def test_selects_one_per_group_with_deterministic_runner_up(self):
        values={group:[(1e-4,1.2),(3e-4,1.0),(1e-3,1.3)] for group in REQUIRED_GROUPS}
        temporary,root,manifest=self.fixture(values)
        try:
            result=select_learning_rates(manifest,root);self.assertTrue(result["selection_complete"])
            self.assertEqual(set(result["selected"]),set(REQUIRED_GROUPS));self.assertFalse(result["ood_metrics_used"])
            for group in REQUIRED_GROUPS:
                self.assertEqual(result["selected"][group],3e-4);self.assertEqual(result["selections"][group]["runner_up"]["learning_rate"],1e-4)
        finally:temporary.cleanup()

    def test_failed_jobs_are_excluded_and_all_failed_group_is_unselected(self):
        values={group:[(1e-4,1.0)] for group in REQUIRED_GROUPS};statuses={("gru",0):"failed"}
        temporary,root,manifest=self.fixture(values,statuses)
        try:
            result=select_learning_rates(manifest,root);self.assertFalse(result["selection_complete"])
            self.assertNotIn("gru",result["selected"]);self.assertTrue(any("all trials failed" in item for item in result["warnings"]))
        finally:temporary.cleanup()

    def test_tie_and_grid_edge_warnings(self):
        values={group:[(1e-4,1.0),(3e-4,1.005),(1e-3,2.0)] for group in REQUIRED_GROUPS}
        temporary,root,manifest=self.fixture(values)
        try:
            result=select_learning_rates(manifest,root)
            for group in REQUIRED_GROUPS:
                selection=result["selections"][group];self.assertTrue(selection["effectively_tied"])
                self.assertTrue(any("lowest tested grid edge" in item for item in selection["warnings"]))
        finally:temporary.cleanup()


if __name__ == "__main__":
    unittest.main()
