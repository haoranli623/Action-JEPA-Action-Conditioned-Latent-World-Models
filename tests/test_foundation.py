from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import action_jepa
from action_jepa.config import load_json_config


class FoundationSmokeTest(unittest.TestCase):
    def test_package_imports(self) -> None:
        self.assertEqual(action_jepa.__version__, "0.3.0")

    def test_smoke_config_loads(self) -> None:
        config = load_json_config(ROOT / "configs" / "smoke.json")
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["seed"], 0)
        self.assertTrue(config["train"]["horizons"])

    def test_non_object_config_is_rejected(self) -> None:
        path = ROOT / "tests" / "_invalid_config.json"
        try:
            path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_json_config(path)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
