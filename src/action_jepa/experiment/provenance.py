from __future__ import annotations
import hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import torch
from .configuration import ExperimentConfig
from .identity import experiment_id, run_id


def sha256_file(path: str | Path | None) -> str | None:
    if path is None: return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_run_metadata(directory: str | Path, config: ExperimentConfig, source: str,
                       argv: list[str], manifest_path: str | Path,
                       normalization_path: str | Path | None = None) -> dict:
    root = Path(directory); root.mkdir(parents=True, exist_ok=True)
    def git(*args: str) -> str | None:
        try: return subprocess.run(["git", *args], check=True, text=True, capture_output=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError): return None
    metadata = {"experiment_id": experiment_id(config), "run_id": run_id(config),
        "config_source": source, "command": argv, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.runtime.seed, "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")), "python_version": sys.version.split()[0],
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "platform": platform.system(), "dataset_manifest_checksum": sha256_file(manifest_path),
        "normalization_checksum": sha256_file(normalization_path)}
    (root / "environment.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    (root / "resolved_config.json").write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n")
    return metadata
