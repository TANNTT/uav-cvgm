"""Configuration loading helpers.

All YAML configs live under ``configs/`` at the project root. ``ProjectConfig``
bundles the four config files used across the codebase.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


def project_root() -> Path:
    """Return the repository root (two levels above this file's package)."""
    # src/uav_cvgm/utils/config.py -> root is parents[3]
    return Path(__file__).resolve().parents[3]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = project_root() / path
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class ProjectConfig:
    paths: Dict[str, Any]
    protocol: Dict[str, Any]
    search_space: Dict[str, Any]
    class_mapping: Dict[str, Any]

    @property
    def processed_root(self) -> Path:
        return project_root() / self.paths["processed_root"]

    @property
    def unified_names(self) -> Dict[int, str]:
        return self.class_mapping["unified"]["names"]

    @property
    def num_classes(self) -> int:
        return len(self.unified_names)


def load_all_configs(config_dir: str | Path = "configs") -> ProjectConfig:
    base = Path(config_dir)
    if not base.is_absolute():
        base = project_root() / base
    return ProjectConfig(
        paths=load_yaml(base / "paths.yaml"),
        protocol=load_yaml(base / "protocol.yaml"),
        search_space=load_yaml(base / "search_space.yaml"),
        class_mapping=load_yaml(base / "class_mapping.yaml"),
    )
