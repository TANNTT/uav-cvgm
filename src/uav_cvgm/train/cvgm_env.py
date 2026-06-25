"""DDP-safe propagation of CVGM hyperparameters to Ultralytics subprocesses.

Ultralytics rejects unknown train args and spawns fresh processes for multi-GPU
training, so custom components (MC-Dropout, TFL, STAL, local norm) read their
configuration from environment variables inherited by every rank.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

from ..cvgm.hparams import HParams

_ENV = "UAV_CVGM_HP"
_MC_ENV = "UAV_MC_DROPOUT_P"
_MUSGD_ENV = "UAV_USE_MUSGD"


def set_cvgm_hparams(hp: HParams, *, delta_scale: float = 0.0) -> None:
    doc = dict(hp.as_dict())
    doc["delta_scale"] = float(delta_scale)
    os.environ[_ENV] = json.dumps(doc)
    os.environ[_MC_ENV] = str(float(hp.get("mc_dropout_p", 0.0) or 0.0))


def set_use_musgd(enabled: bool = True) -> None:
    os.environ[_MUSGD_ENV] = "1" if enabled else "0"


def get_cvgm_hparams() -> Dict[str, Any]:
    raw = os.environ.get(_ENV, "")
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def mc_dropout_p() -> float:
    try:
        return float(os.environ.get(_MC_ENV, "0.0"))
    except ValueError:
        return 0.0


def use_musgd() -> bool:
    return os.environ.get(_MUSGD_ENV, "1") == "1"
