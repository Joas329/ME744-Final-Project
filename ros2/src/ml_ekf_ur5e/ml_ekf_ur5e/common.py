"""Shared bits of the ROS nodes: where the config lives, and sim-time <-> stamp."""

import os
import json

from pathlib import Path
from ament_index_python.packages import get_package_share_directory


def default_config() -> str:
    try:
        return str(Path(get_package_share_directory("ml_ekf_ur5e")) / "config" / "ur5e.json")
    except Exception:
        return str(Path(__file__).resolve().parent.parent / "config" / "ur5e.json")


def load_config(path: str) -> dict:
    cfg = json.loads(Path(path or default_config()).read_text())
    mj = os.path.expandvars(cfg["model"]["mjcf"])
    if "$" in mj or not Path(mj).exists():
        raise RuntimeError(f"MuJoCo model not found: {cfg['model']['mjcf']} -> {mj}. "
                           "Set MENAGERIE to your clone of github.com/google-deepmind/mujoco_menagerie")
    return cfg

def to_stamp(stamp, t: float) -> None:
    stamp.sec = int(t)
    stamp.nanosec = int(round((t - int(t)) * 1e9))
    if stamp.nanosec >= 1_000_000_000:
        stamp.sec += 1
        stamp.nanosec -= 1_000_000_000


def from_stamp(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9
