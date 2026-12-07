"""Render device probing: which Cycles devices does Blender see (OptiX, CUDA, HIP, Metal, oneAPI, CPU)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from itaca_data_gen.settings import settings

BLENDER_DIR = Path(__file__).resolve().parent / "blender"


def blender_env() -> dict[str, str]:
    """Environment for Blender subprocesses: drop PYTHONPATH (e.g. ROS) that breaks Blender's Python."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def blenderproc_run(script: str, *args: str) -> list[str]:
    """Command line running ``blender/<script>`` with ``blenderproc run`` (honours ITACA_BLENDER_INSTALL_PATH)."""
    cmd = ["blenderproc", "run"]
    if settings().blender_install_path:
        cmd += ["--blender-install-path", str(settings().blender_install_path)]
    return [*cmd, str(BLENDER_DIR / script), *args]


def probe_device(force: bool = False) -> dict:
    """Run ``blender/probe_devices.py`` once and cache the result in ``<data>/device.json``."""
    cache = settings().device_file
    if cache.exists() and not force:
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(blenderproc_run("probe_devices.py", str(cache)), env=blender_env(),
                             capture_output=True, text=True, timeout=1800)
        info = json.loads(cache.read_text()) if cache.exists() else {"best": "CPU", "devices": [],
                                                                    "error": res.stdout[-1500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:  # blender missing, timeout, ...
        info = {"best": "CPU", "devices": [], "error": str(exc)}
    info["cpu_count"] = os.cpu_count()
    cache.write_text(json.dumps(info, indent=2))
    return info


def cached_device() -> dict:
    """The last probe result without probing (CPU if never probed)."""
    f = settings().device_file
    return json.loads(f.read_text()) if f.exists() else {"best": "CPU", "devices": [], "cpu_count": os.cpu_count()}


def resolve_device(requested: str, info: dict) -> str:
    """``cpu`` -> CPU; ``auto`` and ``gpu`` -> the best device found (CPU if there is no GPU)."""
    return "CPU" if requested == "cpu" else info.get("best", "CPU")
