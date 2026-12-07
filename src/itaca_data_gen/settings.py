"""Filesystem locations, read from the environment (or set by the CLI with :func:`configure`).

* ``ITACA_DATA_DIR`` (default ``./data``): ``projects/``, ``jobs/`` (job folders = datasets), ``device.json``
* ``ITACA_ASSETS_DIR`` (default ``./assets``): ``haven*/hdris/``, ``datasets/``, ``thumbs/``, ``index.json``,
  ``links.json``
* ``ITACA_CCTEXTURES_DIR`` (default ``<assets>/cctextures``): ambientCG CC0 textures
  (``<Name>/<Name>_2K-JPG_Color.jpg`` ...)
* ``ITACA_BLENDER_INSTALL_PATH`` (optional): where BlenderProc keeps/downloads Blender 4.2
  (``blenderproc run --blender-install-path``); unset = BlenderProc's default (``~/blender``)

Relative paths are resolved against the current working directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    assets_dir: Path
    cctextures_dir: Path
    blender_install_path: Path | None

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def device_file(self) -> Path:
        return self.data_dir / "device.json"

    @property
    def thumbs_dir(self) -> Path:
        return self.assets_dir / "thumbs"

    @property
    def index_file(self) -> Path:
        return self.assets_dir / "index.json"

    @property
    def links_file(self) -> Path:
        return self.assets_dir / "links.json"

    @property
    def datasets_dir(self) -> Path:
        return self.assets_dir / "datasets"


@cache
def settings() -> Settings:
    assets = Path(os.environ.get("ITACA_ASSETS_DIR", "assets")).expanduser().resolve()
    return Settings(
        data_dir=Path(os.environ.get("ITACA_DATA_DIR", "data")).expanduser().resolve(),
        assets_dir=assets,
        cctextures_dir=Path(os.environ.get("ITACA_CCTEXTURES_DIR", assets / "cctextures")).expanduser().resolve(),
        blender_install_path=Path(blender).expanduser().resolve() if (blender := os.environ.get(
            "ITACA_BLENDER_INSTALL_PATH")) else None,
    )


def configure(data_dir: str | Path | None = None, assets_dir: str | Path | None = None,
              cctextures_dir: str | Path | None = None) -> Settings:
    """Override locations (sets the environment variables, so Blender subprocesses inherit them)."""
    for name, value in (("ITACA_DATA_DIR", data_dir), ("ITACA_ASSETS_DIR", assets_dir),
                        ("ITACA_CCTEXTURES_DIR", cctextures_dir)):
        if value is not None:
            os.environ[name] = str(value)
    settings.cache_clear()
    return settings()


def ensure_dirs() -> None:
    s = settings()
    for d in (s.data_dir, s.projects_dir, s.jobs_dir, s.assets_dir):
        d.mkdir(parents=True, exist_ok=True)
