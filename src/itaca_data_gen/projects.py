"""On-disk project storage: one JSON file + folders per project.

Layout (under ``ITACA_DATA_DIR``, see :mod:`itaca_data_gen.settings`)::

    projects/<pid>/project.json       itaca_data_gen.schema.Project
    projects/<pid>/objects/<oid>/     uploaded source, source_parts.glb, model.glb, thumbnails
    projects/<pid>/textures/          uploaded image textures
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

from itaca_data_gen.schema import Project
from itaca_data_gen.settings import ensure_dirs, settings


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def project_dir(pid: str) -> Path:
    if not pid or "/" in pid or ".." in pid:
        raise ValueError("invalid project id")
    return settings().projects_dir / pid


def list_projects() -> list[dict]:
    ensure_dirs()
    out = []
    for d in sorted(settings().projects_dir.iterdir()):
        f = d / "project.json"
        if not f.exists():
            continue
        try:
            p = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        out.append({"id": p["id"], "name": p["name"], "description": p.get("description", ""),
                    "updated": p.get("updated", 0), "created": p.get("created", 0),
                    "num_objects": len(p.get("objects", [])),
                    "thumb": next((f"objects/{o['id']}/thumb.png" for o in p.get("objects", [])), None)})
    return sorted(out, key=lambda x: -x["updated"])


def load_project(pid: str) -> Project:
    f = project_dir(pid) / "project.json"
    if not f.exists():
        raise FileNotFoundError(pid)
    return Project.model_validate_json(f.read_text())


def save_project(p: Project) -> Project:
    d = project_dir(p.id)
    d.mkdir(parents=True, exist_ok=True)
    p.updated = time.time()
    tmp = d / "project.json.tmp"
    tmp.write_text(p.model_dump_json(indent=2))
    tmp.replace(d / "project.json")
    return p


def create_project(name: str, description: str = "", base: Project | None = None) -> Project:
    pid = new_id()
    now = time.time()
    if base is not None:
        p = base.model_copy(deep=True)
        p.id, p.name, p.created = pid, name, now
    else:
        p = Project(id=pid, name=name, description=description, created=now, updated=now)
    return save_project(p)


def duplicate_project(pid: str, name: str | None = None) -> Project:
    src = load_project(pid)
    new = create_project(name or f"{src.name} (copy)", src.description, base=src)
    sd, dd = project_dir(pid), project_dir(new.id)
    for sub in ("objects", "textures"):
        if (sd / sub).exists():
            shutil.copytree(sd / sub, dd / sub, dirs_exist_ok=True)
    return save_project(new)


def delete_project(pid: str) -> None:
    d = project_dir(pid)
    if d.exists():
        shutil.rmtree(d)
