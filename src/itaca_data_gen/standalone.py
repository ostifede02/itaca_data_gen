"""Standalone export: a zip that renders a project with only BlenderProc installed."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from itaca_data_gen.devices import BLENDER_DIR
from itaca_data_gen.jobs import asset_paths
from itaca_data_gen.projects import project_dir
from itaca_data_gen.schema import JobConfig, Project

PACKAGE_DIR = Path(__file__).resolve().parent

README = """# {name}: standalone BlenderProc job

Exported by itaca_data_gen. Requirements: `pip install blenderproc==2.8.0` (Blender 4.2).

    blenderproc run render_job.py --config job.json

* `job.json`: the full configuration (`itaca_data_gen.schema.JobConfig`, all defaults filled in).
  Asset paths (HDRIs, CC textures) are absolute paths of the machine that exported it; edit
  `assets.hdris` / `assets.cc_textures_dir` if you move it.
* `itaca_data_gen/sampling.py`, `obb.py`: the scene sampler (numpy only), identical to the dashboard's
  layout preview.
* `render_job.py`: builds each scene in Blender, renders and writes `output/frames`, BOP parts and HDF5.
  The final BOP / COCO layout is assembled with
  `itaca-datagen job merge . --project-dir project` (needs `pip install itaca_data_gen`), or use
  `output/frames/*_inst.png` + `*_meta.json` directly.
"""


def export_script(p: Project, device: str) -> bytes:
    """Zip bytes with ``render_job.py``, the sampler, ``job.json`` (all scenes, one worker) and the models."""
    cfg = JobConfig(job_id="standalone", kind="full", project=p, project_dir="project", output_dir="output",
                    assets=asset_paths(p), scene_indices=list(range(p.output.dataset.num_scenes)), worker_id=0,
                    device=device, package_root=".")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("job.json", cfg.model_dump_json(indent=1))
        z.write(BLENDER_DIR / "render_job.py", "render_job.py")
        z.writestr("itaca_data_gen/__init__.py", "")
        for mod in ("sampling.py", "obb.py"):
            z.write(PACKAGE_DIR / mod, f"itaca_data_gen/{mod}")
        pdir = project_dir(p.id)
        for o in p.objects:
            z.write(pdir / o.model_file, f"project/{o.model_file}")
        if (pdir / "textures").exists():
            for f in (pdir / "textures").iterdir():
                z.write(f, f"project/textures/{f.name}")
        z.writestr("run.sh", "#!/bin/sh\n# Renders the whole dataset into ./output (frames/, bop_parts/, hdf5/)\n"
                             "cd \"$(dirname \"$0\")\" && blenderproc run render_job.py --config job.json\n")
        z.writestr("README.md", README.format(name=p.name))
    return buf.getvalue()
