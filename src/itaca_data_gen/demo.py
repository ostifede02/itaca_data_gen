"""Create the "Demo" project from the procedural samples (spray bottle + screwdriver).

Run: ``itaca-datagen project demo`` (idempotent: replaces an existing project named "Demo").
"""
from __future__ import annotations

import shutil
from pathlib import Path

from itaca_data_gen import meshproc, projects
from itaca_data_gen.presets import MATERIAL_PRESETS, deep_merge
from itaca_data_gen.schema import IR, Project, R

SAMPLES = Path(__file__).resolve().parent / "samples"


def _mat(spec, preset: str, **over):
    data = deep_merge(spec.model_dump(), MATERIAL_PRESETS[preset])
    data.update(over)
    data["preset"] = preset
    return type(spec).model_validate(data)


def add_object(project: Project, src: Path, name: str, class_id: int, extra_files: tuple = ()) -> meshproc.ObjectSpec:
    """Copy a source file into the project and import it (used by the demo and tests)."""
    pdir = projects.project_dir(project.id)
    oid_tmp = projects.new_id()
    rel = f"objects/{oid_tmp}"
    odir = pdir / rel
    odir.mkdir(parents=True, exist_ok=True)
    dst = odir / f"source{src.suffix.lower()}"
    shutil.copy(src, dst)
    for f in extra_files:
        shutil.copy(f, odir / Path(f).name)
    spec = meshproc.create_object(dst, odir, rel, name=name, class_id=class_id)
    spec.id = oid_tmp
    return spec


def create_demo() -> Project:
    for p in projects.list_projects():
        if p["name"] == "Demo":
            projects.delete_project(p["id"])
    project = projects.create_project("Demo", "Spray bottle + screwdriver, upright on a textured plane, random HDRI.")

    bottle = add_object(project, SAMPLES / "spray_bottle.obj", "spray_bottle", 1,
                        extra_files=(SAMPLES / "spray_bottle.mtl",))
    for part in bottle.parts:
        if part.id == "body":
            part.material = _mat(part.material, "Translucent plastic", base_color="#2f6fd6", transmission=0.5)
            part.material.randomization.hsv.enabled = True
            part.material.randomization.hsv.hue = 0.04
        elif part.id == "label":
            part.material = _mat(part.material, "Paper")
        else:
            part.material = _mat(part.material, "Glossy plastic", base_color="#f2f2f2", coat=0.0, roughness=0.3)
    bottle.instances = IR(2)

    driver = add_object(project, SAMPLES / "screwdriver.glb", "screwdriver", 2)
    for part in driver.parts:
        if part.id == "handle":
            part.material = _mat(part.material, "Rubber", base_color="#c0180f", roughness=0.75)
        else:
            part.material = _mat(part.material, "Polished metal")
    driver.instances = IR(2)

    for o in (bottle, driver):
        o.pose.mode = "upright"
        o.pose.x = R(-0.25, 0.25)
        o.pose.y = R(-0.25, 0.25)
    project.objects = [bottle, driver]
    s = project.scene
    s.support.type = "plane"
    s.support.size_x = s.support.size_y = 1.2
    s.support.material.mode = "random_cc_texture"
    s.support.material.filters = ["Wood", "Planks", "Marble", "Tiles", "Fabric", "Concrete", "Plastic"]
    s.background.mode = "random_hdri"
    project.camera.distance = R(0.55, 0.9)
    project.camera.elevation = R(20, 60)
    project.output.dataset.name = "demo"
    project.output.dataset.num_scenes = 20
    project.camera.poses_per_scene = 5
    return projects.save_project(project)
