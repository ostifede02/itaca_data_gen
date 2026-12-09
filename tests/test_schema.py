import json

import pytest
from pydantic import ValidationError

from itaca_data_gen import presets
from itaca_data_gen.schema import JobConfig, MaterialSpec, Project, Range


def test_defaults_roundtrip():
    p = Project(id="x", name="t")
    again = Project.model_validate_json(p.model_dump_json())
    assert again == p
    d = p.model_dump()
    # every default is filled in: the Blender runner relies on plain dict access
    assert d["camera"]["intrinsics"]["width"] == 640
    assert d["scene"]["support"]["material"]["mode"] == "random_cc_texture"


def test_range_order_is_validated():
    with pytest.raises(ValidationError):
        Range(min=2, max=1)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        Project.model_validate({"id": "x", "name": "t", "camera": {"distanse": {"min": 1, "max": 2}}})


def test_material_bounds():
    with pytest.raises(ValidationError):
        MaterialSpec(roughness=1.5)
    assert MaterialSpec(base_color="#ff0000").mode == "principled"


@pytest.mark.parametrize("name", list(presets.PROJECT_PRESETS))
def test_project_presets_produce_valid_projects(name, bottle_spec):
    p = Project(id="x", name="t", objects=[bottle_spec])
    out = Project.model_validate(presets.apply_project_preset(p.model_dump(), name))
    assert out.objects[0].pose.mode == presets.PROJECT_PRESETS[name]["pose_mode"]


def test_material_and_lighting_presets_are_valid():
    for _name, patch in presets.MATERIAL_PRESETS.items():
        data = presets.deep_merge(MaterialSpec().model_dump(), patch)
        MaterialSpec.model_validate(data)
    from itaca_data_gen.schema import LightGroup
    for _name, pre in presets.LIGHTING_PRESETS.items():
        for g in pre["lights"]:
            LightGroup.model_validate(presets.deep_merge(LightGroup().model_dump(), g))


def test_jobconfig_json_is_plain():
    p = Project(id="x", name="t")
    cfg = JobConfig(job_id="j", project=p, project_dir="/tmp", output_dir="/tmp/o", assets={"root": "/a"})
    d = json.loads(cfg.model_dump_json())
    assert d["project"]["output"]["formats"] == ["bop", "coco", "png"]


def test_part_filter_validation(bottle_spec):
    from itaca_data_gen.schema import PartFilter
    from itaca_data_gen.validation import validate
    p = Project(id="x", name="t", objects=[bottle_spec])
    oid = bottle_spec.id
    p.output.part_filters[oid] = PartFilter(segmentation=[], bbox=["nozzle", "gone"])
    msgs = [m for m in validate(p, 1, 1) if m["field"] == "output.part_filters"]
    assert any(m["level"] == "warning" and "segmentation" in m["message"] for m in msgs)
    assert any(m["level"] == "info" and "2D boxes" in m["message"] for m in msgs)
    assert Project.model_validate_json(p.model_dump_json()).output.part_filters[oid].bbox == ["nozzle", "gone"]


def test_orbit_camera_becomes_shell():
    from itaca_data_gen.schema import CameraSpec
    c = CameraSpec.model_validate({"mode": "orbit", "orbit_count": 12})
    assert c.mode == "shell" and c.poses_per_scene == 12
    assert CameraSpec.model_validate({"mode": "fixed", "orbit_count": 3}).mode == "fixed"


def test_preview_samples():
    from itaca_data_gen import jobs
    from itaca_data_gen.schema import Project
    p = Project(id="x", name="x")
    for level, n in jobs.PREVIEW_SAMPLES.items():
        assert jobs.preview_overrides(p, samples=n).output.quality.samples == n, level
