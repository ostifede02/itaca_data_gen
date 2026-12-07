import numpy as np
import pytest

from itaca_data_gen import meshproc


def test_sample_bottle_import(bottle_spec):
    assert [p.id for p in bottle_spec.parts] == ["nozzle", "trigger", "trigger_head", "neck", "label", "body"] or \
        sorted(p.id for p in bottle_spec.parts) == sorted(["body", "label", "neck", "trigger_head", "trigger",
                                                          "nozzle"])
    assert bottle_spec.units == "m"
    assert bottle_spec.up_axis == "+Y"
    # ~24 cm tall in the canonical Z-up frame, origin at the bottom centre
    assert bottle_spec.dimensions[2] == pytest.approx(0.24, abs=0.01)
    assert bottle_spec.bbox_min[2] == pytest.approx(0.0, abs=1e-9)
    assert abs(bottle_spec.bbox_min[0] + bottle_spec.bbox_max[0]) < 1e-9
    assert 8 <= len(bottle_spec.hull_points) <= 256


@pytest.mark.parametrize("extent,units", [(250.0, "mm"), (25.0, "cm"), (0.25, "m")])
def test_unit_guess(extent, units):
    assert meshproc.guess_units(extent) == units


@pytest.mark.parametrize("up,front", [("+Y", "+Z"), ("+Z", "-Y"), ("-X", "+Y"), ("+X", "-Z")])
def test_axis_rotation(up, front):
    R = meshproc.axis_rotation(up, front)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R @ meshproc.AXES[up], [0, 0, 1])
    assert np.allclose(R @ meshproc.AXES[front], [0, -1, 0])


def test_gltf_convention_matches_blender_import():
    # glTF (+Y up, +Z front) -> Blender maps (x, y, z) -> (x, -z, y)
    R = meshproc.axis_rotation("+Y", "+Z")
    assert np.allclose(R @ [1, 2, 3], [1, -3, 2])


def test_merge_and_split_parts(samples, tmp_path):
    import shutil
    shutil.copy(samples / "screwdriver.glb", tmp_path / "source.glb")
    spec = meshproc.create_object(tmp_path / "source.glb", tmp_path, "objects/s")
    assert sorted(p.id for p in spec.parts) == ["handle", "shaft"]
    meshproc.merge_parts(tmp_path, ["handle", "shaft"], "all")
    spec = meshproc.build_canonical(spec, tmp_path, "objects/s", compute_stable=False)
    assert [p.id for p in spec.parts] == ["all"]
    ids = meshproc.split_part(tmp_path, "all")
    assert len(ids) == 2
