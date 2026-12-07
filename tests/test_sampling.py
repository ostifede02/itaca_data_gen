"""Pose / camera sampling tests (shared sampler used by the preview and the Blender runner)."""
import math

import numpy as np
import pytest
import trimesh

from itaca_data_gen import meshproc, sampling
from itaca_data_gen.schema import IR, ObjectSpec, Project, R

SUPPORT_PLANE = {"type": "plane", "size_x": 1.0, "size_y": 1.0, "height": 0.05, "wall_thickness": 0.01}


def posed(T, hull):
    T = np.asarray(T)
    return np.asarray(hull) @ T[:3, :3].T + T[:3, 3]


def make_project(obj: ObjectSpec, **kw) -> dict:
    p = Project(id="p", name="t", objects=[obj])
    p.scene.background.mode = "color"
    for k, v in kw.items():
        setattr(p, k, v)
    return p.model_dump()


# --------------------------------------------------------------------------------- upright mode
def test_upright_rests_on_surface_and_keeps_up_axis(bottle_spec):
    hull = np.asarray(bottle_spec.hull_points)
    rng = np.random.default_rng(1)
    pose = bottle_spec.pose.model_dump() | {"mode": "upright", "x": {"min": -0.3, "max": 0.3},
                                            "y": {"min": -0.2, "max": 0.2}, "yaw": {"min": -90, "max": 90}}
    for _ in range(300):
        T, on_surface, _ = sampling.sample_object_pose(rng, pose, hull, [], SUPPORT_PLANE)
        T = np.asarray(T)
        P = posed(T, hull)
        assert on_surface
        assert abs(P[:, 2].min()) < 1e-9, "object must touch z=0 exactly"
        # object +Z stays world +Z (only yaw is sampled)
        assert np.allclose(T[:3, 2], [0, 0, 1], atol=1e-12)
        yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        assert -90 - 1e-9 <= yaw <= 90 + 1e-9
        assert -0.3 <= T[0, 3] <= 0.3 and -0.2 <= T[1, 3] <= 0.2


def test_upright_in_plan_never_penetrates_and_avoids_collisions(bottle_spec):
    obj = bottle_spec.model_copy(deep=True)
    obj.instances = IR(6)
    obj.pose.mode = "upright"
    proj = make_project(obj)
    for scene in range(10):
        plan = sampling.plan_scene(proj, scene)
        circles = []
        for inst in plan["objects"]:
            P = posed(inst["matrix"], obj.hull_points)
            assert abs(P[:, 2].min()) < 1e-9
            c = 0.5 * (P.min(0) + P.max(0))
            circles.append((c[:2], np.linalg.norm(P[:, :2] - c[:2], axis=1).max()))
        for i in range(len(circles)):
            for j in range(i + 1, len(circles)):
                d = np.linalg.norm(circles[i][0] - circles[j][0])
                assert d >= circles[i][1] + circles[j][1], "bounding circles overlap"


# --------------------------------------------------------------------------------- stable poses
def test_stable_poses_of_a_box():
    box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    box.apply_translation([0, 0, 0.15])
    poses = meshproc.stable_poses(box)
    assert len(poses) == 6, "a box has 6 resting faces"
    assert abs(sum(p.probability for p in poses) - 1) < 1e-6
    # resting on the largest face (0.2 x 0.3) is the most probable
    top = np.asarray(poses[0].transform)[:3, :3]
    up_in_obj = top.T @ np.array([0, 0, 1.0])
    assert abs(abs(up_in_obj[0]) - 1) < 1e-6


def test_stable_mode_samples_selected_poses_resting_on_surface():
    box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
    hull = box.vertices
    sps = [s.model_dump() for s in meshproc.stable_poses(box)]
    pose = ObjectSpec(id="o", name="b").pose.model_dump() | {"mode": "stable", "stable_pose_ids": [1, 3]}
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        T, on_surface, sid = sampling.sample_object_pose(rng, pose, hull, sps, SUPPORT_PLANE)
        T = np.asarray(T)
        seen.add(sid)
        assert sid in (1, 3)
        assert abs(posed(T, hull)[:, 2].min()) < 1e-9
        # the world-up direction expressed in object coordinates equals the stable pose's (yaw doesn't change it)
        Rs = np.asarray(sps[sid]["transform"])[:3, :3]
        assert np.allclose(T[:3, :3].T @ [0, 0, 1], Rs.T @ [0, 0, 1], atol=1e-9)
    assert seen == {1, 3}


def test_bottle_has_stable_poses(bottle_spec):
    assert bottle_spec.stable_poses, "spray bottle should have stable poses"
    assert abs(sum(s.probability for s in bottle_spec.stable_poses) - 1) < 1e-6


# ------------------------------------------------------------------------------- other modes
def test_free_mode_rotations_are_proper_and_spread(bottle_spec):
    hull = np.asarray(bottle_spec.hull_points)
    pose = bottle_spec.pose.model_dump() | {"mode": "free"}
    rng = np.random.default_rng(3)
    zs = []
    for _ in range(2000):
        T, _, _ = sampling.sample_object_pose(rng, pose, hull, [], SUPPORT_PLANE)
        R_ = np.asarray(T)[:3, :3]
        assert abs(np.linalg.det(R_) - 1) < 1e-9
        assert posed(T, hull)[:, 2].min() > 0, "free objects never penetrate the support"
        zs.append(R_[:, 2])
    assert np.linalg.norm(np.mean(zs, axis=0)) < 0.08, "object axes should be ~uniform on the sphere"


def test_fixed_mode_is_exact(bottle_spec):
    pose = bottle_spec.pose.model_dump() | {"mode": "fixed", "fixed_location": (0.1, 0.2, 0.3),
                                            "fixed_rotation": (0, 0, 90)}
    T, _, _ = sampling.sample_object_pose(np.random.default_rng(0), pose, np.zeros((1, 3)), [], SUPPORT_PLANE)
    assert np.allclose(np.asarray(T)[:3, 3], [0.1, 0.2, 0.3])
    assert np.allclose(np.asarray(T)[:3, 0], [0, 1, 0], atol=1e-12)


def test_bin_keeps_objects_inside_walls(bottle_spec):
    obj = bottle_spec.model_copy(deep=True)
    obj.instances = IR(4)
    obj.pose.mode = "physics"
    p = Project(id="p", name="t", objects=[obj])
    p.scene.support.type, p.scene.support.size_x, p.scene.support.size_y = "bin", 0.5, 0.4
    for s in range(5):
        plan = sampling.plan_scene(p.model_dump(), s)
        for inst in plan["objects"]:
            P = posed(inst["matrix"], obj.hull_points)
            assert np.all(np.abs(P[:, 0]) <= 0.24) and np.all(np.abs(P[:, 1]) <= 0.19)
            assert P[:, 2].min() > 0


# ------------------------------------------------------------------------------------- camera
def test_shell_camera_respects_ranges_and_looks_at_target(bottle_spec):
    obj = bottle_spec.model_copy(deep=True)
    p = Project(id="p", name="t", objects=[obj])
    c = p.camera
    c.distance, c.elevation, c.azimuth, c.roll = R(0.5, 0.8), R(20, 60), R(-45, 45), R(0, 0)
    c.look_at_jitter = 0.0
    c.min_visible_objects = 0
    c.poses_per_scene = 50
    plan = sampling.plan_scene(p.model_dump(), 0)
    for cam in plan["cameras"]:
        T = np.asarray(cam["cam2world"])
        target = np.asarray(cam["look_at"])
        v = T[:3, 3] - target
        d = np.linalg.norm(v)
        el = math.degrees(math.asin(v[2] / d))
        az = math.degrees(math.atan2(v[1], v[0]))
        assert 0.5 - 1e-9 <= d <= 0.8 + 1e-9
        assert 20 - 1e-6 <= el <= 60 + 1e-6
        assert -45 - 1e-6 <= az <= 45 + 1e-6
        # Blender camera looks along -Z: -Z axis points at the target
        assert np.allclose(-T[:3, 2], -v / d, atol=1e-9)
        # zero roll: camera x-axis is horizontal
        assert abs(T[2, 0]) < 1e-9


def test_plans_are_deterministic(bottle_spec):
    p = make_project(bottle_spec)
    a, b = sampling.plan_scene(p, 7), sampling.plan_scene(p, 7)
    assert a["objects"][0]["matrix"] == b["objects"][0]["matrix"]
    assert a["cameras"] == b["cameras"]
    assert sampling.plan_scene(p, 8)["cameras"] != a["cameras"]


def test_intrinsics_fov():
    K = sampling.intrinsics_to_K({"width": 640, "height": 480, "mode": "fov", "fov_deg": 90.0})
    assert K[0, 0] == pytest.approx(320.0)
    assert K[0, 2] == 320 and K[1, 2] == 240


def test_material_randomization_ranges():
    from itaca_data_gen.schema import MaterialSpec
    m = MaterialSpec(base_color="#3366cc")
    m.randomization.roughness.enabled = True
    m.randomization.roughness.range = R(0.2, 0.4)
    m.randomization.hsv.enabled = True
    rng = np.random.default_rng(0)
    for _ in range(100):
        out = sampling.resolve_material(rng, m.model_dump(), [])
        assert 0.2 <= out["roughness"] <= 0.4
        assert out["base_color"].startswith("#") and len(out["base_color"]) == 7


def test_plan_without_objects():
    plan = sampling.plan_scene(Project(id="p", name="empty").model_dump(), 0)
    assert plan["objects"] == [] and plan["cameras"] and plan["lights"]
