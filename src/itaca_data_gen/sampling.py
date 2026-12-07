"""Scene-layout sampling shared by the backend (instant layout preview) and the Blender runner.

This module depends on **numpy only** so it can be imported inside Blender's bundled Python.
It operates on the plain-dict form of :class:`bpui.schema.Project` (``Project.model_dump()``).

``plan_scene(project, scene_index, seed, assets)`` turns a configuration + scene index into a fully
resolved, JSON-serialisable *scene plan*: object instance poses, resolved materials, support, lights,
background and camera poses. The runner only *executes* a plan (plus physics, if requested), so the
browser preview and the real render use exactly the same sampling logic and RNG stream.

Equivalences with BlenderProc (documented for the UI tooltips):

* camera position: ``bproc.sampler.shell(center, radius_min, radius_max, elevation_min, elevation_max,
  azimuth_min, azimuth_max)`` (uniform angles + uniform radius) — reimplemented in :func:`sample_shell`.
* camera rotation: ``bproc.camera.rotation_from_forward_vec(target - location, inplane_rot=roll)``
  — reimplemented in :func:`look_at_rotation` (camera looks down -Z, +Y up).
* free rotation: ``bproc.sampler.uniformSO3()`` — :func:`uniform_so3`.
"""
from __future__ import annotations

import colorsys
import math
from typing import Any

import numpy as np

Dict = dict[str, Any]

# ------------------------------------------------------------------------------------- math utils


def hex_to_rgb(h: str) -> list[float]:
    """'#rrggbb' -> [r, g, b] in 0..1 (sRGB)."""
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def rgb_to_hex(rgb: list[float]) -> str:
    return "#" + "".join(f"{int(round(max(0.0, min(1.0, c)) * 255)):02x}" for c in rgb[:3])


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Blender 'XYZ' Euler (radians): R = Rz @ Ry @ Rx."""
    return rot_z(rz) @ rot_y(ry) @ rot_x(rx)


def matrix_to_euler_xyz(R: np.ndarray) -> list[float]:
    """Inverse of :func:`euler_xyz_to_matrix` (radians)."""
    sy = -R[2, 0]
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(sy) < 0.999999:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return [rx, ry, rz]


def uniform_so3(rng: np.random.Generator) -> np.ndarray:
    """Uniformly distributed random rotation (Shoemake's method), same distribution as bproc uniformSO3."""
    u1, u2, u3 = rng.random(3)
    q = np.array([math.sqrt(1 - u1) * math.sin(2 * math.pi * u2), math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
                  math.sqrt(u1) * math.sin(2 * math.pi * u3), math.sqrt(u1) * math.cos(2 * math.pi * u3)])
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def look_at_rotation(location, target, roll_deg: float = 0.0) -> np.ndarray:
    """Camera rotation (Blender convention: looks along -Z, +Y up) pointing from location to target.

    Equivalent to ``bproc.camera.rotation_from_forward_vec(target - location, inplane_rot=roll)``.
    """
    f = np.asarray(target, dtype=float) - np.asarray(location, dtype=float)
    n = np.linalg.norm(f)
    f = f / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])
    z_axis = -f
    up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:  # looking straight up/down
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    return R @ rot_z(math.radians(roll_deg))


def sample_shell(rng: np.random.Generator, center, dist: Dict, elev: Dict,
                 azim: Dict) -> tuple[np.ndarray, float, float, float]:
    """Point on a spherical shell sector, uniform in angles and radius (== bproc.sampler.shell)."""
    el = math.radians(uniform(rng, elev))
    az = math.radians(uniform(rng, azim))
    r = uniform(rng, dist)
    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return np.asarray(center, dtype=float) + r * d, r, math.degrees(el), math.degrees(az)


def uniform(rng: np.random.Generator, rng_range: Dict) -> float:
    lo, hi = float(rng_range["min"]), float(rng_range["max"])
    return lo if hi <= lo else float(rng.uniform(lo, hi))


def randint(rng: np.random.Generator, rng_range: Dict) -> int:
    lo, hi = int(rng_range["min"]), int(rng_range["max"])
    return lo if hi <= lo else int(rng.integers(lo, hi + 1))


def intrinsics_to_K(intr: Dict) -> np.ndarray:
    """Pinhole K from the Intrinsics config (fov = horizontal FOV; focal = focal + sensor width)."""
    w, h = intr["width"], intr["height"]
    if intr["mode"] == "K":
        return np.asarray(intr["K"], dtype=float)
    if intr["mode"] == "fov":
        fx = (w / 2.0) / math.tan(math.radians(intr["fov_deg"]) / 2.0)
    else:
        fx = intr["focal_mm"] / intr["sensor_width_mm"] * w
    return np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1]], dtype=float)


def project_points(K: np.ndarray, cam2world: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points with a Blender camera (-Z forward). Returns (uv Nx2, depth N)."""
    w2c = np.linalg.inv(cam2world)
    pc = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
    # Blender cam -> OpenCV cam: flip Y and Z
    pc_cv = pc * np.array([1.0, -1.0, -1.0])
    z = pc_cv[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = (K[:2, :2] @ (pc_cv[:, :2] / zs[:, None]).T).T + K[:2, 2]
    return uv, z


def kelvin_to_rgb(k: float) -> list[float]:
    """Approximate black-body colour (Tanner Helland), returned in 0..1."""
    t = k / 100.0
    if t <= 66:
        r = 255.0
        g = 99.4708025861 * math.log(max(t, 1e-6)) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60) ** -0.0755148492)
        b = 255.0
    return [max(0.0, min(255.0, c)) / 255.0 for c in (r, g, b)]


# ------------------------------------------------------------------------------- primitive shapes


def primitive_hull(shape: str, size: float) -> np.ndarray:
    """Hull sample points of a primitive whose bottom sits at z=0 and is centred on the Z axis."""
    s = size / 2.0
    if shape == "cube":
        pts = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (0, size)])
    else:
        a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        ring = np.column_stack([np.cos(a), np.sin(a)]) * s
        if shape == "sphere":
            pts = [np.column_stack([ring * math.cos(e), np.full(16, s + s * math.sin(e))])
                   for e in np.linspace(-math.pi / 2, math.pi / 2, 9)]
            pts = np.vstack(pts)
        elif shape == "cone":
            pts = np.vstack([np.column_stack([ring, np.zeros(16)]), [[0, 0, size]]])
        elif shape == "torus":
            pts = np.vstack([np.column_stack([ring, np.full(16, z)]) for z in (0, size * 0.3)])
        else:  # cylinder
            pts = np.vstack([np.column_stack([ring, np.full(16, z)]) for z in (0, size)])
    return np.asarray(pts, dtype=float)


# ----------------------------------------------------------------------------------- placement


class Placer:
    """Greedy collision avoidance with bounding circles (on-surface) / spheres (in the air)."""

    def __init__(self, gap: float, enabled: bool):
        self.gap = gap
        self.enabled = enabled
        self.items: list[tuple[np.ndarray, float, bool]] = []  # (center3, radius, on_surface)

    def fits(self, center: np.ndarray, radius: float, on_surface: bool) -> bool:
        if not self.enabled:
            return True
        for c, r, surf in self.items:
            d = float(np.linalg.norm(center[:2] - c[:2])) if on_surface and surf else float(np.linalg.norm(center - c))
            if d < radius + r + self.gap:
                return False
        return True

    def add(self, center: np.ndarray, radius: float, on_surface: bool) -> None:
        self.items.append((center, radius, on_surface))


def _support_interior(support: Dict) -> tuple[float, float]:
    """Half extents of the usable area on the support (bin interior excludes the walls)."""
    hx, hy = support["size_x"] / 2.0, support["size_y"] / 2.0
    if support["type"] == "bin":
        hx -= support["wall_thickness"]
        hy -= support["wall_thickness"]
    return max(hx, 0.0), max(hy, 0.0)


def _inside_bin(P: np.ndarray, support: Dict, hx: float, hy: float, margin: float = 0.002) -> bool:
    """For bins, the whole posed hull must lie inside the walls (otherwise physics ejects it)."""
    if support["type"] != "bin":
        return True
    return bool(np.all(np.abs(P[:, 0]) <= hx - margin) and np.all(np.abs(P[:, 1]) <= hy - margin))


def _clip_range(r: Dict, lo: float, hi: float) -> Dict:
    a, b = max(float(r["min"]), lo), min(float(r["max"]), hi)
    if a > b:
        m = 0.5 * (lo + hi)
        return {"min": m, "max": m}
    return {"min": a, "max": b}


def sample_object_pose(rng: np.random.Generator, pose: Dict, hull: np.ndarray, stable_poses: list[Dict],
                       support: Dict) -> tuple[np.ndarray | None, bool, int | None]:
    """Sample one world pose (4x4) for an object with the given pose config.

    Returns (T or None, on_surface flag, stable pose id).
    """
    mode = pose["mode"]
    has_surface = support["type"] != "none"
    stable_id: int | None = None
    if mode == "fixed":
        R = euler_xyz_to_matrix(*[math.radians(a) for a in pose["fixed_rotation"]])
        return make_T(R, pose["fixed_location"]), False, None

    if mode in ("upright", "stable"):
        Rb = np.eye(3)
        if mode == "stable" and stable_poses:
            ids = [i for i in (pose.get("stable_pose_ids") or range(len(stable_poses))) if 0 <= i < len(stable_poses)]
            if not ids:
                ids = list(range(len(stable_poses)))
            p = np.array([max(stable_poses[i]["probability"], 1e-6) for i in ids], dtype=float)
            stable_id = int(ids[int(rng.choice(len(ids), p=p / p.sum()))])
            Rb = np.asarray(stable_poses[stable_id]["transform"], dtype=float)[:3, :3]
        R = rot_z(math.radians(uniform(rng, pose["yaw"]))) @ Rb
        P = hull @ R.T
        z = -float(P[:, 2].min())  # rest exactly on z = 0
        return make_T(R, [uniform(rng, pose["x"]), uniform(rng, pose["y"]), z]), True, stable_id

    # free / physics
    if mode == "physics" or pose.get("uniform_rotation", True):
        R = uniform_so3(rng)
    else:
        R = euler_xyz_to_matrix(math.radians(uniform(rng, pose["roll"])), math.radians(uniform(rng, pose["pitch"])),
                                math.radians(uniform(rng, pose["yaw"])))
    P = hull @ R.T
    height = uniform(rng, pose["physics"]["drop_height"]) if mode == "physics" else uniform(rng, pose["z"])
    z = height
    if has_surface:
        z = max(z, -float(P[:, 2].min()) + 0.001)
    if mode == "physics":
        z = height - float(P[:, 2].min())
    return make_T(R, [uniform(rng, pose["x"]), uniform(rng, pose["y"]), z]), False, None


def _bounds_for(T: np.ndarray, hull: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Bounding sphere centre/radius and the 2D bounding circle centre offset for a posed hull."""
    P = hull @ T[:3, :3].T + T[:3, 3]
    lo, hi = P.min(0), P.max(0)
    c = 0.5 * (lo + hi)
    r = float(np.linalg.norm(P - c, axis=1).max())
    return c, r, P


def _circle_radius(P: np.ndarray, c: np.ndarray) -> float:
    return float(np.linalg.norm(P[:, :2] - c[:2], axis=1).max())


# ----------------------------------------------------------------------------------- materials


def resolve_material(rng: np.random.Generator, mat: Dict, cc_textures: list[str]) -> Dict:
    """Apply per-instance randomisation to a MaterialSpec dict and return the concrete material."""
    out = {k: v for k, v in mat.items() if k != "randomization"}
    rnd = mat.get("randomization") or {}
    if out["mode"] == "original":
        return out
    color = hex_to_rgb(out["base_color"])
    pal = rnd.get("palette", {})
    if pal.get("enabled"):
        if pal.get("colors"):
            color = hex_to_rgb(pal["colors"][int(rng.integers(len(pal["colors"])))])
        else:
            color = [float(c) for c in rng.random(3)]
    hsv = rnd.get("hsv", {})
    if hsv.get("enabled"):
        h, s, v = colorsys.rgb_to_hsv(*color)
        h = (h + rng.uniform(-hsv["hue"], hsv["hue"])) % 1.0
        s = min(1.0, max(0.0, s + rng.uniform(-hsv["saturation"], hsv["saturation"])))
        v = min(1.0, max(0.0, v + rng.uniform(-hsv["value"], hsv["value"])))
        color = list(colorsys.hsv_to_rgb(h, s, v))
    out["base_color"] = rgb_to_hex(color)
    if rnd.get("roughness", {}).get("enabled"):
        out["roughness"] = uniform(rng, rnd["roughness"]["range"])
    if rnd.get("metallic", {}).get("enabled"):
        out["metallic"] = uniform(rng, rnd["metallic"]["range"])
    cc = rnd.get("cc_texture", {})
    if cc.get("enabled") and cc_textures and rng.random() < cc.get("probability", 1.0):
        cands = filter_names(cc_textures, cc.get("filters") or [])
        if cands:
            out["mode"] = "cc_texture"
            out["cc_texture"] = cands[int(rng.integers(len(cands)))]
    return out


def filter_names(names: list[str], filters: list[str]) -> list[str]:
    if not filters:
        return list(names)
    fl = [f.lower() for f in filters if f]
    return [n for n in names if any(f in n.lower() for f in fl)] or []


def resolve_surface_material(rng: np.random.Generator, sm: Dict, cc_textures: list[str]) -> Dict:
    mode = sm["mode"]
    out = {"mode": "color", "color": sm["color"], "roughness": sm.get("roughness", 0.6), "cc_texture": None}
    if mode == "random_color":
        out["color"] = rgb_to_hex(list(rng.random(3)))
    elif mode == "cc_texture" and sm.get("cc_texture"):
        out.update(mode="cc_texture", cc_texture=sm["cc_texture"])
    elif mode == "random_cc_texture":
        cands = filter_names(cc_textures, sm.get("filters") or [])
        if cands:
            out.update(mode="cc_texture", cc_texture=cands[int(rng.integers(len(cands)))])
        else:
            out["color"] = rgb_to_hex(list(rng.random(3)))
    return out


# ---------------------------------------------------------------------------------------- lights


def sample_lights(rng: np.random.Generator, lighting: Dict, center: np.ndarray) -> list[Dict]:
    lights = []
    for g in lighting.get("lights", []):
        for _ in range(randint(rng, g["count"])):
            loc, r, el, az = sample_shell(rng, center, g["distance"], g["elevation"], g["azimuth"])
            if g["color_mode"] == "temperature":
                color = kelvin_to_rgb(uniform(rng, g["temperature"]))
            else:
                a, b = np.array(hex_to_rgb(g["color_min"])), np.array(hex_to_rgb(g["color_max"]))
                color = list(a + (b - a) * rng.random(3))
            R = look_at_rotation(loc, center)  # lights also emit along local -Z
            lights.append({"type": g["type"], "location": loc.tolist(), "rotation": R.tolist(),
                           "energy": uniform(rng, g["energy"]), "color": [float(c) for c in color],
                           "size": g["size"], "spot_angle": g["spot_angle"],
                           "distance": r, "elevation": el, "azimuth": az})
    return lights


# ---------------------------------------------------------------------------------------- camera


def _camera_poses(rng: np.random.Generator, cam: Dict, instances: list[Dict], support: Dict,
                  warnings: list[str]) -> list[Dict]:
    K = intrinsics_to_K(cam["intrinsics"])
    w, h = cam["intrinsics"]["width"], cam["intrinsics"]["height"]
    centers = np.array([i["center"] for i in instances if i.get("is_target")]) if instances else np.zeros((0, 3))
    if len(centers) == 0:
        centers = np.zeros((0, 3))
    min_vis = min(cam.get("min_visible_objects", 0), len(centers))

    def target_point() -> np.ndarray:
        if cam["look_at"] == "object_centroid" and len(centers):
            t = centers.mean(0)
        elif cam["look_at"] == "random_object" and len(centers):
            t = centers[int(rng.integers(len(centers)))]
        else:
            t = np.array([0.0, 0.0, 0.0])
        j = cam.get("look_at_jitter", 0.0)
        return t + (rng.uniform(-j, j, 3) if j > 0 else 0.0)

    def n_visible(T: np.ndarray) -> int:
        if not len(centers):
            return 0
        uv, z = project_points(K, T, centers)
        return int(np.sum((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)))

    poses: list[Dict] = []
    if cam["mode"] == "fixed":
        for p in cam["fixed_poses"]:
            R = look_at_rotation(p["location"], p["look_at"], p.get("roll", 0.0))
            poses.append({"cam2world": make_T(R, p["location"]).tolist(), "look_at": list(p["look_at"]),
                          "distance": float(np.linalg.norm(np.subtract(p["location"], p["look_at"]))),
                          "elevation": None, "azimuth": None, "roll": p.get("roll", 0.0)})
        return poses

    if cam["mode"] == "orbit":
        n = cam["orbit_count"]
        a0, a1 = cam["azimuth"]["min"], cam["azimuth"]["max"]
        full = (a1 - a0) >= 359.999
        azs = np.linspace(a0, a1, n, endpoint=not full) if n > 1 else np.array([0.5 * (a0 + a1)])
        target = target_point()
        r = 0.5 * (cam["distance"]["min"] + cam["distance"]["max"])
        el = 0.5 * (cam["elevation"]["min"] + cam["elevation"]["max"])
        for az in azs:
            loc, _, _, _ = sample_shell(rng, target, {"min": r, "max": r}, {"min": el, "max": el},
                                        {"min": float(az), "max": float(az)})
            roll = uniform(rng, cam["roll"])
            T = make_T(look_at_rotation(loc, target, roll), loc)
            poses.append({"cam2world": T.tolist(), "look_at": target.tolist(), "distance": r, "elevation": el,
                          "azimuth": float(az), "roll": roll})
        return poses

    has_surface = support["type"] != "none"
    failed = 0
    for _ in range(cam["poses_per_scene"]):
        best = None
        for _attempt in range(cam["max_retries"]):
            target = target_point()
            loc, r, el, az = sample_shell(rng, target, cam["distance"], cam["elevation"], cam["azimuth"])
            roll = uniform(rng, cam["roll"])
            T = make_T(look_at_rotation(loc, target, roll), loc)
            cand = {"cam2world": T.tolist(), "look_at": target.tolist(), "distance": r, "elevation": el,
                    "azimuth": az, "roll": roll}
            best = best or cand
            if has_surface and loc[2] < cam["min_height"]:
                continue
            if n_visible(T) < min_vis:
                continue
            best = cand
            break
        else:
            failed += 1
        poses.append(best)
    if failed:
        warnings.append(f"{failed} camera pose(s) did not satisfy the constraints after {cam['max_retries']} "
                        f"retries (min height / min visible objects); kept best effort.")
    return poses


# ------------------------------------------------------------------------------------ scene plan


def scene_rng(seed: int, scene_index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int(scene_index)])


def plan_scene(project: Dict, scene_index: int, seed: int | None = None, assets: Dict | None = None) -> Dict:
    """Sample a complete scene plan. Deterministic for a given (seed, scene_index)."""
    assets = assets or {}
    seed = project["output"]["dataset"]["seed"] if seed is None else seed
    rng = scene_rng(seed, scene_index)
    cc_textures: list[str] = assets.get("cc_textures") or []
    hdris: list[str] = assets.get("hdris") or []
    scene = project["scene"]
    support = scene["support"]
    warnings: list[str] = []

    plan: Dict = {"scene": scene_index, "seed": seed, "warnings": warnings}
    plan["support"] = dict(support, material=resolve_surface_material(rng, support["material"], cc_textures))

    # ---- objects
    placer = Placer(scene["collision"]["min_gap"], scene["collision"]["enabled"])
    hx, hy = _support_interior(support)
    instances: list[Dict] = []
    for obj in project["objects"]:
        if not obj.get("include", True):
            continue
        hull = np.asarray(obj.get("hull_points") or [[0, 0, 0]], dtype=float)
        n = randint(rng, obj["instances"])
        pose_cfg = dict(obj["pose"])
        if support["type"] in ("plane", "box", "bin") and pose_cfg["mode"] in ("upright", "stable", "physics"):
            # keep the sampled area on the support (bin: inside the walls, minus the object footprint)
            foot = float(np.linalg.norm(hull[:, :2], axis=1).max()) if len(hull) else 0.0
            margin = foot if support["type"] == "bin" and pose_cfg["mode"] == "upright" else 0.0
            pose_cfg["x"] = _clip_range(pose_cfg["x"], -hx + margin, hx - margin)
            pose_cfg["y"] = _clip_range(pose_cfg["y"], -hy + margin, hy - margin)
        for k in range(n):
            placed = None
            tries = scene["collision"]["max_retries"] if pose_cfg["mode"] != "fixed" else 1
            for attempt in range(tries):
                T, on_surface, sid = sample_object_pose(rng, pose_cfg, hull, obj.get("stable_poses") or [], support)
                if pose_cfg["mode"] == "physics":  # crowded: spawn progressively higher (objects stack when dropped)
                    T[2, 3] += (attempt // 10) * 0.05
                c, r, P = _bounds_for(T, hull)
                rad = _circle_radius(P, c) if on_surface else r
                if pose_cfg["mode"] != "fixed" and not _inside_bin(P, support, hx, hy):
                    continue
                if pose_cfg["mode"] == "fixed" or placer.fits(c, rad, on_surface):
                    placer.add(c, rad, on_surface)
                    placed = (T, sid, c, r)
                    break
            if placed is None:
                warnings.append(f"Could not place instance {k + 1} of '{obj['name']}' without collisions "
                                f"after {tries} tries — the support area is probably too small.")
                continue
            T, sid, c, r = placed
            mats = {p["id"]: resolve_material(rng, p["material"], cc_textures) for p in obj.get("parts", [])}
            if obj.get("keep_original_materials"):
                for m in mats.values():
                    m["mode"] = "original"
            instances.append({"object_id": obj["id"], "name": obj["name"], "instance": k,
                              "class_id": obj["class_id"], "class_name": obj["class_name"],
                              "matrix": T.tolist(), "pose_mode": pose_cfg["mode"], "stable_pose_id": sid,
                              "center": c.tolist(), "radius": r, "materials": mats, "is_target": True,
                              "physics": obj["pose"]["physics"]})
    plan["objects"] = instances

    # ---- distractors
    dis = scene["distractors"]
    distractors = []
    if dis["enabled"] and dis["shapes"]:
        for _ in range(randint(rng, dis["count"])):
            shape = dis["shapes"][int(rng.integers(len(dis["shapes"])))]
            size = uniform(rng, dis["size"])
            hull = primitive_hull(shape, size)
            pcfg = {"mode": dis["pose_mode"], "x": {"min": -hx, "max": hx}, "y": {"min": -hy, "max": hy},
                    "z": {"min": 0.05, "max": 0.3}, "yaw": {"min": -180, "max": 180}, "uniform_rotation": True,
                    "physics": {"drop_height": {"min": 0.1, "max": 0.3}}}
            for _ in range(scene["collision"]["max_retries"]):
                T, on_surface, _ = sample_object_pose(rng, pcfg, hull, [], support)
                c, r, P = _bounds_for(T, hull)
                rad = _circle_radius(P, c) if on_surface else r
                if placer.fits(c, rad, on_surface):
                    placer.add(c, rad, on_surface)
                    distractors.append({"shape": shape, "size": size, "matrix": T.tolist(), "center": c.tolist(),
                                        "radius": r, "pose_mode": dis["pose_mode"],
                                        "material": resolve_surface_material(rng, dis["material"], cc_textures)})
                    break
    plan["distractors"] = distractors

    # ---- background
    bg = scene["background"]
    b: Dict = {"mode": bg["mode"], "visible_to_camera": bg.get("visible_to_camera", True)}
    lighting = project["lighting"]
    scale = lighting.get("world_strength_scale", 1.0) if lighting.get("hdri_lighting", True) else 0.0
    if bg["mode"] in ("hdri", "random_hdri"):
        cand = hdris
        if bg["mode"] == "hdri" and bg.get("hdri"):
            cand = [h for h in hdris if bg["hdri"] in h] or cand
        if cand:
            b["hdri"] = cand[int(rng.integers(len(cand)))]
        else:
            b["mode"] = "color"
            warnings.append("No HDRI available — falling back to a solid background colour.")
        b["strength"] = uniform(rng, bg["strength"]) * scale
        b["rotation"] = uniform(rng, bg["rotation"])
        b["color"] = bg["color"]
    elif bg["mode"] == "random_color":
        b["color"] = rgb_to_hex(list(rng.random(3)))
        b["strength"] = uniform(rng, bg["strength"]) * scale
    elif bg["mode"] == "composite":
        imgs = assets.get("composite_images") or []
        b["image"] = imgs[int(rng.integers(len(imgs)))] if imgs else None
        b["color"] = bg["color"]
        b["strength"] = uniform(rng, bg["strength"]) * scale
        if not imgs:
            warnings.append("Composite background selected but no images found in the folder.")
    else:
        b["color"] = bg["color"]
        b["strength"] = uniform(rng, bg["strength"]) * scale
    plan["background"] = b

    # ---- lights & cameras
    center = np.array(instances[0]["center"]) * 0 if not instances else np.mean([i["center"] for i in instances], 0)
    plan["lights"] = sample_lights(rng, project["lighting"], np.asarray(center, dtype=float))
    plan["cameras"] = _camera_poses(rng, project["camera"], instances, support, warnings)
    plan["K"] = intrinsics_to_K(project["camera"]["intrinsics"]).tolist()
    plan["resolution"] = [project["camera"]["intrinsics"]["width"], project["camera"]["intrinsics"]["height"]]
    return plan
