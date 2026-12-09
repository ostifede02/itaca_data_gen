"""Mesh import and processing with trimesh.

Pipeline for an uploaded object (``data/projects/<pid>/objects/<oid>/``):

1. ``import_source`` — read the uploaded file (OBJ+MTL, PLY, STL, GLB/GLTF directly; FBX/.blend via a
   headless Blender conversion to GLB) and split it into *parts* (scene nodes / OBJ objects+groups /
   material slots, optionally connected components). Parts are stored in their **source frame** in
   ``source_parts.glb`` (one node per part, node name = part id).
2. ``build_canonical`` — apply units, up/front axes and recentering, then write ``model.glb``
   (glTF Y-up; Blender's importer turns it into our canonical +Z-up frame), a decimated preview if the
   mesh is huge, convex-hull sample points, stable poses (``trimesh.poses.compute_stable_poses``),
   mesh checks and thumbnails.
"""
from __future__ import annotations

import io
import json
import math
import re
import subprocess
import uuid
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from trimesh.visual.material import PBRMaterial, SimpleMaterial

from itaca_data_gen.devices import blender_env, blenderproc_run
from itaca_data_gen.schema import MeshCheck, ObjectSpec, PartSpec, StablePose

AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}
ZUP_TO_YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
YUP_TO_ZUP = np.linalg.inv(ZUP_TO_YUP)
NEEDS_BLENDER = {".fbx", ".blend"}  # converted to GLB by convert_with_blender
SUPPORTED = {".obj", ".ply", ".stl", ".glb", ".gltf"} | NEEDS_BLENDER
PREVIEW_FACE_LIMIT = 300_000


# ------------------------------------------------------------------------------------- helpers
def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()
    return s or "part"


def axis_rotation(up: str, front: str) -> np.ndarray:
    """Rotation mapping the source up axis to +Z and the source front axis to -Y."""
    u, f = np.array(AXES[up], float), np.array(AXES[front], float)
    if abs(np.dot(u, f)) > 0.5:  # invalid combination: pick any perpendicular front
        f = np.array([0, 0, 1.0]) if abs(u[2]) < 0.5 else np.array([0, 1.0, 0])
        f = f - np.dot(f, u) * u
        f /= np.linalg.norm(f)
    r3, r2 = u, -f
    r1 = np.cross(r2, r3)
    return np.vstack([r1, r2, r3])


def guess_units(extent: float) -> str:
    """Typical objects are 1 cm .. 2 m. 250 -> mm, 25 -> cm, 0.25 -> m."""
    if extent > 100:
        return "mm"
    if extent > 3:
        return "cm"
    return "m"


def default_up(ext: str) -> tuple[str, str]:
    """Conventional axes per format: glTF/OBJ/FBX are +Y up (front +Z); STL/PLY are usually +Z up (front -Y)."""
    if ext in (".stl", ".ply", ".blend"):
        return "+Z", "-Y"
    return "+Y", "+Z"


def _material_color(mesh: trimesh.Trimesh) -> list[float] | None:
    v = mesh.visual
    try:
        if isinstance(v, trimesh.visual.TextureVisuals) and v.material is not None:
            m = v.material
            if isinstance(m, PBRMaterial) and m.baseColorFactor is not None:
                return list(np.asarray(m.baseColorFactor[:3], float) / 255.0)
            if isinstance(m, SimpleMaterial):
                return list(np.asarray(m.diffuse[:3], float) / 255.0)
            return list(np.asarray(m.main_color[:3], float) / 255.0)
        if isinstance(v, trimesh.visual.ColorVisuals) and v.kind is not None:
            return list(np.asarray(v.main_color[:3], float) / 255.0)
    except Exception:
        return None
    return None


def _has_uv(mesh: trimesh.Trimesh) -> bool:
    uv = getattr(mesh.visual, "uv", None)
    return uv is not None and len(uv) == len(mesh.vertices)


def _has_texture(mesh: trimesh.Trimesh) -> bool:
    m = getattr(mesh.visual, "material", None)
    if m is None:
        return False
    return getattr(m, "baseColorTexture", None) is not None or getattr(m, "image", None) is not None


def _ensure_named_material(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    """Make sure the mesh carries a PBR material named after its part (keeps textures if present)."""
    mesh = mesh.copy()
    v = mesh.visual
    if isinstance(v, trimesh.visual.TextureVisuals) and v.material is not None:
        mat = v.material
        if isinstance(mat, SimpleMaterial):
            mat = mat.to_pbr()
        mat = mat.copy() if hasattr(mat, "copy") else mat
        mat.name = name
        mesh.visual = trimesh.visual.TextureVisuals(uv=v.uv, material=mat)
    else:
        col = _material_color(mesh) or [0.7, 0.7, 0.7]
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=None, material=PBRMaterial(name=name, baseColorFactor=[int(c * 255) for c in col] + [255],
                                          metallicFactor=0.0, roughnessFactor=0.5))
    return mesh


# ------------------------------------------------------------------------------------- import
def converted_path(src: Path) -> Path:
    """Where the GLB converted from an FBX/.blend upload is stored."""
    return src.with_suffix(".converted.glb")


def convert_with_blender(src: Path, dst: Path, timeout: int = 300) -> None:
    """Convert FBX/.blend to GLB with a headless Blender pass (``blender/convert_to_glb.py``)."""
    res = subprocess.run(blenderproc_run("convert_to_glb.py", str(src), str(dst)), env=blender_env(),
                         capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0 or not dst.exists():
        raise RuntimeError("Blender conversion failed:\n" + (res.stdout[-2000:] + res.stderr[-2000:]))



def _scene_parts(scene: trimesh.Scene) -> list[tuple[str, trimesh.Trimesh]]:
    parts = []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        geom = scene.geometry[gname]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        m = geom.copy()
        m.apply_transform(T)
        parts.append((str(node), m))
    return parts


def import_source(path: Path, split_components: bool = False) -> list[tuple[str, trimesh.Trimesh]]:
    """Load a mesh file and return its parts as (name, mesh) in the source frame/units."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type {ext}. Supported: {', '.join(sorted(SUPPORTED))}")
    if ext in NEEDS_BLENDER:
        glb = converted_path(path)
        if not glb.exists():  # may have been converted beforehand (e.g. by `itaca-datagen convert`)
            convert_with_blender(path, glb)
        path, ext = glb, ".glb"
    kwargs = {}
    if ext == ".obj":
        kwargs = {"split_objects": True, "split_groups": True, "group_material": False}
    loaded = trimesh.load(str(path), force=None, process=False, **kwargs)
    if isinstance(loaded, trimesh.Scene):
        parts = _scene_parts(loaded)
    elif isinstance(loaded, trimesh.Trimesh):
        parts = [(path.stem, loaded)]
    else:
        raise ValueError("File does not contain a triangle mesh")
    if not parts:
        raise ValueError("No mesh geometry found in file")
    if split_components:
        out = []
        for name, m in parts:
            comps = m.split(only_watertight=False)
            if len(comps) <= 1:
                out.append((name, m))
            else:
                out += [(f"{name}_{i}", c) for i, c in enumerate(comps)]
        parts = out
    # unique, clean names
    seen: dict[str, int] = {}
    named = []
    for name, m in parts:
        base = _dedupe_name(slug(name.split("/")[-1]))
        n = seen.get(base, 0)
        seen[base] = n + 1
        named.append((base if n == 0 else f"{base}_{n}", m))
    return named


def _dedupe_name(name: str) -> str:
    """trimesh names OBJ geometry '<object>_<group>'; collapse 'body_body' -> 'body'."""
    half = len(name) // 2
    if len(name) % 2 == 1 and name[half] == "_" and name[:half] == name[half + 1:]:
        return name[:half]
    return name


def save_parts(parts: list[tuple[str, trimesh.Trimesh]], dst: Path) -> None:
    scene = trimesh.Scene()
    for pid, m in parts:
        scene.add_geometry(_ensure_named_material(m, pid), geom_name=pid, node_name=pid)
    dst.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(dst), include_normals=True)


def load_parts(src: Path) -> list[tuple[str, trimesh.Trimesh]]:
    scene = trimesh.load(str(src), force="scene", process=False)
    return _scene_parts(scene)


# ----------------------------------------------------------------------------- canonical model
def canonical_transform(spec: ObjectSpec, parts: list[tuple[str, trimesh.Trimesh]]) -> np.ndarray:
    """4x4 transform source frame -> canonical frame (Z-up metres, recentred)."""
    S = UNIT_SCALE[spec.units]
    R = axis_rotation(spec.up_axis, spec.front_axis)
    T = np.eye(4)
    T[:3, :3] = R * S
    allv = np.vstack([m.vertices for _, m in parts]) @ T[:3, :3].T
    lo, hi = allv.min(0), allv.max(0)
    if spec.recenter == "bbox_center":
        T[:3, 3] = -(lo + hi) / 2
    elif spec.recenter == "bottom_center":
        T[:3, 3] = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return T


def build_canonical(spec: ObjectSpec, obj_dir: Path, rel_dir: str, compute_stable: bool = True) -> ObjectSpec:
    """(Re)build model.glb and all derived data for an object. Returns the updated spec."""
    parts = load_parts(obj_dir / "source_parts.glb")
    T = canonical_transform(spec, parts)
    canon: list[tuple[str, trimesh.Trimesh]] = []
    for pid, m in parts:
        c = m.copy()
        c.apply_transform(T)
        canon.append((pid, c))
    merged = trimesh.util.concatenate([m for _, m in canon])

    # model.glb in glTF convention (Y-up)
    scene = trimesh.Scene()
    for pid, m in canon:
        y = m.copy()
        y.apply_transform(ZUP_TO_YUP)
        scene.add_geometry(_ensure_named_material(y, pid), geom_name=pid, node_name=pid)
    scene.export(str(obj_dir / "model.glb"), include_normals=True)

    total_faces = int(sum(len(m.faces) for _, m in canon))
    preview = obj_dir / "model_preview.glb"
    if total_faces > PREVIEW_FACE_LIMIT:
        _write_decimated_preview(canon, preview, PREVIEW_FACE_LIMIT)
    elif preview.exists():
        preview.unlink()

    lo, hi = merged.bounds
    spec.bbox_min = tuple(float(x) for x in lo)
    spec.bbox_max = tuple(float(x) for x in hi)
    spec.dimensions = tuple(float(x) for x in (hi - lo))
    spec.face_count = total_faces
    spec.hull_points = [tuple(map(float, p)) for p in hull_points(merged)]
    spec.model_file = f"{rel_dir}/model.glb"

    # parts metadata (keep user edits)
    old = {p.id: p for p in spec.parts}
    new_parts = []
    for pid, m in canon:
        p = old.get(pid) or PartSpec(id=pid, name=pid.replace("_", " "))
        p.face_count = int(len(m.faces))
        p.has_uv = _has_uv(m)
        col = _material_color(m)
        p.original_color = "#" + "".join(f"{int(round(c * 255)):02x}" for c in col) if col else None
        if pid not in old and col:
            p.material.base_color = p.original_color
        new_parts.append(p)
    spec.parts = new_parts
    spec.checks = mesh_checks(canon, merged, obj_dir)
    if compute_stable:
        spec.stable_poses = stable_poses(merged)
        render_stable_thumbnails(canon, spec.stable_poses, obj_dir)
    render_thumbnail(canon, obj_dir / "thumb.png")
    return spec


def _write_decimated_preview(canon, dst: Path, limit: int) -> None:
    try:
        import fast_simplification
    except ImportError:
        return
    total = sum(len(m.faces) for _, m in canon)
    ratio = 1.0 - limit / total
    scene = trimesh.Scene()
    for pid, m in canon:
        v, f = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32),
                                            target_reduction=float(ratio))
        d = trimesh.Trimesh(v, f, process=False)
        d.apply_transform(ZUP_TO_YUP)
        d.visual = _ensure_named_material(m, pid).visual if not _has_uv(m) else trimesh.visual.TextureVisuals(
            material=PBRMaterial(name=pid, baseColorFactor=[180, 180, 180, 255]))
        scene.add_geometry(_ensure_named_material(d, pid), geom_name=pid, node_name=pid)
    scene.export(str(dst), include_normals=True)


def hull_points(mesh: trimesh.Trimesh, max_points: int = 256) -> np.ndarray:
    try:
        pts = mesh.convex_hull.vertices
    except Exception:
        pts = mesh.vertices
    pts = np.asarray(pts)
    if len(pts) > max_points:
        # farthest-point subsampling keeps the extremes
        idx = [int(np.argmax(pts[:, 2])), int(np.argmin(pts[:, 2]))]
        d = np.min(np.linalg.norm(pts[:, None, :] - pts[idx][None], axis=2), axis=1)
        while len(idx) < max_points:
            i = int(np.argmax(d))
            idx.append(i)
            d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
        pts = pts[idx]
    return pts


def stable_poses(mesh: trimesh.Trimesh, min_prob: float = 0.01, max_poses: int = 12) -> list[StablePose]:
    try:
        hull = mesh.convex_hull
        com = mesh.center_mass if mesh.is_watertight and mesh.volume > 0 else hull.center_mass
        transforms, probs = trimesh.poses.compute_stable_poses(hull, center_mass=com, n_samples=1)
    except Exception:
        return []
    out = []
    for T, p in sorted(zip(transforms, probs, strict=False), key=lambda x: -x[1]):
        if p < min_prob or len(out) >= max_poses:
            continue
        out.append(StablePose(transform=np.asarray(T).tolist(), probability=float(p)))
    total = sum(s.probability for s in out) or 1.0
    for s in out:
        s.probability /= total
    return out


def mesh_checks(canon, merged: trimesh.Trimesh, obj_dir: Path) -> list[MeshCheck]:
    checks: list[MeshCheck] = []
    if not merged.is_watertight:
        checks.append(MeshCheck(level="warning", code="non_manifold",
                                message="Mesh is not watertight (open edges / non-manifold). Physics and stable "
                                        "poses use the convex hull, so this is usually fine."))
    if not merged.is_winding_consistent:
        checks.append(MeshCheck(level="warning", code="winding",
                                message="Inconsistent face winding: some normals are probably flipped."))
    elif merged.is_watertight and merged.volume < 0:
        checks.append(MeshCheck(level="warning", code="flipped_normals",
                                message="All normals point inwards (negative volume). Use 'Fix normals'."))
    n = len(merged.faces)
    if n > PREVIEW_FACE_LIMIT:
        checks.append(MeshCheck(level="warning", code="high_poly",
                                message=f"{n:,} faces — the browser uses a decimated preview; rendering uses "
                                        "the full mesh."))
    no_uv = [pid for pid, m in canon if not _has_uv(m)]
    if no_uv:
        checks.append(MeshCheck(level="info", code="no_uv",
                                message=f"Parts without UVs: {', '.join(no_uv)}. Textures on these parts will use "
                                        f"automatic (smart) UV projection."))
    src_obj = [p for p in obj_dir.iterdir() if p.suffix.lower() == ".obj" and p.name.startswith("source")]
    if src_obj:
        try:
            txt = src_obj[0].read_text(errors="ignore")
            if "\nvn " not in txt:
                checks.append(MeshCheck(level="info", code="no_normals",
                                        message="Source OBJ has no vertex normals; they are computed automatically."))
        except OSError:
            pass
    ext = merged.extents
    if ext.max() > 5:
        checks.append(MeshCheck(level="warning", code="large",
                                message=f"Object is {ext.max():.2f} m large — check units."))
    if ext.max() < 0.005:
        checks.append(MeshCheck(level="warning", code="small",
                                message=f"Object is only {ext.max() * 1000:.1f} mm — check units."))
    return checks


def fix_normals(obj_dir: Path) -> None:
    parts = load_parts(obj_dir / "source_parts.glb")
    fixed = []
    for pid, m in parts:
        m = m.copy()
        m.fix_normals()
        fixed.append((pid, m))
    save_parts(fixed, obj_dir / "source_parts.glb")


# ------------------------------------------------------------------------------------ part ops
def merge_parts(obj_dir: Path, part_ids: list[str], new_id: str) -> None:
    """Merge the given parts into one part ``new_id`` (material of the first, UVs kept if all parts have them)."""
    parts = load_parts(obj_dir / "source_parts.glb")
    have = [pid for pid, _ in parts]
    missing = [p for p in part_ids if p not in have]
    if missing:
        raise ValueError(f"Parts not found in the mesh: {', '.join(missing)} (the part list is out of date; "
                         "reload the page)")
    sel = [m for pid, m in parts if pid in part_ids]
    if len(sel) < 2:
        raise ValueError("Select at least two parts to merge")
    if new_id in have and new_id not in part_ids:
        raise ValueError(f"A part named '{new_id}' already exists; choose another name")
    first_visual = _ensure_named_material(sel[0], new_id).visual.material
    uvs = [getattr(m.visual, "uv", None) for m in sel]
    keep_uv = all(uv is not None and len(uv) == len(m.vertices) for uv, m in zip(uvs, sel, strict=True))
    merged = trimesh.util.concatenate([trimesh.Trimesh(m.vertices, m.faces, process=False) for m in sel])
    merged.visual = trimesh.visual.TextureVisuals(uv=np.vstack(uvs) if keep_uv else None, material=first_visual)
    out, done = [], False
    for pid, m in parts:
        if pid in part_ids:
            if not done:
                out.append((new_id, merged))
                done = True
        else:
            out.append((pid, m))
    save_parts(out, obj_dir / "source_parts.glb")


def split_part(obj_dir: Path, part_id: str) -> list[str]:
    parts = load_parts(obj_dir / "source_parts.glb")
    out, new_ids = [], []
    for pid, m in parts:
        if pid != part_id:
            out.append((pid, m))
            continue
        comps = m.split(only_watertight=False)
        if len(comps) <= 1:
            raise ValueError("Part has a single connected component")
        for i, c in enumerate(comps):
            nid = f"{pid}_{i}"
            new_ids.append(nid)
            out.append((nid, c))
    save_parts(out, obj_dir / "source_parts.glb")
    return new_ids


# ------------------------------------------------------------------------------------- thumbnails
def _raster(parts: list[tuple[str, trimesh.Trimesh]], R: np.ndarray, size: int = 256,
            bg=(24, 26, 32, 255)) -> Image.Image:
    """Tiny painter's-algorithm renderer (flat Lambert shading) for thumbnails without OpenGL."""
    tris, cols = [], []
    for _, m in parts:
        if len(m.faces) > 6000:
            idx = np.random.default_rng(0).choice(len(m.faces), 6000, replace=False)
            faces = m.faces[idx]
        else:
            faces = m.faces
        col = _material_color(m) or [0.7, 0.7, 0.7]
        tris.append(m.vertices[faces] @ R.T)
        cols.append(np.tile(col, (len(faces), 1)))
    if not tris:
        return Image.new("RGBA", (size, size), bg)
    tri = np.concatenate(tris)
    col = np.concatenate(cols)
    pts = tri.reshape(-1, 3)
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    scale = 0.85 * size / max(hi - lo).max() if max(hi - lo) > 0 else 1
    center = (lo + hi) / 2
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    order = np.argsort(tri[:, :, 2].mean(1))  # far (low z) first; view looks down -z
    img = Image.new("RGBA", (size, size), bg)
    draw = ImageDraw.Draw(img)
    for i in order:
        xy = (tri[i, :, :2] - center) * scale
        poly = [(size / 2 + x, size / 2 - y) for x, y in xy]
        c = tuple(int(255 * min(1, v * shade[i])) for v in col[i]) + (255,)
        draw.polygon(poly, fill=c)
    return img


def view_rotation(elev_deg: float = 20, azim_deg: float = -35) -> np.ndarray:
    """World(Z-up) -> view(x right, y up, z towards viewer) rotation for a camera at elev/azim."""
    a, e = math.radians(azim_deg), math.radians(elev_deg)
    Rz = np.array([[math.cos(-a), -math.sin(-a), 0], [math.sin(-a), math.cos(-a), 0], [0, 0, 1]])
    to_view = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # look along +Y: x->x, z->y, -y->z
    Rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return Rx @ to_view @ Rz


def render_thumbnail(canon, dst: Path, size: int = 256) -> None:
    _raster(canon, view_rotation(), size).save(dst)


def render_stable_thumbnails(canon, poses: list[StablePose], obj_dir: Path) -> None:
    for old in obj_dir.glob("stable_*.png"):
        old.unlink()
    V = view_rotation(15, -30)
    for k, sp in enumerate(poses):
        T = np.asarray(sp.transform)
        posed = []
        for pid, m in canon:
            c = m.copy()
            c.apply_transform(T)
            posed.append((pid, c))
        img = _raster(posed, V, 160)
        # ground line
        d = ImageDraw.Draw(img)
        d.line([(8, 150), (152, 150)], fill=(90, 100, 120, 255), width=1)
        img.save(obj_dir / f"stable_{k}.png")


def material_sphere(color_hex: str, metallic: float, roughness: float, size: int = 96,
                    transmission: float = 0.0, emission: float = 0.0) -> bytes:
    """Analytic shaded sphere PNG used for material preset thumbnails."""
    c = np.array([int(color_hex[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    r2 = xx**2 + yy**2
    mask = r2 <= 1
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    n = np.stack([xx, -yy, nz], -1)
    l = np.array([-0.4, 0.6, 0.7])
    l /= np.linalg.norm(l)
    v = np.array([0, 0, 1.0])
    h = (l + v) / np.linalg.norm(l + v)
    ndl = np.clip(n @ l, 0, 1)
    shin = 2 + (1 - roughness) ** 2 * 200
    spec = np.clip(n @ h, 0, 1) ** shin * (0.04 + 0.96 * metallic) * (1.5 - roughness)
    diff = (1 - metallic) * (0.15 + 0.85 * ndl)
    # fake environment reflection (bright sky above, dark floor), blurred by roughness
    refl_dir_y = 2 * nz * n[..., 1]  # y-component of the reflection vector for view (0,0,1)
    sky = np.clip(0.5 + 0.5 * refl_dir_y, 0, 1)
    env = 0.3 + 0.7 * sky ** (1 + 3 * (1 - roughness))
    fres = 0.04 + 0.96 * (1 - nz) ** 5
    refl = metallic * c[None, None] * env[..., None] + (1 - metallic) * (fres * env * (1 - roughness))[..., None]
    col = c[None, None] * diff[..., None] + refl + (c * metallic + (1 - metallic))[None, None] * spec[..., None]
    if transmission > 0:
        tint = np.array([0.85, 0.9, 0.95]) * (1 - nz[..., None] * 0.5)
        col = col * (1 - 0.6 * transmission) + 0.6 * transmission * tint
    if emission > 0:
        col = np.clip(c[None, None] * (0.8 + 0.4 * nz[..., None]), 0, 1)
    img = np.zeros((size, size, 4), np.uint8)
    img[..., :3] = np.clip(col * 255, 0, 255)
    img[..., 3] = mask * 255
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------------- creation
def create_object(upload: Path, obj_dir: Path, rel_dir: str, name: str | None = None,
                  class_id: int = 1, split_components: bool = False) -> ObjectSpec:
    """Import an uploaded file into ``obj_dir`` and return a fully populated ObjectSpec."""
    ext = upload.suffix.lower()
    parts = import_source(upload, split_components=split_components)
    save_parts(parts, obj_dir / "source_parts.glb")
    up, front = default_up(ext)
    allv = np.vstack([m.vertices for _, m in parts])
    extent = float((allv.max(0) - allv.min(0)).max())
    oid = uuid.uuid4().hex[:8]
    nm = name or upload.stem
    spec = ObjectSpec(id=oid, name=nm, class_id=class_id, class_name=slug(nm), source_file=f"{rel_dir}/{upload.name}",
                      units=guess_units(extent), up_axis=up, front_axis=front)
    return build_canonical(spec, obj_dir, rel_dir)


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2))
