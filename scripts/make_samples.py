"""Generate the procedural sample objects used by the demo project.

Creates, in ``src/itaca_data_gen/samples/``:

* ``spray_bottle.obj/.mtl`` - six named parts (body, label, neck, trigger_head, trigger, nozzle),
  one group + material per part.
* ``screwdriver.glb`` - handle + metal shaft.

All objects are modelled in metres with +Z up and the origin at the bottom centre, then
written with the standard **+Y up** convention of OBJ/glTF (so the uploader's default
"Y up" guess is correct). Front of the bottle (nozzle) points to -Y in the Z-up frame,
which becomes +Z in the Y-up files.

Run: ``python scripts/make_samples.py``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

OUT = Path(__file__).resolve().parent.parent / "src" / "itaca_data_gen" / "samples"

# Z-up (Blender) -> Y-up (glTF/OBJ): (x, y, z) -> (x, z, -y)
ZUP_TO_YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)


def revolve(profile: list[tuple[float, float]], sections: int = 64) -> trimesh.Trimesh:
    """Revolve an (r, z) polyline around +Z. The profile should start and end on the axis."""
    mesh = trimesh.creation.revolve(np.asarray(profile, dtype=float), sections=sections)
    mesh.fix_normals()
    return mesh


def rounded_profile(points: list[tuple[float, float]], radius: float, segments: int = 6) -> list[tuple[float, float]]:
    """Round interior corners of a polyline with small circular fillets (simple chamfer subdivision)."""
    pts = np.asarray(points, dtype=float)
    out = [tuple(pts[0])]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        da, dc = a - b, c - b
        la, lc = np.linalg.norm(da), np.linalg.norm(dc)
        r = min(radius, la / 2, lc / 2)
        p0, p2 = b + da / la * r, b + dc / lc * r
        for t in np.linspace(0, 1, segments):  # quadratic Bezier through the corner
            p = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t**2 * p2
            out.append(tuple(p))
    out.append(tuple(pts[-1]))
    return out


def colored(mesh: trimesh.Trimesh, name: str, rgba: tuple[float, float, float, float],
            metallic: float = 0.0, roughness: float = 0.5) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=None,
        material=PBRMaterial(name=name, baseColorFactor=[int(c * 255) for c in rgba],
                             metallicFactor=metallic, roughnessFactor=roughness),
    )
    mesh.metadata["name"] = name
    return mesh


def cylinder_uv(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Assign simple cylindrical UVs (useful so textures can be applied to labels/handles)."""
    v = mesh.vertices
    u = (np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi)) + 0.5
    z = v[:, 2]
    w = (z - z.min()) / max(float(np.ptp(z)), 1e-9)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([u, w]), material=mesh.visual.material)
    return mesh


def spray_bottle() -> dict[str, trimesh.Trimesh]:
    body_profile = rounded_profile(
        [(0.0, 0.0), (0.040, 0.0), (0.040, 0.135), (0.016, 0.170), (0.0, 0.170)], radius=0.012)
    body = revolve(body_profile)
    # thin band: revolve a closed ring profile (tube wall 1 mm thick) around the body
    label = revolve([(0.0400, 0.035), (0.0410, 0.035), (0.0410, 0.105), (0.0400, 0.105)])
    neck = revolve(rounded_profile(
        [(0.0, 0.165), (0.0175, 0.165), (0.0175, 0.195), (0.0, 0.195)], radius=0.002))
    head = trimesh.creation.box(extents=[0.032, 0.075, 0.045])
    head.apply_translation([0.0, -0.016, 0.2175])
    nozzle = trimesh.creation.cylinder(radius=0.0065, height=0.016, sections=32)
    nozzle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    nozzle.apply_translation([0.0, -0.0615, 0.225])
    trigger = trimesh.creation.box(extents=[0.016, 0.012, 0.060])
    trigger.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-18), [1, 0, 0]))
    trigger.apply_translation([0.0, -0.040, 0.172])

    parts = {
        "body": colored(body, "body", (0.15, 0.45, 0.9, 0.6), roughness=0.25),
        "label": colored(label, "label", (0.95, 0.93, 0.85, 1.0), roughness=0.85),
        "neck": colored(neck, "neck", (0.95, 0.95, 0.95, 1.0), roughness=0.4),
        "trigger_head": colored(head, "trigger_head", (0.95, 0.95, 0.95, 1.0), roughness=0.4),
        "trigger": colored(trigger, "trigger", (0.95, 0.95, 0.95, 1.0), roughness=0.4),
        "nozzle": colored(nozzle, "nozzle", (0.95, 0.95, 0.95, 1.0), roughness=0.4),
    }
    parts["label"] = cylinder_uv(parts["label"])
    return parts


def screwdriver() -> dict[str, trimesh.Trimesh]:
    handle = revolve(rounded_profile(
        [(0.0, 0.0), (0.014, 0.0), (0.016, 0.030), (0.015, 0.085), (0.008, 0.105), (0.0, 0.105)],
        radius=0.004), sections=12)  # 12 sections -> faceted grip
    shaft = revolve([(0.0, 0.100), (0.0032, 0.100), (0.0032, 0.205), (0.0010, 0.215), (0.0, 0.215)], sections=32)
    return {
        "handle": cylinder_uv(colored(handle, "handle", (0.8, 0.08, 0.06, 1.0), roughness=0.7)),
        "shaft": colored(shaft, "shaft", (0.8, 0.8, 0.82, 1.0), metallic=1.0, roughness=0.15),
    }


def yup_scene(parts: dict[str, trimesh.Trimesh]) -> trimesh.Scene:
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        m = mesh.copy()
        m.apply_transform(ZUP_TO_YUP)
        scene.add_geometry(m, geom_name=name, node_name=name)
    return scene


def _obj_with_groups(scene: trimesh.Scene) -> tuple[str, str]:
    """Hand-written OBJ writer: guarantees one `o`/`g` + `usemtl` per part (portable across importers)."""
    lines = ["# itaca_data_gen sample object (metres, +Y up)", "mtllib {MTL}"]
    mtl_lines: list[str] = []
    v_off = vt_off = 1
    for name, mesh in scene.geometry.items():
        mat = mesh.visual.material
        rgba = np.asarray(getattr(mat, "baseColorFactor", [200, 200, 200, 255]), dtype=float) / 255.0
        mtl_lines += [f"newmtl {name}", f"Kd {rgba[0]:.4f} {rgba[1]:.4f} {rgba[2]:.4f}", f"d {rgba[3]:.4f}",
                      f"Pm {getattr(mat, 'metallicFactor', 0) or 0:.3f}",
                      f"Pr {getattr(mat, 'roughnessFactor', 0.5) or 0.5:.3f}", ""]
        lines += [f"o {name}", f"g {name}", f"usemtl {name}"]
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices]
        uv = getattr(mesh.visual, "uv", None)
        has_uv = uv is not None and len(uv) == len(mesh.vertices)
        if has_uv:
            lines += [f"vt {u:.6f} {w:.6f}" for u, w in uv]
        for f in mesh.faces:
            if has_uv:
                lines.append("f " + " ".join(f"{i + v_off}/{i + vt_off}" for i in f))
            else:
                lines.append("f " + " ".join(str(i + v_off) for i in f))
        v_off += len(mesh.vertices)
        if has_uv:
            vt_off += len(uv)
    return "\n".join(lines) + "\n", "\n".join(mtl_lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    obj_text, mtl = _obj_with_groups(yup_scene(spray_bottle()))  # one object/group + material per part
    (OUT / "spray_bottle.obj").write_text(obj_text.replace("{MTL}", "spray_bottle.mtl"))
    (OUT / "spray_bottle.mtl").write_text(mtl)
    yup_scene(screwdriver()).export(OUT / "screwdriver.glb", include_normals=True)
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:32s} {f.stat().st_size / 1024:8.1f} KiB")


if __name__ == "__main__":
    main()
