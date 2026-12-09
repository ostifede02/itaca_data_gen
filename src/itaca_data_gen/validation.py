"""Human-readable validation of a project before rendering."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from itaca_data_gen import gt, sampling
from itaca_data_gen.schema import Project


def _msg(level: str, section: str, message: str, field: str = "") -> dict:
    return {"level": level, "section": section, "field": field, "message": message}


def validate(p: Project, n_hdris: int, n_cc: int) -> list[dict]:
    out: list[dict] = []
    objs = [o for o in p.objects if o.include]
    sup = p.scene.support
    cam = p.camera

    # ---- objects
    if not objs:
        out.append(_msg("error", "objects", "No objects are included. Upload an object or enable one."))
    largest = max((max(o.dimensions) for o in objs), default=0.0)
    names_by_id: dict[int, set] = {}
    models_by_id: dict[int, set] = {}  # class id -> (object, parts) of GT groups using it
    pd = p.model_dump()
    for o in objs:
        for e in gt.entries(pd, o.model_dump()):
            names_by_id.setdefault(e["class_id"], set()).add(e["class_name"])
            if e["group"] is not None:
                models_by_id.setdefault(e["class_id"], set()).add(
                    (o.id, None if e["parts"] is None else tuple(sorted(e["parts"]))))
        if o.pose.mode in ("upright", "stable", "physics") and sup.type == "none":
            lvl = "error" if o.pose.mode == "physics" else "warning"
            out.append(_msg(lvl, "scene", f"'{o.name}' uses {o.pose.mode} pose mode but there is no support "
                                          f"surface{' — objects would fall forever' if lvl == 'error' else ''}.",
                            "scene.support.type"))
        if o.pose.mode == "stable" and not o.stable_poses:
            out.append(_msg("error", "scene", f"'{o.name}' uses stable poses but none were computed."))
        if o.pose.mode == "stable" and o.stable_poses and o.pose.stable_pose_ids and \
                not any(0 <= i < len(o.stable_poses) for i in o.pose.stable_pose_ids):
            out.append(_msg("error", "scene", f"'{o.name}': none of the selected stable poses exist."))
        groups = p.output.gt_groups.get(o.id)
        pf = p.output.part_filters.get(o.id)
        ids = {pt.id for pt in o.parts}
        if groups:
            seen: set = set()
            for g in groups:
                if g.name in seen:
                    out.append(_msg("warning", "output", f"'{o.name}': two GT groups are named '{g.name}'.",
                                    "output.gt_groups"))
                seen.add(g.name)
                if not (g.segmentation or g.bbox or g.bbox_oriented):
                    out.append(_msg("info", "output", f"'{o.name}' / {g.name}: the group writes no mask or 2D box "
                                                      "(only BOP ground truth).", "output.gt_groups"))
                if g.parts is None:
                    continue
                if not any(s in ids for s in g.parts):
                    out.append(_msg("error", "output", f"'{o.name}' / {g.name}: the GT group has no parts.",
                                    "output.gt_groups"))
                elif any(s not in ids for s in g.parts):
                    out.append(_msg("info", "output", f"'{o.name}' / {g.name}: some parts of the GT group no longer "
                                                      "exist (re-imported?) and are ignored.", "output.gt_groups"))
        elif pf:
            sels = (("segmentation", pf.segmentation), ("2D boxes", pf.bbox), ("oriented boxes", pf.bbox_oriented))
            for what, sel in sels:
                if sel is None:
                    continue
                if not any(s in ids for s in sel):
                    out.append(_msg("warning", "output", f"'{o.name}': no parts selected for {what} — it will have "
                                                         f"no {what} ground truth.", "output.part_filters"))
                elif any(s not in ids for s in sel):
                    out.append(_msg("info", "output", f"'{o.name}': some parts selected for {what} no longer "
                                                      f"exist (re-imported?) and are ignored.", "output.part_filters"))
        if max(o.dimensions) == 0:
            out.append(_msg("error", "objects", f"'{o.name}' has no geometry."))
        for part in o.parts:
            m = part.material
            textured = m.mode == "cc_texture" or m.base_color_texture or m.randomization.cc_texture.enabled
            if textured and not part.has_uv and not o.keep_original_materials:
                out.append(_msg("info", "materials", f"'{o.name}/{part.name}' gets a texture but has no UVs; "
                                                     "automatic smart UV projection will be used."))
            if (m.mode == "cc_texture" or m.randomization.cc_texture.enabled) and n_cc == 0:
                out.append(_msg("warning", "materials", f"'{o.name}/{part.name}' uses CC textures but none are "
                                                        "downloaded (Assets page)."))
        if o.pose.mode == "physics" and o.pose.physics.min_sim_time > o.pose.physics.max_sim_time:
            out.append(_msg("error", "scene", f"'{o.name}': physics min simulation time > max simulation time."))
    for cid, names in names_by_id.items():
        if len(names) > 1:
            out.append(_msg("warning", "objects", f"Class id {cid} is shared by different class names "
                                                  f"({', '.join(sorted(names))}). BOP uses one model per id.",
                            "objects.class_id"))
    for cid, models in models_by_id.items():
        if len(models) > 1:
            out.append(_msg("warning", "output", f"Class id {cid} is used by GT groups with different parts. BOP "
                                                 "keeps one model per id (the first group's).", "output.gt_groups"))

    # ---- fit on support
    if sup.type in ("plane", "box", "bin") and objs:
        area = sup.size_x * sup.size_y
        if sup.type == "bin":
            area = max(sup.size_x - 2 * sup.wall_thickness, 0) * max(sup.size_y - 2 * sup.wall_thickness, 0)
        need = 0.0
        for o in objs:
            if o.pose.mode in ("upright", "stable", "physics"):
                hull = np.asarray(o.hull_points or [[0, 0, 0]])
                r = float(np.linalg.norm(hull[:, :2], axis=1).max()) if o.pose.mode == "upright" else \
                    float(np.linalg.norm(hull, axis=1).max())
                need += o.instances.max * math.pi * r * r
        if need > 0.9 * area:
            out.append(_msg("warning", "scene", f"Too many objects for the {sup.type} size: the objects' footprints "
                                                f"(~{need:.3f} m²) exceed 90% of the usable area ({area:.3f} m²). "
                                                "Some instances will be skipped.", "scene.support.size_x"))
        if sup.type == "bin" and largest > 0 and min(sup.size_x, sup.size_y) - 2 * sup.wall_thickness < largest * 0.5:
            out.append(_msg("warning", "scene", "The bin interior is smaller than the objects."))

    # ---- background / assets
    bg = p.scene.background
    if bg.mode in ("hdri", "random_hdri") and n_hdris == 0:
        out.append(_msg("warning", "scene", "HDRI background selected but no HDRIs are downloaded — a solid colour "
                                            "will be used.", "scene.background.mode"))
    if sup.type != "none" and sup.material.mode in ("cc_texture", "random_cc_texture") and n_cc == 0:
        out.append(_msg("warning", "scene", "Support uses CC textures but none are downloaded — a random colour "
                                            "will be used."))
    if bg.mode == "composite" and (not bg.composite_folder or not Path(bg.composite_folder).is_dir()):
        out.append(_msg("error", "scene", "Composite background: the image folder does not exist.",
                        "scene.background.composite_folder"))
    if not p.lighting.lights and (not p.lighting.hdri_lighting or bg.mode in ("transparent",)) \
            and bg.mode not in ("hdri", "random_hdri"):
        out.append(_msg("warning", "lighting", "No light sources and no HDRI lighting — images may be dark."))

    # ---- camera
    if cam.mode == "shell":
        if largest > 0 and cam.distance.min < largest:
            out.append(_msg("warning", "camera", f"Camera minimum distance ({cam.distance.min:.2f} m) is smaller than "
                                                 f"the largest object ({largest:.2f} m); the camera may end up inside "
                                                 "or very close to objects.", "camera.distance"))
        for name, r in (("elevation", cam.elevation),):
            if r.min < -90 or r.max > 90:
                out.append(_msg("error", "camera", f"Camera {name} must be within [-90°, 90°].", f"camera.{name}"))
        if sup.type != "none" and cam.elevation.max <= 0:
            out.append(_msg("warning", "camera", "All camera elevations are below the support surface."))
        if cam.min_visible_objects > sum(o.instances.min for o in objs):
            out.append(_msg("warning", "camera", f"'Min visible objects' ({cam.min_visible_objects}) is larger than "
                                                 "the minimum number of object instances per scene.",
                            "camera.min_visible_objects"))
    if cam.mode == "fixed" and not cam.fixed_poses:
        out.append(_msg("error", "camera", "Fixed camera mode needs at least one pose."))
    intr = cam.intrinsics
    if intr.mode == "K":
        K = intr.K
        if not (0 < K[0][2] < intr.width and 0 < K[1][2] < intr.height):
            out.append(_msg("warning", "camera", "Principal point (cx, cy) lies outside the image.",
                            "camera.intrinsics.K"))
    K = sampling.intrinsics_to_K(intr.model_dump())
    hfov = math.degrees(2 * math.atan(intr.width / 2 / K[0][0]))
    if cam.mode == "shell" and largest > 0:
        size_px = largest / max(cam.distance.max, 1e-6) * K[0][0]
        if size_px < 12:
            out.append(_msg("warning", "camera", f"At the maximum distance the largest object is only ~{size_px:.0f} "
                                                 f"px wide (HFOV {hfov:.0f}°).", "camera.distance"))

    # ---- output
    o = p.output
    if not o.formats:
        out.append(_msg("error", "output", "Select at least one output format."))
    if "bop" in o.formats and not o.outputs.depth:
        out.append(_msg("info", "output", "BOP output always includes depth images."))
    if o.dataset.num_scenes == 1 and o.dataset.val_fraction > 0:
        out.append(_msg("info", "output", "With a single scene the validation split is empty."))
    if o.workers > 1 and o.dataset.num_scenes < o.workers:
        out.append(_msg("info", "output", f"Only {o.dataset.num_scenes} scene(s): fewer workers will be used."))
    px = intr.width * intr.height
    if px * o.quality.samples > 1920 * 1080 * 1024:
        out.append(_msg("info", "output", "High resolution × samples: rendering will be slow on CPU."))
    return out
