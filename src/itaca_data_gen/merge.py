"""Post-processing of a finished full job: assemble BOP and COCO datasets, write dataset_info.json.

Output layout (``data/jobs/<jid>/output``)::

    frames/<scene>_<frame>_rgb.png|jpg, _depth.png (uint16 mm), _inst.png, _class.png, _meta.json, ...
    bop/<name>/{camera.json, models/, train_pbr/<scene>/, val_pbr/<scene>/}
    coco/instances_train.json, coco/instances_val.json   (file_name relative to output/)
    hdf5/<scene>/<frame>.hdf5
    dataset_info.json
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import trimesh
from pycocotools import mask as mask_utils

from itaca_data_gen import gt
from itaca_data_gen.projects import project_dir
from itaca_data_gen.schema import Project

FORMAT_VERSION = 1  # of the dataset contract in docs/dataset_format.md


def split_of(scene: int, num_scenes: int, val_fraction: float) -> str:
    """Deterministic split: the last ceil(val_fraction * N) scenes are validation."""
    n_val = int(np.ceil(val_fraction * num_scenes)) if val_fraction > 0 and num_scenes > 1 else 0
    return "val" if scene >= num_scenes - n_val else "train"


def merge_outputs(jdir: Path, models_root: Path | None = None) -> dict:
    """Assemble BOP / COCO from ``<jdir>/output`` and write ``dataset_info.json``.

    ``jdir/job.json`` is a Project (job folders) or a JobConfig (standalone exports). Object models are read
    from ``models_root`` (default: the project folder).
    """
    data = json.loads((jdir / "job.json").read_text())
    project = Project.model_validate(data.get("project", data))
    models_root = models_root or project_dir(project.id)
    out = jdir / "output"
    ds = project.output.dataset
    n = ds.num_scenes
    metas = sorted((out / "frames").glob("*_meta.json"))
    info: dict = {"name": ds.name, "frames": len(metas), "scenes": n, "formats": project.output.formats,
                  "classes": sorted(gt.classes(project.model_dump()).items())}
    if "bop" in project.output.formats:
        info["bop"] = _merge_bop(project, out, n, ds.val_fraction, models_root)
    if "coco" in project.output.formats:
        info["coco"] = _write_coco(project, out, metas, n, ds.val_fraction)
    (out / "dataset_info.json").write_text(json.dumps(info, indent=1, default=list))
    return info


def _merge_bop(project: Project, out: Path, n: int, val_fraction: float, models_root: Path) -> dict:
    name = project.output.dataset.name
    parts = out / "bop_parts"
    dst = out / "bop" / name
    dst.mkdir(parents=True, exist_ok=True)
    chunks = 0
    if parts.exists():
        for sdir in sorted(parts.iterdir()):
            scene = int(sdir.name.split("_")[0])
            src = sdir / name
            if (src / "camera.json").exists() and not (dst / "camera.json").exists():
                shutil.copy(src / "camera.json", dst / "camera.json")
            split = split_of(scene, n, val_fraction)
            for chunk in sorted((src / "train_pbr").glob("*")):
                target = dst / f"{split}_pbr" / f"{scene:06d}"
                if target.exists():
                    shutil.rmtree(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(chunk), str(target))
                chunks += 1
        shutil.rmtree(parts)
    _write_bop_models(project, dst / "models", models_root)
    info = write_bop_info(project, dst)
    return {"path": f"bop/{name}", "chunks": chunks, "masks": info["masks"]}


def write_bop_info(project: Project, root: Path) -> dict:
    """``<bop>/dataset_info.json``: the part of the dataset contract that BOP itself has no place for
    (class names, split sizes, whether visibility masks exist). See docs/dataset_format.md."""
    scenes = sorted(root.glob("*_pbr/*/scene_gt.json"))
    splits: dict[str, int] = {}
    for sg in scenes:
        splits[sg.parent.parent.name] = splits.get(sg.parent.parent.name, 0) + len(json.loads(sg.read_text()))
    info = {
        "format": "bop",
        "format_version": FORMAT_VERSION,
        "name": project.output.dataset.name,
        "classes": {str(k): v for k, v in gt.classes(project.model_dump()).items()},
        "splits": splits,
        "masks": bool(scenes) and all((sg.parent / "mask_visib").is_dir() for sg in scenes),
        "depth_unit": "depth PNG value x scene_camera depth_scale = mm",
        "pose_unit": "mm",
    }
    (root / "dataset_info.json").write_text(json.dumps(info, indent=1))
    return info


def _model_mesh(path: Path, parts: list[str] | None) -> trimesh.Trimesh:
    """The canonical model (model.glb, one node per part), or only the given parts of it."""
    scene = trimesh.load(str(path), force="scene")
    meshes = []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname]
        if isinstance(g, trimesh.Trimesh) and (parts is None or str(node) in parts):
            meshes.append(g.copy().apply_transform(T))
    if not meshes:
        raise ValueError(f"{path}: none of the parts {parts} found")
    return trimesh.util.concatenate(meshes)


def _write_bop_models(project: Project, models: Path, models_root: Path) -> None:
    """BOP object models: obj_<id>.ply in millimetres + models_info.json. With GT groups, obj_<id> is the group's
    class and its model the group's parts (same object frame, so poses are the object's)."""
    models.mkdir(parents=True, exist_ok=True)
    info = {}
    pd = project.model_dump()
    for o in project.objects:
        if not o.include:
            continue
        for e in gt.entries(pd, o.model_dump()):
            if str(e["class_id"]) in info:
                continue
            mesh = _model_mesh(models_root / o.model_file, e["parts"])
            mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))  # Y-up -> Z-up
            mesh.apply_scale(1000.0)
            plain = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
            plain.export(str(models / f"obj_{e['class_id']:06d}.ply"))
            lo, hi = plain.bounds
            try:
                hull = plain.convex_hull.vertices
                from scipy.spatial.distance import pdist
                diameter = float(pdist(hull).max())
            except Exception:
                diameter = float(np.linalg.norm(hi - lo))
            info[str(e["class_id"])] = {"diameter": diameter, "min_x": float(lo[0]), "min_y": float(lo[1]),
                                        "min_z": float(lo[2]), "size_x": float(hi[0] - lo[0]),
                                        "size_y": float(hi[1] - lo[1]), "size_z": float(hi[2] - lo[2])}
    (models / "models_info.json").write_text(json.dumps(info, indent=1))


def _write_coco(project: Project, out: Path, metas: list[Path], n: int, val_fraction: float) -> dict:
    cats = {k: {"id": k, "name": v, "supercategory": "object"} for k, v in gt.classes(project.model_dump()).items()}
    data = {s: {"info": {"description": f"{project.output.dataset.name} ({s})", "version": "1.0"},
                "licenses": [], "images": [], "annotations": [], "categories": list(cats.values())}
            for s in ("train", "val")}
    ann_id = 1
    for img_id, mp in enumerate(metas, start=1):
        meta = json.loads(mp.read_text())
        split = split_of(meta["scene"], n, val_fraction)
        d = data[split]
        stem = mp.name[:-len("_meta.json")]
        d["images"].append({"id": img_id, "file_name": f"frames/{meta['rgb']}", "width": meta["width"],
                            "height": meta["height"], "scene": meta["scene"], "frame": meta["frame"]})
        inst = cv2.imread(str(mp.parent / f"{stem}_inst.png"), cv2.IMREAD_UNCHANGED)
        if inst is None:
            continue
        for o in meta["objects"]:
            # box: the runner's bbox_2d follows the parts selected for boxes (may differ from the mask parts)
            box = o.get("bbox_2d")
            if "group" in o:  # GT group: its own mask (groups overlap, so _inst.png cannot hold them)
                if "mask_rle" in o:
                    rle = mask_utils.frPyObjects(o["mask_rle"], *o["mask_rle"]["size"])
                    area = int(mask_utils.area(rle))
                else:
                    rle, area = None, int(box[2] * box[3]) if box else 0
            else:
                m = (inst == o["instance"]).astype(np.uint8)
                area = int(m.sum())
                rle = mask_utils.encode(np.asfortranarray(m))
            if area == 0 and not (box and box[2] > 0):
                continue
            if rle is None and box is None:
                continue
            if rle is not None:
                rle["counts"] = rle["counts"].decode("ascii")
            x, y, w, h = [float(v) for v in (box if box is not None else mask_utils.toBbox(rle))]
            ann = {"id": ann_id, "image_id": img_id, "category_id": o["class_id"],
                   "segmentation": rle if rle is not None else [], "area": area, "bbox": [x, y, w, h],
                   "iscrowd": 0, "visib_fract": o.get("visib_fract")}
            if "group" in o:
                ann["group"] = o["group"]
            obb = o.get("bbox_2d_oriented")
            if obb:
                # non-standard COCO extension: rotated box [cx, cy, w, h, angle_deg] + its 4 corners (x1,y1,...)
                ann["bbox_oriented"] = [*obb["center"], *obb["size"], obb["angle"]]
                ann["bbox_oriented_corners"] = [v for c in obb["corners"] for v in c]
            d["annotations"].append(ann)
            ann_id += 1
    (out / "coco").mkdir(exist_ok=True)
    res = {}
    for s, d in data.items():
        if not d["images"]:
            continue
        (out / "coco" / f"instances_{s}.json").write_text(json.dumps(d))
        res[s] = {"images": len(d["images"]), "annotations": len(d["annotations"])}
    return res


def dataset_stats(out: Path) -> dict:
    """Statistics for the dataset viewer: per-class counts, visibility histogram, camera distribution."""
    metas = sorted((out / "frames").glob("*_meta.json"))
    per_class: dict = {}
    vis: list[float] = []
    dist, elev, azim = [], [], []
    for mp in metas:
        m = json.loads(mp.read_text())
        for o in m["objects"]:
            c = per_class.setdefault(o["class_name"], {"class_id": o["class_id"], "instances": 0, "visible": 0})
            c["instances"] += 1
            if o.get("visible_pixels", 0) > 0:
                c["visible"] += 1
            vis.append(o.get("visib_fract", 0.0))
        cam = m.get("camera", {})
        if cam.get("distance") is not None:
            dist.append(cam["distance"])
        if cam.get("elevation") is not None:
            elev.append(cam["elevation"])
        if cam.get("azimuth") is not None:
            azim.append(cam["azimuth"])

    def hist(v, bins, rng):
        if not v:
            return {"edges": [], "counts": []}
        c, e = np.histogram(v, bins=bins, range=rng)
        return {"edges": [float(x) for x in e], "counts": [int(x) for x in c]}

    return {"frames": len(metas), "per_class": per_class,
            "visibility": hist(vis, 10, (0, 1)),
            "distance": hist(dist, 12, (min(dist), max(dist) + 1e-6) if dist else None),
            "elevation": hist(elev, 12, (-90, 90)), "azimuth": hist(azim, 12, (-180, 180))}
