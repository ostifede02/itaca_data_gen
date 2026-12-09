"""Ground-truth groups: which annotations each object instance produces.

By default an object is annotated as a whole: one entry per instance, with the object's class, and the parts
counted for masks / 2D boxes / oriented boxes chosen by ``output.part_filters``. An object with
``output.gt_groups`` instead produces one entry per group and instance: each group has its own class and its
own parts (``None`` = the entire object), so e.g. the entire object, two solids together and one solid alone
become three classes, each with its own mask and boxes.

Works on plain project dicts (``Project.model_dump()``) and needs only numpy: it also runs inside
Blender's Python (``blender/render_job.py``).
"""
from __future__ import annotations

import numpy as np

KINDS = ("segmentation", "bbox", "bbox_oriented")  #: per-group outputs: mask, 2D box, oriented 2D box


def part_filter(project: dict, obj_id: str) -> dict:
    """``{kind: [part ids] | None}`` of an object annotated as a whole (None = all parts)."""
    pf = (project["output"].get("part_filters") or {}).get(obj_id) or {}
    out = {k: pf.get(k) for k in KINDS}
    if "bbox_oriented" not in pf:  # projects from before the separate oriented-box selection
        out["bbox_oriented"] = out["bbox"]
    return out


def object_groups(project: dict, obj: dict) -> list[dict] | None:
    """The GT groups of an object (dicts with name, class_id, class_name, parts and one bool per kind), or None
    when the object is annotated as a whole."""
    groups = (project["output"].get("gt_groups") or {}).get(obj["id"])
    return [dict(g) for g in groups] if groups else None


def entries(project: dict, obj: dict) -> list[dict]:
    """What one instance of ``obj`` is annotated as: a list of entries ``{group, class_id, class_name, parts,
    kinds}``. ``group`` is None for an object annotated as a whole. ``parts`` (None = all) is what the entry
    stands for (its BOP model, mask and pose); ``kinds`` maps each output the entry produces (mask, 2D box,
    oriented box) to the parts it covers."""
    groups = object_groups(project, obj)
    if groups is None:
        return [{"group": None, "class_id": int(obj["class_id"]), "class_name": obj["class_name"],
                 "parts": None, "kinds": part_filter(project, obj["id"])}]
    return [{"group": g["name"], "class_id": int(g["class_id"]), "class_name": g["class_name"],
             "parts": g.get("parts"), "kinds": {k: g.get("parts") for k in KINDS if g.get(k, True)}}
            for g in groups]


def classes(project: dict) -> dict[int, str]:
    """Class id -> name of everything annotated (included objects and their groups), first name wins."""
    out: dict[int, str] = {}
    for o in project["objects"]:
        if o["include"]:
            for e in entries(project, o):
                out.setdefault(e["class_id"], e["class_name"])
    return dict(sorted(out.items()))


def uses_groups(project: dict) -> bool:
    return any(o["include"] and object_groups(project, o) for o in project["objects"])


def mask_to_rle(mask: np.ndarray) -> dict:
    """Uncompressed COCO RLE (column-major run lengths, starting with a run of zeros) of a binary mask."""
    h, w = mask.shape
    flat = np.asarray(mask, bool).flatten(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0]:
        counts = [0, *counts]
    return {"size": [int(h), int(w)], "counts": [int(c) for c in counts]}
