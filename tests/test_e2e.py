"""End-to-end: render 2 frames of the demo with Blender and validate files + annotations.

Run with:  pytest tests/test_e2e.py --e2e   (needs Blender: `blenderproc quickstart` once)
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def rendered(samples):
    from itaca_data_gen import assets, jobs
    from itaca_data_gen.demo import create_demo
    from itaca_data_gen.devices import probe_device
    from itaca_data_gen.settings import settings
    if not settings().index_file.exists():
        assets.build_index(thumbs=False)
    p = create_demo()
    p.output.dataset.num_scenes = 2  # two scenes: exercises the per-scene clean-up path
    p.camera.poses_per_scene = 1
    p.output.quality.samples = 16
    p.output.formats = ["bop", "coco", "hdf5", "png"]
    p.output.dataset.val_fraction = 0.5  # scene 1 -> val split
    p.output.outputs.bbox_2d_oriented = True
    jid = jobs.build_job(p, "full", device_info=probe_device())
    assert jobs.run_job(jid, echo=False)["state"] == "done", jobs.read_status(jid)
    return p, jobs.job_dir(jid) / "output"


def test_frame_files(rendered):
    p, out = rendered
    for f in range(2):  # (scene f, frame 0)
        stem = out / "frames" / f"{f:05d}_000"
        rgb = cv2.imread(f"{stem}_rgb.png")
        assert rgb is not None and rgb.shape == (480, 640, 3)
        assert rgb.std() > 5, "image should not be blank"
        depth = cv2.imread(f"{stem}_depth.png", cv2.IMREAD_UNCHANGED)
        assert depth.dtype == np.uint16 and (depth > 0).mean() > 0.5
        inst = cv2.imread(f"{stem}_inst.png", cv2.IMREAD_UNCHANGED)
        cls = cv2.imread(f"{stem}_class.png", cv2.IMREAD_UNCHANGED)
        meta = json.loads(Path(f"{stem}_meta.json").read_text())
        assert len(meta["objects"]) == 4  # 2 bottles + 2 screwdrivers
        visible = [o for o in meta["objects"] if o["visible_pixels"] > 0]
        assert visible, "at least one object must be visible"
        for o in meta["objects"]:
            m = inst == o["instance"]
            assert m.sum() == o["visible_pixels"]
            if m.any():
                assert set(np.unique(cls[m])) == {o["class_id"]}
                x, y, w, h = o["bbox_2d"]
                ys, xs = np.nonzero(m)
                assert (x, y, w, h) == (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
                assert 0 < o["visib_fract"] <= 1
                # oriented box: encloses the mask and is no larger than the axis-aligned box
                ob = o["bbox_2d_oriented"]
                assert ob["size"][0] >= ob["size"][1] > 0 and -90 <= ob["angle"] < 90
                assert ob["size"][0] * ob["size"][1] <= w * h + 1e-3
                poly = np.array(ob["corners"], np.float32)
                assert all(cv2.pointPolygonTest(poly, (float(px) + 0.5, float(py) + 0.5), True) >= -0.01
                           for px, py in zip(xs[::50], ys[::50], strict=False))
                assert o["bbox_2d_oriented_amodal"] is not None
            else:
                assert o["bbox_2d_oriented"] is None
            # 6D pose: projecting the object origin with K must land inside its amodal box (if in view)
            t = np.asarray(o["cam_t_m2c"])
            if t[2] > 0 and o["silhouette_pixels"] > 50:
                K = np.asarray(meta["K"])
                u, v = (K @ t)[:2] / t[2]
                bx, by, bw, bh = o["bbox_2d_amodal"]
                assert bx - 5 <= u <= bx + bw + 5 and by - 5 <= v <= by + bh + 5
        assert (out / "hdf5" / f"{f:05d}" / "0.hdf5").exists()


def test_coco_loads_with_pycocotools(rendered):
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    _, out = rendered
    assert (out / "coco" / "instances_val.json").exists()
    coco = COCO(str(out / "coco" / "instances_train.json"))
    assert len(coco.getImgIds()) == 1
    assert {c["name"] for c in coco.loadCats(coco.getCatIds())} == {"spray_bottle", "screwdriver"}
    anns = coco.loadAnns(coco.getAnnIds())
    assert anns
    for a in anns:
        m = coco.annToMask(a)
        assert m.sum() == a["area"]
        assert mask_utils.area(a["segmentation"]) == a["area"]
        assert len(a["bbox_oriented"]) == 5 and len(a["bbox_oriented_corners"]) == 8
        img = coco.loadImgs(a["image_id"])[0]
        assert (out / img["file_name"]).exists()


def test_bop_loads_with_bop_toolkit(rendered):
    bop = pytest.importorskip("bop_toolkit_lib.inout")
    p, out = rendered
    root = out / "bop" / p.output.dataset.name
    info = json.loads((root / "dataset_info.json").read_text())
    assert info["classes"] == {"1": "spray_bottle", "2": "screwdriver"} and info["masks"] is True
    assert info["splits"] == {"train_pbr": 1, "val_pbr": 1}
    cam = bop.load_json(str(root / "camera.json"))
    assert cam["width"] == 640 and cam["height"] == 480
    assert (root / "val_pbr" / "000001" / "scene_gt.json").exists()
    models_info = bop.load_json(str(root / "models" / "models_info.json"), keys_to_int=True)
    assert set(models_info) == {1, 2}
    for obj_id in models_info:
        model = bop.load_ply(str(root / "models" / f"obj_{obj_id:06d}.ply"))
        assert model["pts"].shape[1] == 3
    # BOP poses (mm) agree with our per-frame annotations (m)
    for scene, split in ((0, "train"), (1, "val")):
        chunk = root / f"{split}_pbr" / f"{scene:06d}"
        gt = bop.load_scene_gt(str(chunk / "scene_gt.json"))
        info = bop.load_json(str(chunk / "scene_gt_info.json"), keys_to_int=True)
        scam = bop.load_scene_camera(str(chunk / "scene_camera.json"))
        assert sorted(gt) == [0] and sorted(scam) == [0]
        f = 0
        meta = json.loads((out / "frames" / f"{scene:05d}_000_meta.json").read_text())
        ours = sorted((o["class_id"], tuple(np.round(np.asarray(o["cam_t_m2c"]) * 1000, 1))) for o in meta["objects"])
        theirs = sorted((g["obj_id"], tuple(np.round(np.asarray(g["cam_t_m2c"]).ravel(), 1))) for g in gt[f])
        for (c1, t1), (c2, t2) in zip(ours, theirs, strict=False):
            assert c1 == c2 and np.allclose(t1, t2, atol=0.5)
        assert len(info[f]) == len(gt[f])
        assert (chunk / "rgb" / f"{f:06d}.png").exists() and (chunk / "depth" / f"{f:06d}.png").exists()
        assert (chunk / "mask_visib" / f"{f:06d}_000000.png").exists()


@pytest.fixture(scope="module")
def rendered_parts(samples):
    """Demo with part filters: bottle = whole mask / box around nozzle + trigger head;
    screwdriver = mask of the shaft only / box around the whole object."""
    from itaca_data_gen import assets, jobs
    from itaca_data_gen.demo import create_demo
    from itaca_data_gen.devices import probe_device
    from itaca_data_gen.schema import PartFilter
    from itaca_data_gen.settings import settings
    if not settings().index_file.exists():
        assets.build_index(thumbs=False)
    p = create_demo()
    p.output.dataset.num_scenes = 1
    p.camera.poses_per_scene = 2
    p.output.quality.samples = 8
    p.output.formats = ["coco", "png"]
    p.output.dataset.val_fraction = 0.0
    p.output.outputs.bbox_2d_oriented = True
    by_name = {o.name: o for o in p.objects}
    p.output.part_filters = {by_name["spray_bottle"].id: PartFilter(bbox=["nozzle", "trigger_head"]),
                             by_name["screwdriver"].id: PartFilter(segmentation=["shaft"])}
    jid = jobs.build_job(p, "full", device_info=probe_device())
    assert jobs.run_job(jid, echo=False)["state"] == "done", jobs.read_status(jid)
    return p, jobs.job_dir(jid) / "output"


def _box(m):
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def test_part_filters(rendered_parts):
    _, out = rendered_parts
    checked = {"spray_bottle": 0, "screwdriver": 0}
    for mp in sorted((out / "frames").glob("*_meta.json")):
        meta = json.loads(mp.read_text())
        inst = cv2.imread(str(mp).replace("_meta.json", "_inst.png"), cv2.IMREAD_UNCHANGED)
        for o in meta["objects"]:
            m = inst == o["instance"]
            assert m.sum() == o["visible_pixels"]
            if o["class_name"] == "spray_bottle":
                assert o["gt_parts"] == {"segmentation": None, "bbox": ["trigger head", "nozzle"],
                                         "bbox_oriented": ["trigger head", "nozzle"]}
                if m.any() and o["bbox_2d"][2] > 0:
                    # box around the head parts only: inside the whole-bottle mask's box and much smaller
                    x, y, w, h = o["bbox_2d"]
                    X, Y, W, H = _box(m)
                    assert x >= X and y >= Y and x + w <= X + W and y + h <= Y + H
                    assert w * h < 0.8 * W * H
                    assert m[y:y + h, x:x + w].mean() > 0.3
                    ob = o["bbox_2d_oriented"]
                    assert ob["size"][0] * ob["size"][1] <= w * h + 1e-3
                    checked["spray_bottle"] += 1
            else:
                assert o["gt_parts"] == {"segmentation": ["shaft"], "bbox": None, "bbox_oriented": None}
                if m.any():
                    # mask of the shaft only: inside the whole-object box, which also spans the handle
                    x, y, w, h = o["bbox_2d"]
                    X, Y, W, H = _box(m)
                    assert x <= X and y <= Y and x + w >= X + W and y + h >= Y + H
                    assert w * h > W * H
                    checked["screwdriver"] += 1
    assert all(checked.values()), checked
    from pycocotools.coco import COCO
    coco = COCO(str(out / "coco" / "instances_train.json"))
    metas = {}
    for mp in (out / "frames").glob("*_meta.json"):
        meta = json.loads(mp.read_text())
        metas[f"frames/{meta['rgb']}"] = meta
    for a in coco.loadAnns(coco.getAnnIds()):
        assert coco.annToMask(a).sum() == a["area"]
        img = coco.loadImgs(a["image_id"])[0]
        assert a["bbox"] in [o["bbox_2d"] for o in metas[img["file_name"]]["objects"]]


@pytest.fixture(scope="module")
def rendered_groups(samples):
    """Demo with GT groups on the bottle: the entire bottle, nozzle + trigger head (box only), the body."""
    from itaca_data_gen import assets, jobs
    from itaca_data_gen.demo import create_demo
    from itaca_data_gen.devices import probe_device
    from itaca_data_gen.schema import GtGroup
    from itaca_data_gen.settings import settings
    if not settings().index_file.exists():
        assets.build_index(thumbs=False)
    p = create_demo()
    p.output.dataset.num_scenes = 1
    p.camera.poses_per_scene = 2
    p.output.quality.samples = 8
    p.output.formats = ["bop", "coco", "png"]
    p.output.dataset.val_fraction = 0.0
    p.output.outputs.bbox_2d_oriented = True
    bottle = next(o for o in p.objects if o.name == "spray_bottle")
    p.output.gt_groups = {bottle.id: [
        GtGroup(name="entire", class_id=bottle.class_id, class_name=bottle.class_name),
        GtGroup(name="head", class_id=10, class_name="bottle_head", parts=["nozzle", "trigger_head"],
                segmentation=False),
        GtGroup(name="body", class_id=11, class_name="bottle_body", parts=["body"])]}
    jid = jobs.build_job(p, "full", device_info=probe_device())
    assert jobs.run_job(jid, echo=False)["state"] == "done", jobs.read_status(jid)
    return p, jobs.job_dir(jid) / "output"


def test_gt_groups(rendered_groups):
    from pycocotools import mask as mask_utils
    p, out = rendered_groups
    n_bottle = 0
    entries_per_frame = []
    for mp in sorted((out / "frames").glob("*_meta.json")):
        meta = json.loads(mp.read_text())
        entries_per_frame.append(len(meta["objects"]))
        by_inst: dict = {}
        for o in meta["objects"]:
            by_inst.setdefault(o["instance"], []).append(o)
        for objs in by_inst.values():
            if "group" not in objs[0]:
                assert len(objs) == 1
                continue
            n_bottle += 1
            g = {o["group"]: o for o in objs}
            assert list(g) == ["entire", "head", "body"]
            assert [g[k]["class_id"] for k in g] == [objs[0]["class_id"], 10, 11]
            assert "mask_rle" in g["entire"] and "mask_rle" in g["body"] and "mask_rle" not in g["head"]
            entire, body = (mask_utils.decode(mask_utils.frPyObjects(g[k]["mask_rle"], *g[k]["mask_rle"]["size"]))
                            for k in ("entire", "body"))
            assert entire.sum() == g["entire"]["visible_pixels"] and body.sum() == g["body"]["visible_pixels"]
            assert not (body & ~entire.astype(bool)).any() and body.sum() < entire.sum()
            if entire.any() and g["head"]["bbox_2d"][2] > 0:
                x, y, w, h = g["head"]["bbox_2d"]
                X, Y, W, H = g["entire"]["bbox_2d"]
                assert x >= X and y >= Y and x + w <= X + W and y + h <= Y + H and w * h < W * H
    assert n_bottle
    bop = out / "bop" / p.output.dataset.name
    info = json.loads((bop / "dataset_info.json").read_text())
    assert {"10", "11"} <= set(info["classes"]) and info["masks"]
    assert (bop / "models" / "obj_000010.ply").exists() and (bop / "models" / "obj_000011.ply").exists()
    scene = next((bop / "train_pbr").iterdir())
    gts = json.loads((scene / "scene_gt.json").read_text())
    infos = json.loads((scene / "scene_gt_info.json").read_text())
    assert [len(gts[str(i)]) for i in range(len(gts))] == entries_per_frame
    for im, entries in gts.items():
        for k, inf in enumerate(infos[im]):
            assert len(entries) == len(infos[im])
            m = cv2.imread(str(scene / "mask_visib" / f"{int(im):06d}_{k:06d}.png"), cv2.IMREAD_GRAYSCALE)
            assert int((m > 0).sum()) == inf["px_count_visib"]
    coco = json.loads((out / "coco" / "instances_train.json").read_text())
    assert {10, 11} <= {c["id"] for c in coco["categories"]}
    assert any(a.get("group") == "head" and a["segmentation"] == [] for a in coco["annotations"])


def test_preview_and_layout_jobs(samples):
    from itaca_data_gen import jobs
    from itaca_data_gen.demo import create_demo

    p = create_demo()
    jid = jobs.build_job(p, "preview", [0])
    st = jobs.run_job(jid, echo=False)
    assert st["state"] == "done" and st["frames_done"] == 3
    assert len(list((jobs.job_dir(jid) / "output" / "frames").glob("*_rgb.png"))) == 3
    jid = jobs.build_job(p, "layout", [0])
    assert jobs.run_job(jid, echo=False)["state"] == "done"
    plan = json.loads((jobs.job_dir(jid) / "output" / "layout_00000.json").read_text())
    assert len(plan["objects"]) == 4 and plan["cameras"]


def test_pause_resume_and_cancel_by_signal(samples):
    import os
    import signal
    import subprocess
    import sys
    import time

    from itaca_data_gen import jobs
    from itaca_data_gen.demo import create_demo

    p = create_demo()
    p.output.dataset.num_scenes = 50
    jid = jobs.build_job(p, "full")
    proc = subprocess.Popen([sys.executable, "-m", "itaca_data_gen.cli", "job", "run", jid], env=os.environ)

    def wait_for(state: str) -> None:
        for _ in range(600):
            if jobs.read_status(jid)["state"] == state:
                return
            time.sleep(0.1)
        raise AssertionError(f"job never reached {state}: {jobs.read_status(jid)['state']}")

    wait_for("running")
    proc.send_signal(signal.SIGUSR1)
    wait_for("paused")
    proc.send_signal(signal.SIGUSR2)
    wait_for("running")
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=120) == 1
    assert jobs.read_status(jid)["state"] == "cancelled"
