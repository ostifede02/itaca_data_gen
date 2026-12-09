import blenderproc as bproc  # noqa: I001  (must be the first import for `blenderproc run`)
"""BlenderProc job runner of itaca_data_gen.

Usage::

    blenderproc run render_job.py --config /path/to/worker_0.json

The job config is ``itaca_data_gen.schema.JobConfig`` dumped to JSON (all defaults filled). For every scene index
assigned to this worker the runner:

1. samples a scene plan with the shared ``itaca_data_gen.sampling.plan_scene`` (same code as the browser preview),
2. builds the scene in Blender (support, objects + per-part materials, distractors, lights, world),
3. optionally runs the rigid-body simulation (physics pose mode) and re-plans cameras on the result,
4. renders all camera poses and writes outputs:
   * ``frames/<scene>_<frame>_{rgb,depth,inst,class,normals,diffuse,nocs}.png`` + ``_meta.json`` (always;
     used by the dataset viewer and for COCO generation in the backend merge step),
   * ``bop_parts/<scene>/`` via ``bproc.writer.write_bop`` (merged by the backend); with GT groups
     (``gt.py``) the runner rewrites its ground truth (scene_gt, scene_gt_info, masks) with one entry per group,
   * ``hdf5/<scene>/`` via ``bproc.writer.write_hdf5``.

Progress is reported on stdout as lines ``@@ITACA {json}`` which the backend parses and streams to the UI.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

import bpy
import cv2
import numpy as np


def emit(event: str, **kw) -> None:
    print("@@ITACA " + json.dumps({"event": event, "t": time.time(), **kw}), flush=True)


parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
with open(args.config, encoding="utf-8") as fh:
    CFG = json.load(fh)

# relative paths (standalone export) are relative to the config file
_cfg_dir = os.path.dirname(os.path.abspath(args.config))
for _k in ("project_dir", "output_dir", "package_root"):
    if CFG.get(_k) and not os.path.isabs(CFG[_k]):
        CFG[_k] = os.path.normpath(os.path.join(_cfg_dir, CFG[_k]))
_package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, CFG.get("package_root") or _package_root)
from itaca_data_gen import gt, sampling  # noqa: E402
from itaca_data_gen.obb import oriented_bbox  # noqa: E402

PROJECT = CFG["project"]
OUT = CFG["output_dir"]
KIND = CFG["kind"]
OUTCFG = PROJECT["output"]
TOGGLES = OUTCFG["outputs"]
QUALITY = OUTCFG["quality"]
FORMATS = set(OUTCFG["formats"])
ASSETS = CFG["assets"]
OBJ_BY_ID = {o["id"]: o for o in PROJECT["objects"]}
# part (solid) -> code 1..n per object; written into the material pass index to tell parts apart per pixel
PART_CODE = {o["id"]: {p["id"]: k + 1 for k, p in enumerate(o["parts"])} for o in PROJECT["objects"]}


def _part_codes(obj_id: str, sel):
    """Part codes of the selected part ids of an object, or None when all parts count."""
    codes = PART_CODE.get(obj_id, {})
    if sel is None or set(codes) <= set(sel):
        return None
    return np.array(sorted(codes[s] for s in sel if s in codes), dtype=np.int32)


# per included object: its ground-truth entries (gt.entries) with part codes instead of part ids
GT_ENTRIES = {oid: [dict(e, codes=_part_codes(oid, e["parts"]),
                         kind_codes={k: _part_codes(oid, p) for k, p in e["kinds"].items()})
                    for e in gt.entries(PROJECT, o)]
              for oid, o in OBJ_BY_ID.items() if o["include"]}
GROUPS = gt.uses_groups(PROJECT)
NEEDS_CODES = {oid: any(e["codes"] is not None or any(c is not None for c in e["kind_codes"].values()) for e in es)
               for oid, es in GT_ENTRIES.items()}
NEEDS_PARTMAP = any(NEEDS_CODES.values())

# BlenderProc's BOP writer passes keyword args to ``np.random`` etc.; seed the global RNG for its internals.
np.random.seed((OUTCFG["dataset"]["seed"] * 7919 + CFG["worker_id"]) & 0xFFFFFFFF)


# ------------------------------------------------------------------------------------------ setup
PROGRESS = {"main_pass": False, "rendered": 0, "base": 0, "total": 0, "scene": -1}


def _on_render_post(scene, *_):
    """Blender handler: called after every rendered frame -> fine-grained progress for the UI."""
    if PROGRESS["main_pass"]:
        PROGRESS["rendered"] += 1
        emit("render_frame", scene=PROGRESS["scene"], done=PROGRESS["base"] + PROGRESS["rendered"],
             total=PROGRESS["total"])


def setup_renderer() -> None:
    bproc.init()
    dev = CFG.get("device", "CPU")
    if dev == "CPU":
        bproc.renderer.set_render_devices(use_only_cpu=True)
    else:
        bproc.renderer.set_render_devices(desired_gpu_device_type=[dev],
                                          desired_gpu_ids=OUTCFG.get("gpu_ids") or None)
    if CFG.get("cpu_threads"):
        bproc.renderer.set_cpu_threads(int(CFG["cpu_threads"]))
    bproc.renderer.set_max_amount_of_samples(int(QUALITY["samples"]))
    if QUALITY["noise_threshold"] > 0:
        bproc.renderer.set_noise_threshold(float(QUALITY["noise_threshold"]))
    bproc.renderer.set_denoiser(None if QUALITY["denoiser"] == "NONE" else QUALITY["denoiser"])
    b = int(QUALITY["max_bounces"])
    bproc.renderer.set_light_bounces(diffuse_bounces=b, glossy_bounces=b, max_bounces=b,
                                     transmission_bounces=max(b, 4), transparent_max_bounces=max(b, 8))
    transparent = PROJECT["scene"]["background"]["mode"] in ("transparent", "composite")
    bproc.renderer.set_output_format(file_format="PNG", color_depth=int(QUALITY["color_depth"]),
                                     enable_transparency=transparent)
    if QUALITY["motion_blur"]:
        bproc.renderer.enable_motion_blur(motion_blur_length=float(QUALITY["motion_blur_length"]))
    if KIND == "layout":
        return
    if TOGGLES["depth"] or "bop" in FORMATS:
        bproc.renderer.enable_depth_output(activate_antialiasing=False)
    if TOGGLES["normals"]:
        bproc.renderer.enable_normals_output()
    if TOGGLES["diffuse"]:
        bproc.renderer.enable_diffuse_color_output()
    # segmentation is always rendered: it drives bboxes, visibility, COCO and the dataset viewer
    bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"],
                                              default_values={"category_id": 0})
    if NEEDS_PARTMAP:
        enable_part_index_output()
    intr = PROJECT["camera"]["intrinsics"]
    bproc.camera.set_intrinsics_from_K_matrix(sampling.intrinsics_to_K(intr), intr["width"], intr["height"],
                                              clip_start=intr["clip_start"], clip_end=intr["clip_end"])


def enable_part_index_output() -> None:
    """Material-index pass (IndexMA) -> data["partmap"], same mechanism as bproc's segmentation (IndexOB).

    Every part material of a part-filtered object gets pass_index = part code (see tag_part_materials), so
    together with the instance map each pixel can be attributed to an (instance, part).
    """
    from blenderproc.python.utility.Utility import Utility
    bpy.context.scene.render.use_compositing = True
    bpy.context.scene.use_nodes = True
    bpy.context.scene.view_layers["ViewLayer"].use_pass_material_index = True
    tree = bpy.context.scene.node_tree
    out_dir = Utility.get_temporary_directory()
    node = tree.nodes.new("CompositorNodeOutputFile")
    node.base_path = out_dir
    node.format.file_format = "OPEN_EXR"
    node.file_slots.values()[0].path = "partmap_"
    comb = tree.nodes.new("CompositorNodeCombineColor")
    comb.mode = "HSV"
    tree.links.new(tree.nodes.get("Render Layers").outputs["IndexMA"], comb.inputs[2])
    tree.links.new(comb.outputs["Image"], node.inputs["Image"])
    Utility.add_output_entry({"key": "partmap", "path": os.path.join(out_dir, "partmap_") + "%04d.exr",
                              "version": "3.0.0", "trim_redundant_channels": True})


def tag_part_materials(instances, slot_parts) -> None:
    """pass_index = part code on the materials of part-filtered instances (copying materials shared between
    different parts, e.g. cached CC textures, so each code is unambiguous)."""
    owner: dict = {}
    for (inst, mo), slot_part in zip(instances, slot_parts, strict=False):
        codes = PART_CODE.get(inst["object_id"], {})
        if not NEEDS_CODES.get(inst["object_id"]):
            continue
        for idx, slot in enumerate(mo.blender_obj.material_slots):
            mat = slot.material
            if mat is None:
                continue
            code = codes.get(slot_part.get(idx), 0)
            if owner.get(mat.name, code) != code:
                mat = mat.copy()
                slot.material = mat
            mat.pass_index = code
            owner[mat.name] = code


# --------------------------------------------------------------------------------------- materials
CC_CACHE: dict = {}


def cc_material(name: str):
    """Load (once per scene) a CC0 texture material by exact asset name."""
    if name in CC_CACHE:
        return CC_CACHE[name]
    mats = bproc.loader.load_ccmaterials(ASSETS["cc_textures_dir"], used_assets=[name], use_all_materials=True)
    mat = next((m for m in mats if m.get_name() == name), mats[0] if mats else None)
    CC_CACHE[name] = mat
    return mat


def lin(hexcol: str) -> list:
    return [sampling.srgb_to_linear(c) for c in sampling.hex_to_rgb(hexcol)] + [1.0]


def load_image(path: str, non_color: bool = False):
    p = path if os.path.isabs(path) else os.path.join(CFG["project_dir"], path)
    if not os.path.exists(p):
        print(f"WARNING: texture not found: {p}")
        return None
    img = bpy.data.images.load(p, check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def build_principled(m: dict, name: str):
    """Create a Blender 4.x Principled BSDF material from a resolved MaterialSpec dict."""
    if m["mode"] == "cc_texture" and m.get("cc_texture"):
        base = cc_material(m["cc_texture"])
        if base is not None:
            return base
    mat = bproc.material.create(name)
    s = mat.set_principled_shader_value
    s("Base Color", lin(m["base_color"]))
    s("Metallic", float(m["metallic"]))
    s("Roughness", float(m["roughness"]))
    s("IOR", float(m["ior"]))
    s("Specular IOR Level", float(m["specular"]))
    s("Transmission Weight", float(m["transmission"]))
    s("Alpha", float(m["alpha"]))
    s("Emission Color", lin(m["emission_color"]))
    s("Emission Strength", float(m["emission_strength"]))
    s("Coat Weight", float(m["coat"]))
    s("Coat Roughness", float(m["coat_roughness"]))
    s("Subsurface Weight", float(m["subsurface"]))
    s("Sheen Weight", float(m["sheen"]))
    nodes, links = mat.blender_obj.node_tree.nodes, mat.blender_obj.node_tree.links
    bsdf = mat.get_the_one_node_with_type("BsdfPrincipled")
    scale = float(m.get("texture_scale", 1.0))

    def tex_node(img):
        t = nodes.new("ShaderNodeTexImage")
        t.image = img
        if scale != 1.0:
            mp = nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (scale, scale, scale)
            tc = nodes.new("ShaderNodeTexCoord")
            links.new(tc.outputs["UV"], mp.inputs["Vector"])
            links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    if m.get("base_color_texture"):
        img = load_image(m["base_color_texture"])
        if img is not None:
            links.new(tex_node(img).outputs["Color"], bsdf.inputs["Base Color"])
    if m.get("roughness_texture"):
        img = load_image(m["roughness_texture"], non_color=True)
        if img is not None:
            links.new(tex_node(img).outputs["Color"], bsdf.inputs["Roughness"])
    if m.get("normal_texture"):
        img = load_image(m["normal_texture"], non_color=True)
        if img is not None:
            nm = nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = float(m.get("normal_strength", 1.0))
            links.new(tex_node(img).outputs["Color"], nm.inputs["Color"])
            links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def surface_material(sm: dict, name: str):
    if sm["mode"] == "cc_texture" and sm.get("cc_texture"):
        mat = cc_material(sm["cc_texture"])
        if mat is not None:
            return mat
    mat = bproc.material.create(name)
    mat.set_principled_shader_value("Base Color", lin(sm["color"]))
    mat.set_principled_shader_value("Roughness", float(sm.get("roughness", 0.6)))
    return mat


# ------------------------------------------------------------------------------------------ objects
def import_model(obj_spec: dict):
    """Import the canonical GLB, join all part meshes into one MeshObject, one material slot per part.

    Returns (MeshObject, {slot_index: part_id}).
    """
    path = os.path.join(CFG["project_dir"], obj_spec["model_file"])
    loaded = bproc.loader.load_obj(path)
    for o in loaded:  # bake node transforms (glTF Y-up -> Z-up conversion lives in parent empties)
        mw = o.blender_obj.matrix_world.copy()
        o.blender_obj.parent = None
        o.blender_obj.matrix_world = mw
        o.persist_transformation_into_mesh()
    # remove empties left by the glTF importer
    for ob in list(bpy.data.objects):
        if ob.type == "EMPTY" and not ob.children:
            bpy.data.objects.remove(ob, do_unlink=True)
    # tag every polygon with its part through the material slot
    part_ids = [p["id"] for p in obj_spec["parts"]]
    slot_part: dict[int, str] = {}
    main = loaded[0]
    if len(loaded) > 1:
        main.join_with_other_objects(loaded[1:])
    for i, slot in enumerate(main.blender_obj.material_slots):
        mname = slot.material.name if slot.material else ""
        pid = next((p for p in part_ids if mname == p or mname.startswith(p + ".")), None)
        if pid is None:  # fall back to the order of parts
            pid = part_ids[min(i, len(part_ids) - 1)] if part_ids else f"part{i}"
        slot_part[i] = pid
    main.set_shading_mode("AUTO", 30)
    return main, slot_part


def duplicate_mesh(obj):
    """Duplicate with an independent mesh datablock so each instance can have its own materials."""
    new = obj.blender_obj.copy()
    new.data = obj.blender_obj.data.copy()
    bpy.context.collection.objects.link(new)
    return bproc.types.MeshObject(new)


def apply_part_materials(mo, slot_part: dict, materials: dict, tag: str) -> None:
    needs_uv = False
    for idx, pid in slot_part.items():
        m = materials.get(pid)
        if m is None or m["mode"] == "original":
            continue
        mat = build_principled(m, f"{tag}_{pid}")
        if mat is not None:
            mo.set_material(idx, mat)
        if m["mode"] == "cc_texture" or m.get("base_color_texture"):
            needs_uv = True
    if needs_uv and not mo.has_uv_mapping():
        mo.add_uv_mapping("smart")


def build_support(sup: dict) -> list:
    """Create the support as separate box/plane parts (robust BOX colliders for physics). Top surface at z=0."""
    t = sup["type"]
    if t == "none":
        return []
    sx, sy, h, wt = sup["size_x"], sup["size_y"], sup["height"], sup["wall_thickness"]
    mat = surface_material(sup["material"], "support_mat")
    parts = []
    if t == "plane":
        parts.append(bproc.object.create_primitive("PLANE", scale=[sx / 2, sy / 2, 1]))
    else:
        # bin floors are made at least 2 cm thick (below z=0) so falling objects cannot tunnel through
        floor_t = h if t == "box" else max(wt, 0.02)
        parts.append(bproc.object.create_primitive("CUBE", scale=[sx / 2, sy / 2, floor_t / 2],
                                                   location=[0, 0, -floor_t / 2]))
        if t == "bin":
            for (cx, cy, ex, ey) in ((sx / 2 - wt / 2, 0, wt / 2, sy / 2), (-sx / 2 + wt / 2, 0, wt / 2, sy / 2),
                                     (0, sy / 2 - wt / 2, sx / 2, wt / 2), (0, -sy / 2 + wt / 2, sx / 2, wt / 2)):
                parts.append(bproc.object.create_primitive("CUBE", scale=[ex, ey, h / 2], location=[cx, cy, h / 2]))
    for i, p in enumerate(parts):
        p.set_name(f"support_{i}")
        p.add_uv_mapping("cube")
        p.scale_uv_coordinates(max(sx, sy))
        p.replace_materials(mat)
        p.set_cp("category_id", 0)
    return parts


def build_distractor(d: dict, idx: int):
    shape = d["shape"]
    s = d["size"]
    kind = {"cube": "CUBE", "sphere": "SPHERE", "cylinder": "CYLINDER", "cone": "CONE"}.get(shape)
    if kind is None:  # torus
        bpy.ops.mesh.primitive_torus_add(major_radius=s * 0.35, minor_radius=s * 0.15)
        o = bproc.types.MeshObject(bpy.context.object)
        o.set_location([0, 0, s * 0.15])
    else:
        o = bproc.object.create_primitive(kind, scale=[s / 2, s / 2, s / 2], location=[0, 0, s / 2])
    o.persist_transformation_into_mesh()
    o.set_name(f"distractor_{idx}")
    o.set_local2world_mat(np.asarray(d["matrix"]))
    o.replace_materials(surface_material(d["material"], f"distractor_mat_{idx}"))
    o.add_uv_mapping("smart")
    o.set_cp("category_id", 0)
    return o


def build_lights(lights: list) -> None:
    for i, l in enumerate(lights):
        light = bproc.types.Light(light_type=l["type"], name=f"light_{i}")
        light.set_location(l["location"])
        light.set_rotation_mat(np.asarray(l["rotation"]))
        light.set_energy(float(l["energy"]))
        light.set_color(l["color"])
        data = light.blender_obj.data
        if l["type"] == "AREA":
            data.size = max(float(l["size"]), 1e-3)
        elif l["type"] in ("POINT", "SPOT"):
            light.set_radius(float(l["size"]))
            if l["type"] == "SPOT":
                data.spot_size = math.radians(float(l["spot_angle"]))
        elif l["type"] == "SUN":
            data.angle = math.radians(2.0)


def build_world(bg: dict) -> None:
    world = bpy.context.scene.world
    if not world.use_nodes:  # bproc.clean_up() creates a fresh world without a node tree
        world.use_nodes = True
    mode = bg["mode"]
    strength = float(bg.get("strength", 1.0))
    if mode in ("hdri", "random_hdri") and bg.get("hdri"):
        bproc.world.set_world_background_hdr_img(bg["hdri"], strength=strength,
                                                 rotation_euler=[0.0, 0.0, math.radians(bg.get("rotation", 0.0))])
        if not bg.get("visible_to_camera", True):
            _camera_sees_color(bg.get("color", "#303030"))
    else:
        rgb = lin(bg.get("color", "#303030"))[:3]
        bproc.renderer.set_world_background(rgb, strength=strength)


def _camera_sees_color(hexcol: str) -> None:
    """HDRI lights the scene but camera rays see a solid colour (Light Path ▸ Is Camera Ray mix)."""
    world = bpy.context.scene.world
    nt = world.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    hdri_bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    plain = nt.nodes.new("ShaderNodeBackground")
    plain.inputs["Color"].default_value = lin(hexcol)
    mix = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(hdri_bg.outputs["Background"], mix.inputs[1])
    nt.links.new(plain.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def run_physics(instances: list, support: list, distractors: list) -> None:
    for part in support:
        part.enable_rigidbody(active=False, collision_shape="BOX", friction=0.8)
    sim_min, sim_max = 1.0, 2.0
    for inst, mo in instances:
        ph = inst["physics"]
        if inst["pose_mode"] == "physics":
            sim_min, sim_max = max(sim_min, ph["min_sim_time"]), max(sim_max, ph["max_sim_time"])
            if ph.get("mass") is not None:
                mo.enable_rigidbody(active=True, collision_shape=ph["collision_shape"], mass=float(ph["mass"]),
                                    friction=float(ph["friction"]))
            else:
                mo.enable_rigidbody(active=True, collision_shape=ph["collision_shape"],
                                    mass_factor=float(ph["density"]), friction=float(ph["friction"]))
        else:
            mo.enable_rigidbody(active=False, collision_shape="CONVEX_HULL")
    for d, mo in distractors:
        mo.enable_rigidbody(active=d["pose_mode"] == "physics", collision_shape="CONVEX_HULL", mass_factor=300.0)
    bproc.object.simulate_physics_and_fix_final_poses(min_simulation_time=sim_min, max_simulation_time=sim_max,
                                                      check_object_interval=1.0, substeps_per_frame=20,
                                                      solver_iters=20)


# --------------------------------------------------------------------------------- annotation utils
BL2CV = np.diag([1.0, -1.0, -1.0, 1.0])


def silhouette_area(K, cam2world, obj2world, verts, faces, w, h) -> tuple[int, list, "np.ndarray | None"]:
    """Unoccluded silhouette pixel count, amodal bbox and silhouette mask by rasterising the projected triangles."""
    pts = (obj2world[:3, :3] @ verts.T).T + obj2world[:3, 3]
    uv, z = sampling.project_points(np.asarray(K), np.asarray(cam2world), pts)
    if np.any(z <= 1e-4):
        keep = np.all(z[faces] > 1e-4, axis=1)
        faces = faces[keep]
    if len(faces) == 0:
        return 0, [0, 0, 0, 0], None
    mask = np.zeros((h, w), np.uint8)
    tri = np.round(uv[faces] * 4).astype(np.int32)  # 2 bits sub-pixel precision
    # one call per triangle: a single fillPoly over all triangles would XOR overlapping triangles
    for t in tri:
        cv2.fillConvexPoly(mask, t, 1, lineType=cv2.LINE_8, shift=2)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, [0, 0, 0, 0], None
    return (int(len(xs)), [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
            mask)


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img / 257).astype(np.uint8)
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def composite(rgba: np.ndarray, bg_path: str) -> np.ndarray:
    h, w = rgba.shape[:2]
    bg = cv2.imread(bg_path, cv2.IMREAD_COLOR)
    if bg is None:
        return rgba[..., :3]
    bg = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    s = max(w / bg.shape[1], h / bg.shape[0])
    bg = cv2.resize(bg, (int(math.ceil(bg.shape[1] * s)), int(math.ceil(bg.shape[0] * s))))
    y0, x0 = (bg.shape[0] - h) // 2, (bg.shape[1] - w) // 2
    bg = bg[y0:y0 + h, x0:x0 + w].astype(np.float32)
    maxv = 65535.0 if rgba.dtype == np.uint16 else 255.0
    a = rgba[..., 3:4].astype(np.float32) / maxv
    fg = rgba[..., :3].astype(np.float32) / maxv * 255.0
    out = fg * a + bg * (1 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_png(path: str, img: np.ndarray) -> None:
    if img.ndim == 3 and img.shape[2] >= 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    d = depth.copy()
    valid = np.isfinite(d) & (d > 0) & (d < 1e3)
    if not valid.any():
        return np.zeros((*d.shape, 3), np.uint8)
    lo, hi = np.percentile(d[valid], 1), np.percentile(d[valid], 99)
    n = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    c = cv2.applyColorMap((255 - n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    c[~valid] = 0
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------------------- per scene
def process_scene(scene_idx: int, n_done: int, n_total_frames: int) -> int:
    bproc.utility.reset_keyframes()
    CC_CACHE.clear()
    t0 = time.time()
    plan = sampling.plan_scene(PROJECT, scene_idx, assets=ASSETS)
    for w in plan["warnings"]:
        emit("warning", scene=scene_idx, message=w)
    support = build_support(plan["support"])

    # objects (import each model once per scene, duplicate for further instances)
    templates: dict = {}
    instances = []
    slot_parts = []
    for i, inst in enumerate(plan["objects"]):
        spec = OBJ_BY_ID[inst["object_id"]]
        if inst["object_id"] not in templates:
            mo, slot_part = import_model(spec)
            templates[inst["object_id"]] = (mo, slot_part, True)
        else:
            tmo, slot_part, _ = templates[inst["object_id"]]
            mo = duplicate_mesh(tmo)
        mo.set_name(f"inst_{i:03d}_{spec['name']}")
        mo.set_local2world_mat(np.asarray(inst["matrix"]))
        mo.set_cp("category_id", int(inst["class_id"]))
        mo.set_cp("itaca_instance", i)
        apply_part_materials(mo, slot_part, inst["materials"], f"s{scene_idx}_i{i}")
        instances.append((inst, mo))
        slot_parts.append(slot_part)
    distractors = [(d, build_distractor(d, k)) for k, d in enumerate(plan["distractors"])]
    build_lights(plan["lights"])
    build_world(plan["background"])

    needs_physics = any(i["pose_mode"] == "physics" for i, _ in instances) or \
        any(d["pose_mode"] == "physics" for d, _ in distractors)
    if needs_physics:
        emit("log", message=f"scene {scene_idx}: running physics simulation")
        run_physics(instances, support, distractors)
        lost = [(i, mo) for i, mo in instances if mo.get_location()[2] < -0.2]
        for inst, mo in lost:  # fell off the support: remove from scene and annotations
            emit("warning", scene=scene_idx, message=f"'{inst['name']}' fell off the support during physics; removed")
            mo.delete()
        kept = [k for k, (_, mo) in enumerate(instances) if all(mo is not m for _, m in lost)]
        instances = [instances[k] for k in kept]
        slot_parts = [slot_parts[k] for k in kept]
        plan["objects"] = [i for i, _ in instances]
        for inst, mo in instances:
            inst["matrix"] = mo.get_local2world_mat().tolist()
            hull = np.asarray(OBJ_BY_ID[inst["object_id"]]["hull_points"] or [[0, 0, 0]], dtype=float)
            P = hull @ np.asarray(inst["matrix"])[:3, :3].T + np.asarray(inst["matrix"])[:3, 3]
            inst["center"] = (0.5 * (P.min(0) + P.max(0))).tolist()
        rng = np.random.default_rng([OUTCFG["dataset"]["seed"] & 0xFFFFFFFF, scene_idx, 1])
        warn: list = []
        plan["cameras"] = sampling._camera_poses(rng, PROJECT["camera"], plan["objects"], plan["support"], warn)
        for d, mo in distractors:
            d["matrix"] = mo.get_local2world_mat().tolist()

    # camera poses (+ ray-cast visibility check for the "min visible objects" constraint)
    cam_cfg = PROJECT["camera"]
    target_objs = {mo for _, mo in instances}
    for k, cam in enumerate(plan["cameras"]):
        T = np.asarray(cam["cam2world"])
        min_vis = min(cam_cfg["min_visible_objects"], len(instances))
        if KIND != "layout" and cam_cfg["mode"] == "shell" and min_vis > 0:
            rng = np.random.default_rng([OUTCFG["dataset"]["seed"] & 0xFFFFFFFF, scene_idx, 100 + k])
            for _attempt in range(cam_cfg["max_retries"]):
                if len(bproc.camera.visible_objects(T, sqrt_number_of_rays=12) & target_objs) >= min_vis:
                    break
                sub = dict(cam_cfg, poses_per_scene=1)
                cam = sampling._camera_poses(rng, sub, plan["objects"], plan["support"], [])[0]
                T = np.asarray(cam["cam2world"])
            plan["cameras"][k] = cam
        bproc.camera.add_camera_pose(T, frame=k)
        if cam_cfg["dof"]["enabled"]:
            camdata = bpy.context.scene.camera.data
            camdata.dof.use_dof = True
            camdata.dof.aperture_fstop = float(cam_cfg["dof"]["fstop"])
            camdata.dof.focus_distance = float(cam["distance"])
            camdata.dof.keyframe_insert(data_path="focus_distance", frame=k)

    if KIND == "layout":
        plan["objects"] = [i for i, _ in instances]
        with open(os.path.join(OUT, f"layout_{scene_idx:05d}.json"), "w") as fh:
            json.dump(plan, fh)
        emit("layout", scene=scene_idx, path=f"layout_{scene_idx:05d}.json")
        bproc.clean_up(clean_up_camera=False)
        return 0

    # assign pass indices for segmentation (enable_segmentation_output only did it for objects at init time)
    for index, ob in enumerate(o for o in bpy.context.scene.objects if o.type == "MESH"):
        ob.pass_index = index + 1
    if NEEDS_PARTMAP:
        tag_part_materials(instances, slot_parts)

    emit("scene_start", scene=scene_idx, frames=len(plan["cameras"]))
    PROGRESS.update(main_pass=True, rendered=0, base=n_done, total=n_total_frames, scene=scene_idx)
    try:
        data = bproc.renderer.render(load_keys={"colors", "distance", "normals", "diffuse", "depth", "segmap",
                                                "partmap"} if NEEDS_PARTMAP else None)
    finally:
        PROGRESS["main_pass"] = False
    if TOGGLES["nocs"]:
        data.update(bproc.renderer.render_nocs())
    n_frames = len(plan["cameras"])
    partmaps = data.pop("partmap", None)  # internal: not written to HDF5
    bop_gt = write_scene_outputs(scene_idx, plan, instances, slot_parts, data, partmaps, n_done, n_total_frames)

    if "bop" in FORMATS and instances:
        bop_dir = os.path.join(OUT, "bop_parts", f"{scene_idx:05d}")
        try:
            bproc.writer.write_bop(bop_dir,
                                   target_objects=[mo for _, mo in instances], depths=data["depth"],
                                   colors=data["colors"], color_file_format=QUALITY["image_format"],
                                   dataset=OUTCFG["dataset"]["name"], m2mm=None, annotation_unit="mm",
                                   frames_per_chunk=100000, calc_mask_info_coco=True, num_worker=2,
                                   jpg_quality=QUALITY["jpg_quality"])
        except Exception as exc:  # pyrender/EGL problems: fall back to poses only, masks come from the backend
            emit("warning", scene=scene_idx, message=f"BOP mask/info computation failed ({exc}); writing poses only")
            bop_dir = os.path.join(OUT, "bop_parts", f"{scene_idx:05d}_noinfo")
            bproc.writer.write_bop(bop_dir,
                                   target_objects=[mo for _, mo in instances], depths=data["depth"],
                                   colors=data["colors"], color_file_format=QUALITY["image_format"],
                                   dataset=OUTCFG["dataset"]["name"], annotation_unit="mm",
                                   frames_per_chunk=100000, calc_mask_info_coco=False)
        if bop_gt is not None:
            write_bop_groups(os.path.join(bop_dir, OUTCFG["dataset"]["name"], "train_pbr", "000000"), bop_gt)
    if "hdf5" in FORMATS:
        bproc.writer.write_hdf5(os.path.join(OUT, "hdf5", f"{scene_idx:05d}"), data)
    emit("scene_done", scene=scene_idx, frames=n_frames, seconds=time.time() - t0)
    bproc.clean_up(clean_up_camera=False)
    return n_frames


def write_scene_outputs(scene_idx, plan, instances, slot_parts, data, partmaps, n_done, n_total) -> None:
    fdir = os.path.join(OUT, "frames")
    os.makedirs(fdir, exist_ok=True)
    K = plan["K"]
    w, h = plan["resolution"]
    ext = "jpg" if QUALITY["image_format"] == "JPEG" else "png"
    # geometry of each instance for silhouettes (local mesh coordinates)
    geo = {}
    for i, (inst, mo) in enumerate(instances):
        mesh = mo.get_mesh()
        verts = np.array([v.co[:] for v in mesh.vertices], dtype=np.float64)
        codes = PART_CODE.get(inst["object_id"], {})
        tris, tri_code = [], []
        for poly in mesh.polygons:
            vs = poly.vertices[:]
            code = codes.get(slot_parts[i].get(poly.material_index), 0)
            for j in range(1, len(vs) - 1):
                tris.append((vs[0], vs[j], vs[j + 1]))
                tri_code.append(code)
        geo[i] = (verts, np.asarray(tris, dtype=np.int64).reshape(-1, 3), np.asarray(tri_code, dtype=np.int32))
    bop_gt: list = []  # per frame: BOP ground truth entries (only with GT groups)
    for f in range(len(plan["cameras"])):
        stem = os.path.join(fdir, f"{scene_idx:05d}_{f:03d}")
        cam2world = np.asarray(plan["cameras"][f]["cam2world"])
        rgb = data["colors"][f]
        bgmode = plan["background"]["mode"]
        if bgmode == "composite" and plan["background"].get("image"):
            rgb = composite(rgb, plan["background"]["image"])
        # RGB frames are always written: the dataset viewer and the COCO export need them
        if ext == "jpg":
            cv2.imwrite(stem + "_rgb.jpg", cv2.cvtColor(to_uint8(rgb)[..., :3], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, int(QUALITY["jpg_quality"])])
        elif rgb.ndim == 3 and rgb.shape[2] == 4:
            cv2.imwrite(stem + "_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGRA))
        else:
            write_png(stem + "_rgb.png", rgb)
        depth = None
        if "depth" in data:
            depth = np.asarray(data["depth"][f], dtype=np.float32)
            noise = OUTCFG["depth_noise"]
            if noise["model"] == "gaussian":
                depth = depth + np.random.normal(0, noise["sigma"], depth.shape).astype(np.float32)
            elif noise["model"] == "kinect_azure":
                depth = bproc.postprocessing.add_kinect_azure_noise(depth, to_uint8(data["colors"][f])[..., :3])
            if TOGGLES["depth"]:
                d16 = np.clip(np.nan_to_num(depth, nan=0, posinf=0) * 1000.0, 0, 65535)
                d16[depth > 65.0] = 0
                cv2.imwrite(stem + "_depth.png", d16.astype(np.uint16))
                cv2.imwrite(stem + "_depthvis.jpg", cv2.cvtColor(colorize_depth(depth), cv2.COLOR_RGB2BGR))
        inst_map = np.asarray(data["instance_segmaps"][f])
        attr = data["instance_attribute_maps"][f]
        # map Blender instance idx -> our instance index (by object name)
        name_to_i = {mo.get_name(): i for i, (_, mo) in enumerate(instances)}
        inst_out = np.zeros(inst_map.shape, np.uint16)
        cls_out = np.zeros(inst_map.shape, np.uint16)
        pm = None
        if partmaps is not None:
            pm = np.asarray(partmaps[f])
            pm = np.rint(pm[..., 0] if pm.ndim == 3 else pm).astype(np.int32)
        # visible pixels of each instance; restricted to parts by visible_mask()
        wholes: dict = {}
        empty = np.zeros(inst_map.shape, bool)
        for a in attr:
            i = name_to_i.get(a.get("name"))
            if i is not None:
                wholes[i] = inst_map == a["idx"]

        def visible_mask(i, codes, pm=pm, wholes=wholes, empty=empty):
            whole = wholes.get(i, empty)
            return whole if codes is None or pm is None else whole & np.isin(pm, codes)
        # instance / class maps: the mask parts of each entry; with several entries (GT groups) per instance
        # the first group wins where they overlap
        for i, (inst, _) in enumerate(instances):
            for e in reversed(GT_ENTRIES[inst["object_id"]]):
                if "segmentation" in e["kind_codes"]:
                    seg = visible_mask(i, e["kind_codes"]["segmentation"])
                    inst_out[seg] = i + 1
                    cls_out[seg] = e["class_id"]
        # instance masks are always written (COCO, bboxes and visibility statistics are derived from them).
        # 8-bit PNG when ids fit (browsers can't read 16-bit PNG values), else 16-bit.
        cv2.imwrite(stem + "_inst.png", inst_out.astype(np.uint8) if len(instances) < 255 else inst_out)
        if TOGGLES["class_segmentation"]:
            cv2.imwrite(stem + "_class.png", cls_out.astype(np.uint8) if cls_out.max() < 255 else cls_out)
        if TOGGLES["normals"] and "normals" in data:
            n = np.asarray(data["normals"][f], dtype=np.float32)
            write_png(stem + "_normals.png", np.clip(n * 255, 0, 255).astype(np.uint8))
        if TOGGLES["diffuse"] and "diffuse" in data:
            write_png(stem + "_diffuse.png", to_uint8(np.asarray(data["diffuse"][f])))
        if TOGGLES["nocs"] and "nocs" in data:
            write_png(stem + "_nocs.png", to_uint8(np.asarray(data["nocs"][f])[..., :3]))
        # per-object annotations
        cam_cv = cam2world @ BL2CV
        w2c_cv = np.linalg.inv(cam_cv)
        objs = []
        frame_bop = []
        for i, (inst, mo) in enumerate(instances):
            o2w = mo.get_local2world_mat()
            spec = OBJ_BY_ID[inst["object_id"]]
            verts, faces, tri_code = geo[i]
            cam_T_obj = w2c_cv @ o2w
            sils: dict = {}

            def silhouette(codes, o2w=o2w, verts=verts, faces=faces, tri_code=tri_code, sils=sils, c2w=cam2world):
                """(pixel count, amodal bbox, mask) of the unoccluded silhouette of the given parts (cached)."""
                key = None if codes is None else tuple(codes.tolist())
                if key not in sils:
                    sub = faces if codes is None else faces[np.isin(tri_code, codes)]
                    sils[key] = silhouette_area(K, c2w, o2w, verts, sub, w, h)
                return sils[key]
            for e in GT_ENTRIES[inst["object_id"]]:
                kc = e["kind_codes"]
                # visibility follows the mask parts (the entry's parts when it writes no mask)
                vis_c = kc.get("segmentation", e["codes"])
                vis_mask = visible_mask(i, vis_c)
                visible_px = int(np.count_nonzero(vis_mask))
                full_px = silhouette(vis_c)[0]
                if e["codes"] is None:
                    lo, hi = np.asarray(spec["bbox_min"]), np.asarray(spec["bbox_max"])
                else:  # 3D box of the group's parts
                    used = faces[np.isin(tri_code, e["codes"])]
                    pv = verts[np.unique(used)] if len(used) else verts[:1]
                    lo, hi = pv.min(0), pv.max(0)
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                    for z in (lo[2], hi[2])])
                cw = (o2w[:3, :3] @ corners.T).T + o2w[:3, 3]
                uv, zc = sampling.project_points(np.asarray(K), cam2world, cw)
                entry = {"instance": i + 1, "object_id": inst["object_id"], "name": inst["name"],
                         "class_id": e["class_id"], "class_name": e["class_name"],
                         "visible_pixels": visible_px, "silhouette_pixels": full_px,
                         "visib_fract": float(min(1.0, visible_px / full_px)) if full_px else 0.0}
                names = {p["id"]: p["name"] for p in spec["parts"]}
                by_code = {c: pid for pid, c in PART_CODE[inst["object_id"]].items()}
                if e["group"] is not None:
                    entry["group"] = e["group"]
                    entry["name"] = f"{inst['name']} / {e['group']}"
                    entry["parts"] = None if e["codes"] is None else [names[by_code[x]] for x in e["codes"]]
                elif any(c is not None for c in kc.values()):
                    entry["gt_parts"] = {k: None if c is None else [names[by_code[x]] for x in c]
                                         for k, c in kc.items()}
                if e["group"] is not None and "segmentation" in kc:
                    entry["mask_rle"] = gt.mask_to_rle(vis_mask)  # groups overlap: _inst.png can't hold them
                if TOGGLES["bbox_2d"] and "bbox" in kc:
                    m = visible_mask(i, kc["bbox"])
                    ys, xs = np.nonzero(m)
                    entry["bbox_2d"] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                                        int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0, 0, 0]
                    entry["bbox_2d_amodal"] = silhouette(kc["bbox"])[1]
                if TOGGLES.get("bbox_2d_oriented") and "bbox_oriented" in kc:
                    # minimum-area rotated rectangles (cv2.minAreaRect) of the visible mask / full silhouette
                    sil_mask = silhouette(kc["bbox_oriented"])[2]
                    entry["bbox_2d_oriented"] = oriented_bbox(visible_mask(i, kc["bbox_oriented"]))
                    entry["bbox_2d_oriented_amodal"] = oriented_bbox(sil_mask) if sil_mask is not None else None
                if TOGGLES["bbox_3d"]:
                    entry["bbox_3d_cam"] = ((w2c_cv[:3, :3] @ cw.T).T + w2c_cv[:3, 3]).tolist()
                    entry["bbox_3d_px"] = uv.tolist()
                if TOGGLES["pose_6d"]:
                    entry["cam_R_m2c"] = cam_T_obj[:3, :3].tolist()
                    entry["cam_t_m2c"] = cam_T_obj[:3, 3].tolist()
                    entry["world_T_obj"] = o2w.tolist()
                objs.append(entry)
                if GROUPS:  # BOP ground truth of the entry's parts (the whole object without groups)
                    b_vis = visible_mask(i, e["codes"])
                    b_px, b_box, b_sil = silhouette(e["codes"])
                    frame_bop.append({"obj_id": e["class_id"], "R": cam_T_obj[:3, :3], "t": cam_T_obj[:3, 3],
                                      "mask_visib": b_vis, "mask": b_sil, "px_all": b_px, "bbox_obj": b_box})
        bop_gt.append(frame_bop)
        meta = {"scene": scene_idx, "frame": f, "width": w, "height": h, "K": K,
                "cam2world": cam2world.tolist(), "cam2world_cv": cam_cv.tolist(),
                "camera": {k: plan["cameras"][f][k] for k in ("distance", "elevation", "azimuth", "roll")},
                "rgb": os.path.basename(stem) + f"_rgb.{ext}", "objects": objs,
                "background": {k: v for k, v in plan["background"].items() if k in ("mode", "hdri", "image")}}
        with open(stem + "_meta.json", "w") as fh:
            json.dump(meta, fh)
        emit("frame", scene=scene_idx, frame=f, stem=os.path.basename(stem), ext=ext,
             done=n_done + f + 1, total=n_total)
    return bop_gt if GROUPS else None


def _bbox(mask) -> list:
    ys, xs = np.nonzero(mask) if mask is not None else ((), ())
    if len(xs) == 0:
        return [-1, -1, -1, -1]
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def write_bop_groups(chunk_dir: str, bop_gt: list) -> None:
    """Replace BlenderProc's per-object BOP ground truth of a scene with one entry per GT group: scene_gt,
    scene_gt_info, mask/ and mask_visib/ (from the runner's own masks). Image ids = frame indices."""
    import shutil
    for sub in ("mask", "mask_visib"):
        shutil.rmtree(os.path.join(chunk_dir, sub), ignore_errors=True)
        os.makedirs(os.path.join(chunk_dir, sub))
    coco = os.path.join(chunk_dir, "scene_gt_coco.json")  # BlenderProc's, per object: no longer matches
    if os.path.exists(coco):
        os.remove(coco)
    scene_gt, scene_info = {}, {}
    for im, entries in enumerate(bop_gt):
        scene_gt[str(im)], scene_info[str(im)] = [], []
        for k, e in enumerate(entries):
            mask = e["mask"] if e["mask"] is not None else np.zeros(e["mask_visib"].shape, bool)
            vis = e["mask_visib"] & mask.astype(bool)
            n_vis = int(np.count_nonzero(vis))
            scene_gt[str(im)].append({"cam_R_m2c": np.asarray(e["R"]).reshape(-1).tolist(),
                                      "cam_t_m2c": (np.asarray(e["t"]) * 1000.0).tolist(), "obj_id": e["obj_id"]})
            scene_info[str(im)].append({"bbox_obj": _bbox(mask), "bbox_visib": _bbox(vis),
                                        "px_count_all": int(e["px_all"]), "px_count_valid": n_vis,
                                        "px_count_visib": n_vis,
                                        "visib_fract": float(n_vis / e["px_all"]) if e["px_all"] else 0.0})
            cv2.imwrite(os.path.join(chunk_dir, "mask", f"{im:06d}_{k:06d}.png"), mask.astype(np.uint8) * 255)
            cv2.imwrite(os.path.join(chunk_dir, "mask_visib", f"{im:06d}_{k:06d}.png"), vis.astype(np.uint8) * 255)
    for name, d in (("scene_gt.json", scene_gt), ("scene_gt_info.json", scene_info)):
        with open(os.path.join(chunk_dir, name), "w") as fh:
            json.dump(d, fh, indent=1)


# ------------------------------------------------------------------------------------------- main
def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    emit("start", worker=CFG["worker_id"], scenes=CFG["scene_indices"], kind=KIND, device=CFG.get("device"))
    setup_renderer()
    bpy.app.handlers.render_post.append(_on_render_post)
    frames_per_scene = len(PROJECT["camera"]["fixed_poses"]) if PROJECT["camera"]["mode"] == "fixed" else \
        PROJECT["camera"]["poses_per_scene"]
    total = frames_per_scene * len(CFG["scene_indices"])
    done = 0
    stop_flag = os.path.join(os.path.dirname(args.config), f"STOP_{CFG['worker_id']}")
    for s in CFG["scene_indices"]:
        if os.path.exists(stop_flag) or os.path.exists(os.path.join(os.path.dirname(args.config), "STOP")):
            emit("cancelled")
            break
        try:
            done += process_scene(s, done, total)
        except Exception as exc:
            emit("error", scene=s, message=str(exc), trace=traceback.format_exc())
            raise
    emit("done", frames=done)


main()
