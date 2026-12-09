# Dataset format (contract with training)

`itaca_data_gen` and its consumers (e.g. `itaca_model_train`) share **only** this on-disk format. It is the
[BOP format](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md) plus one small
JSON file. Consumers must treat the folder as read-only.

Format version: **1** (`dataset_info.json` → `format_version`). Any incompatible change bumps it.

## Where it is

A full render job writes it to:

```
<ITACA_DATA_DIR>/jobs/<job_id>/output/bop/<dataset_name>/      ← the "dataset folder"
```

Training takes the path of that folder. (`output/` also holds `frames/`, `coco/` and `hdf5/`; they are
viewer and export formats, not part of this contract.)

## Layout

```
<dataset>/
  dataset_info.json              itaca addition, see below
  camera.json                    BOP camera (default intrinsics, width, height)
  models/
    obj_000001.ply               object model, millimetres, object frame (+Z up, origin as uploaded)
    models_info.json             {"<obj_id>": {diameter, min_x, min_y, min_z, size_x, size_y, size_z}} (mm)
  train_pbr/<scene:06d>/         one folder per rendered scene of the training split
    rgb/<im:06d>.png|jpg         RGB (8-bit)
    depth/<im:06d>.png           uint16 depth; value × depth_scale = millimetres
    mask/<im:06d>_<gt:06d>.png   full (amodal) silhouette of GT instance <gt>
    mask_visib/<im:06d>_<gt:06d>.png   visible part of GT instance <gt>
    scene_camera.json            per image: cam_K, depth_scale
    scene_gt.json                per image: [{obj_id, cam_R_m2c (row-major 3x3), cam_t_m2c (mm)}]
    scene_gt_info.json           per image: [{bbox_obj, bbox_visib ([x, y, w, h] px), px_count_all,
                                              px_count_visib, visib_fract}], same order as scene_gt
    scene_gt_coco.json           COCO annotations of the scene (BlenderProc; absent with GT groups)
  val_pbr/<scene:06d>/           same as train_pbr, validation split (may be absent)
```

- `obj_id` equals the object's **class id** in the project; instances of the same class share a model.
- **Ground-truth groups**: an object can be annotated as several groups instead of as a whole (e.g. the
  entire object, two of its solids together, one solid alone), each with its own class id. Every group of
  every instance is then a GT entry of its own: `obj_id` = the group's class, the model `obj_<id>.ply` = the
  group's solids in the object frame, the pose = the object's pose, and `mask/`, `mask_visib/` and the boxes
  cover the group's solids only. Entries of the same instance overlap; consumers need no special handling.
  `scene_gt_coco.json` is absent in datasets with groups (use the job's `coco/`).
- The split is by scene: the last ⌈val_fraction × scenes⌉ scenes are `val_pbr`.
- Poses map model coordinates (mm) to the OpenCV camera frame (x right, y down, z forward).

## dataset_info.json

```json
{
  "format": "bop",
  "format_version": 1,
  "name": "demo",
  "classes": {"1": "spray_bottle", "2": "screwdriver"},
  "splits": {"train_pbr": 95, "val_pbr": 5},
  "masks": true,
  "depth_unit": "depth PNG value x scene_camera depth_scale = mm",
  "pose_unit": "mm"
}
```

| Key | Meaning |
|---|---|
| `classes` | `obj_id` (string) → class name. Detectors map these ids to contiguous labels themselves. |
| `splits` | number of images per split folder present. |
| `masks` | `true` when every scene has `mask/` and `mask_visib/` (required by pose training). BlenderProc computes them with pyrender; if that fails the render job warns and writes poses only, and this is `false`. |

## Consumer rules

- Read only the files listed here; ignore unknown files and keys.
- Check `format == "bop"` and `format_version == 1`; refuse other versions with a clear error.
- Images with no visible object (`visib_fract == 0` for all instances) are legal.
