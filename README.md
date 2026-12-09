# itaca_data_gen

Synthetic dataset generation with [BlenderProc 2](https://github.com/DLR-RM/BlenderProc): import meshes,
give every part a material (with domain randomization), compose scenes with five pose modes, set lighting
and camera ranges, and render multi-worker jobs that write **BOP**, **COCO**, **HDF5** and **PNG/JSON**
datasets.

It is a library and a command line tool (`itaca-datagen`). The itacavision dashboard is a UI on top of it;
nothing here depends on the dashboard or on training. The dataset handed to training is BOP, specified in
[docs/dataset_format.md](docs/dataset_format.md).

## Install

```bash
conda env create -f environment.yml          # Python 3.11 + pinned dependencies (pyproject.toml) + dev tools
conda activate itaca_data_gen
conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib   # only if Blender lacks X11/GL libraries
conda env config vars set ITACA_BLENDER_INSTALL_PATH=$HOME/.local/share/itaca/blender   # optional
conda activate itaca_data_gen
itaca-datagen probe                          # first run downloads Blender 4.2.1 and reports the render device
```

Without conda: `pip install -e ".[dev]"` (Python 3.11).

### Configuration

All locations are environment variables (or the global CLI options `--data-dir`, `--assets-dir`,
`--cctextures-dir`); relative paths are resolved against the working directory.

| Variable | Default | Contents |
|---|---|---|
| `ITACA_DATA_DIR` | `./data` | `projects/<id>/`, `jobs/<id>/` (each full job is a dataset), `device.json` |
| `ITACA_ASSETS_DIR` | `./assets` | `haven/hdris/` (HDRIs), `datasets/`, `thumbs/`, `index.json`, `links.json` |
| `ITACA_CCTEXTURES_DIR` | `<assets>/cctextures` | ambientCG CC0 textures (~46 GB) |
| `ITACA_BLENDER_INSTALL_PATH` | BlenderProc default (`~/blender`) | where Blender 4.2 is installed/downloaded |

`assets/` and `data/` are gitignored and must never go into git or a Docker image: mount them.

### Assets

| Asset | Command | Size |
|---|---|---|
| Poly Haven HDRIs (1k) | `itaca-datagen assets download haven_hdris` | 1.5 GB |
| ambientCG CC0 textures (2K) | `itaca-datagen assets download cc_textures` | ~46 GB |
| others (`haven_hdris_2k`, `haven_textures`, `ikea`, `pix3d`, `scenenet`, `blenderkit`) | `itaca-datagen assets download <key>` | |

Own assets: drop `haven/hdris/<name>/<name>.hdr|.exr` or `<cctextures>/<Name>/<Name>_2K-JPG_{Color,NormalGL,Roughness}.jpg`
and run `itaca-datagen assets index`. Datasets that need a manual download (3D-FRONT, Replica, BOP, ShapeNet,
Matterport3D; see `assets.MANUAL`) are registered with `itaca-datagen assets link <key> <folder>`.

## Usage

```bash
itaca-datagen project demo                                 # Demo project: spray bottle + screwdriver
itaca-datagen render --demo --scenes 2 --frames 3          # build and run a full job (blocking)
itaca-datagen project list
itaca-datagen project create "Bins" --preset "Bin picking" # presets: see presets.PROJECT_PRESETS
itaca-datagen validate --project <id>                      # exit code 1 on errors
itaca-datagen job create --project <id> --kind preview     # prints the job id (kinds: full, preview, layout)
itaca-datagen job run <job_id>                             # run it; SIGTERM cancels, SIGUSR1/SIGUSR2 pause/resume
itaca-datagen job status <job_id>
itaca-datagen export-script <id> -o job.zip                # standalone: `blenderproc run render_job.py --config job.json`
itaca-datagen schema                                       # JSON schema of a project
itaca-datagen convert model.fbx                            # FBX/.blend -> model.converted.glb (Blender)
```

Projects are JSON files (`itaca_data_gen.schema.Project`): create and edit them through the dashboard, or
export one (`project export`), edit it and render it with `render --config project.json`.

### Python API

| Module | Use |
|---|---|
| `schema` | pydantic models: `Project`, `ObjectSpec`, `JobConfig`, ... |
| `projects` | `create_project`, `load_project`, `save_project`, `duplicate_project`, `delete_project`, `list_projects` |
| `meshproc` | `create_object` (upload → parts, canonical GLB, hull, stable poses, checks, thumbnails), `build_canonical`, `merge_parts`, `split_part`, `fix_normals`, `material_sphere` |
| `sampling` | `plan_scene(project_dict, scene_index)`: the scene sampler used for the instant preview *and* by Blender |
| `validation` | `validate(project, n_hdris, n_cc)` → human-readable messages |
| `jobs` | `build_job`, `run_job`, `read_status`, `list_jobs`, `job_dir` |
| `merge` | `merge_outputs`, `dataset_stats` |
| `assets` | `build_index`, `get_index`, `download`, `set_link`, `hdri_file`, `cc_file` |
| `devices` | `probe_device`, `cached_device` |
| `presets`, `demo`, `standalone`, `settings` | presets, Demo project, standalone zip, locations |

### Jobs

`jobs.build_job` writes `<data>/jobs/<job_id>/` (`job.json`, `worker_<k>.json`, `status.json`), and
`jobs.run_job` (`itaca-datagen job run`) starts one Blender process per worker
(`blenderproc run blender/render_job.py`), keeps `status.json` (state, pid, per-worker progress, ETA, warnings,
error) and `log.txt` up to date, and assembles BOP/COCO when a full job finishes. States: `queued`,
`running`, `paused`, `merging`, `done`, `failed`, `cancelled`. A UI follows a job by reading those two files.

## What it can do

| Step | Features |
|---|---|
| Objects | OBJ(+MTL/textures), PLY, STL, GLB/GLTF, FBX, .blend; parts from objects/groups/material slots or connected components; merge/split/hide parts; units, up/front axis, recentering; mesh checks and normal fixing; decimated preview; class id/name |
| Materials | Principled BSDF, 15 presets, image textures, CC textures, per-part randomization (HSV, palette, roughness/metallic ranges, random CC texture by filter) |
| Scene | pose modes upright / stable poses / physics drop / free 6-DoF / fixed; support none, plane, box, bin; collision avoidance; distractors; background HDRI, random HDRI, colour, random colour, transparent, composite, HDRI lights only |
| Lighting | 4 presets, point/sun/area/spot light groups, HDRI lighting |
| Camera | random shell, fixed poses; visibility/height constraints; intrinsics by FOV, focal+sensor or K, sensor presets; depth of field |
| Output | RGB, depth (+ Gaussian / Kinect Azure noise), normals, instance/class masks, 2D (+ oriented) / 3D boxes, 6D poses, NOCS, albedo; per-part ground truth and ground-truth groups (several classes per object: entire object, sets of solids); BOP, COCO, HDF5, PNG; quality, workers, device |

Conventions: world = Blender frame (metres, +Z up, support top at z = 0); object canonical frame +Z up,
front −Y; annotations in the OpenCV camera convention. The sampler's RNG is `default_rng([seed, scene])`, so
the layout preview of scene *i* is exactly scene *i* of the dataset.

## Repository layout

```
src/itaca_data_gen/
  schema.py settings.py projects.py presets.py demo.py      configuration and storage
  meshproc.py sampling.py obb.py validation.py              mesh import, scene sampling, checks
  jobs.py merge.py devices.py assets.py standalone.py       jobs, dataset assembly, devices, assets
  cli.py                                                    itaca-datagen
  blender/render_job.py probe_devices.py convert_to_glb.py  run inside Blender (`blenderproc run`)
  samples/                                                  demo meshes (regenerate: scripts/make_samples.py)
docs/dataset_format.md                                      the contract with training
tests/
```

## Tests

```bash
ruff check . && pytest            # schema, sampling, mesh processing, CLI (no Blender)
pytest --e2e                      # renders with Blender: frames, masks, boxes, poses, COCO, BOP (bop_toolkit),
                                  # part filters, preview/layout jobs, pause/resume/cancel
```

The BOP check needs `pip install --no-deps "bop_toolkit_lib @ git+https://github.com/thodan/bop_toolkit@cea62d651c7e395b2e1962b9749e4e89693c6ac4" pypng imageio`.

## Known limitations

* The instant layout preview shows physics objects at their spawn poses; a `layout` job runs the simulation.
* Collision avoidance uses bounding circles/spheres; physics resolves the remaining contacts.
* Distractors are primitives; downloaded datasets are not wired into the scene builder yet.
* NOCS uses BlenderProc's `render_nocs`, which assumes object coordinates within [-1, 1] m.

## License

Apache-2.0 (see `LICENSE`). BlenderProc and Blender are GPL-3.0; HDRIs and textures are CC0.
