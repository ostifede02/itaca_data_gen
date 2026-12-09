# itaca_data_gen

Synthetic dataset generation with BlenderProc. Standalone: never import from `itaca_model_train` or `itacavision`.

- Env: `conda activate itaca_data_gen` (Python 3.11), `pip install -e ".[dev]"`. Blender 4.2 via `blenderproc quickstart`.
- Check: `ruff check . && pytest` (fast); `pytest --e2e` renders with Blender (~minutes on CPU).
- `schema.py` is the single source of truth (pydantic). Keep it backward compatible: exported projects must import.
- `sampling.py`, `obb.py` and `gt.py` also run inside Blender's Python: numpy/cv2 only, no pydantic, no package imports.
- `blender/*.py` run under `blenderproc run`: `import blenderproc` must stay the first statement.
- Paths come only from `settings.py` (`ITACA_DATA_DIR`, `ITACA_ASSETS_DIR`, `ITACA_CCTEXTURES_DIR`); no absolute paths.
- `assets/` (HDRIs, 46 GB `cctextures`) and `data/` are gitignored; never copy or re-download `cctextures`.
- The dataset handed to training is BOP; its contract is `docs/dataset_format.md`. Change both together.
- Commit locally in small logical commits; do not push.
