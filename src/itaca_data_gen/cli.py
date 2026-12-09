"""Command line interface: ``itaca-datagen``.

Examples::

    itaca-datagen project demo                                  # (re)create the Demo project
    itaca-datagen render --demo --scenes 1 --frames 2           # build + run a full job
    itaca-datagen job create --project <id> --kind preview      # build only (prints the job id)
    itaca-datagen job run <job_id>                              # run a built job (blocking)
    itaca-datagen assets index                                  # rebuild the asset index + thumbnails

Global options (``--data-dir``, ``--assets-dir``, ``--cctextures-dir``) override the ``ITACA_*`` variables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from itaca_data_gen import settings as settings_mod


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=1, default=str))


def _load_project(args: argparse.Namespace):
    from itaca_data_gen import projects
    from itaca_data_gen.schema import Project

    if getattr(args, "demo", False):
        from itaca_data_gen.demo import create_demo
        return create_demo()
    if args.project:
        return projects.load_project(args.project)
    data = json.loads(Path(args.config).read_text())
    return Project.model_validate(data.get("project", data))


def _apply_overrides(project, args: argparse.Namespace):
    if args.scenes:
        project.output.dataset.num_scenes = args.scenes
    if args.frames:
        project.camera.poses_per_scene = args.frames
    if args.workers:
        project.output.workers = args.workers
    if args.samples:
        project.output.quality.samples = args.samples
    if args.width:
        i = project.camera.intrinsics
        s = args.width / i.width
        i.width, i.height = args.width, int(round(i.height * s))
    return project


def _create_job(args: argparse.Namespace) -> str:
    from itaca_data_gen import assets, jobs
    from itaca_data_gen.devices import cached_device

    settings_mod.ensure_dirs()
    if not settings_mod.settings().index_file.exists():
        assets.build_index()
    project = _apply_overrides(_load_project(args), args)
    scenes = [args.scene] if args.kind != "full" else None
    return jobs.build_job(project, args.kind, scenes, cached_device(), args.label,
                          preview_samples=args.samples or jobs.PREVIEW_SAMPLES["medium"])


# ------------------------------------------------------------------------------------ commands
def cmd_project(args: argparse.Namespace) -> int:
    from itaca_data_gen import presets, projects
    from itaca_data_gen.schema import Project

    if args.action == "list":
        _print(projects.list_projects())
    elif args.action == "create":
        p = projects.create_project(args.name, args.description)
        if args.preset:
            p = projects.save_project(Project.model_validate(presets.apply_project_preset(p.model_dump(),
                                                                                          args.preset)))
        print(p.id)
    elif args.action == "import":
        data = json.loads(Path(args.file).read_text())
        p = Project.model_validate(data.get("project", data))
        print(projects.create_project(p.name + " (imported)", p.description, base=p).id)
    elif args.action == "export":
        text = projects.load_project(args.id).model_dump_json(indent=2)
        Path(args.output).write_text(text) if args.output else print(text)
    elif args.action == "duplicate":
        print(projects.duplicate_project(args.id).id)
    elif args.action == "delete":
        projects.delete_project(args.id)
    elif args.action == "demo":
        from itaca_data_gen.demo import create_demo
        print(create_demo().id)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from itaca_data_gen import assets, validation

    idx = assets.get_index()
    msgs = validation.validate(_load_project(args), len(idx["hdris"]), len(idx["cc_textures"]))
    _print(msgs)
    return 1 if any(m["level"] == "error" for m in msgs) else 0


def cmd_job(args: argparse.Namespace) -> int:
    from itaca_data_gen import jobs
    from itaca_data_gen.merge import merge_outputs

    if args.action == "create":
        print(_create_job(args))
    elif args.action == "run":
        st = jobs.run_job(args.job_id)
        return 0 if st["state"] == "done" else 1
    elif args.action == "list":
        _print([{k: s.get(k) for k in ("id", "kind", "label", "state", "frames_done", "frames_total")}
                for s in jobs.list_jobs(args.kind)])
    elif args.action == "status":
        _print(jobs.read_status(args.job_id))
    elif args.action == "merge":
        _print(merge_outputs(Path(args.job_dir), Path(args.project_dir) if args.project_dir else None))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from itaca_data_gen import jobs

    jid = _create_job(args)
    st = jobs.run_job(jid)
    print(f"job {jid} {st['state']} -> {jobs.job_dir(jid) / 'output'}")
    if st.get("dataset"):
        _print(st["dataset"])
    if st.get("error"):
        print(f"error: {st['error']}", file=sys.stderr)
    return 0 if st["state"] == "done" else 1


def cmd_export_script(args: argparse.Namespace) -> int:
    from itaca_data_gen import projects
    from itaca_data_gen.devices import cached_device, resolve_device
    from itaca_data_gen.standalone import export_script

    p = projects.load_project(args.id)
    Path(args.output).write_bytes(export_script(p, resolve_device(p.output.device, cached_device())))
    return 0


def cmd_assets(args: argparse.Namespace) -> int:
    from itaca_data_gen import assets

    if args.action == "index":
        idx = assets.build_index(thumbs=not args.no_thumbs)
        print(f"indexed {len(idx['hdris'])} HDRIs and {len(idx['cc_textures'])} CC textures")
    elif args.action == "download":
        if args.key not in assets.DOWNLOADABLE:
            print(f"unknown download {args.key!r}; choose from {', '.join(assets.DOWNLOADABLE)}", file=sys.stderr)
            return 2

        def progress(fraction: float, line: str) -> None:
            print("@@ITACA " + json.dumps({"event": "download", "key": args.key, "progress": fraction,
                                           "last": line}), flush=True)

        assets.download(args.key, progress)
    elif args.action == "link":
        if args.folder and not Path(args.folder).is_dir():
            print(f"folder {args.folder} does not exist", file=sys.stderr)
            return 2
        _print(assets.set_link(args.key, args.folder))
        assets.build_index(thumbs=False)
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    from itaca_data_gen.devices import probe_device

    _print(probe_device(force=args.force))
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from itaca_data_gen.meshproc import convert_with_blender, converted_path

    src = Path(args.source)
    convert_with_blender(src, converted_path(src))
    print(converted_path(src))
    return 0


def cmd_schema(_args: argparse.Namespace) -> int:
    from itaca_data_gen.schema import Project

    schema = Project.model_json_schema(mode="serialization")
    schema["title"] = "Project"
    _print(schema)
    return 0


# ------------------------------------------------------------------------------------- parser
def _source_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true", help="(re)create the Demo project and use it")
    g.add_argument("--project", help="project id")
    g.add_argument("--config", help="path to a Project JSON (an exported project)")


def _job_args(p: argparse.ArgumentParser) -> None:
    _source_args(p)
    p.add_argument("--kind", default="full", choices=["full", "preview", "layout"])
    p.add_argument("--scene", type=int, default=0, help="scene index for preview/layout jobs")
    p.add_argument("--label", default="")
    p.add_argument("--scenes", type=int, help="override the number of scenes")
    p.add_argument("--frames", type=int, help="override camera poses per scene")
    p.add_argument("--workers", type=int, help="override the number of Blender workers")
    p.add_argument("--samples", type=int, help="override render samples")
    p.add_argument("--width", type=int, help="override the image width (height keeps the aspect ratio)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="itaca-datagen", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="projects and jobs (default $ITACA_DATA_DIR or ./data)")
    ap.add_argument("--assets-dir", help="HDRIs, thumbnails, index (default $ITACA_ASSETS_DIR or ./assets)")
    ap.add_argument("--cctextures-dir", help="CC0 textures (default $ITACA_CCTEXTURES_DIR or <assets>/cctextures)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("project", help="manage projects")
    psub = p.add_subparsers(dest="action", required=True)
    psub.add_parser("list")
    c = psub.add_parser("create")
    c.add_argument("name")
    c.add_argument("--description", default="")
    c.add_argument("--preset", help="project preset name (see presets.PROJECT_PRESETS)")
    psub.add_parser("import").add_argument("file")
    e = psub.add_parser("export")
    e.add_argument("id")
    e.add_argument("-o", "--output")
    psub.add_parser("duplicate").add_argument("id")
    psub.add_parser("delete").add_argument("id")
    psub.add_parser("demo")
    p.set_defaults(func=cmd_project)

    p = sub.add_parser("validate", help="check a project before rendering (exit 1 on errors)")
    _source_args(p)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("job", help="build, run and inspect render jobs")
    jsub = p.add_subparsers(dest="action", required=True)
    _job_args(jsub.add_parser("create", help="build a job folder and print its id"))
    jsub.add_parser("run", help="run a built job (blocking)").add_argument("job_id")
    jsub.add_parser("list").add_argument("--kind", choices=["full", "preview", "layout"])
    jsub.add_parser("status").add_argument("job_id")
    m = jsub.add_parser("merge", help="assemble BOP/COCO in a job folder (e.g. a standalone export)")
    m.add_argument("job_dir")
    m.add_argument("--project-dir", help="folder with the object models (default: the project folder)")
    p.set_defaults(func=cmd_job)

    p = sub.add_parser("render", help="build and run a job (blocking)")
    _job_args(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("export-script", help="zip that renders a project with only BlenderProc")
    p.add_argument("id")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_export_script)

    p = sub.add_parser("assets", help="asset index, downloads and linked datasets")
    asub = p.add_subparsers(dest="action", required=True)
    asub.add_parser("index").add_argument("--no-thumbs", action="store_true")
    asub.add_parser("download").add_argument("key")
    lk = asub.add_parser("link")
    lk.add_argument("key")
    lk.add_argument("folder", help="dataset folder ('' to unlink)")
    p.set_defaults(func=cmd_assets)

    p = sub.add_parser("probe", help="probe Blender render devices (cached in <data>/device.json)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("convert", help="convert an FBX/.blend upload to <name>.converted.glb with Blender")
    p.add_argument("source")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("schema", help="print the Project JSON schema")
    p.set_defaults(func=cmd_schema)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings_mod.configure(args.data_dir, args.assets_dir, args.cctextures_dir)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
