"""Render jobs: build a job folder, then run it (Blender workers + merge).

A job is a folder ``<data>/jobs/<job_id>/``::

    job.json            the Project as submitted
    worker_<k>.json     JobConfig of worker k (disjoint scene indices)
    status.json         state, per-worker progress, ETA, warnings, error, dataset summary
    log.txt             every line printed by the workers, prefixed with [w<k>]
    output/             frames/, bop/, coco/, hdf5/, dataset_info.json (see docs/dataset_format.md)

:func:`build_job` creates it (cheap, no Blender); :func:`run_job` runs it to completion (blocking) and is what
``itaca-datagen job run`` calls. Workers report progress as ``@@ITACA {json}`` lines on stdout.

Control while running (signals to the ``run_job`` process): ``SIGTERM``/``SIGINT`` cancel, ``SIGUSR1`` pauses
and ``SIGUSR2`` resumes the Blender workers.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, TextIO

from itaca_data_gen import assets
from itaca_data_gen.devices import blender_env, blenderproc_run, resolve_device
from itaca_data_gen.merge import merge_outputs
from itaca_data_gen.projects import project_dir
from itaca_data_gen.schema import AssetPaths, JobConfig, JobKind, Project
from itaca_data_gen.settings import settings

EVENT_PREFIX = "@@ITACA "
ACTIVE_STATES = ("queued", "running", "paused", "merging")
PACKAGE_PARENT = Path(__file__).resolve().parent.parent  # put on sys.path inside Blender


def job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9A-Za-z-]+", job_id):
        raise ValueError(f"invalid job id {job_id!r}")
    return settings().jobs_dir / job_id


def read_status(job_id: str) -> dict:
    return json.loads((job_dir(job_id) / "status.json").read_text())


def write_status(job_id: str, status: dict) -> None:
    f = job_dir(job_id) / "status.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=1))
    tmp.replace(f)


def list_jobs(kind: str | None = None) -> list[dict]:
    out = []
    for st in sorted(settings().jobs_dir.glob("*/status.json"), reverse=True):
        try:
            s = json.loads(st.read_text())
        except json.JSONDecodeError:
            continue
        if kind is None or s["kind"] == kind:
            out.append(s)
    return out


# ----------------------------------------------------------------------------------- building
def frames_per_scene(p: Project) -> int:
    c = p.camera
    return len(c.fixed_poses) if c.mode == "fixed" else c.poses_per_scene


def asset_paths(p: Project) -> AssetPaths:
    bg = p.scene.background
    comp: list[str] = []
    if bg.mode == "composite" and bg.composite_folder and Path(bg.composite_folder).is_dir():
        comp = sorted(str(f) for f in Path(bg.composite_folder).iterdir()
                      if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    s = settings()
    return AssetPaths(root=str(s.assets_dir),
                      hdris=assets.hdri_paths(bg.hdri_filters, bg.hdri if bg.mode == "hdri" else None),
                      cc_textures_dir=str(s.cctextures_dir), cc_textures=assets.cc_names(),
                      composite_images=comp)


PREVIEW_SAMPLES = {"fast": 8, "medium": 16, "high": 64}  #: quick render preview quality levels


def preview_overrides(p: Project, max_width: int = 400, frames: int = 3, samples: int = 16) -> Project:
    """Cheap settings for the quick render preview (one scene, few frames, low res, ``samples`` samples)."""
    q = p.model_copy(deep=True)
    intr = q.camera.intrinsics
    if intr.width > max_width:
        s = max_width / intr.width
        if intr.mode == "K":
            intr.K = [[intr.K[0][0] * s, 0, intr.K[0][2] * s], [0, intr.K[1][1] * s, intr.K[1][2] * s], [0, 0, 1]]
        intr.width, intr.height = int(round(intr.width * s)), int(round(intr.height * s))
    q.camera.poses_per_scene = min(q.camera.poses_per_scene, frames)
    q.camera.fixed_poses = q.camera.fixed_poses[:frames]
    q.output.quality.samples = samples
    q.output.quality.noise_threshold = max(q.output.quality.noise_threshold, 0.1)
    q.output.quality.max_bounces = min(q.output.quality.max_bounces, 4)
    q.output.formats = ["png"]
    q.output.workers = 1
    q.output.dataset.num_scenes = 1
    return q


def build_job(project: Project, kind: JobKind, scene_indices: list[int] | None = None,
              device_info: dict | None = None, label: str = "", preview_samples: int = 16) -> str:
    """Create the job folder (configs, ``status.json`` in state ``queued``) and return the job id.

    ``preview`` jobs get :func:`preview_overrides` applied here, rendered with ``preview_samples`` samples.
    """
    if kind == "preview":
        project = preview_overrides(project, samples=preview_samples)
    jid = time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(2).hex()
    jdir = job_dir(jid)
    out = jdir / "output"
    out.mkdir(parents=True)
    if scene_indices is None:
        scene_indices = list(range(project.output.dataset.num_scenes))
    nworkers = max(1, min(project.output.workers if kind == "full" else 1, len(scene_indices)))
    device = resolve_device(project.output.device, device_info or {"best": "CPU"})
    threads = project.output.cpu_threads or max(1, (os.cpu_count() or 1) // nworkers)
    paths = asset_paths(project)
    configs = []
    for k in range(nworkers):
        cfg = JobConfig(job_id=jid, kind=kind, project=project, project_dir=str(project_dir(project.id)),
                        output_dir=str(out), assets=paths, scene_indices=scene_indices[k::nworkers], worker_id=k,
                        device=device, cpu_threads=threads if device == "CPU" or nworkers > 1 else 0,
                        package_root=str(PACKAGE_PARENT))
        (jdir / f"worker_{k}.json").write_text(cfg.model_dump_json(indent=1))
        configs.append(cfg)
    total = frames_per_scene(project) * len(scene_indices) if kind != "layout" else len(scene_indices)
    status = {"id": jid, "kind": kind, "label": label, "project_id": project.id, "project_name": project.name,
              "state": "queued", "created": time.time(), "started": None, "finished": None,
              "workers": [{"id": k, "scenes": c.scene_indices, "done": 0, "state": "queued"} for k, c in
                          enumerate(configs)],
              "frames_done": 0, "frames_total": total, "device": device, "seed": project.output.dataset.seed,
              "num_scenes": len(scene_indices), "error": None, "warnings": [], "recent_frames": []}
    (jdir / "job.json").write_text(project.model_dump_json(indent=1))
    write_status(jid, status)
    return jid


def worker_cmd(cfg_path: Path) -> list[str]:
    return blenderproc_run("render_job.py", "--config", str(cfg_path))


# ----------------------------------------------------------------------------------- running
class _Run:
    """State of one running job: worker processes, status bookkeeping and signal handling."""

    def __init__(self, job_id: str, echo: bool) -> None:
        self.jid = job_id
        self.jdir = job_dir(job_id)
        self.echo = echo
        self.status = read_status(job_id)
        self.lock = threading.RLock()
        self.procs: list[subprocess.Popen] = []
        self.cancelled = False

    def update(self, **kw: Any) -> None:
        with self.lock:
            self.status.update(kw)
            write_status(self.jid, self.status)

    def signal_workers(self, sig: int) -> None:
        for p in self.procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, sig)

    def on_signal(self, signum: int, _frame: Any) -> None:
        if signum in (signal.SIGTERM, signal.SIGINT):
            self.cancelled = True
            (self.jdir / "STOP").write_text("stop")
            self.signal_workers(signal.SIGCONT)
            self.signal_workers(signal.SIGTERM)
        elif signum == signal.SIGUSR1:
            self.signal_workers(signal.SIGSTOP)
            self.update(state="paused")
        elif signum == signal.SIGUSR2:
            self.signal_workers(signal.SIGCONT)
            self.update(state="running")

    def read_worker(self, worker: int, p: subprocess.Popen, log: TextIO) -> None:
        assert p.stdout is not None
        for line in p.stdout:
            with self.lock:
                log.write(f"[w{worker}] {line}")
            if line.startswith(EVENT_PREFIX):
                try:
                    ev = json.loads(line[len(EVENT_PREFIX):])
                except json.JSONDecodeError:
                    continue
                self.handle_event(worker, ev)
                if self.echo:
                    print(f"[w{worker}] {line.rstrip()[:300]}", flush=True)
            elif self.echo and ("Error" in line or "Traceback" in line):
                print(f"[w{worker}] {line.rstrip()[:300]}", flush=True)
        p.wait()

    def handle_event(self, worker: int, ev: dict) -> None:
        with self.lock:
            s = self.status
            w = s["workers"][worker]
            kind = ev["event"]
            if kind == "frame":
                w["done"] = ev["done"]
                w["state"] = "running"
                s["frames_done"] = sum(x["done"] for x in s["workers"])
                s["recent_frames"] = ([{"stem": ev["stem"], "ext": ev["ext"]}] + s["recent_frames"])[:200]
                el = time.time() - (s["started"] or time.time())
                s["eta"] = el / max(s["frames_done"], 1) * (s["frames_total"] - s["frames_done"])
            elif kind == "render_frame":
                w["rendered"] = ev["done"]
                s["frames_rendered"] = sum(x.get("rendered", x["done"]) for x in s["workers"])
                el = time.time() - (s["started"] or time.time())
                s["eta"] = el / max(s["frames_rendered"], 1) * (s["frames_total"] - s["frames_rendered"])
            elif kind == "start":
                w["state"] = "running"
            elif kind == "done":
                w["state"] = "done"
            elif kind == "warning":
                s["warnings"] = (s["warnings"] + [ev["message"]])[-50:]
            elif kind == "error":
                w["state"] = "failed"
                s["error"] = ev["message"]
            elif kind == "layout":
                s["frames_done"] += 1
            elif kind == "scene_done":
                w.setdefault("scene_seconds", []).append(ev.get("seconds"))
            write_status(self.jid, s)

    def run(self) -> dict:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
            signal.signal(sig, self.on_signal)
        self.update(state="running", started=time.time(), pid=os.getpid())
        with open(self.jdir / "log.txt", "a", buffering=1) as log:
            for w in self.status["workers"]:
                self.procs.append(subprocess.Popen(
                    worker_cmd(self.jdir / f"worker_{w['id']}.json"), env=blender_env(), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True))
            readers = [threading.Thread(target=self.read_worker, args=(k, p, log)) for k, p in enumerate(self.procs)]
            for t in readers:
                t.start()
            for t in readers:
                t.join()
        codes = [p.returncode for p in self.procs]
        if self.cancelled:
            self.update(state="cancelled", finished=time.time())
        elif any(codes):
            self.update(state="failed", finished=time.time(),
                        error=self.status.get("error") or f"worker exit codes {codes}; see log.txt")
        elif self.status["kind"] == "full":
            self.update(state="merging")
            try:
                self.update(state="done", finished=time.time(), frames_done=self.status["frames_total"],
                            dataset=merge_outputs(self.jdir))
            except Exception as exc:  # report any merge problem in the job status
                self.update(state="failed", finished=time.time(), error=f"merge failed: {exc}")
        else:
            self.update(state="done", finished=time.time())
        return self.status


def run_job(job_id: str, echo: bool = True) -> dict:
    """Run a built job to completion (blocking) and return its final status."""
    status = read_status(job_id)
    if status["state"] != "queued":
        raise RuntimeError(f"job {job_id} is {status['state']}, not queued")
    return _Run(job_id, echo).run()
