"""Asset index (HDRIs, CC0 textures, optional datasets) with thumbnails, and dataset downloads.

The index lives in ``<assets>/index.json`` and the thumbnails in ``<assets>/thumbs/{hdri,cc}/<name>.jpg``.
Paths in the index are relative (HDRIs to the assets folder, CC textures to the CC texture folder), so the
index stays valid when the folders are moved or mounted elsewhere. Rebuild it with
``itaca-datagen assets index``.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from itaca_data_gen.settings import settings

# Downloads offered by the dashboard (all via `blenderproc download <cmd>`). {assets} / {cctextures}
# are replaced by the configured folders.
DOWNLOADABLE = {
    "haven_hdris": {"title": "Poly Haven HDRIs (1k)", "cmd": ["haven", "{assets}/haven", "--types", "hdris",
                                                             "--resolution", "1k", "--threads", "8"],
                    "size": "~1.5 GB", "license": "CC0"},
    "haven_hdris_2k": {"title": "Poly Haven HDRIs (2k)", "cmd": ["haven", "{assets}/haven_2k", "--types", "hdris",
                                                                "--resolution", "2k", "--threads", "8"],
                       "size": "~6 GB", "license": "CC0"},
    "cc_textures": {"title": "ambientCG CC0 PBR textures (2K)", "cmd": ["cc_textures", "{cctextures}"],
                    "size": "~45 GB (full set)", "license": "CC0"},
    "haven_textures": {"title": "Poly Haven textures", "cmd": ["haven", "{assets}/haven", "--types", "textures"],
                       "size": "~10 GB", "license": "CC0"},
    "ikea": {"title": "IKEA 3D models", "cmd": ["ikea", "{assets}/datasets/ikea"], "size": "~2 GB",
             "license": "see ikea.csail.mit.edu"},
    "pix3d": {"title": "Pix3D", "cmd": ["pix3d", "{assets}/datasets/pix3d"], "size": "~3.5 GB",
              "license": "CC-BY 4.0"},
    "scenenet": {"title": "SceneNet (scenes)", "cmd": ["scenenet", "{assets}/datasets/scenenet"],
                 "size": "~1 GB + textures", "license": "research only"},
    "blenderkit": {"title": "BlenderKit (free materials)", "cmd": ["blenderkit", "{assets}/datasets/blenderkit",
                                                                  "--categories", "materials"],
                   "size": "large", "license": "Royalty Free / CC0"},
}

# Datasets that need manual download / license acceptance.
MANUAL = {
    "front3d": {"title": "3D-FRONT / 3D-FUTURE", "url": "https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset",
                "steps": "Request access on the Tianchi page, accept the license, download 3D-FRONT, 3D-FUTURE-model "
                         "and 3D-FRONT-texture, extract them into one folder and point the Assets page at it."},
    "replica": {"title": "Replica", "url": "https://github.com/facebookresearch/Replica-Dataset",
                "steps": "Accept the license in the Replica repo, run its download script, then point at the folder."},
    "bop": {"title": "BOP datasets (YCB-V, T-LESS, LM-O, ...)", "url": "https://bop.felk.cvut.cz/datasets/",
            "steps": "Download '<ds>_base.zip' and '<ds>_models.zip' from the BOP site (or HuggingFace "
                     "bop-benchmark), unzip into one folder; BOP object models can then be used as distractors."},
    "shapenet": {"title": "ShapeNetCore.v2", "url": "https://shapenet.org",
                 "steps": "Register and accept the terms on shapenet.org, download ShapeNetCore.v2 and point at it."},
    "matterport3d": {"title": "Matterport3D", "url": "https://niessner.github.io/Matterport/",
                     "steps": "Sign the terms of use, get download_mp.py, run `blenderproc download matterport3d "
                              "<download_mp.py> <out>`."},
}

CC_MAPS = ("Color", "NormalGL", "Roughness")

_lock = threading.Lock()
_index_cache: dict | None = None


def _hdri_thumb(src: Path, dst: Path) -> None:
    img = cv2.imread(str(src), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        return
    img = cv2.resize(img, (256, 128), interpolation=cv2.INTER_AREA)
    tm = cv2.createTonemapReinhard(gamma=2.2, intensity=0.0, light_adapt=0.0, color_adapt=0.0)
    ldr = np.clip(np.nan_to_num(tm.process(img.astype(np.float32))) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst), ldr, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _cc_thumb(src: Path, dst: Path) -> None:
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return
    cv2.imwrite(str(dst), cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])


def cc_category(name: str) -> str:
    i = 0
    while i < len(name) and not name[i].isdigit():
        i += 1
    return name[:i] or name


def build_index(thumbs: bool = True) -> dict:
    """Scan the asset folders and (re)build the index + missing thumbnails."""
    global _index_cache
    s = settings()
    (s.thumbs_dir / "hdri").mkdir(parents=True, exist_ok=True)
    (s.thumbs_dir / "cc").mkdir(parents=True, exist_ok=True)
    hdris = []
    for root in sorted(s.assets_dir.glob("haven*/hdris")):
        for d in sorted(root.iterdir()):
            files = sorted(d.glob("*.hdr")) + sorted(d.glob("*.exr"))
            if not files:
                continue
            t = s.thumbs_dir / "hdri" / f"{d.name}.jpg"
            if thumbs and not t.exists():
                _hdri_thumb(files[0], t)
            hdris.append({"name": d.name, "path": str(files[0].relative_to(s.assets_dir)),
                          "thumb": f"hdri/{d.name}.jpg", "size": files[0].stat().st_size})
    cc = []
    if s.cctextures_dir.exists():
        for d in sorted(s.cctextures_dir.iterdir()):
            col = d / f"{d.name}_2K-JPG_Color.jpg"
            if not col.exists():
                col = d / f"{d.name}_2K_Color.jpg"
            if not col.exists():
                continue
            t = s.thumbs_dir / "cc" / f"{d.name}.jpg"
            if thumbs and not t.exists():
                _cc_thumb(col, t)
            cc.append({"name": d.name, "category": cc_category(d.name), "thumb": f"cc/{d.name}.jpg",
                       "color": str(col.relative_to(s.cctextures_dir))})
    datasets = {key: {"installed": installed(key)} for key in DOWNLOADABLE}
    index = {"built": time.time(), "hdris": hdris, "cc_textures": cc, "datasets": datasets, "links": load_links()}
    with _lock:
        s.index_file.parent.mkdir(parents=True, exist_ok=True)
        s.index_file.write_text(json.dumps(index))
        _index_cache = index
    return index


def _download_target(key: str) -> Path:
    s = settings()
    return Path(DOWNLOADABLE[key]["cmd"][1].format(assets=s.assets_dir, cctextures=s.cctextures_dir))


def installed(key: str) -> bool:
    p = _download_target(key)
    if key.startswith("haven_hdris"):
        p = p / "hdris"
    elif key == "haven_textures":
        p = p / "textures"
    return p.exists() and any(p.iterdir())


def load_links() -> dict:
    f = settings().links_file
    return json.loads(f.read_text()) if f.exists() else {}


def set_link(key: str, folder: str) -> dict:
    """Remember the folder of a manually downloaded dataset (empty folder = forget it)."""
    links = load_links()
    if folder:
        links[key] = folder
    else:
        links.pop(key, None)
    f = settings().links_file
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(links, indent=2))
    return links


def get_index() -> dict:
    global _index_cache
    if _index_cache is None:
        f = settings().index_file
        if not f.exists():
            return build_index()
        _index_cache = json.loads(f.read_text())
    return _index_cache


def hdri_file(name: str) -> Path | None:
    """Absolute path of an HDRI by asset name."""
    item = next((h for h in get_index()["hdris"] if h["name"] == name), None)
    return settings().assets_dir / item["path"] if item else None


def cc_file(name: str, kind: str) -> Path | None:
    """Absolute path of a CC texture map (``kind`` in :data:`CC_MAPS`), if present."""
    if kind not in CC_MAPS or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        return None
    f = settings().cctextures_dir / name / f"{name}_2K-JPG_{kind}.jpg"
    return f if f.exists() else None


def hdri_paths(filters: list[str], specific: str | None = None) -> list[str]:
    """Absolute paths of the candidate HDRIs: one named HDRI, or all whose name contains a filter."""
    items = get_index()["hdris"]
    if specific:
        items = [h for h in items if h["name"] == specific] or items
    elif filters:
        fl = [f.lower() for f in filters]
        items = [h for h in items if any(f in h["name"].lower() for f in fl)] or items
    root = settings().assets_dir
    return [str(root / h["path"]) for h in items]


def cc_names() -> list[str]:
    return [c["name"] for c in get_index()["cc_textures"]]


def disk_usage() -> dict:
    s = settings()
    folders = {name: s.assets_dir / name for name in ("haven", "haven_2k", "datasets", "thumbs")}
    folders["cctextures"] = s.cctextures_dir
    return {name: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) for name, p in folders.items()
            if p.exists()}


def download(key: str, on_progress: Callable[[float, str], None]) -> None:
    """Run ``blenderproc download`` for a :data:`DOWNLOADABLE` entry, then rebuild the index.

    ``on_progress(fraction, last_line)`` is called whenever the tool prints output.
    """
    s = settings()
    cmd = ["blenderproc", "download"] + [c.format(assets=s.assets_dir, cctextures=s.cctextures_dir)
                                         for c in DOWNLOADABLE[key]["cmd"]]
    s.assets_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(s.assets_dir))
    assert proc.stdout is not None
    pct = re.compile(rb"(\d{1,3})%")
    progress, buf = 0.0, b""
    while chunk := proc.stdout.read1(4096):
        buf = (buf + chunk)[-400:]
        found = pct.findall(buf)
        if found:
            progress = min(int(found[-1]), 100) / 100
        lines = buf.decode(errors="ignore").replace("\r", "\n").strip().splitlines()
        on_progress(progress, lines[-1] if lines else "")
    if proc.wait() != 0:
        raise RuntimeError(f"`{' '.join(cmd)}` failed with exit code {proc.returncode}")
    build_index()
