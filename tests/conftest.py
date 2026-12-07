"""Test configuration: data in a temporary directory; assets are the repository's assets/ (read-only)."""
import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["ITACA_DATA_DIR"] = tempfile.mkdtemp(prefix="itaca_data_gen_test_")
os.environ.setdefault("ITACA_ASSETS_DIR", str(ROOT / "assets"))
os.environ.pop("PYTHONPATH", None)


def pytest_addoption(parser):
    parser.addoption("--e2e", action="store_true", help="run the Blender end-to-end render test")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--e2e"):
        return
    skip = pytest.mark.skip(reason="needs --e2e (renders with Blender, ~1 min)")
    for item in items:
        if "e2e" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def samples() -> Path:
    return ROOT / "src" / "itaca_data_gen" / "samples"


@pytest.fixture(scope="session")
def bottle_spec(samples, tmp_path_factory):
    """Spray bottle imported through the real mesh pipeline (canonical frame, hull, stable poses)."""
    import shutil

    from itaca_data_gen import meshproc
    d = tmp_path_factory.mktemp("bottle")
    shutil.copy(samples / "spray_bottle.obj", d / "source.obj")
    shutil.copy(samples / "spray_bottle.mtl", d / "spray_bottle.mtl")
    return meshproc.create_object(d / "source.obj", d, "objects/x", name="spray_bottle")
