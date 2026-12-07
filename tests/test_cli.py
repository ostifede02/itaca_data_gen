"""The ``itaca-datagen`` command line (no Blender needed)."""

import json

from itaca_data_gen import jobs, projects
from itaca_data_gen.cli import main


def test_schema_lists_the_project_definitions(capsys):
    assert main(["schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["title"] == "Project"
    assert {"PoseSpec", "MaterialSpec", "OutputSpec"} <= set(schema["$defs"])


def test_project_create_export_import(tmp_path, capsys):
    assert main(["project", "create", "cli test", "--preset", "Bin picking"]) == 0
    pid = capsys.readouterr().out.strip()
    assert projects.load_project(pid).scene.support.type == "bin"
    out = tmp_path / "p.json"
    assert main(["project", "export", pid, "-o", str(out)]) == 0
    assert main(["project", "import", str(out)]) == 0
    new = projects.load_project(capsys.readouterr().out.strip())
    assert new.name == "cli test (imported)" and new.scene.support.type == "bin"


def test_demo_validates_and_builds_a_preview_job(capsys):
    assert main(["project", "demo"]) == 0
    pid = capsys.readouterr().out.strip()
    assert main(["validate", "--project", pid]) == 0
    capsys.readouterr()
    assert main(["job", "create", "--project", pid, "--kind", "preview", "--width", "200"]) == 0
    jid = capsys.readouterr().out.strip()
    st = jobs.read_status(jid)
    assert st["state"] == "queued" and st["kind"] == "preview" and st["num_scenes"] == 1
    cfg = json.loads((jobs.job_dir(jid) / "worker_0.json").read_text())
    assert cfg["project"]["camera"]["intrinsics"]["width"] == 200
    assert cfg["project"]["output"]["formats"] == ["png"]


def test_export_script_zip(tmp_path, capsys):
    import zipfile

    assert main(["project", "demo"]) == 0
    pid = capsys.readouterr().out.strip()
    out = tmp_path / "demo.zip"
    assert main(["export-script", pid, "-o", str(out)]) == 0
    names = set(zipfile.ZipFile(out).namelist())
    assert {"job.json", "render_job.py", "run.sh", "README.md", "itaca_data_gen/sampling.py",
            "itaca_data_gen/obb.py"} <= names
    assert sum(n.endswith("model.glb") for n in names) == 2
    cfg = json.loads(zipfile.ZipFile(out).read("job.json"))
    assert cfg["package_root"] == "." and cfg["project_dir"] == "project"
