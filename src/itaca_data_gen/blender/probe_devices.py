import blenderproc as bproc  # noqa: F401  (must be the first import)

"""Probe Cycles render devices inside Blender. Run: blenderproc run runner/probe_devices.py [out.json]

Writes JSON {"blender_version", "devices": [{type, name, id}], "best": "OPTIX|CUDA|HIP|METAL|ONEAPI|CPU",
"principled_inputs": [...]} to the given path (or prints it).
"""
import json
import sys

import bpy

prefs = bpy.context.preferences.addons["cycles"].preferences
devices, best = [], "CPU"
for dtype in ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"]:
    try:
        found = prefs.get_devices_for_type(dtype)
    except Exception:  # unsupported type on this platform/build
        found = []
    for d in found:
        devices.append({"type": d.type, "name": d.name, "id": d.id})
    if best == "CPU" and any(d.type == dtype for d in found):
        best = dtype

mat = bpy.data.materials.new("probe")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
result = {
    "blender_version": bpy.app.version_string,
    "devices": devices,
    "best": best,
    "principled_inputs": [i.name for i in bsdf.inputs],
}
out = sys.argv[-1] if sys.argv[-1].endswith(".json") else None
if out:
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
print("PROBE_RESULT " + json.dumps(result))
