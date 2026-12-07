import blenderproc as bproc  # noqa: F401  (must be the first import)

"""Convert FBX / .blend (or anything Blender can import) to GLB, keeping one node per mesh object.

Usage: blenderproc run runner/convert_to_glb.py <input> <output.glb>
"""
import sys

import bpy

src, dst = sys.argv[-2], sys.argv[-1]
bproc.init()
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
low = src.lower()
if low.endswith(".blend"):
    with bpy.data.libraries.load(src, link=False) as (data_from, data_to):
        data_to.objects = list(data_from.objects)
    for ob in data_to.objects:
        if ob is not None and ob.type == "MESH":
            bpy.context.scene.collection.objects.link(ob)
else:
    bproc.loader.load_obj(src)
bpy.ops.object.select_all(action="DESELECT")
for ob in bpy.context.scene.objects:
    ob.select_set(ob.type == "MESH")
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_apply=True)
print("CONVERTED", dst)
