"""Headless Blender post-processing for TRELLIS.2 GLBs.

blender -b --factory-startup -P trellis2/blender_post.py -- \
    --in raw.glb --out-dir DIR --name NAME [--height 1.8] [--tris 0] [--res 640] [--samples 24]

1. import the GLB, flatten the hierarchy and apply transforms
2. normalise: centre on X/Y, feet (lowest point) on Z=0, scale to --height metres (0 = keep)
3. optional Decimate (collapse) to --tris triangles (UVs and textures are kept)
4. report.json: tris/verts, dimensions, loose parts, non-manifold edges, textures
5. preview.png: 2 rows x 4 views (front, right, back, three-quarter); top row textured,
   bottom row clay (geometry only - fingers, silhouettes, holes are easiest to judge here)
6. export DIR/NAME.glb
"""
import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--height", type=float, default=1.8)
ap.add_argument("--tris", type=int, default=0)
ap.add_argument("--res", type=int, default=640)
ap.add_argument("--samples", type=int, default=24)
a = ap.parse_args(argv)
os.makedirs(a.out_dir, exist_ok=True)

# ---------------------------------------------------------------- import
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.inp)
scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh objects in " + a.inp)

for o in meshes:  # flatten hierarchy, keep world transform
    mw = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = mw
for o in [o for o in scene.objects if o.type != "MESH"]:
    bpy.data.objects.remove(o, do_unlink=True)

bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
obj.name = a.name
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def bbox():
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return co.min(0), co.max(0)


def tri_count():
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


raw_tris = tri_count()
lo, hi = bbox()
raw_dims = (hi - lo).tolist()

# ---------------------------------------------------------------- normalise
scale = a.height / (hi[2] - lo[2]) if a.height > 0 and hi[2] > lo[2] else 1.0
centre = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
obj.location = -centre * scale
obj.scale = (scale, scale, scale)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# ---------------------------------------------------------------- decimate
if a.tris and tri_count() > a.tris:
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = a.tris / tri_count()
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)

# ---------------------------------------------------------------- stats
bm = bmesh.new()
bm.from_mesh(obj.data)
# glTF stores per-vertex UVs/normals, so the importer splits vertices along every UV
# seam - unwelded, each UV chart would count as a loose part with open borders. Weld a
# throwaway copy for the topology stats (the exported mesh is not touched).
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * float(max(hi - lo)))
non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
boundary = sum(1 for e in bm.edges if e.is_boundary)
seen, parts, part_sizes = set(), 0, []
bm.faces.ensure_lookup_table()
for f in bm.faces:
    if f.index in seen:
        continue
    parts += 1
    stack, n = [f], 0
    seen.add(f.index)
    while stack:
        cur = stack.pop()
        n += 1
        for e in cur.edges:
            for nf in e.link_faces:
                if nf.index not in seen:
                    seen.add(nf.index)
                    stack.append(nf)
    part_sizes.append(n)
bm.free()

textures = []
for mat in obj.data.materials:
    if mat and mat.use_nodes:
        for nd in mat.node_tree.nodes:
            if nd.type == "TEX_IMAGE" and nd.image:
                socket = nd.outputs["Color"].links[0].to_socket.name if nd.outputs["Color"].links else "?"
                textures.append({"material": mat.name, "image": nd.image.name,
                                 "size": list(nd.image.size), "feeds": socket})

lo, hi = bbox()
report = {
    "input": a.inp,
    "raw_tris": raw_tris,
    "raw_dims": [round(x, 4) for x in raw_dims],
    "scale_applied": round(scale, 5),
    "tris": tri_count(),
    "verts": len(obj.data.vertices),
    "dims_m": [round(x, 4) for x in (hi - lo).tolist()],
    "loose_parts": parts,
    "largest_parts_faces": sorted(part_sizes, reverse=True)[:5],
    "non_manifold_edges": non_manifold,
    "boundary_edges": boundary,
    "uv_layers": [uv.name for uv in obj.data.uv_layers],
    "materials": [m.name for m in obj.data.materials if m],
    "textures": textures,
    "preview_layout": "row 1 textured, row 2 clay; columns: front(-Y), right(+X), back(+Y), three-quarter",
}

# ---------------------------------------------------------------- export
glb_out = os.path.join(a.out_dir, a.name + ".glb")
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.ops.export_scene.gltf(filepath=glb_out, export_format="GLB", use_selection=True)
report["output_glb"] = glb_out

# ---------------------------------------------------------------- previews
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = a.samples
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = a.res
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"

world = bpy.data.worlds.new("bg")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.42, 0.42, 0.45, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
scene.world = world

for name, rot, energy in (("key", (math.radians(50), 0, math.radians(-35)), 3.0),
                          ("fill", (math.radians(60), 0, math.radians(140)), 1.2)):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = energy
    lo_ = bpy.data.objects.new(name, ld)
    lo_.rotation_euler = rot
    scene.collection.objects.link(lo_)

dims = hi - lo
cam_d = bpy.data.cameras.new("cam")
cam_d.type = "ORTHO"
cam_d.ortho_scale = max(dims) * 1.12
cam = bpy.data.objects.new("cam", cam_d)
scene.collection.objects.link(cam)
scene.camera = cam
target = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))
dist = max(dims) * 3

clay = bpy.data.materials.new("clay")
clay.use_nodes = True
bsdf = clay.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.3, 0.29, 0.27, 1)   # mid clay: shading stays readable
bsdf.inputs["Roughness"].default_value = 0.55

views = [("front", 0), ("right", 90), ("back", 180), ("threeq", -35)]
tiles = []
for row, override in (("tex", None), ("clay", clay)):
    bpy.context.view_layer.material_override = override
    for vname, az in views:
        r = math.radians(az)
        direction = Vector((math.sin(r), -math.cos(r), 0.12 if vname == "threeq" else 0.0)).normalized()
        cam.location = target + direction * dist
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        path = os.path.join(a.out_dir, f"_view_{row}_{vname}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path)
        px = np.empty(a.res * a.res * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        tiles.append(px.reshape(a.res, a.res, 4))
        bpy.data.images.remove(img)
        os.remove(path)
bpy.context.view_layer.material_override = None

# Blender image rows run bottom-up: put the textured row on top.
top = np.concatenate(tiles[:4], axis=1)
bottom = np.concatenate(tiles[4:], axis=1)
sheet = np.concatenate([bottom, top], axis=0)
h, w = sheet.shape[:2]
out_img = bpy.data.images.new("preview", w, h, alpha=True)
out_img.pixels.foreach_set(sheet.ravel())
out_img.filepath_raw = os.path.join(a.out_dir, "preview.png")
out_img.file_format = "PNG"
out_img.save()
report["preview"] = out_img.filepath_raw

with open(os.path.join(a.out_dir, "report.json"), "w") as f:
    json.dump(report, f, indent=1)
print("REPORT", json.dumps(report))
