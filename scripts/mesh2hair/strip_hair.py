# strip_hair.py: a Tripo body whose hair is baked into the mesh, made ready for a separate hair model: the hair that hangs
# away from the skull (below the ears, or off the head's surface) is cut away; the cap that is the scalp stays.
#   blender -b -P strip_hair.py -- <rigged body.glb> <out.glb> [--lum 80] [--below 0.35] [--off 1.15]
# Hair = faces whose texture (at the face's UV centre) is darker than --lum, above the chest. Cut: hair faces lower than
# --below head radii under the head centre, or further than --off head radii from it.
import bpy, sys, os
import numpy as np
argv = sys.argv[sys.argv.index('--') + 1:]
def opt(k, d=None): return argv[argv.index(k) + 1] if k in argv else d
IN, OUT = argv[0], argv[1]
LUM = float(opt('--lum', '80')) / 255; BELOW = float(opt('--below', '0.35')); OFF = float(opt('--off', '1.15'))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=IN)
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.parent is None and o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
body = max((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: len(o.data.vertices))
me = body.data
HBN = next(b.name for b in arm.data.bones if b.name.endswith('Head') and 'Top' not in b.name)
vg = body.vertex_groups[HBN]
V = np.array([body.matrix_world @ v.co for v in me.vertices])
hw = np.zeros(len(V))
for v in me.vertices:
    for g in v.groups:
        if g.group == vg.index: hw[v.index] = g.weight
img = next(n.image for n in me.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
IW, IH = img.size
px = np.empty(IW * IH * 4, np.float32); img.pixels.foreach_get(px); px = px.reshape(IH, IW, 4)
uvd = me.uv_layers.active.data
ymax = V[:, 2].max(); height = ymax - V[:, 2].min()
# the skull: head-weighted vertices that are not hair (skin is lighter than the hair)
fc = np.zeros((len(me.polygons), 3)); fl = np.zeros(len(me.polygons))
for p in me.polygons:
    u = np.mean([uvd[li].uv[0] for li in p.loop_indices]); v = np.mean([uvd[li].uv[1] for li in p.loop_indices])
    c = px[min(int(v * IH), IH - 1), min(int(u * IW), IW - 1), :3]
    fl[p.index] = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    fc[p.index] = V[list(p.vertices)].mean(0)
hairf = (fl < LUM) & (fc[:, 2] > ymax - 0.40 * height)
vhair = np.zeros(len(V), bool)
for p in me.polygons:
    if hairf[p.index]: vhair[list(p.vertices)] = True
# the skull from all head-weighted vertices (the hair shell is the back of a Tripo head); its radius from the ears
headv = V[hw > 0.6]; skin = V[(hw > 0.6) & ~vhair]
HC = np.array([skin[:, 0].mean(), headv[:, 1].mean(), headv[:, 2].mean()])
HR = float((np.percentile(skin[:, 0], 98) - np.percentile(skin[:, 0], 2)) / 2)
ax = np.linalg.norm(fc[:, :2] - HC[:2], axis=1)
# cut only what hangs below the ears, close round the head axis (long hair down the back and over the shoulders)
cut = hairf & (fc[:, 2] < HC[2] - BELOW * HR) & (ax < OFF * HR)
print('STRIP faces', len(me.polygons), 'hair', int(hairf.sum()), 'cut', int(cut.sum()), 'head centre', HC.round(3), 'radius', round(HR, 3))
import bmesh
bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(cut)[0]], context='FACES'); bm.to_mesh(me); bm.free()
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=90, export_animations=True,
                          export_animation_mode='ACTIONS', export_skins=True, export_morph=True, export_morph_normal=False, export_tangents=False)
print('STRIP wrote', OUT, os.path.getsize(OUT))
