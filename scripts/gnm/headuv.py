
# Gives the Tripo head/neck/collar its own 4K material and a spherical UV, so the reference photos can be projected onto it.
# blender -b -P headuv.py -- body.glb outdir
import bpy, sys, math, numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
glb, out = argv[0], argv[1]
F = Vector((1, 0, 0)); UP = Vector((0, 0, 1)); SIDE = F.cross(UP)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and not any(m.type == 'ARMATURE' for m in o.modifiers): bpy.data.objects.remove(o, do_unlink=True)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
body = max([o for o in bpy.context.scene.objects if o.type == 'MESH'], key=lambda o: len(o.data.vertices))
me = body.data; mw = body.matrix_world
BV = np.array([tuple(mw @ v.co) for v in me.vertices]); BN = np.array([tuple((mw.to_3x3() @ v.normal).normalized()) for v in me.vertices])
top = BV[:, 2].max(); S = (top - BV[:, 2].min()) / 1.67
eye_z = top - 0.118 * S; zcut = eye_z - float(argv[2] if len(argv) > 2 else 0.20) * S
hv = BV[BV[:, 2] > eye_z - 0.05 * S]; c = np.array([hv[:, 0].mean(), hv[:, 1].mean(), eye_z])
uvl = me.uv_layers.active.data
def base_image(m):
    if not (m and m.use_nodes): return None
    for lk in m.node_tree.links:
        if lk.to_socket.name == 'Base Color' and lk.from_node.type == 'TEX_IMAGE': return lk.from_node.image
    for nd in m.node_tree.nodes:
        if nd.type == 'TEX_IMAGE' and nd.image and 'basecolor' in nd.image.name.lower(): return nd.image
    return None
imgs = [base_image(m) for m in me.materials]
print('BASE images', [i.name if i else None for i in imgs])
sel_idx = [p.index for p in me.polygons if all(BV[v, 2] > zcut for v in p.vertices)]
sel = [me.polygons[i] for i in sel_idx]
assert all(len(p.vertices) == 3 for p in sel), 'expects triangles'
T = len(sel)
P = np.zeros((T, 3, 3)); N_ = np.zeros((T, 3, 3)); OUV = np.zeros((T, 3, 2)); NUV = np.zeros((T, 3, 2)); MI = np.zeros(T, int)
f_, s_ = np.array(F), np.array(SIDE)
for k, p in enumerate(sel):
    P[k] = BV[list(p.vertices)]; N_[k] = BN[list(p.vertices)]; MI[k] = p.material_index
    OUV[k] = [tuple(uvl[l].uv) for l in p.loop_indices]
# keep the old images on disk for the fallback colour
names = []
for i, im in enumerate(imgs):
    if im is None: names.append(''); continue
    pth = out + '/old_%d.png' % i; im.filepath_raw = pth; im.file_format = 'PNG'; im.save(); names.append(pth)
# non-overlapping unwrap of the head region (collar and hair shells must not share texels)
bpy.context.view_layer.objects.active = body; body.select_set(True)
import bmesh
all_uv = np.zeros(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get('uv', all_uv)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE')
bm = bmesh.from_edit_mesh(me); bm.faces.ensure_lookup_table(); ss = set(sel_idx)
for v in bm.verts: v.select = False
for e in bm.edges: e.select = False
for f_ in bm.faces: f_.select = f_.index in ss
bm.select_flush_mode(); bmesh.update_edit_mesh(me)
print('selected faces', sum(1 for f_ in bm.faces if f_.select))
bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.004, area_weight=0.0, correct_aspect=True, scale_to_bounds=True)
bpy.ops.object.mode_set(mode='OBJECT')
me = body.data; uvl = me.uv_layers.active.data
new_uv = np.zeros(len(me.loops) * 2, np.float32); uvl.foreach_get('uv', new_uv)
keep = np.ones(len(me.loops), bool)
for i in sel_idx:
    for l in me.polygons[i].loop_indices: keep[l] = False
new_uv = new_uv.reshape(-1, 2); new_uv[keep] = all_uv.reshape(-1, 2)[keep]; uvl.foreach_set('uv', new_uv.reshape(-1))
sel = [me.polygons[i] for i in sel_idx]
for k, p in enumerate(sel):
    NUV[k] = [tuple(uvl[l].uv) for l in p.loop_indices]
print('NUV range', NUV.reshape(-1, 2).min(0).round(3).tolist(), NUV.reshape(-1, 2).max(0).round(3).tolist())
np.savez(out + '/head_tris.npz', P=P, N=N_, OUV=OUV, NUV=NUV, MI=MI, imgs=np.array(names), c=c, S=S, zcut=zcut, eye_z=eye_z)
# new material + UVs
hd = bpy.data.materials.new('tripo_head_hd'); hd.use_nodes = True
bsdf = hd.node_tree.nodes['Principled BSDF']
import os
ph = bpy.data.images.new('head_hd', 64, 64); ph.filepath_raw = out + '/head_hd_placeholder.png'; ph.file_format = 'PNG'; ph.save()
tx = hd.node_tree.nodes.new('ShaderNodeTexImage'); tx.image = ph
hd.node_tree.links.new(tx.outputs[0], bsdf.inputs['Base Color'])
bsdf.inputs['Metallic'].default_value = 0.0; bsdf.inputs['Roughness'].default_value = 0.62
if 'Specular IOR Level' in bsdf.inputs: bsdf.inputs['Specular IOR Level'].default_value = 0.3
me.materials.append(hd); hi = len(me.materials) - 1
for k, p in enumerate(sel):
    p.material_index = hi
bpy.ops.wm.save_as_mainfile(filepath=out + '/body_hd.blend')
print('HEADUV done tris', T, 'zcut', round(zcut, 4), 'S', round(S, 4))
