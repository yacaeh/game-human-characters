
# Mesh2Hair strands (from the rest-pose body bust) on the game glb; optional: hide our hair shell + locks
import bpy, sys, json, numpy as np, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]
game, spos, sjs, njs, outp, views, hide = a[0], a[1], a[2], a[3], a[4], a[5].split(','), a[6] == '1'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=game)
for o in list(bpy.data.objects):
    if o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
for o in bpy.data.objects:
    if o.type == 'ARMATURE': o.data.pose_position = 'REST'
if hide:
    import bmesh
    for o in [o for o in bpy.data.objects if o.type == 'MESH']:
        bm = bmesh.new(); bm.from_mesh(o.data); uvl = bm.loops.layers.uv.active; kill = []
        for f in bm.faces:
            u = sum(l[uvl].uv.x for l in f.loops) / len(f.loops); v = sum(l[uvl].uv.y for l in f.loops) / len(f.loops)
            if (0.5 <= u < 0.75 and 0.25 <= v < 0.5) or (0.5 <= u <= 1.0 and 0.0 <= v < 0.25): kill.append(f)
        bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(o.data); bm.free(); print('M2H hid shell faces', len(kill))
nm = json.load(open(njs)); sj = json.load(open(sjs))
S = np.fromfile(spos, np.float32).reshape(sj['strandCount'], sj['pps'], 3).astype(np.float64)
raw = S / nm['scale'] - np.array(nm['offset'])
W = np.stack([raw[..., 0], -raw[..., 2], raw[..., 1]], -1)
fit = len(a) > 7 and a[7] == '1'
if fit:
    # seat the Tripo-derived groom on the GNM head: roots onto the scalp, every point kept outside the skin, segment lengths kept
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); vs, fs = [], []
    for o in [o for o in bpy.data.objects if o.type == 'MESH']:
        e = o.evaluated_get(dg); m = e.to_mesh(); M = o.matrix_world; b0 = len(vs)
        vs += [M @ v.co for v in m.vertices]; fs += [[b0 + i for i in p.vertices] for p in m.polygons]; e.to_mesh_clear()
    bvh = BVHTree.FromPolygons(vs, fs)
    Ns, Pp = W.shape[:2]; seg = np.linalg.norm(np.diff(W, axis=1), axis=2); tt = np.linspace(0, 1, Pp)
    clear = (0.4 + 2.6 * tt ** 0.7) * 1e-3; moved = 0
    for si in range(Ns):
        P_ = W[si]
        loc, n, fi, d = bvh.find_nearest(Vector(P_[0]), 0.05)
        if loc is not None:
            sd = (Vector(P_[0]) - loc).dot(n)
            if sd < clear[0] or sd > 0.004:
                delta = np.array(loc + n * clear[0]) - P_[0]; P_ += delta[None] * np.exp(-tt * 3)[:, None]; moved += 1
        for k in range(1, Pp):
            dv = P_[k] - P_[k - 1]; L = np.linalg.norm(dv) + 1e-12; P_[k] = P_[k - 1] + dv / L * seg[si, k - 1]
            loc, n, fi, d = bvh.find_nearest(Vector(P_[k]), 0.03)
            if loc is not None:
                sd = (Vector(P_[k]) - loc).dot(n)
                if sd < clear[k]: P_[k] = P_[k] + np.array(n) * (clear[k] - sd)
        W[si] = P_
    print('M2H fitted strands', Ns, 'roots moved', moved)
np.save(outp + '_strands_body.npy', W.astype(np.float32))
cv = bpy.data.hair_curves.new('m2h'); cv.add_curves([sj['pps']] * sj['strandCount'])
cv.position_data.foreach_set('vector', W.reshape(-1).astype(np.float32))
rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
t = np.tile(np.linspace(0, 1, sj['pps']), sj['strandCount']); rad.data.foreach_set('value', (0.00004 * (1 - 0.7 * t)).astype(np.float32))
ob = bpy.data.objects.new('m2h_hair', cv); bpy.context.scene.collection.objects.link(ob)
mat = bpy.data.materials.new('hair'); mat.use_nodes = True; nt = mat.node_tree
for n in list(nt.nodes):
    if n.type != 'OUTPUT_MATERIAL': nt.nodes.remove(n)
hb = nt.nodes.new('ShaderNodeBsdfHairPrincipled'); hb.parametrization = 'MELANIN'
hb.inputs['Melanin'].default_value = 0.95; hb.inputs['Melanin Redness'].default_value = 0.15; hb.inputs['Roughness'].default_value = 0.35; hb.inputs['Radial Roughness'].default_value = 0.45
nt.links.new(hb.outputs[0], nt.nodes['Material Output'].inputs[0]); cv.materials.append(mat)
sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = 48; sc.cycles.device = 'GPU'
sc.render.resolution_x = 640; sc.render.resolution_y = 720; sc.view_settings.view_transform = 'AgX'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.3, 0.31, 0.33, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
c = W.reshape(-1, 3); tgt = Vector(((c[:, 0].max() + c[:, 0].min()) / 2, (c[:, 1].max() + c[:, 1].min()) / 2, c[:, 2].max() - 0.12))
for nm_, loc, en in (('key', (0.9, -1.6, 0.6), 220), ('rim', (-1.1, 1.3, 0.5), 160)):
    L = bpy.data.lights.new(nm_, 'AREA'); L.energy = en; L.size = 1.2; lo = bpy.data.objects.new(nm_, L); lo.location = tgt + Vector(loc); sc.collection.objects.link(lo)
    lo.rotation_euler = (tgt - lo.location).to_track_quat('-Z', 'Y').to_euler()
cam = bpy.data.cameras.new('c'); cam.lens = 85; co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
for vdeg in views:
    ang = math.radians(float(vdeg)); co.location = tgt + Vector((math.cos(ang) * 0.9, -math.sin(ang) * 0.9, 0.02))
    co.rotation_euler = (tgt - co.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = outp + '_v%s.png' % vdeg; bpy.ops.render.render(write_still=True)
print('M2H rendered', len(views))
