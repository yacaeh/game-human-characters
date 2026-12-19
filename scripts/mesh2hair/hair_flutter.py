
# Flutter prototype: Mesh2Hair guide strands simulated with verlet (gravity, inertia, wind, shape memory, head collision);
# render strands follow their 3 nearest guides. Renders a short Eevee clip of the run cycle.
import bpy, sys, json, math, numpy as np, bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index('--') + 1:]
game, spos_npy, sjs, outdir = a[0], a[1], a[2], a[3]
clip = a[4] if len(a) > 4 else 'run'; nfr = int(a[5]) if len(a) > 5 else 60; wind = float(a[6]) if len(a) > 6 else 1.0
yaw = float(a[7]) if len(a) > 7 else 35; fill = (a[8] == '1') if len(a) > 8 else True
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=game)
for o in list(bpy.data.objects):
    if o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
body = [o for o in bpy.data.objects if o.type == 'MESH'][0]
# shell faces (our old opaque hair) -> coverage centroids for fill, then delete them
bm = bmesh.new(); bm.from_mesh(body.data); uvl = bm.loops.layers.uv.active; kill = []; cov = []
for f in bm.faces:
    u = sum(l[uvl].uv.x for l in f.loops) / len(f.loops); v = sum(l[uvl].uv.y for l in f.loops) / len(f.loops)
    if 0.5 <= u < 0.75 and 0.25 <= v < 0.5: cov.append(body.matrix_world @ f.calc_center_median())
    if (0.5 <= u < 0.75 and 0.25 <= v < 0.5) or (0.5 <= u <= 1.0 and 0.0 <= v < 0.25): kill.append(f)
bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(body.data); bm.free()
hbn = [b.name for b in arm.data.bones if b.name.lower().endswith('head')][0]
arm.data.pose_position = 'REST'; bpy.context.view_layer.update()
H0 = np.array(arm.matrix_world @ arm.data.bones[hbn].matrix_local)
W = np.load(spos_npy).astype(np.float64); sj = json.load(open(sjs)); Ns, P = W.shape[:2]
gflag = np.array(sj['guides'][:Ns], bool)
# rest skin BVH for fill
dg = bpy.context.evaluated_depsgraph_get(); e = body.evaluated_get(dg); m = e.to_mesh(); M = body.matrix_world
vs = [M @ v.co for v in m.vertices]; fs = [list(p.vertices) for p in m.polygons]; e.to_mesh_clear(); bvh = BVHTree.FromPolygons(vs, fs)
if fill and cov:
    from mathutils.kdtree import KDTree
    roots = W[:, 0]; kd = KDTree(len(roots))
    for i, r in enumerate(roots): kd.insert(Vector(r), i)
    kd.balance(); add = []; rng = np.random.default_rng(7)
    up = Vector(H0[:3, 1]); back = -Vector(H0[:3, 2])   # bone Y = up the head; bone Z points forward (Mixamo)
    for c in cov:
        lc = bvh.find_nearest(Vector(c), 0.05)[0]
        if lc is None or kd.find(lc)[2] < 0.008: continue
        for _ in range(3):
            loc, n, fi, d = bvh.find_nearest(c + Vector(rng.normal(0, 0.003, 3)), 0.03)
            if loc is None: continue
            t = (-up * 0.8 + back * 0.4); t = (t - n * t.dot(n)).normalized(); L = rng.uniform(0.008, 0.014)
            s = np.linspace(0, 1, P)[:, None]
            pts = np.array(loc + n * 0.0004)[None] + np.array(t)[None] * s * L + np.array(n)[None] * (s * 0.0015)
            add.append(pts)
    if add:
        W = np.concatenate([W, np.array(add)]); gflag = np.concatenate([gflag, np.zeros(len(add), bool)]); print('FLUT fill strands', len(add))
Ns = len(W)
Hi = np.linalg.inv(H0); Lr = W @ Hi[:3, :3].T + Hi[:3, 3]          # rest strands in head-bone space
gi = np.nonzero(gflag)[0]; G = len(gi)
# render strand -> 3 nearest guides by root
rg = Lr[gi, 0]; d = np.linalg.norm(Lr[:, 0][:, None] - rg[None], axis=2); nn = np.argsort(d, 1)[:, :3]
wv = 1 / (np.take_along_axis(d, nn, 1) + 0.002); wv /= wv.sum(1, keepdims=True)
segL = np.linalg.norm(np.diff(Lr[gi], axis=1), axis=2)
tt = np.linspace(0, 1, P)
# head collider: ellipsoid fitted to the skin points near the scalp, in head space
sk = np.array(vs) @ Hi[:3, :3].T + Hi[:3, 3]; sk = sk[(sk[:, 1] > np.percentile(Lr[:, 0, 1], 5) - 0.02) & (np.linalg.norm(sk - Lr[:, 0].mean(0), axis=1) < 0.16)]
cen = sk.mean(0); rad = np.percentile(np.abs(sk - cen), 97, axis=0)
_hv = np.array(vs) @ Hi[:3, :3].T + Hi[:3, 3]; _keep = np.linalg.norm(_hv - Lr[:, 0].mean(0), axis=1) < 0.15
_hf = [f_ for f_ in fs if all(_keep[i] for i in f_)]
hbvh = BVHTree.FromPolygons([Vector(p) for p in _hv], _hf)
clr = (0.4 + 2.0 * tt ** 0.7) * 1e-3
print('FLUT strands', Ns, 'guides', G, 'collider', cen.round(3).tolist(), rad.round(3).tolist())
# curves object
cv = bpy.data.hair_curves.new('hair'); cv.add_curves([P] * Ns)
rad_a = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
rad_a.data.foreach_set('value', np.tile(0.00004 * (1 - 0.7 * tt), Ns).astype(np.float32))
ob = bpy.data.objects.new('hair', cv); bpy.context.scene.collection.objects.link(ob)
mat = bpy.data.materials.new('hair'); mat.use_nodes = True; nt = mat.node_tree
for n_ in list(nt.nodes):
    if n_.type != 'OUTPUT_MATERIAL': nt.nodes.remove(n_)
hbsdf = nt.nodes.new('ShaderNodeBsdfHairPrincipled'); hbsdf.parametrization = 'MELANIN'
hbsdf.inputs['Melanin'].default_value = 0.97; hbsdf.inputs['Melanin Redness'].default_value = 0.0; hbsdf.inputs['Roughness'].default_value = 0.38
nt.links.new(hbsdf.outputs[0], nt.nodes['Material Output'].inputs[0]); cv.materials.append(mat)
# animation
act = [x for x in bpy.data.actions if clip in x.name.lower()]
arm.data.pose_position = 'POSE'
if act:
    arm.animation_data_create(); arm.animation_data.action = act[0]
    if hasattr(arm.animation_data, 'action_slot') and act[0].slots: arm.animation_data.action_slot = act[0].slots[0]
    f0, f1 = [int(x) for x in act[0].frame_range]
else: f0, f1 = 1, 60
sc = bpy.context.scene; fps = 30; sc.render.fps = fps
hipn = [b.name for b in arm.data.bones if b.name.lower().endswith('hips')]
hipn = hipn[0] if hipn else arm.data.bones[0].name
_r0 = None
def head_mat(fr):
    # locomotion plays in place, as in the engine: strip the hips' drift on the floor
    global _r0
    sc.frame_set(int(fr), subframe=fr - int(fr)); Hm = np.array(arm.matrix_world @ arm.pose.bones[hbn].matrix)
    r = np.array(arm.matrix_world @ arm.pose.bones[hipn].matrix)[:3, 3]
    if _r0 is None: _r0 = r.copy()
    Hm[0, 3] -= r[0] - _r0[0]; Hm[1, 3] -= r[1] - _r0[1]
    return Hm
sub = 4; dt = 1.0 / (fps * sub); grav = np.array([0, 0, -9.81])
stiff = (0.6 * (1 - tt) ** 2 + float(a[9]) if len(a) > 9 else 0.6 * (1 - tt) ** 2 + 0.07)[None, :, None] if False else (0.6 * (1 - tt) ** 2 + (float(a[9]) if len(a) > 9 else 0.07))[None, :, None]; drag = 0.12; k_in = float(a[10]) if len(a) > 10 else 0.6
Hm = head_mat(f0); x = (Lr[gi] @ Hm[:3, :3].T + Hm[:3, 3]); xp = x.copy(); Tp = x.copy(); Tpp = x.copy()
rng = np.random.default_rng(3)
def step(Hm, tsec):
    # verlet in the head's moving frame: carry the head motion, keep relative velocity (damped), add a scaled
    # inertial kick from the head's acceleration (k_in = 1 would be pure world-space inertia)
    global x, xp, Tp, Tpp
    T = Lr[gi] @ Hm[:3, :3].T + Hm[:3, 3]
    vrel = (x - xp) - (Tp - Tpp); xp = x.copy()
    v = (T - Tp) + vrel * (1 - drag) - k_in * (T - 2 * Tp + Tpp)
    Tpp = Tp; Tp = T.copy()
    wdir = np.array([0.8, 0.5, 0.15]); gust = wind * (1.2 + 0.9 * math.sin(tsec * 2.3) + 0.5 * math.sin(tsec * 5.1 + 1.3))
    acc = grav * 0.35 + wdir * gust * (0.6 + 0.4 * rng.random((G, 1, 1)))
    x = x + v + acc * dt * dt * tt[None, :, None]
    x[:, 0] = T[:, 0]
    x += (T - x) * stiff
    for k in range(1, P):
        dv = x[:, k] - x[:, k - 1]; L = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-9; x[:, k] = x[:, k - 1] + dv / L * segL[:, k - 1:k]
    Hi_ = np.linalg.inv(Hm); xl = x @ Hi_[:3, :3].T + Hi_[:3, 3]
    hit = 0
    for gidx in range(G):
        for k in range(1, P):
            p_ = Vector(xl[gidx, k]); loc, n, fi, dd = hbvh.find_nearest(p_, 0.02)
            if loc is None: continue
            sd = (p_ - loc).dot(n)
            if sd < clr[k]: xl[gidx, k] = np.array(loc + n * clr[k]); hit += 1
    if hit: x = xl @ Hm[:3, :3].T + Hm[:3, 3]
    return T
# pre-roll so the hair settles into the first pose
for i in range(30): step(head_mat(f0), i / fps)
cam = bpy.data.cameras.new('c'); cam.lens = 70; co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
sc.render.engine = 'CYCLES'; sc.cycles.samples = 32; sc.cycles.device = 'GPU'; sc.cycles.use_denoising = True
sc.render.resolution_x = 640; sc.render.resolution_y = 720; sc.view_settings.view_transform = 'AgX'
try: sc.eevee.taa_render_samples = 24
except Exception: pass
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.3, 0.31, 0.33, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.7
lights = []
for nm_, loc, en in (('key', (0.9, -1.6, 0.6), 220), ('rim', (-1.1, 1.3, 0.5), 160)):
    Lg = bpy.data.lights.new(nm_, 'AREA'); Lg.energy = en; Lg.size = 1.2; lo = bpy.data.objects.new(nm_, Lg); sc.collection.objects.link(lo); lights.append((lo, Vector(loc)))
import os; os.makedirs(outdir, exist_ok=True)
fr = f0; frame = 0; tsec = 1.0; tot = 0
while frame < nfr:
    for s_ in range(sub):
        fr_s = f0 + ((fr - f0 + s_ / sub) % max(1, f1 - f0)); Hm = head_mat(fr_s); T = step(Hm, tsec); tsec += dt
    off = (x - T)                                                      # guide displacement from the animated rest shape
    sc.frame_set(int(f0 + ((fr + 1 - f0) % max(1, f1 - f0))))
    rr = np.array(arm.matrix_world @ arm.pose.bones[hipn].matrix)[:3, 3]; arm.location.x -= rr[0] - _r0[0]; arm.location.y -= rr[1] - _r0[1]; bpy.context.view_layer.update()
    Hm = head_mat(f0 + ((fr + 1 - f0) % max(1, f1 - f0)))
    Tall = Lr @ Hm[:3, :3].T + Hm[:3, 3]
    Wf = Tall + np.einsum('nk,nkpd->npd', wv, off[nn]) * 1.0
    cv.position_data.foreach_set('vector', Wf.reshape(-1).astype(np.float32))
    hp = Vector(Hm[:3, 3]); fwd = Vector((Hm[:3, :3] @ np.linalg.inv(H0[:3, :3]) @ np.array([1.0, 0, 0])).tolist()); fwd.z = 0; fwd.normalize()
    ang = math.radians(yaw); side = fwd.cross(Vector((0, 0, 1)))
    dirv = (fwd * math.cos(ang) + side * math.sin(ang)).normalized()
    cH = Wf.reshape(-1, 3).mean(0); tgt = Vector((cH[0], cH[1], cH[2] - 0.07)); co.location = tgt + dirv * 1.05 + Vector((0, 0, 0.05)); co.rotation_euler = (tgt - co.location).to_track_quat('-Z', 'Y').to_euler()
    for lo, lv in lights:
        lo.location = tgt + Vector(lv); lo.rotation_euler = (tgt - lo.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = os.path.join(outdir, 'f%04d.png' % frame); bpy.ops.render.render(write_still=True)
    arm.location.x = 0; arm.location.y = 0
    tip = np.linalg.norm(off[:, -1], axis=1); tot += float(np.median(tip)); mx = max(globals().get('mx', 0), float(np.percentile(tip, 95))); globals()['mx'] = mx; frame += 1; fr += 1
    if fr >= f1: fr = f0
print('FLUT rendered', frame, 'clip', act[0].name if act else None, 'range', f0, f1, 'median tip offset mm', round(tot / max(1, frame) * 1000, 1), 'p95 max mm', round(globals().get('mx', 0) * 1000, 1))
