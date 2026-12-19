# hair_cards_glb.py: the game's separate hair model, from a groom fitted to the body (m2h_view2.py --fit -> *_strands_body.npy).
#   blender -b -P hair_cards_glb.py -- <game body.glb> <strands_body.npy> <out_hair.glb> [--bodyout body_nohair.glb]
#       [--chains 36] [--nj 3] [--colour 34,29,26] [--seed 7] [--sheet atlas.png]
# Writes <out_hair.glb> (alpha-tested hair cards skinned to spring chains under the head bone; the armature is pruned to the
# head's ancestors + the chains) and <out_hair>.springs.json (negative-hair-springs/2, read by the native engine's
# render/hair.rs). --bodyout also writes the body without the baked hair shell and locks, with a dark hair cap painted on
# the scalp under the cards. Coordinates in the json are glTF scene space (Y up) of the rest pose.
import bpy, sys, json, os, math
import numpy as np
from mathutils import Vector, kdtree
argv = sys.argv[sys.argv.index('--') + 1:]
def opt(k, d=None): return argv[argv.index(k) + 1] if k in argv else d
GLB, NPY, OUT = argv[0], argv[1], argv[2]
rng = np.random.default_rng(int(opt('--seed', '7')))
NCH = int(opt('--chains', '36')); NJ = int(opt('--nj', '3'))
COL = np.array([float(x) for x in opt('--colour', '34,29,26').split(',')]) / 255.0
LONG = float(opt('--long', '0.010'))           # strands at least this long become flowing cards
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.parent is None and o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
body = max((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: len(o.data.vertices))
arm.data.pose_position = 'REST'
if arm.animation_data: arm.animation_data.action = None
bpy.context.view_layer.update()
HBN = next(b.name for b in arm.data.bones if b.name.endswith('Head') and 'Top' not in b.name)
AW = np.array(arm.matrix_world)
def bone_world(name):
    return AW @ np.array(arm.data.bones[name].matrix_local)
HM = bone_world(HBN)
def to_gltf(p): return [round(float(p[0]), 5), round(float(p[2]), 5), round(float(-p[1]), 5)]

# ---- groom
S = np.load(NPY).astype(np.float64)                      # strands x points x 3, Blender world, rest pose
seg = np.linalg.norm(np.diff(S, axis=1), axis=2); slen = seg.sum(1)
def resample(P, m):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); s_ = np.r_[0, np.cumsum(d)]
    if s_[-1] < 1e-7: return np.repeat(P[:1], m, 0)
    q = np.linspace(0, s_[-1], m)
    return np.stack([np.interp(q, s_, P[:, a]) for a in range(3)], 1)
# head centre and size from the skin weighted to the head bone
me = body.data
vg = body.vertex_groups.get(HBN)
V = np.array([body.matrix_world @ v.co for v in me.vertices])
hw = np.zeros(len(V))
if vg:
    for v in me.vertices:
        for g in v.groups:
            if g.group == vg.index: hw[v.index] = g.weight
headv = V[hw > 0.6]
HC = headv.mean(0); HR = float(np.percentile(np.linalg.norm(headv - HC, axis=1), 70))
# a short cut ends at the nape: strands are cut where they pass below it (--nape, in head radii under the centre)
zcut = HC[2] - float(opt('--nape', '0.75')) * HR
low = S[..., 2] < zcut
first = np.where(low.any(1), low.argmax(1), S.shape[1])
keep_s = first >= 3
for i in np.nonzero(keep_s & (first < S.shape[1]))[0]:
    S[i] = resample(S[i, :first[i]], S.shape[1])
S = S[keep_s]
seg = np.linalg.norm(np.diff(S, axis=1), axis=2); slen = seg.sum(1)
print('HAIR head centre', HC.round(3), 'radius', round(HR, 3), 'strands', len(S), 'long', int((slen >= LONG).sum()), 'nape cut', int((~keep_s).sum()))

def kmeans(F, k, it=14):
    k = max(1, min(k, len(F)))
    C = F[rng.choice(len(F), k, replace=False)]
    for _ in range(it):
        a = np.argmin(((F[:, None] - C[None]) ** 2).sum(2), 1)
        for j in range(k):
            m = a == j
            if m.any(): C[j] = F[m].mean(0)
    return np.argmin(((F[:, None] - C[None]) ** 2).sum(2), 1), k

M = 10
cards = []      # dict(curve (M,3), width, kind, members)
def build(idx, k, kind):
    if len(idx) == 0: return
    R = np.array([resample(S[i], M) for i in idx])
    F = np.concatenate([R[:, 0], (R[:, -1] - R[:, 0]) * 0.35], 1)
    lab, k = kmeans(F, k)
    for j in range(k):
        mem = np.nonzero(lab == j)[0]
        if len(mem) == 0: continue
        Cc = R[mem].mean(0)
        L = float(np.median(slen[idx[mem]]))
        if kind == 'long' and np.linalg.norm(np.diff(Cc, axis=0), axis=1).sum() < 0.5 * L:
            Cc = R[mem[np.argmin(((R[mem] - Cc) ** 2).sum((1, 2)))]]       # divergent clump: use its most central strand
        d = np.linalg.norm(R[mem, M // 2] - Cc[M // 2], axis=1)
        w = float(np.clip(2.4 * np.sqrt((d ** 2).mean()) + 0.004, 0.005, 0.016) if kind == 'long' else np.clip(1.6 * np.sqrt((d ** 2).mean()) + 0.003, 0.004, 0.008))
        cards.append(dict(curve=Cc, width=w, kind=kind, n=len(mem), root=Cc[0]))
longi = np.nonzero(slen >= LONG)[0]; shorti = np.nonzero((slen < LONG) & (slen > 0.0015))[0]
build(longi, int(np.clip(len(longi) / 22, 120, 900)), 'long')
build(shorti, int(np.clip(len(shorti) / 28, 80, 700)), 'short')
print('HAIR cards', len(cards), 'long', sum(c['kind'] == 'long' for c in cards), 'short', sum(c['kind'] == 'short' for c in cards))

# ---- chains over the long cards (farthest-point roots)
lc = [i for i, c in enumerate(cards) if c['kind'] == 'long']
roots = np.array([cards[i]['root'] for i in lc])
cs = [int(np.argmax(roots[:, 2]))]; dmin = np.linalg.norm(roots - roots[cs[0]], axis=1)
for _ in range(min(NCH, len(roots)) - 1):
    j = int(dmin.argmax()); cs.append(j); dmin = np.minimum(dmin, np.linalg.norm(roots - roots[j], axis=1))
D = np.linalg.norm(roots[:, None] - roots[cs][None], axis=2)
near = np.argsort(D, 1)[:, :2]
Ai = np.linalg.inv(AW)
bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT'); eb = arm.data.edit_bones
chains = []
for c in range(len(cs)):
    mem = [lc[i] for i in np.nonzero(near[:, 0] == c)[0]]
    if not mem: mem = [lc[cs[c]]]
    Cc = resample(np.mean([cards[i]['curve'] for i in mem], axis=0), NJ + 1)
    L = float(np.linalg.norm(np.diff(Cc, axis=0), axis=1).sum())
    if L < 0.006:
        dv = Cc[-1] - Cc[0]; dv = dv / max(np.linalg.norm(dv), 1e-6) if np.linalg.norm(dv) > 1e-6 else (Cc[0] - HC) / np.linalg.norm(Cc[0] - HC)
        Cc = Cc[0] + np.outer(np.linspace(0, 1, NJ + 1), dv * 0.006); L = 0.006
    prev = eb[HBN]; names = []
    for k in range(NJ + 1):
        b = eb.new('hair_%02d_%d' % (c, k) if k < NJ else 'hair_%02d_tip' % c)
        h = Cc[k]; t = Cc[k + 1] if k < NJ else Cc[k] + (Cc[k] - Cc[k - 1]) / max(np.linalg.norm(Cc[k] - Cc[k - 1]), 1e-6) * 0.004
        b.head = (Ai[:3, :3] @ h + Ai[:3, 3]).tolist(); b.tail = (Ai[:3, :3] @ t + Ai[:3, 3]).tolist()
        b.parent = prev; b.use_connect = k > 0; b.use_deform = k < NJ; prev = b; names.append(b.name)
    t_s = float(np.clip((L - 0.02) / 0.10, 0, 1))
    chains.append(dict(joints=names, length_m=round(L, 4), cards=len(mem),
                       stiffness=round(0.30 - 0.24 * t_s, 3), drag=0.14, gravity=round(0.25 + 0.6 * t_s, 3), wind=round(0.5 + 0.8 * t_s, 3)))
# prune: keep the head's ancestors, the head and the chains
keepb = set(); b = eb[HBN]
while b: keepb.add(b.name); b = b.parent
keepb |= {n for ch in chains for n in ch['joints']}
for b in list(eb):
    if b.name not in keepb: eb.remove(b)
bpy.ops.object.mode_set(mode='OBJECT')

# ---- card mesh
verts, faces, uvs, wts = [], [], [], []
NS = 8
for ci, c in enumerate(cards):
    P = c['curve'].copy()
    t0 = P[1] - P[0]; t0 /= max(np.linalg.norm(t0), 1e-9)
    P[0] = P[0] - t0 * 0.0025                              # sink the root under the scalp
    P = resample(P, NS + 1)
    strip = int(rng.integers(0, 8)); u0, u1 = strip / 8 + 0.006, (strip + 1) / 8 - 0.006
    if rng.random() < 0.5: u0, u1 = u1, u0
    lift = 0.0004 if c['kind'] == 'short' else 0.0009 + 0.0006 * rng.random()
    base = len(verts)
    for k in range(NS + 1):
        tt = k / NS
        tg = P[min(k + 1, NS)] - P[max(k - 1, 0)]; tg /= max(np.linalg.norm(tg), 1e-9)
        n = P[k] - HC; n -= tg * n.dot(tg); n /= max(np.linalg.norm(n), 1e-9)
        bn = np.cross(tg, n); bn /= max(np.linalg.norm(bn), 1e-9)
        w = c['width'] * (1 - 0.45 * tt)
        for sgn, u in ((-1, u0), (1, u1)):
            verts.append(P[k] + n * lift + bn * sgn * w / 2)
            uvs.append((u, 1 - tt))                         # Blender v up; glTF v = tt (root 0 -> tip 1)
            wts.append((ci, tt))
    for k in range(NS):
        a = base + 2 * k
        faces.append((a, a + 1, a + 3, a + 2))
hm = bpy.data.meshes.new('hair_cards'); hm.from_pydata([tuple(v) for v in verts], [], faces); hm.update()
uvl = hm.uv_layers.new(name='UVMap')
lu = np.zeros(len(hm.loops) * 2)
for poly in hm.polygons:
    for li in poly.loop_indices:
        vi = hm.loops[li].vertex_index; lu[2 * li:2 * li + 2] = uvs[vi]
uvl.data.foreach_set('uv', lu)
hair = bpy.data.objects.new('hair_model', hm); bpy.context.scene.collection.objects.link(hair)
for p in hm.polygons: p.use_smooth = True
# weights: head near the root, then the two nearest chains along their joints
vgs = {n: hair.vertex_groups.new(name=n) for ch in chains for n in ch['joints'][:NJ]}
vgh = hair.vertex_groups.new(name=HBN)
pos_in_long = {ci: i for i, ci in enumerate(lc)}
for vi, (ci, tt) in enumerate(wts):
    W = {}
    if cards[ci]['kind'] == 'short' or ci not in pos_in_long:
        W[HBN] = 1.0
    else:
        li = pos_in_long[ci]; d2 = D[li, near[li]] ** 2 + 1e-6
        cw = (1 / d2) / (1 / d2).sum()
        if cw[0] > 0.8: cw = np.array([1.0, 0.0])
        wh = 1 - np.clip(tt / 0.22, 0, 1); wh = wh * wh * (3 - 2 * wh); W[HBN] = wh
        q = tt * NJ
        for cc, ww in zip(near[li], cw):
            for k in range(NJ):
                hk = max(0.0, 1 - abs(q - (k + 0.5)))
                if hk * ww * (1 - wh) > 1e-4: W[chains[cc]['joints'][k]] = W.get(chains[cc]['joints'][k], 0) + hk * ww * (1 - wh)
    top = sorted(W.items(), key=lambda x: -x[1])[:4]; s = sum(x[1] for x in top)
    for n, w in top:
        if w / s > 1e-4: (vgh if n == HBN else vgs[n]).add([vi], float(w / s), 'REPLACE')
hair.parent = arm
mo = hair.modifiers.new('Armature', 'ARMATURE'); mo.object = arm

# ---- atlas: 8 strips of soft strands (root at the top row = glTF v 0), drawn 2x and box-filtered
AT = 1024; SS = 2; Wd = AT * SS
img = np.zeros((Wd, Wd, 4), np.float32)
ys = np.arange(Wd) / Wd                                 # glTF v (row 0 = v 0 = root)
for s in range(8):
    x0, x1 = s * Wd / 8, (s + 1) * Wd / 8
    cx, half = (x0 + x1) / 2, (x1 - x0) / 2
    for k in range(70):
        xs = cx + np.clip(rng.normal(0, 0.42), -0.95, 0.95) * half * 0.86
        amp = rng.uniform(0.5, 3.0) * SS; fr = rng.uniform(0.4, 1.6); ph = rng.uniform(0, 6.28)
        drift = rng.normal(0, 0.05) * half
        xc = xs + amp * np.sin(6.283 * fr * ys + ph) + drift * ys
        wid = rng.uniform(0.9, 1.7) * SS * (1 - 0.55 * ys)
        end = rng.uniform(0.62, 1.0)
        fade = np.clip((end - ys) / 0.18, 0, 1)
        core = 1 - abs(xs - cx) / half
        a_line = (0.55 + 0.45 * core) * fade
        shade = COL * rng.uniform(0.75, 1.3) * (0.8 + 0.35 * ys[:, None])
        lo = np.floor(xc - wid - 2).astype(int); 
        for dx in range(0, int(4 * SS + 6)):
            px = lo + dx
            ok = (px >= x0) & (px < x1)
            cov = np.clip(wid / 2 + 0.5 - np.abs(px + 0.5 - xc), 0, 1) * a_line * ok
            rows = np.nonzero(cov > 0)[0]
            if len(rows) == 0: continue
            pxr = px[rows]; c = cov[rows][:, None]
            old_a = img[rows, pxr, 3:4]
            img[rows, pxr, :3] = img[rows, pxr, :3] * (1 - c) + shade[rows] * c
            img[rows, pxr, 3:4] = old_a + c * (1 - old_a)
img = img.reshape(AT, SS, AT, SS, 4).mean((1, 3))
# colour under transparent texels = the strand colour (no dark fringes when filtered)
img[..., :3] = np.where(img[..., 3:4] > 1e-3, img[..., :3] / np.maximum(img[..., 3:4], 1e-3), COL)
img[..., :3] = np.clip(img[..., :3], 0, 1)
bim = bpy.data.images.new('hair_atlas', AT, AT, alpha=True)
bim.pixels.foreach_set(np.flipud(img).astype(np.float32).ravel())   # Blender rows go bottom-up
bim.file_format = 'PNG'; bim.filepath_raw = OUT.replace('.glb', '_atlas.png'); bim.save()
if opt('--sheet'):
    import shutil; shutil.copy(bim.filepath_raw, opt('--sheet'))
rim = bpy.data.images.new('hair_rm', 4, 4, alpha=False)
rim.pixels.foreach_set(np.tile(np.array([0, 0.52, 0, 1], np.float32), 16))
rim.file_format = 'PNG'; rim.filepath_raw = OUT.replace('.glb', '_rm.png'); rim.save()
mat = bpy.data.materials.new('hair'); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']
ti = nt.nodes.new('ShaderNodeTexImage'); ti.image = bim
nt.links.new(ti.outputs['Color'], bsdf.inputs['Base Color'])
gt = nt.nodes.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = 0.5
nt.links.new(ti.outputs['Alpha'], gt.inputs[0]); nt.links.new(gt.outputs[0], bsdf.inputs['Alpha'])
tr = nt.nodes.new('ShaderNodeTexImage'); tr.image = rim; tr.image.colorspace_settings.name = 'Non-Color'
sp = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(tr.outputs['Color'], sp.inputs['Color'])
nt.links.new(sp.outputs['Green'], bsdf.inputs['Roughness']); nt.links.new(sp.outputs['Blue'], bsdf.inputs['Metallic'])
hm.materials.append(mat)

# ---- colliders (glTF scene space, rest): head sphere, plus neck and shoulders for long hair
cols = [dict(bone=HBN, centre=to_gltf(HC), radius=round(HR, 4))]
for nm, r in (('Neck', 0.055), ('LeftShoulder', 0.065), ('RightShoulder', 0.065)):
    bn = next((b.name for b in arm.data.bones if b.name.endswith(nm)), None)
    if bn and bn in keepb:
        cols.append(dict(bone=bn, centre=to_gltf((bone_world(bn) @ np.r_[0, 0, 0, 1])[:3]), radius=r))
meta = dict(format='negative-hair-springs/2', head_bone=HBN, chains=chains, colliders=cols,
            notes='Chains: joint heads + a tip node. Verlet in the head frame (render/hair.rs): inertia from the head, '
                  'gravity in g, wind times the scene wind, pulled back to the rest pose by stiffness (per 1/120 s), damped by drag, '
                  'segment lengths kept, pushed out of the collider spheres (never past the rest pose). Units: the glb scene.')
open(OUT.replace('.glb', '.springs.json'), 'w').write(json.dumps(meta, indent=1))
print('HAIR chains', len(chains), 'joints kept', len(arm.data.bones), 'card verts', len(verts), 'faces', len(faces))

# ---- body without the shell, with a hair cap (optional) — done before the hair export changes the armature selection
bodyout = opt('--bodyout')
if bodyout:
    bm_uv = me.uv_layers.active.data
    fdel = []
    for poly in me.polygons:
        u = np.mean([bm_uv[li].uv[0] for li in poly.loop_indices]); v = np.mean([bm_uv[li].uv[1] for li in poly.loop_indices])
        if not opt('--keepshell') and ((0.5 <= u < 0.75 and 0.25 <= v < 0.5) or (0.5 <= u <= 1.0 and 0.0 <= v < 0.25)): fdel.append(poly.index)
    print('BODY shell+lock faces', len(fdel))
    # cap coverage: distance from each skin vertex to the nearest strand root
    kd = kdtree.KDTree(len(S)); [kd.insert(Vector(p), i) for i, p in enumerate(S[:, 0])]; kd.balance()
    cov = np.zeros(len(V))
    for i in np.nonzero(hw > 0.3)[0]:
        _, _, d = kd.find(Vector(V[i])); cov[i] = np.clip((0.010 - d) / 0.006, 0, 1)
    matb = me.materials[0]; texn = next(n for n in matb.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image)
    im = texn.image; IW, IH = im.size
    px = np.empty(IW * IH * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(IH, IW, 4)
    capc = COL ** 2.2 * 0 + COL      # sRGB-encoded image buffer for 8-bit textures
    painted = 0
    dels = set(fdel)
    for poly in me.polygons:
        if poly.index in dels: continue
        vs = list(poly.vertices)
        if cov[vs].max() <= 0: continue
        L_ = list(poly.loop_indices)
        for a in range(1, len(L_) - 1):
            tri = [L_[0], L_[a], L_[a + 1]]
            P2 = np.array([[bm_uv[li].uv[0] * IW, bm_uv[li].uv[1] * IH] for li in tri]); cv = cov[[me.loops[li].vertex_index for li in tri]]
            x0_, y0_ = np.floor(P2.min(0)).astype(int); x1_, y1_ = np.ceil(P2.max(0)).astype(int)
            x0_, y0_ = max(x0_, 0), max(y0_, 0); x1_, y1_ = min(x1_, IW - 1), min(y1_, IH - 1)
            if x1_ < x0_ or y1_ < y0_: continue
            gx, gy = np.meshgrid(np.arange(x0_, x1_ + 1) + 0.5, np.arange(y0_, y1_ + 1) + 0.5)
            T = np.array([[P2[1, 0] - P2[0, 0], P2[2, 0] - P2[0, 0]], [P2[1, 1] - P2[0, 1], P2[2, 1] - P2[0, 1]]])
            if abs(np.linalg.det(T)) < 1e-9: continue
            bc = np.linalg.solve(T, np.stack([gx.ravel() - P2[0, 0], gy.ravel() - P2[0, 1]]))
            l1, l2 = bc; l0 = 1 - l1 - l2; ins = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
            if not ins.any(): continue
            c = (l0 * cv[0] + l1 * cv[1] + l2 * cv[2])[ins] * 0.92
            yy = gy.ravel()[ins].astype(int); xx = gx.ravel()[ins].astype(int)
            px[yy, xx, :3] = px[yy, xx, :3] * (1 - c[:, None]) + capc[None] * c[:, None]; painted += len(yy)
    im.pixels.foreach_set(px.ravel()); im.update()
    print('BODY cap texels', painted)
    import bmesh
    bmx = bmesh.new(); bmx.from_mesh(me); bmx.faces.ensure_lookup_table()
    bmesh.ops.delete(bmx, geom=[bmx.faces[i] for i in fdel], context='FACES'); bmx.to_mesh(me); bmx.free()
    hair.hide_set(True)
    # the body keeps the full armature: export it from a second scene copy is not needed — the bones removed above were
    # only non-ancestors of the head; restore them by re-importing for the body export
hb_names = [b.name for b in arm.data.bones]

bpy.ops.object.select_all(action='DESELECT'); arm.select_set(True); hair.hide_set(False); hair.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', use_selection=True, export_image_format='AUTO', export_animations=False,
                          export_skins=True, export_morph=False, export_tangents=False)
print('HAIR wrote', OUT, os.path.getsize(OUT))
if bodyout:
    # re-import the original rig for the body (the hair export pruned its bones), then swap in the edited mesh data
    edited = body.data
    bpy.data.objects.remove(hair)
    old_arm = arm
    bpy.ops.import_scene.gltf(filepath=GLB)
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o.parent is None and o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
    arm2 = next(o for o in bpy.data.objects if o.type == 'ARMATURE' and o != old_arm)
    body2 = max((o for o in bpy.data.objects if o.type == 'MESH' and o.parent == arm2), key=lambda o: len(o.data.vertices))
    body2.data = edited
    for o in list(bpy.data.objects):
        if o not in (arm2, body2): bpy.data.objects.remove(o)
    arm2.data.pose_position = 'POSE'
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.gltf(filepath=bodyout, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=90, export_animations=True,
                              export_animation_mode='ACTIONS', export_skins=True, export_morph=True, export_morph_normal=False,
                              export_try_sparse_sk=True, export_tangents=False)
    print('BODY wrote', bodyout, os.path.getsize(bodyout))
