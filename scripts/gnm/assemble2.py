
# Puts the fitted GNM head (face, eyes, teeth, tongue, 68 OpenXR expressions) onto the rigged Tripo body.
# blender -b -P assemble.py -- body.glb gnm_head.npz lmk.json cams.json texdir out.glb [--keep all|game]
import bpy, bmesh, sys, json, math, numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
argv = sys.argv[sys.argv.index('--') + 1:]
glb, headp, lmkp, camp, texd, outp = argv[:6]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and not any(m.type == 'ARMATURE' for m in o.modifiers): bpy.data.objects.remove(o, do_unlink=True)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
body = max([o for o in bpy.context.scene.objects if o.type == 'MESH'], key=lambda o: len(o.data.vertices))
cams = json.load(open(camp)); S = cams['S']; F = Vector(cams['fwd'])
MM = S / 1000.0                      # model units per millimetre
bw = body.matrix_world
BV = np.array([tuple(bw @ v.co) for v in body.data.vertices])
BT = [tuple(p.vertices) for p in body.data.polygons]
bvh_b = BVHTree.FromPolygons([Vector(v) for v in BV], BT)
# 1. Tripo 3D landmarks by raycasting the 2D detections from the known cameras
L = json.load(open(lmkp))
acc = np.zeros((478, 3)); cnt = np.zeros(478)
for c in cams['cams']:
    p2 = L['tripo2d'].get(str(c['yaw']))
    if p2 is None: continue
    mw = Matrix(c['mw']); f = c['lens'] / c['sensor'] * c['res']; cx = cy = c['res'] / 2
    o = mw.translation; R3 = mw.to_3x3()
    wv = 2.0 if c['yaw'] == 0 else 1.0
    for k, (u, v) in enumerate(p2):
        d = (R3 @ Vector(((u - cx) / f, -(v - cy) / f, -1.0))).normalized()
        hit = bvh_b.ray_cast(o, d)
        if hit[0] is not None: acc[k] += wv * np.array(hit[0]); cnt[k] += wv
TP = np.where(cnt[:, None] > 0, acc / np.maximum(cnt, 1e-9)[:, None], np.nan)
G3 = np.nanmean(np.array([L['gnm3d'][k] for k in L['gnm3d']], dtype=float), axis=0)
OVAL = {10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109}
INNER = {78,95,88,178,87,14,317,402,318,324,308,191,80,81,82,13,312,311,310,415}
ok = np.isfinite(TP[:, 0]) & np.isfinite(G3[:, 0]) & np.array([k not in OVAL and k not in INNER for k in range(478)])
def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, s, Vt = np.linalg.svd(B.T @ A / len(a)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; sc = (s * np.diag(D)).sum() / (A ** 2).sum() * len(a)
    return sc, R, mb - sc * R @ ma
idx = np.nonzero(ok)[0]
for it in range(3):
    sc, R, t = umeyama(G3[idx], TP[idx])
    res = np.linalg.norm((sc * G3[idx] @ R.T + t) - TP[idx], axis=1)
    if it < 2: idx = idx[res < np.percentile(res, 85)]
print('ALIGN points', len(idx), 'scale', round(sc, 4), 'expected ~', round(S, 4), 'residual mm median/p90', round(np.median(res) / MM, 2), round(np.percentile(res, 90) / MM, 2))
if opt('--fixscale'):
    sc = S * float(opt('--fixscale')); t = TP[idx].mean(0) - sc * R @ G3[idx].mean(0)
    print('ALIGN fixed scale', round(sc, 4))
H = np.load(headp)
tri = H['tri']; tuv = H['tri_uv']; tile = H['tri_tile']; gn = list(H['group_names']); groups = H['groups']
grp = lambda n: groups[gn.index(n)] > 0.5
X = sc * H['base'] @ R.T + t
nvg = len(X)
# 2. face mask: GNM skin in front of the ears, from the hairline to the upper neck
skin_v = grp('skin'); sock = grp('mouth_sock'); ears = grp('ears')
B0 = H['base']
cen = B0[skin_v].mean(0)
fg = B0[grp('nose_region')].mean(0) - cen; fg /= np.linalg.norm(fg)
ug = B0[grp('forehead_region')].mean(0) - B0[grp('chin_region')].mean(0); ug -= fg * ug.dot(fg); ug /= np.linalg.norm(ug)
ear_c = B0[ears].mean(0)
top = (B0[grp('forehead_region')] @ ug).max()
bot = (B0[grp('chin_region')] @ ug).min() - float(opt('--neck', '45')) / 1000
front = (B0 - ear_c) @ fg > float(opt('--earplane', '10')) / 1000
incl_ears = opt('--ears', '1') == '1'
SCALP = opt('--scalp', '0') == '1'
if SCALP:
    HZ = np.load(opt('--hairnpz')); hairv = HZ['hair'].astype(bool)
    mask = skin_v & ~sock & (B0 @ ug >= bot)
else:
    hairv = np.zeros(nvg, bool)
    mask = skin_v & ~sock & (np.ones(nvg, bool) if incl_ears else ~ears) & front & (B0 @ ug <= top) & (B0 @ ug >= bot)
# keep the biggest connected piece
adj = [[] for _ in range(nvg)]
for a_, b_, c_ in tri:
    for p, q in ((a_, b_), (b_, c_), (c_, a_)): adj[p].append(q); adj[q].append(p)
seen = np.zeros(nvg, bool); best = []
for s in np.nonzero(mask)[0]:
    if seen[s]: continue
    comp = [s]; seen[s] = True; st = [s]
    while st:
        x = st.pop()
        for y in adj[x]:
            if mask[y] and not seen[y]: seen[y] = True; comp.append(y); st.append(y)
    if len(comp) > len(best): best = comp
mask = np.zeros(nvg, bool); mask[best] = True
# distance (mm, along the surface) from the mask edge
import heapq
Xm = X / MM
dist = np.full(nvg, np.inf); hq = []; SOCKBAND = opt('--sockband', '1') == '1'
for v in np.nonzero(mask)[0]:
    # --sockband 0: the mouth opening (mask skin next to the mouth sock) is not a seam with the Tripo body —
    # otherwise the lips get band weight ~0.85: Tripo colour, pinned to the Tripo surface, damped expressions
    if any((skin_v[y] and not mask[y] and (SOCKBAND or not sock[y])) for y in adj[v]): dist[v] = 0; hq.append((0.0, v))
heapq.heapify(hq)
while hq:
    d0, v = heapq.heappop(hq)
    if d0 > dist[v]: continue
    for y in adj[v]:
        if not mask[y]: continue
        nd = d0 + float(np.linalg.norm(Xm[v] - Xm[y]))
        if nd < dist[y]: dist[y] = nd; heapq.heappush(hq, (nd, y))
BAND = float(opt('--band', '16'))
wb = np.where(mask, np.clip(1 - dist / BAND, 0, 1), 0); wb = wb * wb * (3 - 2 * wb)
print('MASK verts', int(mask.sum()), 'edge', int((dist == 0).sum()), 'band', int(((wb > 0) & mask).sum()))
if opt('--wrap', '0') == '1':
    # 2b. wrap: pull the Tripo head onto the photo-fitted GNM head (face, jaw, ears, neck); hair follows smoothly
    UPw = X[grp('forehead_region')].mean(0) - X[grp('chin_region')].mean(0); UPw /= np.linalg.norm(UPw)
    chin_h = (X[grp('chin_region')] @ UPw).min()
    sk_t = (tile == 1001) & skin_v[tri].all(1) & ~sock[tri].any(1)
    bvh_g = BVHTree.FromPolygons([Vector(v) for v in X], [tuple(x) for x in tri[sk_t]])
    anchor_ok_v = grp('hockey_mask') | ears | (((X @ UPw) < (X[ears] @ UPw).mean()) & ~grp('hockey_mask'))
    anchor_t = anchor_ok_v[tri[sk_t]].all(1)
    BNw = np.array([tuple((bw.to_3x3() @ v.normal).normalized()) for v in body.data.vertices])
    hgt = BV @ UPw
    hw = np.clip((hgt - (chin_h - float(opt('--wrapfade', '45')) * MM)) / ((float(opt('--wrapfade', '45')) - 10) * MM), 0, 1); hw = hw * hw * (3 - 2 * hw)
    disp = np.zeros_like(BV); anc = np.zeros(len(BV), bool)
    AR = float(opt('--wrapreach', '14')) * MM
    for i in np.nonzero(hw > 0)[0]:
        loc, nrm, fi, d_ = bvh_g.find_nearest(Vector(BV[i]), AR)
        if loc is None or not anchor_t[fi]: continue
        if hgt[i] < chin_h - float(opt('--neckanchor', '8')) * MM: continue
        if Vector(BNw[i]).dot(nrm) < 0.4: continue
        disp[i] = np.array(loc + nrm * 0.3 * MM) - BV[i]; anc[i] = True
    ai = np.nonzero(anc)[0]
    print('WRAP anchors', len(ai), 'median move mm', round(float(np.median(np.linalg.norm(disp[ai], axis=1)) / MM), 2))
    kd_a = KDTree(len(ai))
    for j, i in enumerate(ai): kd_a.insert(Vector(BV[i]), j)
    kd_a.balance()
    nd = disp.copy()
    for i in np.nonzero(hw > 0)[0]:
        nn = kd_a.find_n(Vector(BV[i]), 12)
        ws = np.array([1.0 / (d + 3 * MM) ** 2 for (_, j, d) in nn]); dv = np.array([disp[ai[j]] for (_, j, d) in nn])
        sm = (ws[:, None] * dv).sum(0) / ws.sum()
        nd[i] = 0.5 * disp[i] + 0.5 * sm if anc[i] else sm
    newp = BV + hw[:, None] * nd
    bwi = bw.inverted()
    for i in np.nonzero(hw > 0)[0]: body.data.vertices[i].co = bwi @ Vector(newp[i])
    body.data.update()
    BV = newp
    bvh_b = BVHTree.FromPolygons([Vector(v) for v in BV], BT)
    print('WRAP moved verts', int((hw > 0).sum()))
pre_del = np.zeros(len(BV), bool)
if SCALP:
    UPs = X[grp('forehead_region')].mean(0) - X[grp('chin_region')].mean(0); UPs /= np.linalg.norm(UPs)
    bot_h = (X[grp('chin_region')] @ UPs).min() - float(opt('--neck', '45')) * MM
    sk_all = (tile == 1001) & skin_v[tri].all(1) & ~sock[tri].any(1)
    bvh_s = BVHTree.FromPolygons([Vector(v) for v in X], [tuple(x) for x in tri[sk_all]])
    hair_t = hairv[tri[sk_all]].any(1)
    face_t = (grp('upper_lip') | grp('lower_lip') | grp('nose_region') | grp('upper_lip_region') | grp('lower_lip_region') | grp('left_cheek_region') | grp('right_cheek_region'))[tri[sk_all]].any(1)
    ff_del = np.zeros(len(BV), bool)
    chin_t = grp('chin_region')[tri[sk_all]].any(1); FFC = float(opt('--facefront_chin', '0')) * MM
    FF = float(opt('--facefront', '0')) * MM
    HR = float(opt('--hairreach', '45')) * MM
    for i, v in enumerate(BV):
        hv_ = (v @ UPs)
        if hv_ < bot_h + 8 * MM: continue
        loc, nrm, fi, d_ = bvh_s.find_nearest(Vector(v), HR)
        if loc is None: continue
        along = (Vector(v) - loc).dot(nrm)
        if hair_t[fi]: pre_del[i] = True                                  # Tripo hair shell / scalp
        elif along < -1 * MM and hv_ > bot_h + 20 * MM: pre_del[i] = True # old Tripo head inside the GNM head
        elif FF > 0 and face_t[fi] and along < FF: ff_del[i] = True        # old Tripo lips/nostrils poking through the GNM face (deleted at the end only)
        elif FFC > 0 and chin_t[fi] and -1 * MM <= along < FFC and hv_ > bot_h + 25 * MM: ff_del[i] = True   # old Tripo chin poking through
    keep_f = [k for k, p in enumerate(BT) if not any(pre_del[j] for j in p)]
    bvh_b = BVHTree.FromPolygons([Vector(v) for v in BV], [BT[k] for k in keep_f])
    poly_map = np.array(keep_f)
    print('SCALP Tripo hair/head removed', int(pre_del.sum()), 'GNM mask verts', int(mask.sum()), 'lip/nose pokers', int(ff_del.sum()))
else:
    poly_map = None
SEAL_T = None
if opt('--seal', '0') == '1':
    # close the small rest gap between the lips by flattening the lip-contact membrane onto its own mid line;
    # the membrane is removed later so an opening mouth shows teeth and the mouth interior
    jdS = H['deltas'][list(H['names']).index('jaw_drop')]
    def taS(P): return np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    PS = B0[tri]; rS = taS(PS + jdS[tri]) / np.maximum(taS(PS), 1e-14)
    mcS = B0[grp('upper_lip') | grp('lower_lip')].mean(0)
    SEAL_T = (tile == 1001) & (np.linalg.norm(PS.mean(1) - mcS, axis=1) < 0.035) & (rS > float(opt('--sealr', '1.6')))
    sv = np.unique(tri[SEAL_T])
    la_s = np.cross(ug, fg)
    xs = B0[sv] @ la_s; ys = B0[sv] @ ug
    ym = np.array([ys[np.abs(xs - x0) < 0.003].mean() for x0 in xs])
    mv_ = np.clip(ym - ys, -float(opt('--sealmax', '1.5')) / 1000, float(opt('--sealmax', '1.5')) / 1000)
    X[sv] = X[sv] + sc * (mv_[:, None] * ug[None, :]) @ R.T
    print('SEAL membrane tris', int(SEAL_T.sum()), 'verts', len(sv), 'max move mm', round(float(np.abs(ym - ys).max() * 1000), 2))
# 3. pin the band onto the original Tripo surface (0.4 mm above it), keep Tripo colour there
Xp = X.copy(); tcol_uv = np.full((nvg, 2), np.nan); tcol_poly = np.full(nvg, -1)
for v in np.nonzero(mask & (wb > 0))[0]:
    loc, nrm, fi, d_ = bvh_b.find_nearest(Vector(X[v]), 60 * MM)
    if loc is None: continue
    _po = float(opt('--pinoff', '0.4')); _tk = float(opt('--edgetuck', '-1'))
    if _tk >= 0: _po = _po - (_po + _tk) * float(np.clip((wb[v] - 0.7) / 0.3, 0, 1))   # band edge tucked under the Tripo skin: no lip of geometry, no shadow line
    tgt = np.array(loc + nrm * _po * MM)
    Xp[v] = X[v] + wb[v] * (tgt - X[v]); tcol_poly[v] = fi if poly_map is None else poly_map[fi]
    tcol_uv[v] = 0
X = Xp
# parts kept: mask skin + eyes, teeth, tongue, mouth
keepv = mask | (grp('eyes') & ~grp('eye_exteriors')) | grp('teeth') | grp('gums') | grp('tongue') | sock
keept = keepv[tri].all(1) & ~((tile == 1001) & ~mask[tri].all(1) & ~sock[tri].all(1))
remap = -np.ones(nvg, int); remap[keepv] = np.arange(int(keepv.sum()))
tri_k = remap[tri[keept]]; tuv_k = tuv[keept]; tile_k = tile[keept]
sock_k = sock[tri[keept]].all(1)
mask_t = keept & (tile == 1001) & mask[tri].all(1)
bvh_m = BVHTree.FromPolygons([Vector(v) for v in X], [tuple(x) for x in tri[mask_t]])
wtri = wb[tri[mask_t]].mean(1)
deepz = (grp('nose_region') | grp('upper_lip_region') | grp('lower_lip_region') | grp('upper_lip') | grp('lower_lip'))[tri[mask_t]].any(1)
DEEP = float(opt('--deep', '25')) * MM
# 4. Tripo vertices hidden under the mask interior are removed
R3b = bw.to_3x3()
BN = [(R3b @ v.normal).normalized() for v in body.data.vertices]
dele = np.zeros(len(BV), bool)
EYEC = Vector(X[grp('eyes')].mean(0)); UPV = Vector(R @ ug if False else (X[grp('forehead_region')].mean(0) - X[grp('chin_region')].mean(0))); UPV.normalize()
lim = float(opt('--reach', '14')) * MM
for i, v in enumerate(BV):
    loc, nrm, fi, d_ = bvh_m.find_nearest(Vector(v), max(lim, DEEP))
    if loc is None: continue
    off = Vector(v) - loc; along = off.dot(nrm); lat = (off - nrm * along).length
    same_sheet = BN[i].dot(nrm) > 0.6
    if wtri[fi] < float(opt('--wdel', '0.55')) and lat < 1.5 * MM and same_sheet and -lim < along < 7 * MM: dele[i] = True
    # nose / mouth: anything of the old Tripo face left inside the GNM nostrils and lip line
    elif deepz[fi] and wtri[fi] < 0.3 and -DEEP < along < 1.0 * MM: dele[i] = True
    # stray bits (hair strands) poking just through the face interior
    elif wtri[fi] < 0.25 and lat < 1.5 * MM and -1 * MM < along < float(opt('--stray', '6')) * MM and (Vector(v) - EYEC).dot(UPV) > 0.01: dele[i] = True
dele |= pre_del
if SCALP: dele |= ff_del
print('TRIPO delete', int(dele.sum()), 'of', len(BV))
kept_tris = [BT[k] for k in range(len(BT)) if not dele[list(BT[k])].any()]
bvh_k = BVHTree.FromPolygons([Vector(v) for v in BV], kept_tris)
chin_lvl = (B0[grp('chin_region')] @ ug).min()
neckv = np.nonzero(mask & (B0 @ ug < chin_lvl + 0.005))[0]
push = np.zeros((nvg, 3)); npush = 0
for v in neckv:
    loc, nrm, fi, d_ = bvh_k.find_nearest(Vector(X[v]), 30 * MM)
    if loc is None: continue
    s_ = (Vector(X[v]) - loc).dot(nrm)
    if s_ > -2.0 * MM:
        push[v] = np.array(loc - nrm * 2.0 * MM) - X[v]; npush += 1
for _ in range(int(opt('--pushsmooth', '6'))):
    p2 = push.copy()
    for v in neckv:
        nb = [y for y in adj[v] if mask[y]]
        if nb:
            m_ = push[nb].mean(0)
            p2[v] = np.where(np.linalg.norm(push[v]) > np.linalg.norm(m_), push[v], 0.5 * (push[v] + m_))
    push = p2
if opt('--push', '1') == '1': X = X + push * (1 - wb)[:, None]
print('NECK pushed inside clothes', npush, 'of', len(neckv))
Xk = X[keepv]; nk = len(Xk)
# 5. build the GNM object
me = bpy.data.meshes.new('gnm_head'); me.from_pydata([tuple(v) for v in Xk], [], [tuple(int(a) for a in x) for x in tri_k]); me.update()
uv = me.uv_layers.new(name='UVMap')
u = tuv_k.copy(); u[..., 0] -= (tile_k - 1001)[:, None]
uv.data.foreach_set('uv', u.reshape(-1).astype(np.float32))
obj = bpy.data.objects.new('gnm_head', me); bpy.context.scene.collection.objects.link(obj)
mi = np.nonzero(grp('hockey_mask')[tri[keept]].all(1))[0][:500]
nsum = sum((me.polygons[int(k)].normal for k in mi), Vector())
if nsum.dot(F) < 0:
    for p in me.polygons: p.flip()
    me.update(); print('flipped GNM faces')
me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
def mat(name, color=None, img=None, rough=0.5, alpha=1.0, spec=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
    if img:
        tx = m.node_tree.nodes.new('ShaderNodeTexImage'); tx.image = bpy.data.images.load(img); m.node_tree.links.new(tx.outputs[0], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    if 'Specular IOR Level' in b.inputs: b.inputs['Specular IOR Level'].default_value = spec
    if alpha < 1:
        b.inputs['Alpha'].default_value = alpha
        if hasattr(m, 'surface_render_method'): m.surface_render_method = 'BLENDED'
    return m
mats = [mat('gnm_skin', img=texd + '/skin.png', rough=0.55, spec=0.35),
        mat('gnm_eyeL', img=texd + '/eyeL.png', rough=0.3, spec=0.45), mat('gnm_eyeR', img=texd + '/eyeR.png', rough=0.3, spec=0.45),
        mat('gnm_cornea', color=(1, 1, 1), rough=0.03, alpha=0.06, spec=1.0),
        mat('gnm_teeth', color=(0.60, 0.56, 0.48), rough=0.35), mat('gnm_tongue', color=(0.30, 0.10, 0.10), rough=0.45),
        mat('gnm_mouth', color=(0.05, 0.015, 0.015), rough=0.8), mat('gnm_gums', color=(0.45, 0.16, 0.16), rough=0.4)]
for m in mats: me.materials.append(m)
tm = {1001: 0, 1002: 1, 1003: 3, 1004: 2, 1005: 3, 1006: 4, 1007: 5}
mid = np.array([tm[int(x)] for x in tile_k]); mid[(tile_k == 1001) & sock_k] = 6
# mouth interior by geometry: skin triangles inside the lip box and behind the lip front
la = np.cross(ug, fg)
lips = grp('upper_lip') | grp('lower_lip')
LB = B0[lips]
lx = LB @ la; ly = LB @ ug; lz = LB @ fg
cB = B0[tri[keept]].mean(1)
cx, cy, cz = cB @ la, cB @ ug, cB @ fg
depth_mm = float(opt('--mouthdepth', '4'))
inside = (cx > lx.min() + 0.002) & (cx < lx.max() - 0.002) & (cy > ly.min() - 0.004) & (cy < ly.max() + 0.002) & (cz < lz.max() - depth_mm / 1000)
inside &= (tile_k == 1001)
if opt('--mouthbox', '0') == '1': mid[inside] = 6
gum_t = grp('gums')[tri[keept]].all(1) & (tile_k == 1006)
mid[gum_t] = 7
# lip seam: triangles that open up when the jaw drops would show stretched lip colour; give them the dark mouth material
jd_ = H['deltas'][list(H['names']).index('jaw_drop')]
def tarea(P): return np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
Pk = B0[tri[keept]]
a0_ = tarea(Pk); a1_ = tarea(Pk + jd_[tri[keept]])
mc_ = B0[grp('upper_lip') | grp('lower_lip')].mean(0)
lipsock = np.linalg.norm(Pk.mean(1) - mc_, axis=1) < float(opt('--seamr', '0.035'))
seam = (tile_k == 1001) & lipsock & (a1_ > float(opt('--seam', '2.5')) * a0_ + 1e-12)
if opt('--seammat', '0') == '1': mid[seam] = 6
if opt('--fold', '0') == '1':
    jdm = H['deltas'][list(H['names']).index('jaw_drop')]
    memk = lipsock & (tile_k == 1001) & (a1_ > float(opt('--membr', '2.2')) * a0_)
    if opt('--foldmat', '0') == '1': mid[memk] = 6
    print('FOLD membrane triangles (kept skin)', int(memk.sum()))
print('MOUTH seam triangles', int(seam.sum()))
# inner lips (wet part that rolls out when the mouth opens): facing away from the front, inside the lip box
nrm_ = np.cross(Pk[:, 1] - Pk[:, 0], Pk[:, 2] - Pk[:, 0]); nrm_ /= np.linalg.norm(nrm_, axis=1, keepdims=True) + 1e-12
fac_ = nrm_ @ fg
if fac_[grp('nose_region')[tri[keept]].all(1)].mean() < 0: fac_ = -fac_
box_ = (cx > lx.min() - 0.002) & (cx < lx.max() + 0.002) & (cy > ly.min() - 0.003) & (cy < ly.max() + 0.003) & (cz > lz.max() - 0.02)
lipany_ = lips[tri[keept]].any(1) | grp('mouth_sock')[tri[keept]].any(1)
inner_ = (tile_k == 1001) & box_ & ~seam & (fac_ < float(opt('--lipface', '0.0')))
mats.append(mat('gnm_innerlip', color=(0.22, 0.06, 0.055), rough=0.3, spec=0.5)); me.materials.append(mats[-1])
mid[inner_ & (mid == 0)] = len(mats) - 1
print('MOUTH inner lip triangles', int((inner_ & (mid == len(mats) - 1)).sum()))
print('MOUTH interior triangles', int(inside.sum()))
me.polygons.foreach_set('material_index', mid.tolist())
# 6. skin weights from the nearest Tripo vertices (before deletion)
kd_b = KDTree(len(BV))
for i, v in enumerate(BV): kd_b.insert(Vector(v), i)
kd_b.balance()
bgroups = {g.index: g.name for g in body.vertex_groups}
bw_ = [dict() for _ in range(len(BV))]
for v in body.data.vertices:
    for ge in v.groups:
        if ge.weight > 1e-4: bw_[v.index][bgroups[ge.group]] = ge.weight
vgs = {}
for i, x in enumerate(Xk):
    acc_w = {}
    for (co, j, d) in kd_b.find_n(Vector(x), 8):
        w = 1.0 / (d + 2 * MM)
        for n, ww in bw_[j].items(): acc_w[n] = acc_w.get(n, 0) + w * ww
    top4 = sorted(acc_w.items(), key=lambda kv: -kv[1])[:4]; s4 = sum(w for _, w in top4)
    for n, w in top4:
        if n not in vgs: vgs[n] = obj.vertex_groups.new(name=n)
        vgs[n].add([i], w / s4, 'REPLACE')
print('GNM weights from', len(vgs), 'bones:', sorted(vgs)[:8])
# 7. expressions as shape keys (the pinned edge does not move)
names = [str(n) for n in H['names']]
want = opt('--keep', 'game')
GAME = ['eyes_closed_l','eyes_closed_r','jaw_drop','jaw_thrust','jaw_sideways_left','jaw_sideways_right','lip_corner_puller_l','lip_corner_puller_r','lip_corner_depressor_l','lip_corner_depressor_r','lip_stretcher_l','lip_stretcher_r','upper_lip_raiser_l','upper_lip_raiser_r','lower_lip_depressor_l','lower_lip_depressor_r','nose_wrinkler_l','nose_wrinkler_r','brow_lowerer_l','brow_lowerer_r','inner_brow_raiser_l','inner_brow_raiser_r','outer_brow_raiser_l','outer_brow_raiser_r','upper_lid_raiser_l','upper_lid_raiser_r','lid_tightener_l','lid_tightener_r','cheek_raiser_l','cheek_raiser_r','lip_pucker_l','lip_pucker_r','lip_funneler_lt','lip_funneler_rt','lip_funneler_lb','lip_funneler_rb','lip_pressor_l','lip_pressor_r','lips_toward','mouth_left','mouth_right','chin_raiser_b','eyes_look_left_l','eyes_look_left_r','eyes_look_right_l','eyes_look_right_r','eyes_look_up_l','eyes_look_up_r','eyes_look_down_l','eyes_look_down_r']
sel = names if want == 'all' else [n for n in GAME if n in names]
obj.shape_key_add(name='Basis')
FOLD = opt('--fold', '0') == '1'
if FOLD:
    def tarea2(P): return np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    jd0 = H['deltas'][list(H['names']).index('jaw_drop')]
    mcg = B0[grp('upper_lip') | grp('lower_lip')].mean(0)
    Pt = B0[tri]; a0g = tarea2(Pt)
    memb_t = (tile == 1001) & (np.linalg.norm(Pt.mean(1) - mcg, axis=1) < 0.035) & (tarea2(Pt + jd0[tri]) > float(opt('--membr', '2.2')) * a0g)
    inc_all = np.zeros(nvg); inc_m = np.zeros(nvg)
    for c_ in range(3):
        np.add.at(inc_all, tri[tile == 1001][:, c_], 1); np.add.at(inc_m, tri[memb_t][:, c_], 1)
    wmem = np.where(inc_all > 0, inc_m / np.maximum(inc_all, 1), 0)
    print('FOLD membrane triangles', int(memb_t.sum()), 'verts', int((wmem > 0).sum()))
att = (1 - np.clip((wb - 0.75) / 0.25, 0, 1))[keepv][:, None]
for n in sel:
    Dn = H['deltas'][names.index(n)].copy()
    if FOLD:
        s_t = np.sqrt(tarea2(B0[tri[memb_t]] + Dn[tri[memb_t]]) / np.maximum(a0g[memb_t], 1e-14)) - 1
        s_v = np.zeros(nvg)
        for c_ in range(3): np.maximum.at(s_v, tri[memb_t][:, c_], np.clip(s_t, 0, 4))
        Dn = Dn - fg[None, :] * (np.minimum(s_v * float(opt('--foldk', '3')) / 1000, float(opt('--foldmax', '14')) / 1000) * wmem)[:, None]
    d = (sc * Dn @ R.T)[keepv] * att
    k = obj.shape_key_add(name=n, from_mix=False)
    k.data.foreach_set('co', (Xk + d).astype(np.float32).reshape(-1)); k.value = 0.0
print('shape keys', len(sel))
# stretch check on the real shape-key data: face triangles that open up with the jaw get the inner-lip material
kb_ = obj.data.shape_keys.key_blocks
nb_ = np.zeros(len(me.vertices) * 3); kb_['Basis'].data.foreach_get('co', nb_); nb_ = nb_.reshape(-1, 3)
nj_ = np.zeros(len(me.vertices) * 3); kb_['jaw_drop'].data.foreach_get('co', nj_); nj_ = nj_.reshape(-1, 3)
T_ = np.array([p.vertices[:] for p in me.polygons])
ra_ = tarea(nj_[T_]) / np.maximum(tarea(nb_[T_]), 1e-14)
mi_ = np.zeros(len(me.polygons), int); me.polygons.foreach_get('material_index', mi_)
ilx = len(mats) - 1
cen_ = nb_[T_[mi_ == ilx]].reshape(-1, 3).mean(0)
near_ = np.linalg.norm(nb_[T_].mean(1) - cen_, axis=1) < float(opt('--seamfinal', '0.028'))
fix_ = (mi_ == 0) & near_ & (ra_ > float(opt('--stretchmax', '1.5'))) & (fac_ < float(opt('--fixface', '0.3')))
mi_[fix_] = ilx; me.polygons.foreach_set('material_index', mi_.tolist())
print('MOUTH stretched skin -> inner lip', int(fix_.sum()))
# Tripo colour under each band vertex (for the texture blend) from the nearest body polygon
def base_image(m):
    if not (m and m.use_nodes): return None
    for lk in m.node_tree.links:
        if lk.to_socket.name == 'Base Color' and lk.from_node.type == 'TEX_IMAGE': return lk.from_node.image
    for nd in m.node_tree.nodes:
        if nd.type == 'TEX_IMAGE' and nd.image and 'basecolor' in nd.image.name.lower(): return nd.image
    return None
bimgs = {p_i: base_image(m) for p_i, m in enumerate(body.data.materials)}
print('BASE images', [(k, v.name if v else None) for k, v in bimgs.items()])
buv = body.data.uv_layers.active.data
tc = np.full((nvg, 3), np.nan); tct = np.ones(nvg, np.float32)   # tct 0: sample from the photo-reprojected head texture (not toned later)
pix = {}
def _untoned(pol): return body.data.materials[pol.material_index].name.startswith('tripo_head_hd') if pol.material_index < len(body.data.materials) and body.data.materials[pol.material_index] else False
for v in np.nonzero(tcol_poly >= 0)[0]:
    pol = body.data.polygons[int(tcol_poly[v])]
    im = bimgs.get(pol.material_index)
    if im is None: continue
    if im.name not in pix: pix[im.name] = (np.array(im.pixels[:], dtype=np.float32).reshape(im.size[1], im.size[0], -1), im)
    P, im_ = pix[im.name]
    vs = [BV[k] for k in pol.vertices]; uvs = [buv[l].uv for l in pol.loop_indices]
    a_, b_, c_ = [np.array(q) for q in vs[:3]]; q = X[v]
    from mathutils.geometry import barycentric_transform
    uvp = barycentric_transform(Vector(q), Vector(a_), Vector(b_), Vector(c_), Vector((*uvs[0], 0)), Vector((*uvs[1], 0)), Vector((*uvs[2], 0)))
    xx = int(np.clip(uvp.x % 1.0 * im_.size[0], 0, im_.size[0] - 1)); yy = int(np.clip(uvp.y % 1.0 * im_.size[1], 0, im_.size[1] - 1))
    tc[v] = P[yy, xx, :3]; tct[v] = 0.0 if _untoned(pol) else 1.0
bandcol = np.zeros((1, 1, 3), np.float32); bandtone = np.ones((1, 1), np.float32)
if opt('--bandtex', '0') == '1':
    # per-texel Tripo colour under the band (not one sample per vertex): the face texture then meets the Tripo
    # texture with the same detail at the seam, so the mask edge (a zigzag of triangles) no longer shows as a colour step
    from mathutils.geometry import barycentric_transform as _btf
    SB = int(opt('--bandres', '2048')); bandcol = np.full((SB, SB, 3), np.nan, np.float32); bandtone = np.ones((SB, SB), np.float32)
    selb = np.nonzero((tile == 1001) & (wb[tri] > 0).any(1) & mask[tri].all(1))[0]; nb_px = 0
    for ti_b in selb:
        p = np.stack([tuv[ti_b, :, 0] * SB, (1 - tuv[ti_b, :, 1]) * SB], 1)
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, SB - 1), min(y1, SB - 1)
        if x1 < x0 or y1 < y0: continue
        xs_, ys_ = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); xs_ = xs_.ravel(); ys_ = ys_.ravel()
        qx, qy = xs_ + 0.5, ys_ + 0.5; a, b, c = p
        dd = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(dd) < 1e-12: continue
        l0 = ((b[1] - c[1]) * (qx - c[0]) + (c[0] - b[0]) * (qy - c[1])) / dd
        l1 = ((c[1] - a[1]) * (qx - c[0]) + (a[0] - c[0]) * (qy - c[1])) / dd
        l2 = 1 - l0 - l1; k = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
        Q = np.stack([l0[k], l1[k], l2[k]], 1) @ X[tri[ti_b]]
        for xx_, yy_, q in zip(xs_[k], ys_[k], Q):
            loc, nrm, fi, d_ = bvh_b.find_nearest(Vector(q), 60 * MM)
            if loc is None: continue
            pol = body.data.polygons[int(fi if poly_map is None else poly_map[fi])]
            im = bimgs.get(pol.material_index)
            if im is None: continue
            if im.name not in pix: pix[im.name] = (np.array(im.pixels[:], dtype=np.float32).reshape(im.size[1], im.size[0], -1), im)
            P, im_ = pix[im.name]
            vs = [BV[kk] for kk in pol.vertices]; uvs = [buv[l].uv for l in pol.loop_indices]
            uvp = _btf(loc, Vector(vs[0]), Vector(vs[1]), Vector(vs[2]), Vector((*uvs[0], 0)), Vector((*uvs[1], 0)), Vector((*uvs[2], 0)))
            px_ = int(np.clip(uvp.x % 1.0 * im_.size[0], 0, im_.size[0] - 1)); py_ = int(np.clip(uvp.y % 1.0 * im_.size[1], 0, im_.size[1] - 1))
            bandcol[yy_, xx_] = P[py_, px_, :3]; bandtone[yy_, xx_] = 0.0 if _untoned(pol) else 1.0; nb_px += 1
    print('BANDTEX texels', nb_px, 'res', SB)
np.savez(outp.replace('.glb', '_band.npz'), wb=wb, mask=mask, tcol=tc, tcol_tone=tct, bandcol=bandcol, bandtone=bandtone, tri=tri, tuv=tuv, tile=tile, imgs=np.array([im.filepath_raw or im.name for im in [x for x in bimgs.values() if x]]))
for nm, (P, im_) in pix.items():
    im_.filepath_raw = outp.replace('.glb', '_atlas_%s.png' % len(nm)); im_.file_format = 'PNG'; im_.save()
    print('ATLAS', nm, im_.filepath_raw)
# 8. delete the covered Tripo face
bm = bmesh.new(); bm.from_mesh(body.data); bm.verts.ensure_lookup_table()
if opt('--seamkeep', '0') == '1' and SCALP:
    # keep Tripo faces that straddle the GNM band edge (some vertices kept) so no gap opens under the band;
    # faces whose vertices are all covered go, then the loose vertices
    bm.faces.ensure_lookup_table()
    df = [f for f in bm.faces if all(dele[v.index] for v in f.verts) or (any(pre_del[v.index] for v in f.verts) and not any(ff_del[v.index] for v in f.verts) and all(dele[v.index] for v in f.verts))]
    straddle = [f for f in bm.faces if any(dele[v.index] for v in f.verts) and not all(dele[v.index] for v in f.verts)]
    # straddling faces that touch the hair shell or the lips/nose pokers still go
    gone_ = [f for f in straddle if any(pre_del[v.index] or ff_del[v.index] for v in f.verts)]
    df += gone_
    n_keep_ = len(straddle) - len(gone_)
    SINK = float(opt('--seamsink', '0')) * MM / max(bw.to_scale()[0], 1e-9)
    if SINK > 0:
        gset = set(gone_); sunk = set()
        for f in straddle:
            if f in gset: continue
            for v in f.verts:
                if dele[v.index] and v.index not in sunk: v.co = v.co - v.normal * SINK; sunk.add(v.index)
        print('SEAMSINK covered corners of kept faces moved in', len(sunk))
    bmesh.ops.delete(bm, geom=list(set(df)), context='FACES_ONLY')
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    print('SEAMKEEP straddling Tripo faces kept', n_keep_)
else:
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(dele)[0]], context='VERTS')
bm.verts.ensure_lookup_table()
seen_ = set(); small = []
headz = top_z = max(v.co.z for v in bm.verts)
for v0 in bm.verts:
    if v0.index in seen_: continue
    comp = [v0]; seen_.add(v0.index); st = [v0]
    while st:
        x = st.pop()
        for e in x.link_edges:
            y = e.other_vert(x)
            if y.index not in seen_: seen_.add(y.index); comp.append(y); st.append(y)
    if len(comp) < int(opt('--island', '0')): small.extend(comp)
CHC = X[grp('chin_region')].mean(0)
nr_ = float(opt('--neckisl', '0'))
if nr_ > 0:
    seen2 = set()
    for v0 in bm.verts:
        if v0.index in seen2: continue
        comp = [v0]; seen2.add(v0.index); st = [v0]
        while st:
            x = st.pop()
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen2: seen2.add(y.index); comp.append(y); st.append(y)
        if len(comp) < 300:
            cc = np.mean([np.array(u.co) for u in comp], 0)
            if np.linalg.norm(cc - CHC) < nr_ and (Vector(cc) - Vector(CHC)).dot(UPV) < 0.01: small.extend(comp)
if small: bmesh.ops.delete(bm, geom=small, context='VERTS')
print('TRIPO small islands removed', len(small))
bm.to_mesh(body.data); bm.free(); body.data.update()
# 9. rig
obj.parent = arm; obj.matrix_parent_inverse = arm.matrix_world.inverted()
md = obj.modifiers.new('Armature', 'ARMATURE'); md.object = arm
arm.data.pose_position = 'POSE'
if opt('--openlips', '1') == '1':
    # the closed-lip seam is a membrane in the GNM mesh; it only stretches when the jaw opens. Remove it so the mouth opens onto teeth, tongue and the mouth sock.
    import bmesh as _bm
    bm2 = _bm.new(); bm2.from_mesh(me); bm2.faces.ensure_lookup_table()
    lipx_ = B0[grp('upper_lip') | grp('lower_lip')] @ la
    cxk = cx
    central_ = np.abs(cxk - lipx_.mean()) < float(opt('--opencentral', '0.8')) * (lipx_.max() - lipx_.min()) / 2
    if SEAL_T is not None: kill = [bm2.faces[int(i)] for i in np.nonzero(SEAL_T[keept])[0]]
    else: kill = [bm2.faces[int(i)] for i in np.nonzero(near_ & central_ & (ra_ > float(opt('--openr', '2.5'))))[0]]
    _bm.ops.delete(bm2, geom=kill, context='FACES_ONLY')
    bm2.to_mesh(me); bm2.free(); me.update()
    print('MOUTH lip seam faces removed', len(kill))
if opt('--rip', '0') == '1':
    # lip rip: split the lip-contact membrane along its mid line; the upper half follows the upper lip,
    # the lower half the lower lip. Closed at rest (no gap), opens onto teeth and the mouth interior.
    import bmesh as _bm
    from mathutils.kdtree import KDTree as _KD
    rip_r = float(opt('--ripr', '1.4'))
    kb_ = obj.data.shape_keys.key_blocks
    nv0 = len(me.vertices)
    T_ = np.array([p.vertices[:] for p in me.polygons])
    Bs = np.zeros(nv0 * 3); kb_['Basis'].data.foreach_get('co', Bs); Bs = Bs.reshape(-1, 3)
    Jd = np.zeros(nv0 * 3); kb_['jaw_drop'].data.foreach_get('co', Jd); Jd = Jd.reshape(-1, 3)
    ra = tarea(Jd[T_]) / np.maximum(tarea(Bs[T_]), 1e-14)
    lipc = sc * (B0[lips].mean(0)) @ R.T + t
    UPt = R @ ug; LAt = R @ la
    cen = Bs[T_].mean(1)
    near = np.linalg.norm(cen - lipc, axis=1) < 0.035 * sc
    lipg = (lips | grp('mouth_sock'))[tri[keept]].any(1)
    memb = near & (tile_k == 1001) & (ra > rip_r)
    zone = memb | (near & lipg & (tile_k == 1001))
    xs = (cen - lipc) @ LAt; ys = (cen - lipc) @ UPt
    mx, my = xs[memb], ys[memb]
    ymid = np.array([my[np.abs(mx - x0) < 0.003 * sc].mean() if (np.abs(mx - x0) < 0.003 * sc).any() else 0.0 for x0 in xs])
    upper = ys > ymid
    bm2 = _bm.new(); bm2.from_mesh(me); bm2.faces.ensure_lookup_table(); bm2.edges.ensure_lookup_table()
    split = [e for e in bm2.edges if len(e.link_faces) == 2 and zone[e.link_faces[0].index] and zone[e.link_faces[1].index] and upper[e.link_faces[0].index] != upper[e.link_faces[1].index]]
    _bm.ops.split_edges(bm2, edges=split)
    bm2.to_mesh(me); bm2.free(); me.update()
    kb_ = obj.data.shape_keys.key_blocks
    nv = len(me.vertices)
    T2 = [p.vertices[:] for p in me.polygons]
    inm = np.zeros(nv, bool); side = np.zeros(nv, int)
    for fi, vs in enumerate(T2):
        if zone[fi]:
            for v in vs:
                side[v] = 1 if upper[fi] else -1
                if memb[fi]: inm[v] = True
    anc = {1: [], -1: []}
    for fi, vs in enumerate(T2):
        if zone[fi] and not memb[fi]:
            for v in vs:
                if not inm[v]: anc[1 if upper[fi] else -1].append(v)
    Bs2 = np.zeros(nv * 3); kb_['Basis'].data.foreach_get('co', Bs2); Bs2 = Bs2.reshape(-1, 3)
    nearest = {}
    for sd in (1, -1):
        av = sorted(set(anc[sd]))
        if not av: continue
        kd_ = _KD(len(av))
        for j, v in enumerate(av): kd_.insert(Vector(Bs2[v]), j)
        kd_.balance()
        for v in np.nonzero(inm & (side == sd))[0]:
            nn = kd_.find_n(Vector(Bs2[v]), 3)
            nearest[int(v)] = [(av[j], 1.0 / (d + 1e-5)) for (_, j, d) in nn]
    for kbk in kb_:
        if kbk.name == 'Basis': continue
        C = np.zeros(nv * 3); kbk.data.foreach_get('co', C); C = C.reshape(-1, 3); D = C - Bs2
        for v, lst in nearest.items():
            w = np.array([x[1] for x in lst]); D[v] = (D[[x[0] for x in lst]] * w[:, None]).sum(0) / w.sum()
        kbk.data.foreach_set('co', (Bs2 + D).astype(np.float32).reshape(-1))
    print('RIP membrane faces', int(memb.sum()), 'split edges', len(split), 'verts', nv0, '->', nv, 'remapped', len(nearest))
np.savez(outp.replace('.glb', '_align.npz'), sc=sc, R=R, t=t, X=X, TP=TP, G3=G3, idx=idx, dele=dele, keepv=keepv)
bpy.ops.wm.save_as_mainfile(filepath=outp.replace('.glb', '.blend'))
bpy.ops.export_scene.gltf(filepath=outp, export_format='GLB', export_animations=True, export_skins=True, export_morph=True, export_morph_normal=False, export_apply=False)
print('ASSEMBLE done', outp)
