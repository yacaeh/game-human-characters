
# Game build of a GNM-face character for the native engine: one skinned mesh, one material, one texture atlas.
# The engine (05_engine_code/native_runtime/src/content/gltf_load.rs) reads the first skinned mesh node only and the
# first base colour texture for every primitive, and has no alpha for actors. So: render-only strand hair becomes an
# opaque hair shell with the strands baked onto it, see-through lens faces are dropped, and every material is packed
# into one atlas (base colour + metallic-roughness + normal).
import bpy, bmesh, sys, os, json, math, numpy as np
from mathutils import Vector, Matrix
argv = sys.argv[sys.argv.index('--') + 1:]
def opt(k, d=None): return argv[argv.index(k) + 1] if k in argv else d
IN, OUT = argv[0], argv[1]
AT = int(opt('--atlas', '4096')); PAD = 8; DBG = opt('--dbg')
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=IN)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
arm.data.pose_position = 'REST'; bpy.context.view_layer.update()   # hair, shell and bake all in the bind pose
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.parent is None and o.name.startswith('Icosphere'): bpy.data.objects.remove(o)   # importer's bone display shape
objs = [o for o in bpy.data.objects if o.type == 'MESH']
head = next(o for o in objs if o.name.startswith('gnm_head'))
base = lambda n: n.split('.')[0]
def src_image0(m):
    if not (m and m.use_nodes): return None
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if b is None or not b.inputs['Base Color'].is_linked: return None
    n = b.inputs['Base Color'].links[0].from_node
    return n.image if n.type == 'TEX_IMAGE' else None
# 1. see-through lens faces cannot be drawn by the engine (no alpha for actors)
for o in objs:
    me = o.data; idx = [i for i, m in enumerate(me.materials) if m and base(m.name) == 'glasses_lens']
    if not idx: continue
    bm = bmesh.new(); bm.from_mesh(me); kill = [f for f in bm.faces if f.material_index in idx]
    bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(me); bm.free(); print('GAME lens faces dropped', len(kill))
# 1b. with the Tripo hair kept (assembled with --scalp 0): sink the GNM skin where the photos show hair a few mm under it,
# so the sculpted Tripo hair is drawn over the hairline instead of being cut into shards by the forehead
if opt('--sinkscalp'):
    from mathutils.kdtree import KDTree as _KD
    hz_ = np.load(opt('--sinkscalp')); h_ = np.load(opt('--headnpz')); al_ = np.load(opt('--align'))
    sc0, R0, t0 = float(al_['sc']), np.array(al_['R']), np.array(al_['t'])
    Bn = h_['base'].astype(np.float64); vn0 = hz_['vn'].astype(np.float64); th0 = hz_['thick'].astype(np.float64)
    st_ = h_['tri'][h_['tri_tile'] == 1001]
    Ee_ = np.concatenate([st_[:, [0, 1]], st_[:, [1, 2]], st_[:, [2, 0]]])
    S0 = (th0 > float(opt('--sinkthr', '0.002'))).astype(np.float64)
    for _ in range(int(opt('--sinksmooth', '3'))):
        s_ = np.zeros(len(S0)); w_ = np.zeros(len(S0))
        np.add.at(s_, Ee_[:, 0], S0[Ee_[:, 1]]); np.add.at(w_, Ee_[:, 0], 1); np.add.at(s_, Ee_[:, 1], S0[Ee_[:, 0]]); np.add.at(w_, Ee_[:, 1], 1)
        S0 = np.where(w_ > 0, 0.5 * S0 + 0.5 * s_ / np.maximum(w_, 1), S0)
    sink = float(opt('--sinkmm', '4')) / 1000 * np.clip((S0 - float(opt('--sinklo', '0.25'))) / 0.4, 0, 1)
    Wn = sc0 * Bn @ R0.T + t0; Dn = -sc0 * (vn0 * sink[:, None]) @ R0.T
    me_ = head.data; Mw = np.array(head.matrix_world); Mi = np.linalg.inv(Mw)
    co_ = np.empty(len(me_.vertices) * 3); me_.vertices.foreach_get('co', co_); co_ = co_.reshape(-1, 3)
    cw = co_ @ Mw[:3, :3].T + Mw[:3, 3]
    kd_ = _KD(len(Wn))
    for i_, p_ in enumerate(Wn): kd_.insert(Vector(p_), i_)
    kd_.balance()
    nn = [kd_.find(Vector(p_)) for p_ in cw]; idx_ = np.array([n[1] for n in nn]); dist_ = np.array([n[2] for n in nn])
    dl = np.where((dist_ < 0.0015)[:, None], Dn[idx_], 0.0) @ Mi[:3, :3].T
    if me_.shape_keys:
        for kb in me_.shape_keys.key_blocks:
            a_ = np.empty(len(me_.vertices) * 3); kb.data.foreach_get('co', a_); kb.data.foreach_set('co', (a_.reshape(-1, 3) + dl).ravel())
    else:
        me_.vertices.foreach_set('co', (co_ + dl).ravel())
    me_.update(); print('GAME scalp sunk verts', int((np.linalg.norm(dl, axis=1) > 1e-5).sum()), 'max mm', round(float(np.linalg.norm(dl, axis=1).max()) * 1000 / max(sc0, 1e-9), 2))
# 1c. Tripo hair kept: wherever a dark (hair) Tripo surface lies within a few mm of the GNM skin, move that skin behind
# it, so the hairline is the sculpted Tripo hair and not hair shards poking through the forehead
if opt('--tuckhair') == '1':
    from mathutils.bvhtree import BVHTree
    tob = next(o for o in objs if o is not head and o.type == 'MESH' and any(m and base(m.name).startswith('tripo') for m in o.data.materials))
    dg_ = bpy.context.evaluated_depsgraph_get(); bvh = BVHTree.FromObject(tob, dg_)
    tme_ = tob.data; luv = np.empty(len(tme_.loops) * 2, np.float32); tme_.uv_layers.active.data.foreach_get('uv', luv); luv = luv.reshape(-1, 2)
    pls = np.empty(len(tme_.polygons), int); tme_.polygons.foreach_get('loop_start', pls); plt = np.empty(len(tme_.polygons), int); tme_.polygons.foreach_get('loop_total', plt)
    pmi = np.empty(len(tme_.polygons), int); tme_.polygons.foreach_get('material_index', pmi)
    cache = {}
    def texlum(pi):
        m = tme_.materials[pmi[pi]]; im = src_image0(m)
        if im is None: return 1.0
        if im.name not in cache:
            a = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(a); cache[im.name] = (a.reshape(im.size[1], im.size[0], 4), im.size)
        A_, (w0, h0) = cache[im.name]; u, v = luv[pls[pi]:pls[pi] + plt[pi]].mean(0)
        px = A_[int(np.clip(v, 0, 0.9999) * h0), int(np.clip(u, 0, 0.9999) * w0)]
        return float(0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])
    me_ = head.data; Mh = np.array(head.matrix_world); Mt = np.array(tob.matrix_world); Mti = np.linalg.inv(Mt); Mhi = np.linalg.inv(Mh)
    co_ = np.empty(len(me_.vertices) * 3); me_.vertices.foreach_get('co', co_); co_ = co_.reshape(-1, 3)
    pt = (co_ @ Mh[:3, :3].T + Mh[:3, 3]) @ Mti[:3, :3].T + Mti[:3, 3]
    TK = float(opt('--tuckmm', '1.5')) / 1000; RCH = float(opt('--tuckreach', '6')) / 1000; LUM = float(opt('--hairlum', '0.2'))
    dl = np.zeros_like(pt); hit = np.zeros(len(pt), bool)
    for i, p in enumerate(pt):
        loc, nrm, fi, dist = bvh.find_nearest(Vector(p), RCH)
        if loc is None or texlum(fi) > LUM: continue
        s = (Vector(p) - loc).dot(nrm)
        if s > -TK: dl[i] = np.array(loc - nrm * TK) - p; hit[i] = True
    # spread the move a little so the skin does not crease around the tucked verts
    tri3 = np.array([p_.vertices[:3] for p_ in me_.polygons if len(p_.vertices) >= 3])
    E3 = np.concatenate([tri3[:, [0, 1]], tri3[:, [1, 2]], tri3[:, [2, 0]]])
    for _ in range(int(opt('--tucksmooth', '3'))):
        s_ = np.zeros_like(dl); w_ = np.zeros(len(dl))
        np.add.at(s_, E3[:, 0], dl[E3[:, 1]]); np.add.at(w_, E3[:, 0], 1); np.add.at(s_, E3[:, 1], dl[E3[:, 0]]); np.add.at(w_, E3[:, 1], 1)
        avg_ = s_ / np.maximum(w_, 1)[:, None]
        dl = np.where(hit[:, None], dl, np.where((np.linalg.norm(avg_, axis=1) > np.linalg.norm(dl, axis=1))[:, None], 0.5 * dl + 0.5 * avg_, dl))
    dlh = (dl @ Mt[:3, :3].T) @ Mhi[:3, :3].T
    if me_.shape_keys:
        for kb in me_.shape_keys.key_blocks:
            a_ = np.empty(len(me_.vertices) * 3); kb.data.foreach_get('co', a_); kb.data.foreach_set('co', (a_.reshape(-1, 3) + dlh).ravel())
    else: me_.vertices.foreach_set('co', (co_ + dlh).ravel())
    me_.update(); print('GAME tuck under Tripo hair verts', int(hit.sum()), 'moved', int((np.linalg.norm(dl, axis=1) > 1e-5).sum()), 'max mm', round(float(np.linalg.norm(dl, axis=1).max()) * 1000, 2))
# 2. hair shell + strand bake
# The shell follows the outer envelope of the real strands (so clumps and partings are in the geometry), its edge is the
# smooth 0.5-contour of the coverage field (not the triangle staircase), and colour / roughness / normal are baked from the
# strands onto it.
shell = None
if opt('--hair'):
    from mathutils.kdtree import KDTree
    HA = json.loads(open(opt('--hair')).read()); HA['children'] = int(opt('--hchildren', '60000'))
    ns = dict(HAIR_ARGS=HA, arm=arm, scn=scn)
    exec(open(HA['lib']).read(), ns)
    hob = ns['ob']; thick, cov, B, tri, tile, vn, skin = ns['thick'], ns['cov_ok'], ns['B'], ns['tri'], ns['tile'], ns['vn'], ns['skin']
    sc_, R_, t_ = ns['sc'], ns['R'], ns['t']; PTS = ns['pts']; Kp_ = PTS.shape[1]
    SH = float(opt('--shellk', '0.92')); GAP = float(opt('--shellgap', '0.0008')); SINK = float(opt('--sink', '0.0008'))
    def lap(x, F, it, keep=None):
        Ee = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        for _ in range(it):
            s = np.zeros(len(x)); w = np.zeros(len(x))
            np.add.at(s, Ee[:, 0], x[Ee[:, 1]]); np.add.at(w, Ee[:, 0], 1); np.add.at(s, Ee[:, 1], x[Ee[:, 0]]); np.add.at(w, Ee[:, 1], 1)
            nx = np.where(w > 0, 0.5 * x + 0.5 * s / np.maximum(w, 1), x)
            x = nx if keep is None else np.where(keep, x, nx)
        return x
    skin_t = tri[tile == 1001]
    S = lap(cov.astype(np.float64), skin_t, 2)
    use = S > 0.01
    ft = skin_t[use[skin_t].all(1)]
    # one midpoint subdivision (finer edge contour and envelope)
    ed = np.concatenate([ft[:, [0, 1]], ft[:, [1, 2]], ft[:, [2, 0]]]); eds = np.sort(ed, axis=1)
    ue, inv = np.unique(eds, axis=0, return_inverse=True); inv = inv.ravel()
    nv = len(B); mid = nv + np.arange(len(ue))
    avg = lambda a: np.concatenate([a, (a[ue[:, 0]] + a[ue[:, 1]]) / 2])
    V2 = avg(B); N2 = avg(vn); N2 /= np.linalg.norm(N2, axis=1, keepdims=True); TH2 = avg(thick); S2 = avg(S)
    nF = len(ft); m01, m12, m20 = mid[inv[:nF]], mid[inv[nF:2 * nF]], mid[inv[2 * nF:]]
    a_, b_, c_ = ft.T
    F2 = np.concatenate([np.c_[a_, m01, m20], np.c_[m01, b_, m12], np.c_[m20, m12, c_], np.c_[m01, m12, m20]])
    S2 = lap(S2, F2, 2)
    # strand envelope: height of the outer strand points over the skin, gathered around each shell vertex
    sk_ = np.nonzero(skin)[0]; kd = KDTree(len(sk_))
    for j_, vi_ in enumerate(sk_): kd.insert(Vector(B[vi_]), j_)
    kd.balance()
    tp_ = np.tile(np.linspace(0, 1, Kp_), len(PTS)); P_ = PTS.reshape(-1, 3)
    pick = np.nonzero(tp_ > 0.2)[0][::2]
    near = sk_[np.fromiter((kd.find(Vector(P_[i]))[1] for i in pick), np.int64, len(pick))]
    dd = ((P_[pick] - B[near]) * vn[near]).sum(1); foot = P_[pick] - dd[:, None] * vn[near]
    kf = KDTree(len(pick))
    for i, p in enumerate(foot): kf.insert(Vector(p), i)
    kf.balance()
    RR = float(opt('--envr', '0.0025')); env = np.full(len(V2), np.nan); cnt = np.zeros(len(V2))
    used = np.unique(F2)
    for v in used:
        if S2[v] < 0.05: continue
        hits = kf.find_range(Vector(V2[v]), RR); cnt[v] = len(hits)
        if len(hits) >= 4: env[v] = np.percentile(dd[[hh[1] for hh in hits]], float(opt('--envpct', '85')))
    # coverage = where strands really are (the render hair is cut at the brow line, the photo hull is not)
    S2 = np.minimum(S2, lap(np.clip(cnt / float(opt('--cntfull', '12')), 0, 1), F2, 2))
    # the photo hull (what the strand render fills) sets the silhouette; the strand envelope only carves shallow grooves
    # where the strands part (between locks), so the shell reads as hair without growing into a lumpy cauliflower
    hull = lap(SH * TH2 + GAP, F2, 3); env = np.where(np.isnan(env), hull, env)
    env = lap(env, F2, int(opt('--envsmooth', '1')))
    env = hull - np.clip(hull - env, 0, float(opt('--groove', '0.003')))
    env = np.maximum(lap(env, F2, 1), GAP)
    tt = np.clip((S2 - 0.3) / 0.4, 0, 1); tt = tt * tt * (3 - 2 * tt)
    off = env * tt - SINK * (1 - tt)
    W = sc_ * (V2 + N2 * off[:, None]) @ R_.T + t_
    rm_ = -np.ones(len(V2), int); rm_[used] = np.arange(len(used))
    me = bpy.data.meshes.new('hair_game'); me.from_pydata(W[used].tolist(), [], rm_[F2].tolist()); me.update()
    shell = bpy.data.objects.new('hair_game', me); scn.collection.objects.link(shell)
    for p in me.polygons: p.use_smooth = True
    bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active = shell; shell.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.004); bpy.ops.object.mode_set(mode='OBJECT')
    print('GAME hair shell verts', len(used), 'faces', len(F2), 'env mm pct', np.percentile(env[used][tt[used] > 0.9] * 1000, [10, 50, 90]).round(1).tolist())
    # strands -> tube mesh (bake source)
    cv = hob.data; nC = len(cv.curves); npt = len(cv.points); Kp = npt // nC
    rr = np.zeros(npt, np.float32); cv.attributes['radius'].data.foreach_get('value', rr); cv.attributes['radius'].data.foreach_set('value', rr * float(opt('--tubek', '2.5')))
    rng_ = np.random.default_rng(3); rnd = rng_.random(nC).astype(np.float32)
    gf = np.zeros(nC, np.float32)
    if 'greyf' in cv.attributes: cv.attributes['greyf'].data.foreach_get('value', gf)
    tp = np.tile(np.linspace(0, 1, Kp), nC).astype(np.float32)
    cd = np.array(HA.get('col_dark', [0.012, 0.011, 0.010])); cg = np.array(HA.get('col_grey', [0.42, 0.42, 0.42])); gain = float(opt('--hgain', '2.6'))
    g_ = np.repeat(gf, Kp)[:, None]
    pc = (cd[None] * gain * (1 - g_) + cg[None] * float(opt('--greygain', '0.8')) * g_) * ((0.45 + 1.1 * np.repeat(rnd, Kp) ** 1.3) * (0.35 + 0.65 * tp ** 0.6))[:, None]
    ca = cv.attributes.new('pcol', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[pc, np.ones(npt)].astype(np.float32).ravel())
    pr_ = np.repeat(float(opt('--hrough', '0.28')) + 0.2 * rng_.random(nC), Kp) + 0.08 * (1 - tp)
    ra = cv.attributes.new('prough', 'FLOAT_COLOR', 'POINT'); ra.data.foreach_set('color', np.c_[pr_, pr_, pr_, np.ones(npt)].astype(np.float32).ravel())
    ng = bpy.data.node_groups.new('tubes', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = ng.nodes.new('NodeGroupInput'); go = ng.nodes.new('NodeGroupOutput'); c2m = ng.nodes.new('GeometryNodeCurveToMesh'); pr = ng.nodes.new('GeometryNodeCurvePrimitiveCircle')
    pr.inputs['Resolution'].default_value = 3; pr.inputs['Radius'].default_value = 1.0
    oi = ng.nodes.new('GeometryNodeObjectInfo'); oi.transform_space = 'RELATIVE'; oi.inputs['Object'].default_value = hob
    ng.links.new(oi.outputs['Geometry'], c2m.inputs['Curve']); ng.links.new(pr.outputs['Curve'], c2m.inputs['Profile Curve'])
    if 'Scale' in c2m.inputs: ng.links.new(ng.nodes.new('GeometryNodeInputRadius').outputs[0], c2m.inputs['Scale'])
    ng.links.new(c2m.outputs['Mesh'], go.inputs[0])
    carrier = bpy.data.objects.new('tube_carrier', bpy.data.meshes.new('tube_carrier')); scn.collection.objects.link(carrier)
    md = carrier.modifiers.new('tubes', 'NODES'); md.node_group = ng
    dg = bpy.context.evaluated_depsgraph_get(); ev = carrier.evaluated_get(dg)
    tme = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    bpy.data.objects.remove(carrier)
    tubes = bpy.data.objects.new('hair_tubes', tme); scn.collection.objects.link(tubes)
    print('GAME tubes faces', len(tme.polygons))
    tm = bpy.data.materials.new('bake_tubes'); tm.use_nodes = True; nt = tm.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    o_ = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission'); at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'pcol'
    nt.links.new(at.outputs['Color'], em.inputs['Color']); nt.links.new(em.outputs[0], o_.inputs['Surface'])
    tme.materials.clear(); tme.materials.append(tm)
    HR = int(opt('--hres', '1024'))
    lin2s = lambda c: np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)
    b0 = lin2s(cd * gain * 0.35)
    def newimg(name, col, noncolor):
        im = bpy.data.images.new(name, HR, HR, alpha=False)
        if noncolor: im.colorspace_settings.name = 'Non-Color'
        im.generated_color = col; return im
    SENT = (1.0, 0.0, 1.0, 1.0)   # texels no strand ray hit; filled from their neighbours after the bake
    img = newimg('hair_bake', SENT, False); rimg = newimg('hair_rough', SENT, True); nimg = newimg('hair_nrm', (0.5, 0.5, 1, 1), True)
    def box(x, r):
        p = np.pad(x, ((r + 1, r), (r + 1, r)) + ((0, 0),) * (x.ndim - 2), mode='edge').cumsum(0).cumsum(1)
        n = 2 * r + 1; return (p[n:, n:] - p[:-n, n:] - p[n:, :-n] + p[:-n, :-n]) / (n * n)
    def fill_soft(im, soft):
        a = np.empty(HR * HR * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(HR, HR, 4)
        # hair is near-neutral, so any magenta tint means the texel holds (part of) the sentinel: refill it
        miss = (np.minimum(a[..., 0], a[..., 2]) - a[..., 1]) > 0.06; c = a[..., :3].copy(); c[miss] = 0
        w = (~miss).astype(np.float32); out = c.copy(); todo = miss.copy(); r = 1
        while todo.any() and r < HR:
            ws = box(w, r); cs = box(c * w[..., None], r); ok = todo & (ws > 1e-4)
            out[ok] = cs[ok] / ws[ok][:, None]; todo &= ~ok; r *= 2
        for _ in range(soft): out = box(out, 1)
        a[..., :3] = out; im.pixels.foreach_set(a.ravel()); print('GAME hair fill', im.name, 'missed texels', int(miss.sum()))
    hm = bpy.data.materials.new('hair_game'); hm.use_nodes = True; hn = hm.node_tree
    bsdf = next(n for n in hn.nodes if n.type == 'BSDF_PRINCIPLED')
    ti = hn.nodes.new('ShaderNodeTexImage'); ti.image = img; hn.links.new(ti.outputs['Color'], bsdf.inputs['Base Color'])
    tr = hn.nodes.new('ShaderNodeTexImage'); tr.image = rimg; hn.links.new(tr.outputs['Color'], bsdf.inputs['Roughness'])
    tn = hn.nodes.new('ShaderNodeTexImage'); tn.image = nimg; nmp = hn.nodes.new('ShaderNodeNormalMap'); hn.links.new(tn.outputs['Color'], nmp.inputs['Color']); hn.links.new(nmp.outputs[0], bsdf.inputs['Normal'])
    me.materials.append(hm)
    scn.render.engine = 'CYCLES'; scn.cycles.samples = int(opt('--bakesamples', '16')); scn.cycles.use_denoising = False
    if scn.world is None: scn.world = bpy.data.worlds.new('w')
    hob.hide_render = True
    bpy.ops.object.select_all(action='DESELECT'); tubes.select_set(True); shell.select_set(True); bpy.context.view_layer.objects.active = shell
    BK = dict(use_selected_to_active=True, cage_extrusion=float(opt('--cage', '0.006')), max_ray_distance=float(opt('--raydist', '0.014')), margin=8, use_clear=False)
    hn.nodes.active = ti; bpy.ops.object.bake(type='EMIT', **BK); fill_soft(img, int(opt('--hsoft', '1')))
    at.attribute_name = 'prough'; hn.nodes.active = tr; bpy.ops.object.bake(type='EMIT', **BK); fill_soft(rimg, 1)
    if opt('--hnrm', '0') == '1': hn.nodes.active = tn; bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT', **BK)
    else: hn.links.remove(nmp.outputs[0].links[0])   # thin-tube normals are noise at this texel size; keep the shell normals
    if DBG:
        for im_, sfx in ((img, 'hair'), (rimg, 'hair_rough'), (nimg, 'hair_nrm')): im_.filepath_raw = DBG + '_' + sfx + '.png'; im_.file_format = 'PNG'; im_.save()
    for im_ in (img, rimg, nimg): im_.pack()
    bpy.data.objects.remove(tubes); bpy.data.objects.remove(hob)
    hb = ns['hb_']; vg = shell.vertex_groups.new(name=hb.name); vg.add(list(range(len(me.vertices))), 1.0, 'REPLACE')
    shell.parent = arm; shell.matrix_parent_inverse = arm.matrix_world.inverted()
    mo = shell.modifiers.new('Armature', 'ARMATURE'); mo.object = arm
    objs.append(shell)
# 3. atlas
def src_image(m, kind):
    if not (m and m.use_nodes): return None
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if b is None: return None
    sock = {'base': 'Base Color', 'rm': 'Roughness', 'nrm': 'Normal'}[kind]
    if not b.inputs[sock].is_linked: return None
    n = b.inputs[sock].links[0].from_node
    for _ in range(4):
        if n.type == 'TEX_IMAGE': return n.image
        ins = [i for i in n.inputs if i.is_linked]
        if not ins: return None
        n = ins[0].links[0].from_node
    return None
def arr(im, w, h, mode):
    c = im.copy(); c.scale(w, h); a = np.empty(w * h * 4, np.float32); c.pixels.foreach_get(a); bpy.data.images.remove(c)
    return a.reshape(h, w, 4)[::-1]
def bsdf_val(m, k, d):
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if (m and m.use_nodes) else None
    return b.inputs[k].default_value if b is not None else d
H2 = AT // 2; Q = AT // 4; E8 = AT // 8
LAYOUT = {'tripo_mat': (0, 0, H2, H2), 'gnm_skin': (H2, 0, H2, H2), 'tripo_head_hd': (0, H2, H2, H2), 'hair_game': (H2, H2, Q, Q),
          'gnm_eyeL': (H2 + Q, H2, E8, E8), 'gnm_eyeR': (H2 + Q + E8, H2, E8, E8)}
def region(name):
    for k, v in LAYOUT.items():
        if base(name).startswith(k): return v
    return None
BASE = np.zeros((AT, AT, 4), np.float32); BASE[..., 3] = 1
RM = np.zeros((AT, AT, 4), np.float32); RM[..., 1] = 0.5; RM[..., 3] = 1
NRM = np.zeros((AT, AT, 4), np.float32); NRM[...] = (0.5, 0.5, 1.0, 1.0)
lin2s = lambda c: np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)
SW = 64; sw_next = [H2 + Q, H2 + E8 + 16]; done = {}
def place(dst, a, x0, y0, w, h):
    dst[y0:y0 + h, x0:x0 + w] = np.pad(a, ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge')
texd = opt('--texd')
for o in objs:
    for m in o.data.materials:
        if m is None or m.name in done: continue
        r = region(m.name); im = src_image(m, 'base')
        if r is not None and im is not None:
            x0, y0, w, h = r; iw, ih = w - 2 * PAD, h - 2 * PAD
            place(BASE, arr(im, iw, ih, 'base'), x0, y0, w, h)
            rim = src_image(m, 'rm')
            if rim is not None:
                a = arr(rim, iw, ih, 'rm')
                if rim.colorspace_settings.name == 'Non-Color' and base(m.name) == 'hair_game': a[..., 1] = a[..., 0]; a[..., 0] = 0; a[..., 2] = 0
                place(RM, a, x0, y0, w, h)
            else:
                rv = bsdf_val(m, 'Roughness', 0.5); mv = bsdf_val(m, 'Metallic', 0.0)
                if base(m.name) == 'gnm_skin' and texd and os.path.exists(texd + '/skin_rough.png'):
                    sr = bpy.data.images.load(texd + '/skin_rough.png'); a = arr(sr, iw, ih, 'rm'); a[..., 1] = a[..., 0]; a[..., 2] = 0; a[..., 0] = 0; place(RM, a, x0, y0, w, h)
                else: RM[y0:y0 + h, x0:x0 + w, 1] = rv; RM[y0:y0 + h, x0:x0 + w, 2] = mv
            nim = src_image(m, 'nrm')
            if nim is None and base(m.name) == 'gnm_skin' and texd and os.path.exists(texd + '/skin_nrm.png'): nim = bpy.data.images.load(texd + '/skin_nrm.png')
            if nim is not None: place(NRM, arr(nim, iw, ih, 'nrm'), x0, y0, w, h)
            done[m.name] = ('rect', r)
        else:
            c = np.array(bsdf_val(m, 'Base Color', (0.5, 0.5, 0.5, 1)))[:3]
            x0, y0 = sw_next; sw_next[0] += SW
            if sw_next[0] + SW > AT: sw_next = [H2 + Q, y0 + SW]
            BASE[y0:y0 + SW, x0:x0 + SW, :3] = lin2s(c); RM[y0:y0 + SW, x0:x0 + SW, 1] = bsdf_val(m, 'Roughness', 0.5); RM[y0:y0 + SW, x0:x0 + SW, 2] = bsdf_val(m, 'Metallic', 0.0)
            done[m.name] = ('swatch', (x0 + SW / 2, y0 + SW / 2))
print('GAME atlas', {k: v[0] for k, v in done.items()})
def mkimg(name, a, noncolor):
    # colour space first: changing it after writing pixels regenerates a generated image (all black)
    im = bpy.data.images.new(name, AT, AT, alpha=False)
    if noncolor: im.colorspace_settings.name = 'Non-Color'
    im.pixels.foreach_set(np.ascontiguousarray(a[::-1]).ravel()); im.update(); im.pack(); return im
ib, ir, inn = mkimg(opt('--name', 'atlas') + '_basecolor', BASE, False), mkimg(opt('--name', 'atlas') + '_rm', RM, True), mkimg(opt('--name', 'atlas') + '_normal', NRM, True)
if DBG:
    for im, sfx in ((ib, 'base'), (ir, 'rm'), (inn, 'nrm')):
        c = im.copy(); c.filepath_raw = DBG + '_atlas_' + sfx + '.png'; c.file_format = 'PNG'; c.save()
AM = bpy.data.materials.new(opt('--name', 'atlas')); AM.use_nodes = True; an = AM.node_tree
ab = next(n for n in an.nodes if n.type == 'BSDF_PRINCIPLED')
t1 = an.nodes.new('ShaderNodeTexImage'); t1.image = ib; an.links.new(t1.outputs['Color'], ab.inputs['Base Color'])
t2 = an.nodes.new('ShaderNodeTexImage'); t2.image = ir; sp = an.nodes.new('ShaderNodeSeparateColor'); an.links.new(t2.outputs['Color'], sp.inputs[0])
an.links.new(sp.outputs[1], ab.inputs['Roughness']); an.links.new(sp.outputs[2], ab.inputs['Metallic'])
t3 = an.nodes.new('ShaderNodeTexImage'); t3.image = inn; nm = an.nodes.new('ShaderNodeNormalMap'); an.links.new(t3.outputs['Color'], nm.inputs['Color']); an.links.new(nm.outputs[0], ab.inputs['Normal'])
for o in objs:
    me = o.data; uvl = me.uv_layers.active
    for l in [l for l in me.uv_layers if l != uvl]: me.uv_layers.remove(l)
    uvl = me.uv_layers[0]; uvl.name = 'UVMap'
    uv = np.empty(len(me.loops) * 2, np.float32); uvl.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    ls = np.empty(len(me.polygons), int); me.polygons.foreach_get('loop_start', ls); lt = np.empty(len(me.polygons), int); me.polygons.foreach_get('loop_total', lt)
    mi = np.empty(len(me.polygons), int); me.polygons.foreach_get('material_index', mi)
    lp = np.repeat(np.arange(len(me.polygons)), lt); lmi = mi[lp]
    for k, m in enumerate(me.materials):
        sel = lmi == k
        if not sel.any() or m is None: continue
        kind, r = done[m.name]
        if kind == 'swatch': uv[sel] = (r[0] / AT, 1 - r[1] / AT)
        else:
            x0, y0, w, h = r; u = np.clip(uv[sel, 0], 0, 1); v = np.clip(uv[sel, 1], 0, 1)
            uv[sel, 0] = (x0 + PAD + u * (w - 2 * PAD)) / AT; uv[sel, 1] = 1 - (y0 + PAD + (1 - v) * (h - 2 * PAD)) / AT
    uvl.data.foreach_set('uv', uv.ravel())
    me.materials.clear(); me.materials.append(AM); me.polygons.foreach_set('material_index', np.zeros(len(me.polygons), int))
# 4. one mesh (the head keeps its expression shape keys; the other parts get zero deltas)
bpy.ops.object.select_all(action='DESELECT')
for o in objs: o.select_set(True)
bpy.context.view_layer.objects.active = head
bpy.ops.object.join(); head.name = opt('--name', 'actor')
me = head.data; arm.data.pose_position = 'POSE'
print('GAME mesh verts', len(me.vertices), 'faces', len(me.polygons), 'shapekeys', len(me.shape_keys.key_blocks) if me.shape_keys else 0, 'groups', len(head.vertex_groups))
w_ok = np.zeros(len(me.vertices), bool)
for v in me.vertices: w_ok[v.index] = any(g.weight > 0 for g in v.groups)
print('GAME unweighted verts', int((~w_ok).sum()))
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=int(opt('--jpq', '90')), export_animations=True, export_animation_mode='ACTIONS',
                          export_skins=True, export_morph=True, export_morph_normal=False, export_try_sparse_sk=True, export_tangents=False)
print('GAME wrote', OUT, os.path.getsize(OUT))
