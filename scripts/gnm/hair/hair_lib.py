
# exec()'d inside a Blender session: builds strand hair on the GNM scalp. Needs: arm, scn, HAIR_ARGS dict
import bpy, numpy as np, math
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
A = HAIR_ARGS
al = np.load(A['align']); sc, R, t = float(al['sc']), np.array(al['R']), np.array(al['t'])
h = np.load(A['head']); hz = np.load(A['scalp'])
B = h['base'].astype(np.float64); tri = h['tri']; tile = h['tri_tile']
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
hairv = hz['hair'].astype(bool); thick = hz['thick'].astype(np.float64); vn = hz['vn'].astype(np.float64); score = hz['score'].astype(np.float64)
rng = np.random.default_rng(int(A.get('seed', 11)))
if float(A.get('face_thick_max', 0)) > 0:
    # over the forehead / brows / temples hair lies on the skin (bangs); the hull cannot carve the gap between bangs and forehead
    _fz = grp('forehead_region') | grp('left_brow_region') | grp('middle_brow_region') | grp('right_brow_region') | grp('left_temple_region') | grp('right_temple_region')
    thick = thick.copy(); _cv0 = thick > float(A.get('cover_thr', 0.002))
    thick[_fz] = np.minimum(thick[_fz], float(A['face_thick_max']))
    thick[_fz & _cv0] = np.maximum(thick[_fz & _cv0], 1.2 * float(A.get('cover_thr', 0.002)))
if A.get('cover_sym'):
    # symmetric haircuts: one view's segmentation can carve one side of the fringe away; take the max with the mirrored side
    _c0 = B[grp('skin')].mean(0); _f = B[grp('nose_region')].mean(0) - _c0; _f /= np.linalg.norm(_f)
    _u = B[grp('forehead_region')].mean(0) - B[grp('chin_region')].mean(0); _u -= _f * _u.dot(_f); _u /= np.linalg.norm(_u)
    _s = np.cross(_u, _f); _M = B - 2 * ((B - _c0) @ _s)[:, None] * _s[None]
    _kd = KDTree(len(B))
    for _i, _p in enumerate(B): _kd.insert(Vector(_p), _i)
    _kd.balance()
    _mi = np.array([_kd.find(Vector(_p))[1] for _p in _M])
    _before = int((thick > float(A.get('cover_thr', 0.002))).sum())
    thick = np.maximum(thick, thick[_mi])
    print('HAIR coverage mirrored', _before, '->', int((thick > float(A.get('cover_thr', 0.002))).sum()), 'verts')
if int(A.get('cover_close', 0)) > 0:
    # close small holes in the photo hair coverage (a centre part in the fringe, a highlight the segmenter missed):
    # dilate then erode over the mesh, and give the filled vertices the mean thickness of their neighbours
    _E = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    def _dil(m):
        o = m.copy(); o[_E[m[_E[:, 0]], 1]] = True; o[_E[m[_E[:, 1]], 0]] = True; return o
    _cv = thick > float(A.get('cover_thr', 0.002)); _c = _cv.copy(); _n = int(A['cover_close'])
    for _ in range(_n): _c = _dil(_c)
    for _ in range(_n): _c = ~_dil(~_c)
    _fill = _c & ~_cv; thick = thick.copy()
    for _ in range(2 * _n + 2):
        _s = np.zeros(len(thick)); _w = np.zeros(len(thick))
        np.add.at(_s, _E[:, 0], thick[_E[:, 1]]); np.add.at(_w, _E[:, 0], 1)
        np.add.at(_s, _E[:, 1], thick[_E[:, 0]]); np.add.at(_w, _E[:, 1], 1)
        thick[_fill] = _s[_fill] / np.maximum(_w[_fill], 1)
    thick[_fill] = np.maximum(thick[_fill], 1.5 * float(A.get('cover_thr', 0.002)))
    print('HAIR coverage holes filled', int(_fill.sum()), 'verts')
cov_ok = thick > float(A.get('cover_thr', 0.002))       # where the photos show hair (decided before any volume scaling)
if float(A.get('edge_taper_mm', 0)) > 0:
    # real hair thins toward where it ends (fringe tips, over the ears, nape): scale the shell thickness by the surface
    # distance to the edge of the covered area, so the hair does not end in a thick mushroom rim
    import heapq as _hq
    _E2 = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _adj = [[] for _ in range(len(B))]
    for _a, _b in _E2: _adj[_a].append(_b); _adj[_b].append(_a)
    _d = np.where(cov_ok, np.inf, 0.0); _h = [(0.0, int(v)) for v in np.nonzero(~cov_ok)[0] if any(cov_ok[w] for w in _adj[v])]
    _hq.heapify(_h)
    while _h:
        _d0, _v = _hq.heappop(_h)
        if _d0 > _d[_v]: continue
        for _w in _adj[_v]:
            if not cov_ok[_w]: continue
            _nd = _d0 + float(np.linalg.norm(B[_v] - B[_w]))
            if _nd < _d[_w]: _d[_w] = _nd; _hq.heappush(_h, (_nd, _w))
    _d = np.where(np.isfinite(_d), _d, 1.0)
    _t = np.clip(_d / (float(A['edge_taper_mm']) / 1000.0), 0, 1); _t = _t * _t * (3 - 2 * _t)
    _tm = float(A.get('edge_taper_min', 0.25))
    thick = np.where(cov_ok, thick * (_tm + (1 - _tm) * _t), thick)
    print('HAIR edge taper mm', A['edge_taper_mm'], 'verts thinned', int((cov_ok & (_t < 0.99)).sum()))
if float(A.get('thick_scale', 1.0)) != 1.0:
    # the visual hull over-estimates hair volume (it is the largest shape consistent with the silhouettes)
    thick = thick * float(A['thick_scale'])
skin = grp('skin')
c0 = B[skin].mean(0)
f = B[grp('nose_region')].mean(0) - c0; f /= np.linalg.norm(f)
u = B[grp('forehead_region')].mean(0) - B[grp('chin_region')].mean(0); u -= f * u.dot(f); u /= np.linalg.norm(u)
s_ = np.cross(u, f)
ht = (tile == 1001) & (hairv[tri].sum(1) >= 2)
if A.get('no_forehead'):
    # bangs cover the forehead in the photos: no roots on the forehead / brows, the fringe grows from the hairline instead
    fz_ = grp('forehead_region') | grp('left_brow_region') | grp('middle_brow_region') | grp('right_brow_region')
    ht &= ~fz_[tri].any(1)
if A.get('face_noroots'):
    # no roots on the face proper (eyes, cheeks, nose, mouth, chin): hair masks bleed there when the fringe covers the brows
    fz2_ = np.zeros(len(B), bool)
    for g_ in ('left_orbital_region', 'right_orbital_region', 'left_infraorbital_region', 'right_infraorbital_region', 'left_zygomatic_region', 'right_zygomatic_region',
               'left_cheek_region', 'right_cheek_region', 'nose_region', 'upper_lip_region', 'lower_lip_region', 'chin_region', 'eyes', 'eye_sockets'):
        fz2_ |= grp(g_)
    ht &= ~fz2_[tri].any(1)
T = tri[ht]; P0 = B[T]
area = np.linalg.norm(np.cross(P0[:, 1] - P0[:, 0], P0[:, 2] - P0[:, 0]), axis=1) / 2
dens = np.clip((score[T].mean(1) - 0.45) / 0.3, 0, 1)
def sample(n):
    p = area * dens; p /= p.sum()
    k = rng.choice(len(T), n, p=p)
    a, b = rng.random(n), rng.random(n); sw = a + b > 1; a[sw], b[sw] = 1 - a[sw], 1 - b[sw]
    w = np.stack([1 - a - b, a, b], 1)
    pos = (B[T[k]] * w[:, :, None]).sum(1); nrm = (vn[T[k]] * w[:, :, None]).sum(1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    th = (thick[T[k]] * w).sum(1)
    return pos, nrm, th
K = int(A.get('points', 10))
_hv = np.nonzero(hairv)[0]
_sc = (B[_hv] - c0) @ u - float(A.get('crown_back', 0.6)) * ((B[_hv] - c0) @ f)
crown_pt = B[_hv[np.argmax(_sc)]]
def strand_shapes(pos, nrm, th, jitter=1.0):
    n = len(pos); r = pos - c0; rl = np.linalg.norm(r, axis=1, keepdims=True); rn = r / rl
    top = np.clip(((rn @ u) - 0.15) / 0.55, 0, 1)
    front = np.clip((rn @ f) / 0.6, 0, 1)
    lat_ = np.cross(u, f)
    comb = -f[None] * (float(A.get('comb_back', 0.75)) - 0.6 * front[:, None] * top[:, None]) + u[None] * (float(A.get('comb_up', 0.55)) * top[:, None] - 0.95 * (1 - top[:, None])) \
        + lat_[None] * (float(A.get('comb_side', 0.0)) * top[:, None])
    if A.get('comb_mode') == 'radial':
        # hair combed straight away from the crown (bowl cut / natural fall)
        r_ = pos - crown_pt[None]; r_ /= np.linalg.norm(r_, axis=1, keepdims=True) + 1e-9
        comb = r_ - u[None] * float(A.get('radial_down', 0.15))
    fr_ = float(A.get('fringe', 0.0))
    ft = np.clip(((rn @ f) + 0.05) / 0.45, 0, 1) * np.clip(((rn @ u) - 0.1) / 0.5, 0, 1) if fr_ > 0 else np.zeros(n)
    if fr_ > 0:
        cf = f[None] * 1.0 - u[None] * 0.35
        comb = comb * (1 - fr_ * ft[:, None]) + cf * (fr_ * ft[:, None])
    comb = comb - nrm * (comb * nrm).sum(1, keepdims=True); comb /= np.linalg.norm(comb, axis=1, keepdims=True) + 1e-9
    th = np.maximum(th, float(A.get('minthick', 0.010)))
    back = np.clip((-(rn @ f) - 0.1) / 0.5, 0, 1) * (1 - top)
    low = np.clip((0.05 - (rn @ u)) / 0.35, 0, 1)
    theta = np.radians(float(A.get('elev_side', 8)) + float(A.get('elev_top', 28)) * top + rng.normal(0, 5, n) * jitter)
    bend_eff = float(A.get('bend', 0.85)) * (1 - top) + float(A.get('bend_top', 0.6)) * top
    fill_ = float(A.get('fill_side', 0.4)) * (1 - top) + float(A.get('fill', 0.7)) * top
    L = np.clip(th * fill_ / (np.sin(np.clip(theta, 0.12, 1.2)) * np.clip(1 - bend_eff, 0.15, 1)), 0.005, float(A.get('maxlen', 0.06)))
    L = L * (1 - float(A.get('low_cut', 0.75)) * low) * (1 - float(A.get('back_cut', 0.6)) * back) * rng.uniform(0.85, 1.1, n)
    L = np.minimum(L, float(A.get('side_max', 0.018)) + top * 0.04)
    if fr_ > 0: L = np.maximum(L, float(A.get('fringe_len', 0.07)) * ft * fr_ * rng.uniform(0.85, 1.05, n))
    d0 = np.cos(theta)[:, None] * comb + np.sin(theta)[:, None] * nrm
    e1 = np.cross(d0, nrm); e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-9; e2 = np.cross(d0, e1)
    S = np.linspace(0, 1, K)[None, :] * L[:, None]
    bend = np.sin(theta)[:, None] * (float(A.get('bend', 0.85)) * (1 - top[:, None]) + float(A.get('bend_top', 0.6)) * top[:, None])
    pts = pos[:, None, :] + d0[:, None, :] * S[..., None] - nrm[:, None, :] * (bend * S ** 2 / L[:, None])[..., None]
    amp = rng.uniform(float(A.get('curl_lo', 0.0012)), float(A.get('curl_hi', 0.0026)), n)[:, None] * np.clip(S / (0.25 * L[:, None]), 0, 1) * (0.4 + 0.6 * top[:, None])
    lam = rng.uniform(float(A.get('lam_lo', 0.010)), float(A.get('lam_hi', 0.016)), n)[:, None]; ph = rng.uniform(0, 2 * np.pi, n)[:, None]
    ell = rng.uniform(0.3, 0.8, n)[:, None]
    pts += amp[..., None] * (np.cos(2 * np.pi * S / lam + ph)[..., None] * e1[:, None, :] + ell[..., None] * np.sin(2 * np.pi * S / lam + ph)[..., None] * e2[:, None, :])
    drift = rng.normal(0, float(A.get('drift', 0.25)), (n, 3)); drift -= nrm * (drift * nrm).sum(1, keepdims=True)
    pts += drift[:, None, :] * (S ** 2 / np.maximum(L[:, None], 1e-6))[..., None]
    h_ = ((pts - pos[:, None, :]) * nrm[:, None, :]).sum(2)
    floor = 0.0006 * np.linspace(0, 1, K)[None, :]
    pts += nrm[:, None, :] * np.maximum(floor - h_, 0)[..., None]
    strand_shapes.top = top
    return pts
NG = int(A.get('guides', 2500)); NC = int(A.get('children', 45000))
gp, gnrm, gth = sample(NG)
G_pts = strand_shapes(gp, gnrm, gth)
cp, cnrm, cth = sample(NC)
kd = KDTree(NG)
for i, p in enumerate(gp): kd.insert(Vector(p), i)
kd.balance()
own = strand_shapes(cp, cnrm, cth, jitter=1.0)
top_c = strand_shapes.top
pgrey = float(A.get('grey_top', 0.22)) * top_c + float(A.get('grey_side', 0.45)) * (1 - top_c)
greyf = (rng.random(NC) < pgrey).astype(np.float32)
gi = np.array([kd.find(Vector(p))[1] for p in cp])
clump = float(A.get('clump', 0.55)) * np.linspace(0, 1, K)[None, :, None] ** 1.3
guided = cp[:, None, :] + (G_pts[gi] - gp[gi][:, None, :])
base_ = guided * float(A.get('follow', 0.8)) + own * (1 - float(A.get('follow', 0.8)))
pts = base_ * (1 - clump) + G_pts[gi] * clump
if int(A.get('piece_n', 0)) > 0:
    # piecey hair: the tips of all strands near one of a few hundred "piece" guides converge on it, so the hair
    # breaks into pointed locks with darker gaps between them (fringe tips, crown), instead of an even pelt
    _pn = min(int(A['piece_n']), NG); _pidx = rng.choice(NG, _pn, replace=False)
    _kp = KDTree(_pn)
    for _i, _p in enumerate(gp[_pidx]): _kp.insert(Vector(_p), _i)
    _kp.balance()
    _pi = _pidx[np.array([_kp.find(Vector(p))[1] for p in cp])]
    _w = float(A.get('piece', 0.7)) * np.linspace(0, 1, K)[None, :, None] ** float(A.get('piece_pow', 1.6))
    pts = pts * (1 - _w) + (G_pts[_pi] + (cp - gp[_pi])[:, None, :] * float(A.get('piece_keep', 0.15))) * _w
    print('HAIR pieces', _pn)
stray = rng.random(NC) < float(A.get('stray', 0.04))
pts[stray] += rng.normal(0, 0.0012, (int(stray.sum()), K, 3)) * np.linspace(0, 1, K)[None, :, None]
pts += rng.normal(0, float(A.get('frizz', 0.00025)), pts.shape) * np.linspace(0, 1, K)[None, :, None]
if A.get('shell'):
    # photo-hull shell: strands are laid inside the hair volume measured from the photos (visual hull thickness per scalp vertex),
    # and cut where the photos show no hair. Silhouette and hairline come from the references, not from hand-tuned lengths.
    sk_ = np.nonzero(skin)[0]; kds = KDTree(len(sk_))
    for j_, vi_ in enumerate(sk_): kds.insert(Vector(B[vi_]), j_)
    kds.balance()
    for it_ in range(int(A.get('shell_iters', 2))):
        flat_ = pts.reshape(-1, 3)
        near_ = np.fromiter((kds.find(Vector(p_))[1] for p_ in flat_), np.int64, len(flat_))
        vi_ = sk_[near_]; nv_ = vn[vi_]; dd_ = ((flat_ - B[vi_]) * nv_).sum(1); thv_ = thick[vi_]
        sk_ramp = np.tile(np.clip(np.linspace(0, 1, K) / float(A.get('shell_ramp', 0.3)), 0, 1), NC)
        layer_ = np.repeat(rng.uniform(float(A.get('shell_lo', 0.35)), 1.0, NC), K)
        lo_ = float(A.get('collide_off', 0.0012)) + layer_ * thv_ * float(A.get('shell_in', 0.85)) * sk_ramp
        fuzz_ = np.repeat(rng.random(NC) ** 2, K) * float(A.get('shell_fuzz', 0.0)) * sk_ramp
        hi_ = np.maximum(lo_, thv_ + float(A.get('shell_gap', 0.0015)) + fuzz_)
        flat_ = flat_ + nv_ * (np.clip(dd_, lo_, hi_) - dd_)[:, None]
        pts = flat_.reshape(pts.shape)
    cov_ = cov_ok[vi_].reshape(NC, K); cov_[:, :2] = True
    if A.get('fringe_stop') is not None:
        # blunt fringe: strands in front of the face end at the brow line (photo coverage alone lets mirrored / closed bangs hang lower)
        _br = B[grp('left_brow_region') | grp('middle_brow_region') | grp('right_brow_region')]
        _hb = float(np.percentile((_br - c0) @ u, float(A.get('fringe_pct', 70)))) + float(A['fringe_stop'])
        _rel = pts - c0
        _fz = ((_rel @ f) > 0.02) & (np.abs(_rel @ s_) < 0.075) & ((_rel @ u) < _hb)
        cov_ &= ~_fz; cov_[:, :2] = True
        print('HAIR fringe stop points', int(_fz.sum()))
    bad_ = ~cov_; first_ = np.where(bad_.any(1), bad_.argmax(1), K)
    idx_ = np.minimum(np.arange(K)[None, :], np.maximum(first_[:, None] - 1, 1))
    pts = np.take_along_axis(pts, idx_[..., None], axis=1)
    print('HAIR shell cut strands', int((first_ < K).sum()), 'of', NC)
if float(A.get('fringe', 0)) > 0 and A.get('fringe_cut', 1):
    # blunt fringe: nothing in front of the face hangs below the brow line (cut, like a bowl cut)
    brow_ = B[grp('left_brow_region') | grp('middle_brow_region') | grp('right_brow_region')]
    hb_ = float(np.percentile((brow_ - c0) @ u, 60)) + float(A.get('fringe_gap', 0.002))
    rel_ = pts - c0; fwd_ = rel_ @ f; hgt_ = rel_ @ u; latv_ = np.abs(rel_ @ s_)
    face_zone = (fwd_ > 0.02) & (latv_ < float(A.get('fringe_halfwidth', 0.065)))
    below = face_zone & (hgt_ < hb_)
    pts = pts + (np.where(below, hb_ - hgt_, 0.0))[..., None] * u[None, None, :]
    print('HAIR fringe cut points', int(below.sum()))
if A.get('collide'):
    # keep strands outside the head: push points that went under the skin back out along the nearest skin normal
    sk_ = np.nonzero(skin)[0]; kdc = KDTree(len(sk_))
    for j_, vi_ in enumerate(sk_): kdc.insert(Vector(B[vi_]), j_)
    kdc.balance()
    flat_ = pts.reshape(-1, 3); off_ = float(A.get('collide_off', 0.0012)); npush_ = 0
    for q_ in range(len(flat_)):
        co_, j_, d_ = kdc.find(Vector(flat_[q_]))
        nv_ = vn[sk_[j_]]; dd_ = (flat_[q_] - B[sk_[j_]]) @ nv_
        if dd_ < off_: flat_[q_] += nv_ * (off_ - dd_); npush_ += 1
    pts = flat_.reshape(pts.shape); print('HAIR collide pushed', npush_)
W = sc * pts.reshape(-1, 3) @ R.T + t
cv = bpy.data.hair_curves.new('gnm_hair')
cv.add_curves([K] * NC)
cv.position_data.foreach_set('vector', W.astype(np.float32).ravel())
rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
r0 = float(A.get('radius_mm', 0.055)) / 1000 * sc
rr = np.tile(np.linspace(r0, r0 * 0.35, K), NC).astype(np.float32)
rad.data.foreach_set('value', rr)
ga = cv.attributes.new('greyf', 'FLOAT', 'CURVE'); ga.data.foreach_set('value', greyf)
ob = bpy.data.objects.new('gnm_hair', cv); bpy.context.scene.collection.objects.link(ob)
m = bpy.data.materials.new('gnm_hair_mat'); m.use_nodes = True; nt = m.node_tree
for nd in list(nt.nodes): nt.nodes.remove(nd)
outn = nt.nodes.new('ShaderNodeOutputMaterial')
ci = nt.nodes.new('ShaderNodeHairInfo')
def hairbsdf(mel, red, rough, col=None):
    hb = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    try: hb.parametrization = 'COLOR' if col is not None else 'MELANIN'
    except Exception: pass
    if A.get('hair_model'):
        try: hb.model = A['hair_model']
        except Exception as e: print('HAIR model', e)
    for k_, v_ in (('Reflection', A.get('refl')), ('Transmission', A.get('trans')), ('Secondary Reflection', A.get('refl2'))):
        if v_ is not None and k_ in hb.inputs: hb.inputs[k_].default_value = float(v_)
    if col is not None: hb.inputs['Color'].default_value = (*col, 1)
    for k_, v_ in (('Melanin', mel), ('Melanin Redness', red), ('Roughness', rough), ('Radial Roughness', float(A.get('rough_radial', 0.35))), ('Coat', float(A.get('coat', 0.0))), ('IOR', float(A.get('ior', 1.55))), ('Random Color', 0.15), ('Random Roughness', 0.2)):
        if k_ in hb.inputs: hb.inputs[k_].default_value = v_
    if 'Random' in hb.inputs: nt.links.new(ci.outputs['Random'], hb.inputs['Random'])
    return hb
dark = hairbsdf(0, 0, float(A.get('rough_dark', 0.30)), tuple(A.get('col_dark', [0.012, 0.011, 0.010])))
grey = hairbsdf(0, 0, float(A.get('rough_grey', 0.34)), tuple(A.get('col_grey', [0.42, 0.42, 0.42])))
mix = nt.nodes.new('ShaderNodeMixShader')
atn = nt.nodes.new('ShaderNodeAttribute'); atn.attribute_name = 'greyf'
nt.links.new(atn.outputs['Fac'], mix.inputs[0])
nt.links.new(dark.outputs[0], mix.inputs[1]); nt.links.new(grey.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], outn.inputs['Surface'])
cv.materials.append(m)
hb_ = next((b for b in arm.data.bones if b.name.lower().endswith('head')), None)
if hb_:
    ob.parent = arm; ob.parent_type = 'BONE'; ob.parent_bone = hb_.name
    ob.matrix_parent_inverse = (arm.matrix_world @ hb_.matrix_local @ Matrix.Translation((0, hb_.length, 0))).inverted()
try: bpy.context.scene.cycles_curves.shape = 'THICK'; bpy.context.scene.cycles_curves.subdivisions = 2
except Exception as e: print('curves settings', e)
print('HAIR strands', NC, 'guides', NG, 'points', NC * K, 'length mm pct', np.percentile(np.linalg.norm(pts[:, -1] - pts[:, 0], axis=1) * 1000, [10, 50, 90]).round(1).tolist())
