
# Projects the reference photos onto the fitted GNM head's UDIM tiles.
import sys, numpy as np, cv2
fit, out = sys.argv[1], sys.argv[2]
SKIN = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
f = np.load(fit)
V = f['verts'].reshape(-1, f['verts'].shape[-2], 3)
P2 = f['v2d'].reshape(-1, f['v2d'].shape[-2], 2)
W2C = f['w2c'].reshape(-1, 4, 4)
imgs = f['images'].reshape(-1, *f['images'].shape[-3:])
HIDIR = sys.argv[6] if len(sys.argv) > 6 else ''
HISC = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
if HIDIR:
    import glob as _g
    imgs = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sorted(_g.glob(HIDIR + '/*.png'))])
    P2 = P2 * HISC
    print('hi refs', imgs.shape, 'scale', HISC)
tri, tuv, tile = f['tri'], f['tri_uv'], f['tri_tile']
nv = V.shape[0]
from gnm.shape import gnm_numpy
from gnm.prediction import gnm_loader
g = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
names = g.vertex_group_names
grp = lambda n: g.vertex_groups[names.index(n)] > 0.5
cornea = grp('eye_exteriors')
occ_tri = ~cornea[tri].all(1)
print('views', nv, 'head bbox (units)', np.ptp(f['neutral'], 0).round(3))
H, W = imgs.shape[1:3]

def vnormals(v):
    n = np.zeros_like(v); a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3): np.add.at(n, tri[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

def raster(pts, tris, w, h, cb):
    # pts: (N,2) pixel coords; calls cb(tri_index, xs, ys, bary(k,3)) per triangle
    for t in tris:
        p = pts[tri_list[t]] if False else None

def bary_grid(p, w, h):
    x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, w - 1), min(y1, h - 1)
    if x1 < x0 or y1 < y0: return None
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    xs = xs.ravel(); ys = ys.ravel(); q = np.stack([xs + 0.5, ys + 0.5], 1)
    a, b, c = p
    d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(d) < 1e-12: return None
    l0 = ((b[1] - c[1]) * (q[:, 0] - c[0]) + (c[0] - b[0]) * (q[:, 1] - c[1])) / d
    l1 = ((c[1] - a[1]) * (q[:, 0] - c[0]) + (a[0] - c[0]) * (q[:, 1] - c[1])) / d
    l2 = 1 - l0 - l1
    m = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
    if not m.any(): return None
    return xs[m], ys[m], np.stack([l0[m], l1[m], l2[m]], 1)

# per-view camera-space depth, cos and z-buffer
views = []
for i in range(nv):
    R, t = W2C[i if W2C.shape[0] == nv else 0][:3, :3], W2C[i if W2C.shape[0] == nv else 0][:3, 3]
    pc = V[i] @ R.T + t
    n = vnormals(V[i]) @ R.T
    cos = np.einsum('ij,ij->i', n, -pc / np.linalg.norm(pc, axis=1, keepdims=True))
    z = np.full((H, W), np.inf, np.float32)
    p2 = P2[i]
    fc = cos[tri].mean(1) > -0.05
    for ti in np.nonzero(occ_tri & fc)[0]:
        r = bary_grid(p2[tri[ti]], W, H)
        if r is None: continue
        xs, ys, bc = r
        d = bc @ pc[tri[ti], 2]
        np.minimum.at(z, (ys, xs), d.astype(np.float32))
    views.append(dict(pc=pc, cos=cos, z=z, p2=p2))
    print('view', i, 'zbuf ok', flush=True)
scale = np.ptp(f['neutral'], 0).max()
# views 0, 3, 4 come from one picture (same light); 1, 2 from another, matched to the front
HARMONIZE = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '1,2').split(',') if x]
MODE = sys.argv[5] if len(sys.argv) > 5 else 'field'
PRI = np.array([1.5, 1.0, 1.0, 1.0, 1.0])[:nv]

def sample(img, x, y):
    n = len(x); k = 4096; pad = (-n) % k
    mx = np.concatenate([x, np.zeros(pad)]).astype(np.float32).reshape(-1, k)
    my = np.concatenate([y, np.zeros(pad)]).astype(np.float32).reshape(-1, k)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n].astype(np.float32)

def bake_tile(tid, size):
    sel = np.nonzero(tile == tid)[0]
    u0 = tid - 1001
    T_idx = np.full((size, size), -1, np.int32); B = np.zeros((size, size, 3), np.float32)
    for ti in sel:
        uv = tuv[ti].copy(); uv[:, 0] -= u0
        p = np.stack([uv[:, 0] * size, (1 - uv[:, 1]) * size], 1)
        r = bary_grid(p, size, size)
        if r is None: continue
        xs, ys, bc = r
        T_idx[ys, xs] = ti; B[ys, xs] = bc
    m = T_idx >= 0
    ti = T_idx[m]; bc = B[m]
    cols, wts = [], []
    for i, vw in enumerate(views):
        vi = tri[ti]
        xy = np.einsum('nk,nkd->nd', bc, vw['p2'][vi])
        d = np.einsum('nk,nk->n', bc, vw['pc'][vi, 2])
        c = np.einsum('nk,nk->n', bc, vw['cos'][vi])
        xi = np.clip(xy[:, 0].astype(int), 0, W - 1); yi = np.clip(xy[:, 1].astype(int), 0, H - 1)
        inb = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
        vis = inb & (d <= vw['z'][yi, xi] + 0.004 * scale)
        w = np.where(vis, np.clip((c - 0.2) / 0.8, 0, 1) ** 3, 0)
        mx = xy[:, 0].astype(np.float32).reshape(-1, 1); my = xy[:, 1].astype(np.float32).reshape(-1, 1)
        col = sample(imgs[i], xy[:, 0] - 0.5, xy[:, 1] - 0.5)
        cols.append(col); wts.append(w)
    cols = np.stack(cols); wts = np.stack(wts)
    return m, cols, wts, ti

def lab(x): return cv2.cvtColor((np.clip(x, 0, 255)).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
def unlab(x): return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3).astype(np.float32)

HM = grp('hockey_mask')
REG = HM | grp('forehead_region') | grp('ears') | grp('left_temple_region') | grp('right_temple_region') | grp('left_parotid_region') | grp('right_parotid_region')
def pullpush(val, wm):
    acc = val * wm[..., None]; lv = [(acc, wm)]
    while lv[-1][0].shape[0] > 4:
        a, w = lv[-1]
        lv.append((cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA), cv2.resize(w, (w.shape[1] // 2, w.shape[0] // 2), interpolation=cv2.INTER_AREA)))
    a, w = lv[-1]; cur = a / np.maximum(w, 1e-6)[..., None]
    for a, w in reversed(lv[:-1]):
        up = cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.minimum(w * 2, 1)[..., None]
        cur = a / np.maximum(w, 1e-6)[..., None] * k + up * (1 - k)
    return cur

def field_match(m, cols, wts, size, ti, ref=0, sigma=None):
    # low-frequency Lab correction field per view, so every view takes the front picture's tone
    sigma = sigma or size / 40
    region = REG[tri[ti]].all(1)
    T = []; Wt = []
    for i in range(len(cols)):
        t = np.zeros((size, size, 3), np.float32); t[m] = lab(cols[i])
        w = np.zeros((size, size), np.float32); w[m] = wts[i]
        T.append(t); Wt.append(w)
    reg = np.zeros((size, size), bool); reg[m] = region
    out_cols = [cols[ref]]
    for i in range(len(cols)):
        if i == ref: continue
        ov = ((Wt[ref] > 0.25) & (Wt[i] > 0.25) & reg).astype(np.float32)
        if ov.sum() < 200: out_cols.append(cols[i]); continue
        d = (T[ref] - T[i])
        bl = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
        num = bl(d * ov[..., None]); den = bl(ov)
        fieldv = pullpush(num / np.maximum(den, 1e-4)[..., None], np.clip(den * 4, 0, 1) * (den > 0.02))
        fieldv = bl(fieldv)
        print('  view', i, 'field mean L/a/b', fieldv[m][wts[i] > 0.2].mean(0).round(1).tolist() if (wts[i] > 0.2).any() else None, flush=True)
        out_cols.append(unlab(T[i][m] + fieldv[m]))
    return np.stack(out_cols)

def finish(m, cols, wts, size, harmonize, ref=0, ti=None):
    if harmonize == 'field':
        cols = field_match(m, cols, wts, size, ti)
    elif harmonize:
        L = [lab(c) for c in cols]
        face = HM[tri[ti]].all(1) if ti is not None else np.ones(len(cols[0]), bool)
        for i in HARMONIZE:
            ov = (wts[ref] > 0.2) & (wts[i] > 0.2) & face & (L[ref][:, 0] > 110)
            if ov.sum() < 500: continue
            a, b = L[i][ov], L[ref][ov]
            ia = np.percentile(a, 75, 0) - np.percentile(a, 25, 0); ib = np.percentile(b, 75, 0) - np.percentile(b, 25, 0)
            g_ = np.clip(ib / (ia + 1e-3), 0.85, 1.15)
            L[i] = (L[i] - np.median(a, 0)) * g_ + np.median(b, 0)
            print('  view', i, 'overlap', int(ov.sum()), 'lab shift', (np.median(b, 0) - np.median(a, 0)).round(1).tolist(), 'gain', g_.round(2).tolist())
        cols = np.stack([unlab(l) for l in L])
    wts = wts * PRI[:, None]
    w2 = wts ** 2
    tot = w2.sum(0)
    col = (cols * w2[..., None]).sum(0) / np.maximum(tot, 1e-8)[:, None]
    img = np.zeros((size, size, 3), np.float32); img[m] = col
    import os as _os
    MB = float(_os.environ.get('BAKE_MB', '0'))
    if MB > 0:
        # multi-band blend: low frequencies = weighted average of all views (tone-matched);
        # fine detail (lip line, lash line, pores) from the single best view per texel, so 1-3 px misregistration
        # between photos no longer blurs or doubles thin features
        sig = size / MB
        def _uv(v, ch=3):
            t = np.zeros((size, size, ch) if ch > 1 else (size, size), np.float32); t[m] = v; return t
        def _nblur(t, w): return cv2.GaussianBlur(t * w[..., None], (0, 0), sig) / np.maximum(cv2.GaussianBlur(w, (0, 0), sig), 1e-6)[..., None]
        low = _nblur(img, _uv((tot > 1e-4).astype(np.float32), 1))
        wp = wts ** 8; wps = wp.sum(0)
        hi = np.zeros((size, size, 3), np.float32)
        ker = np.ones((int(2 * sig) | 1, int(2 * sig) | 1), np.uint8)
        for i in range(len(cols)):
            ti_ = _uv(cols[i]); wi = _uv((wts[i] > 0.02).astype(np.float32), 1)
            # a view's fine detail is used only well inside its coverage: at its silhouette the photo has background in it
            wif = cv2.GaussianBlur(cv2.erode(wi, ker), (0, 0), sig / 2) * wi
            hi += (ti_ - _nblur(ti_, wi)) * (_uv(wp[i] / np.maximum(wps, 1e-20), 1) * wif)[..., None]
            del ti_
        hi = np.clip(hi, -float(_os.environ.get('BAKE_MB_CLAMP', '28')), float(_os.environ.get('BAKE_MB_CLAMP', '28')))
        img = np.where(_uv((tot > 1e-4).astype(np.float32), 1)[..., None] > 0, low + hi, img)
    print('multi-band blend sigma texels', round(sig, 1), flush=True)
    hole = np.zeros((size, size), np.uint8); hole[m] = (tot < 1e-4).astype(np.uint8)
    cov = np.zeros((size, size), np.uint8); cov[m] = 1
    return img, hole, cov, tot

def fill(img, hole, cov, pad=12):
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    known = (cov > 0) & (hole == 0)
    # pull-push fill for holes and outside padding
    acc = np.where(known[..., None], u8.astype(np.float32), 0); wm = known.astype(np.float32)
    lv = [(acc, wm)]
    while lv[-1][0].shape[0] > 8:
        a, w = lv[-1]
        a2 = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
        w2 = cv2.resize(w, (w.shape[1] // 2, w.shape[0] // 2), interpolation=cv2.INTER_AREA)
        lv.append((a2, w2))
    a, w = lv[-1]; cur = a / np.maximum(w, 1e-6)[..., None]
    for a, w in reversed(lv[:-1]):
        up = cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        cur = np.where(w[..., None] > 1e-3, a / np.maximum(w, 1e-6)[..., None] * np.minimum(w * 4, 1)[..., None] + up * (1 - np.minimum(w * 4, 1)[..., None]), up)
    out_ = np.where(known[..., None], u8.astype(np.float32), cur)
    return np.clip(out_, 0, 255).astype(np.uint8)

import os
os.makedirs(out, exist_ok=True)
res = {}
m, cols, wts, ti = bake_tile(1001, SKIN)
img, hole, cov, tot = finish(m, cols, wts, SKIN, MODE, ti=ti)
lipv = grp('upper_lip') | grp('lower_lip') | grp('mouth_sock')
nb = vnormals(f['neutral'] if 'neutral' in f else V[0]); cen_ = f['neutral'][grp('skin')].mean(0)
fwd = f['neutral'][grp('nose_region')].mean(0) - cen_; fwd /= np.linalg.norm(fwd)
facing = nb[tri[ti]].mean(1) @ fwd
mc = f['neutral'][grp('upper_lip') | grp('lower_lip')].mean(0)
dmouth = np.linalg.norm(f['neutral'][tri[ti]].mean(1) - mc, axis=1)
inner = np.zeros((SKIN, SKIN), bool)
import os as _os2
_seen = float(_os2.environ.get('BAKE_INNER_SEEN', '0'))
if _seen > 0:
    # faces the photos see well keep the photo (the lower half of the upper lip faces down but is in plain view);
    # only lip faces the cameras hardly see (rolled-in inner lips, membrane) get the mouth colour
    inner[m] = (lipv[tri[ti]].all(1) & ((tot < 0.08) | ((facing < 0.35) & (tot < _seen)))) | ((tot < 1e-3) & (dmouth < 0.035))
else:
    inner[m] = (lipv[tri[ti]].all(1) & ((tot < 0.08) | (facing < 0.35))) | ((tot < 1e-3) & (dmouth < 0.035))
_lf = float(_os2.environ.get('BAKE_LIPFILL', '-9'))
fillm = np.zeros((SKIN, SKIN), bool)
if _lf > -9:
    # lip faces that face the front at rest but were only seen at grazing angles in the photos: not mouth interior —
    # fill them from the surrounding photo texture (otherwise a flat red sawtooth shows along the lower edge of the upper lip)
    fillm[m] = lipv[tri[ti]].all(1) & ~grp('mouth_sock')[tri[ti]].any(1) & (tot < 0.08) & (facing >= _lf)
    inner &= ~fillm
    print('lip texels filled from photo neighbours', int(fillm.sum()), flush=True)
_dbg = np.zeros((SKIN, SKIN, 3), np.uint8); _dbg[m, 1] = np.clip(np.sqrt(tot) * 255, 0, 255).astype(np.uint8); _dbg[m, 2] = (facing < 0.35) * 160; _dbg[inner, 0] = 255
cv2.imwrite(out + '/lip_inner_dbg.png', _dbg)
print('inner texels', int(inner.sum()), 'seen thr', _seen, flush=True)
if _os2.environ.get('BAKE_LIPDESPEC', '0') == '1':
    # the photos carry wet specular glints on the lips; baked into albedo they show as white streaks (stretched into
    # pale strips when the lips stretch). Pull texels brighter than the local lip median back toward it.
    lipm = np.zeros((SKIN, SKIN), np.float32); lipm[m] = (grp('upper_lip') | grp('lower_lip'))[tri[ti]].any(1)
    lipd = cv2.dilate(lipm, np.ones((9, 9), np.uint8))
    Lab_ = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    wts_ = cv2.GaussianBlur(lipd, (0, 0), 10) + 1e-6
    med = np.stack([cv2.GaussianBlur(Lab_[..., c] * lipd, (0, 0), 10) / wts_ for c in range(3)], -1)
    ex = np.clip((Lab_[..., 0] - med[..., 0] - 4) / 18.0, 0, 1) * cv2.GaussianBlur(lipm, (0, 0), 2)
    Lab2 = Lab_ + (med - Lab_) * ex[..., None] * np.array([0.85, 0.7, 0.7], np.float32)
    img = np.where(lipd[..., None] > 0, cv2.cvtColor(np.clip(Lab2, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32), img)
    print('LIPDESPEC glint texels', int((ex > 0.3).sum()), flush=True)
SMOOTHIN = _os2.environ.get('BAKE_SMOOTHIN', '0') == '1'
SOFT = []                                   # (w, colour) composited after the hole fill
if SMOOTHIN:
    # per-vertex soft regions: faces are still classified, but the paint is driven by each vertex's surface distance
    # (mm) from the nearest outside vertex, interpolated inside each triangle -> no per-triangle sawtooth edges
    import heapq as _hq
    P_ = f['neutral'] if 'neutral' in f else V[0]
    ys_, xs_ = np.nonzero(m); Uu = (xs_ + 0.5) / SKIN; Vv_ = 1 - (ys_ + 0.5) / SKIN
    A_ = tuv[ti]; a_, b_, c_ = A_[:, 0], A_[:, 1], A_[:, 2]
    den = (b_[:, 1] - c_[:, 1]) * (a_[:, 0] - c_[:, 0]) + (c_[:, 0] - b_[:, 0]) * (a_[:, 1] - c_[:, 1]); den = np.where(np.abs(den) < 1e-14, 1e-14, den)
    l0 = ((b_[:, 1] - c_[:, 1]) * (Uu - c_[:, 0]) + (c_[:, 0] - b_[:, 0]) * (Vv_ - c_[:, 1])) / den
    l1 = ((c_[:, 1] - a_[:, 1]) * (Uu - c_[:, 0]) + (a_[:, 0] - c_[:, 0]) * (Vv_ - c_[:, 1])) / den
    BC = np.clip(np.stack([l0, l1, 1 - l0 - l1], 1), 0, 1); BC /= np.maximum(BC.sum(1, keepdims=True), 1e-9)
    nf = len(tri); cntf = np.bincount(ti, minlength=nf); totf = np.bincount(ti, tot, nf) / np.maximum(cntf, 1)
    facf = nb[tri].mean(1) @ fwd; dmf = np.linalg.norm(P_[tri].mean(1) - mc, axis=1)
    hasf = (cntf > 0) & (tile == 1001)
    def vdist(regf):
        outer = np.zeros(len(P_), bool); outer[tri[hasf & ~regf].ravel()] = True
        dv = np.where(outer, 0.0, np.inf); T_ = tri[regf]
        adj_ = {}
        for e0, e1 in np.concatenate([T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [2, 0]]]):
            adj_.setdefault(e0, []).append(e1); adj_.setdefault(e1, []).append(e0)
        hq_ = [(0.0, v) for v in np.unique(T_) if outer[v]]; _hq.heapify(hq_)
        while hq_:
            d0, v = _hq.heappop(hq_)
            if d0 > dv[v]: continue
            for y in adj_.get(v, ()):
                nd = d0 + float(np.linalg.norm(P_[v] - P_[y])) * 1000
                if nd < dv[y]: dv[y] = nd; _hq.heappush(hq_, (nd, y))
        dv = np.where(np.isfinite(dv), dv, 12.0)
        dt = np.zeros((SKIN, SKIN), np.float32); dt[m] = (BC * dv[tri[ti]]).sum(1)
        return dt
    sst = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    innf = hasf & ((lipv[tri].all(1) & ((totf < 0.08) | (facf < 0.35))) | ((totf < 1e-3) & (dmf < 0.035)))
    fillf = np.zeros(nf, bool)
    if _lf > -9:
        fillf = hasf & lipv[tri].all(1) & ~grp('mouth_sock')[tri].any(1) & (totf < 0.08) & (facf >= _lf); innf &= ~fillf
    d_in_ = vdist(innf)
    lipseen = np.zeros((SKIN, SKIN), bool); lipseen[m] = (grp('upper_lip') | grp('lower_lip'))[tri[ti]].all(1) & (tot > 0.3)
    lipmed = np.median(img[lipseen], 0) if lipseen.sum() > 100 else np.array([180, 110, 110], np.float32)
    mouth = np.clip(lipmed * np.array([0.80, 0.58, 0.58]), 0, 255).astype(np.float32); deep = np.array([60, 22, 22], np.float32)
    w_in = sst(d_in_ / 1.6); k_in = np.clip((d_in_ - 1.6) / 5.0, 0, 1)[..., None]
    # lips' inner side and the corner skin: pink mucosa getting a bit darker inward; only the mouth sock goes deep red-black
    muc_deep = np.clip(lipmed * np.array([0.55, 0.33, 0.33]), 0, 255).astype(np.float32)
    sockpx = np.zeros((SKIN, SKIN), np.float32); sockpx[m] = grp('mouth_sock')[tri[ti]].all(1)
    sockpx = cv2.GaussianBlur(sockpx, (0, 0), 3)[..., None]
    SOFT.append((w_in, (mouth * (1 - k_in) + muc_deep * k_in) * (1 - sockpx) + deep * sockpx))
    # nostrils the same way
    nosef = hasf & grp('nose_region')[tri].all(1) & (facf < 0.2) & (totf < 0.05)
    d_no = vdist(nosef); w_no = sst(d_no / 1.2); k_no = np.clip(d_no / 4.0, 0, 1)[..., None]
    SOFT.append((w_no, np.array([70, 36, 32], np.float32) * (1 - k_no) + np.array([40, 18, 16], np.float32) * k_no))
    unk_s = np.zeros((SKIN, SKIN), bool); unk_s[m] = (innf | fillf | nosef)[ti]
    fillm = fillm | unk_s
    inner[:] = False
    print('SMOOTHIN inner faces', int(innf.sum()), 'fill faces', int(fillf.sum()), 'nostril faces', int(nosef.sum()), 'lip median', lipmed.round(0).tolist(), flush=True)

sockt = np.zeros((SKIN, SKIN), bool); sockt[m] = grp('mouth_sock')[tri[ti]].any(1)
d_in = cv2.distanceTransform((~inner).astype(np.uint8), cv2.DIST_L2, 5)
mouth = np.array([150, 70, 70], np.float32); deep = np.array([60, 22, 22], np.float32)
k = np.clip(cv2.distanceTransform(inner.astype(np.uint8), cv2.DIST_L2, 5) / (SKIN * 0.01), 0, 1)[..., None]
img = np.where(inner[..., None], mouth * (1 - k) + deep * k, img) if not SMOOTHIN else img
img = np.where(sockt[..., None], deep, img) if not SMOOTHIN else img
hole = hole * (~inner).astype(np.uint8)
nose_t = np.zeros((SKIN, SKIN), bool); nose_t[m] = grp('nose_region')[tri[ti]].all(1) & (facing < 0.2) & (tot < 0.05)
kn = np.clip(cv2.distanceTransform(nose_t.astype(np.uint8), cv2.DIST_L2, 5) / (SKIN * 0.004), 0, 1)[..., None]
near_skin = cv2.GaussianBlur(img.astype(np.float32), (0, 0), SKIN / 400) * 0.55
img = np.where(nose_t[..., None], near_skin * (1 - kn) + np.array([45, 20, 18], np.float32) * kn, img) if not SMOOTHIN else img
print('nostril texels', int(nose_t.sum()), flush=True)
import os
aop = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), '..', 'ao.npy')
if os.path.exists(aop):
    AO = np.load(aop)
    aot = np.ones((SKIN, SKIN), np.float32)
    for t in np.nonzero(tile == 1001)[0]:
        pp = np.stack([tuv[t, :, 0] * SKIN, (1 - tuv[t, :, 1]) * SKIN], 1).astype(np.int32)
        cv2.fillConvexPoly(aot, pp, float(AO[tri[t]].mean()))
    aot = cv2.GaussianBlur(aot, (0, 0), SKIN / 1500)
    cav = np.clip((0.55 - aot) / 0.35, 0, 1)                      # only real cavities
    nz = np.zeros((SKIN, SKIN), np.float32)
    if _os2.environ.get('BAKE_CAVNOSE', '0') == '1': nz[m] = grp('nose_region')[tri[ti]].any(1) & ~(grp('upper_lip') | grp('lower_lip') | grp('upper_lip_region'))[tri[ti]].any(1)   # rest-pose AO must not stain lip corners that stretch open in expressions
    else: nz[m] = (grp('nose_region') | grp('upper_lip') | grp('lower_lip'))[tri[ti]].any(1)
    nz = cv2.GaussianBlur(nz, (0, 0), SKIN / 800)
    k_ = (cav * nz)[..., None]
    img = img * (1 - 0.85 * k_) + np.array([40, 18, 16], np.float32) * 0.85 * k_
    print('AO cavity texels', int((k_[..., 0] > 0.2).sum()), flush=True)
print('mouth interior texels', int(inner.sum()), flush=True)
print('skin coverage', int(cov.sum()), 'holes', int(hole.sum()), flush=True)
cv2.imwrite(out + '/skin_raw.png', cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
cv2.imwrite(out + '/skin_holes.png', hole * 255)
_unknown = (hole.astype(bool) | fillm | inner).astype(np.uint8)
_filled = fill(img, _unknown, cov)
_filled[inner] = np.clip(img[inner], 0, 255).astype(np.uint8)
for _w, _c in SOFT:
    _filled = np.clip(_filled.astype(np.float32) * (1 - _w[..., None]) + _c * _w[..., None], 0, 255).astype(np.uint8)
cv2.imwrite(out + '/skin.png', cv2.cvtColor(_filled, cv2.COLOR_RGB2BGR))
irv = grp('irises'); puv = grp('pupils')
rng = np.random.default_rng(7)
for tid, nm in [(1002, 'eyeL'), (1004, 'eyeR')]:
    E = 1024; u0 = tid - 1001
    sel = np.nonzero(tile == tid)[0]
    uvs = tuv[sel].reshape(-1, 2).copy(); uvs[:, 0] -= u0; vids = tri[sel].reshape(-1)
    iu = uvs[irv[vids]]; pu = uvs[puv[vids]]
    cen = iu.mean(0); r_i = np.percentile(np.linalg.norm(iu - cen, axis=1), 97); r_p = np.percentile(np.linalg.norm(pu - cen, axis=1), 97) if len(pu) else r_i * 0.4
    yy, xx = np.mgrid[0:E, 0:E]; U = (xx + 0.5) / E; Vv = 1 - (yy + 0.5) / E
    r = np.hypot(U - cen[0], Vv - cen[1]); ang = np.arctan2(Vv - cen[1], U - cen[0])
    sclera = np.array([228, 220, 210], np.float32) - np.clip((r - r_i) / (r_i * 3), 0, 1)[..., None] * np.array([25, 35, 35], np.float32)
    streak = (np.sin(ang * 61) * 0.5 + np.sin(ang * 23 + 1.3) * 0.5) * 0.5 + 0.5
    noise = cv2.GaussianBlur(rng.normal(0, 1, (E, E)).astype(np.float32), (0, 0), 2)
    t_ = np.clip((r - r_p) / max(r_i - r_p, 1e-6), 0, 1)[..., None]
    iris = np.array([92, 62, 40], np.float32) * (1 - t_) + np.array([48, 32, 22], np.float32) * t_
    iris = iris * (0.85 + 0.25 * streak[..., None] + 0.05 * noise[..., None])
    a_i = np.clip((r_i - r) / (r_i * 0.06), 0, 1)[..., None]
    a_p = np.clip((r_p - r) / (r_i * 0.04), 0, 1)[..., None]
    limb = np.exp(-((r - r_i) / (r_i * 0.07)) ** 2)[..., None]
    col = sclera * (1 - a_i) + iris * a_i
    col = col * (1 - 0.55 * limb)
    col = col * (1 - a_p) + np.array([8, 7, 7], np.float32) * a_p
    cv2.imwrite(f'{out}/{nm}.png', cv2.cvtColor(np.clip(col, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(nm, 'iris r', round(float(r_i), 4), 'pupil r', round(float(r_p), 4), 'centre', cen.round(3).tolist(), flush=True)
np.save(out + '/weights_per_view.npy', np.array([0]))
print('done')
