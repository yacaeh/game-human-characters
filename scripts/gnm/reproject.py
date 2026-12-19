
# Projects the reference photos onto the Tripo head/neck/collar (new 4K UV) using the cameras GNM fitted.
import sys, numpy as np, cv2, glob
fitp, headp, alignp, trisp, refdir, out = sys.argv[1:7]
SZ = int(sys.argv[7]) if len(sys.argv) > 7 else 4096
SC = float(sys.argv[8]) if len(sys.argv) > 8 else 2.0          # ref pixel scale vs the fitted images
f = np.load(fitp); h = np.load(headp); al = np.load(alignp); T = np.load(trisp)
sc, R, t = float(al['sc']), al['R'], al['t']
base = h['base']; gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
V = f['verts'].reshape(-1, f['verts'].shape[-2], 3); P2 = f['v2d'].reshape(-1, f['v2d'].shape[-2], 2)
W2C = f['w2c'].reshape(-1, 4, 4); K = f['K'].reshape(-1, 3, 3); nv = V.shape[0]
refs = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sorted(glob.glob(refdir + '/*.png'))]
Hh, Ww = refs[0].shape[:2]
def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, s, Vt = np.linalg.svd(B.T @ A / len(a)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rr = U @ D @ Vt; c = (s * np.diag(D)).sum() / (A ** 2).sum() * len(a); return c, Rr, mb - c * Rr @ ma
head = grp('skin') & ~grp('mouth_sock')
cen = base[head].mean(0); fg_ = base[grp('nose_region')].mean(0) - cen; fg_ /= np.linalg.norm(fg_)
ug = base[grp('forehead_region')].mean(0) - base[grp('chin_region')].mean(0); ug -= fg_ * ug.dot(fg_); ug /= np.linalg.norm(ug)
chin = (base[grp('chin_region')] @ ug).min()
rig = head & (base @ ug > chin)
Pt, Nt, OUV, NUV, MI = T['P'], T['N'], T['OUV'], T['NUV'], T['MI']; zcut = float(T['zcut']); S = float(T['S'])
Pg = ((Pt - t) @ R) / sc; Ng = Nt @ R            # Tripo world -> GNM neutral frame
nt = len(Pt)
from scipy.spatial import cKDTree
skin_idx = np.nonzero(grp('skin'))[0]; tree = cKDTree(base[skin_idx])
dq, iq = tree.query(Pg.reshape(-1, 3), k=8); wq = 1.0 / (dq + 0.003); wq /= wq.sum(1, keepdims=True); iq = skin_idx[iq]
views = []
for i in range(nv):
    ci, Ri, ti = umeyama(base[rig], V[i][rig])
    Rw, tw = W2C[i][:3, :3], W2C[i][:3, 3]
    def proj(X, Ri=Ri, ti=ti, ci=ci, Rw=Rw, tw=tw, Ki=K[i]):
        pc = (ci * X @ Ri.T + ti) @ Rw.T + tw
        uv = pc @ Ki.T; return uv[..., :2] / uv[..., 2:3], pc
    chk, _ = proj(base[rig]); err = np.linalg.norm(chk - P2[i][rig], axis=1)
    Xpos = Pg.reshape(-1, 3) + np.einsum('nk,nkd->nd', wq, V[i][iq] - base[iq])
    pc = Xpos @ Rw.T + tw; uvp = pc @ K[i].T; p2 = (uvp[:, :2] / uvp[:, 2:3]).reshape(nt, 3, 2) * SC; pc = pc.reshape(nt, 3, 3)
    nc = (Ng.reshape(-1, 3) @ Ri.T @ Rw.T).reshape(nt, 3, 3)
    cos = np.einsum('tkd,tkd->tk', nc, -pc / np.linalg.norm(pc, axis=2, keepdims=True))
    views.append(dict(p2=p2, z=pc[..., 2], cos=cos))
    print('view', i, 'reprojection check px (fit scale) median', round(float(np.median(err)), 2), flush=True)
def bary_grid(p, w, h, wrap=False):
    x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
    if not wrap: x0, x1 = max(x0, 0), min(x1, w - 1)
    y0, y1 = max(y0, 0), min(y1, h - 1)
    if x1 < x0 or y1 < y0 or (x1 - x0) * (y1 - y0) > 400000: return None
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); xs = xs.ravel(); ys = ys.ravel()
    q = np.stack([xs + 0.5, ys + 0.5], 1); a, b, c = p
    d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(d) < 1e-12: return None
    l0 = ((b[1] - c[1]) * (q[:, 0] - c[0]) + (c[0] - b[0]) * (q[:, 1] - c[1])) / d
    l1 = ((c[1] - a[1]) * (q[:, 0] - c[0]) + (a[0] - c[0]) * (q[:, 1] - c[1])) / d
    l2 = 1 - l0 - l1; m = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
    return (xs[m], ys[m], np.stack([l0[m], l1[m], l2[m]], 1)) if m.any() else None
# z-buffers
for i, vw in enumerate(views):
    z = np.full((Hh, Ww), np.inf, np.float32)
    front = vw['cos'].mean(1) > -0.1
    for k in np.nonzero(front)[0]:
        r = bary_grid(vw['p2'][k], Ww, Hh)
        if r is None: continue
        xs, ys, bc = r; np.minimum.at(z, (ys, xs), (bc @ vw['z'][k]).astype(np.float32))
    vw['zb'] = z
    img = refs[i]; bg = np.median(np.concatenate([img[:60, :60], img[:60, -60:]]).reshape(-1, 3), 0)
    fgm = (np.abs(img.astype(np.int16) - bg).max(2) > 22).astype(np.uint8)
    vw['fg'] = cv2.erode(fgm, np.ones((9, 9), np.uint8))
    print('view', i, 'zbuf', flush=True)
# texel -> (tri, bary)
TI = np.full((SZ, SZ), -1, np.int32); BC = np.zeros((SZ, SZ, 3), np.float32)
for k in range(nt):
    p = np.stack([NUV[k, :, 0] * SZ, (1 - NUV[k, :, 1]) * SZ], 1)
    r = bary_grid(p, SZ, SZ, wrap=True)
    if r is None: continue
    xs, ys, bc = r; xs = xs % SZ
    TI[ys, xs] = k; BC[ys, xs] = bc
m = TI >= 0; ti = TI[m]; bc = BC[m]; n = len(ti)
print('texels', n, flush=True)
def sample(img, x, y):
    k = 4096; pad = (-len(x)) % k
    mx = np.concatenate([x, np.zeros(pad)]).astype(np.float32).reshape(-1, k); my = np.concatenate([y, np.zeros(pad)]).astype(np.float32).reshape(-1, k)
    o = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return o.reshape(-1, o.shape[-1] if o.ndim == 3 else 1)[:len(x)].astype(np.float32)
Xw = np.einsum('nk,nkd->nd', bc, Pt[ti]); Xg = np.einsum('nk,nkd->nd', bc, Pg[ti])
fade = np.clip((Xw[:, 2] - zcut) / (0.05 * S), 0, 1); fade = fade * fade * (3 - 2 * fade)
headonly = np.clip(((Xg @ ug) - (chin - 0.01)) / 0.02, 0, 1)
# fallback: old Tripo colour, shifted to the projected tone
ouv = np.einsum('nk,nkd->nd', bc, OUV[ti]); mi = MI[ti]; old = np.zeros((n, 3), np.float32)
for j, pth in enumerate(T['imgs']):
    pth = str(pth)
    if not pth: continue
    sel = mi == j
    if not sel.any(): continue
    im = cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB); hh, ww = im.shape[:2]
    old[sel] = sample(im, (ouv[sel, 0] % 1) * ww - 0.5, (1 - ouv[sel, 1] % 1) * hh - 0.5)[:, :3]
GATE = float(sys.argv[9]) if len(sys.argv) > 9 else 28.0
headzone = np.clip(((Xg @ ug) - (chin - 0.03)) / 0.015, 0, 1)
PRI = [1.5, 1, 1, 1, 1]
cols, wts = [], []
for i, vw in enumerate(views):
    xy = np.einsum('nk,nkd->nd', bc, vw['p2'][ti]); d = np.einsum('nk,nk->n', bc, vw['z'][ti]); c = np.einsum('nk,nk->n', bc, vw['cos'][ti])
    xi = np.clip(xy[:, 0].astype(int), 0, Ww - 1); yi = np.clip(xy[:, 1].astype(int), 0, Hh - 1)
    inb = (xy[:, 0] >= 0) & (xy[:, 0] < Ww) & (xy[:, 1] >= 0) & (xy[:, 1] < Hh)
    vis = inb & (d <= vw['zb'][yi, xi] + 0.006 * S / sc * 1.0 + 0.004) & (vw['fg'][yi, xi] > 0)
    w = np.where(vis, np.clip((c - 0.15) / 0.85, 0, 1) ** 3, 0) * PRI[i] * fade
    if i in (1, 2): w = w * headonly
    ci_ = sample(refs[i], xy[:, 0] - 0.5, xy[:, 1] - 0.5)[:, :3]
    w = w * headzone
    cols.append(ci_); wts.append(w)
    print('view', i, 'covers', int((w > 0.05).sum()), flush=True)
cols = np.stack(cols); wts = np.stack(wts)
def lab(x): return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
def unlab(x): return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3).astype(np.float32)
def pullpush(val, wm):
    acc = val * wm[..., None]; lv = [(acc, wm)]
    while lv[-1][0].shape[0] > 4:
        a, w = lv[-1]; lv.append((cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA), cv2.resize(w, (w.shape[1] // 2, w.shape[0] // 2), interpolation=cv2.INTER_AREA)))
    a, w = lv[-1]; cur = a / np.maximum(w, 1e-6)[..., None]
    for a, w in reversed(lv[:-1]):
        up = cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR); k_ = np.minimum(w * 2, 1)[..., None]
        cur = a / np.maximum(w, 1e-6)[..., None] * k_ + up * (1 - k_)
    return cur
# tone field: views 1, 2 (another picture) take the front picture's tone
sig = SZ / 50
for i in (1, 2):
    Ti = np.zeros((SZ, SZ, 3), np.float32); T0 = np.zeros((SZ, SZ, 3), np.float32)
    Ti[m] = lab(cols[i]); T0[m] = lab(cols[0])
    ov = np.zeros((SZ, SZ), np.float32); ov[m] = ((wts[0] > 0.2) & (wts[i] > 0.2)).astype(np.float32)
    if ov.sum() < 200: continue
    bl = lambda x: cv2.GaussianBlur(x, (0, 0), sig)
    num = bl((T0 - Ti) * ov[..., None]); den = bl(ov)
    fld = bl(pullpush(num / np.maximum(den, 1e-4)[..., None], np.clip(den * 4, 0, 1) * (den > 0.02)))
    cols[i] = unlab(Ti[m] + fld[m]); print('view', i, 'tone field mean', fld[m][wts[i] > 0.2].mean(0).round(1).tolist(), flush=True)
lo = lambda c: c
Lold = lab(old)
for i in range(len(cols)):
    dE = np.sqrt(((lab(cols[i]) - Lold) * np.array([0.7, 1.4, 1.4])) ** 2).sum(1)
    g = np.clip((GATE - dE) / (GATE * 0.5), 0, 1)
    print('view', i, 'agree share', round(float((g[wts[i] > 0.05] > 0.5).mean()) if (wts[i] > 0.05).any() else 0, 3), flush=True)
    wts[i] = wts[i] * g
w2 = wts ** 2; tot = w2.sum(0)
proj = (cols * w2[..., None]).sum(0) / np.maximum(tot, 1e-8)[:, None]
both = tot > 0.3
sh = np.median(lab(proj[both]) - lab(old[both]), 0) if both.sum() > 1000 else np.zeros(3)
old2 = unlab(lab(old) + sh * fade[:, None])
print('old->photo Lab shift', sh.round(1).tolist(), 'projected share', round(float((tot > 0.05).mean()), 3), flush=True)
eps = 0.004
fin = (proj * tot[:, None] + old2 * eps) / (tot + eps)[:, None]
fin = np.where(fade[:, None] > 0, fin, old)
img = np.zeros((SZ, SZ, 3), np.float32); img[m] = fin
cov = m.astype(np.float32)
img = np.where(m[..., None], img, pullpush(img, cov))
cv2.imwrite(out, cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
print('saved', out)
