
# Tone-matches the Tripo skin to the reference face and blends the GNM seam band into the Tripo colour under it.
import sys, numpy as np, cv2, glob, os
band, skin_in, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
atlases = sys.argv[4:]
b = np.load(band); wb, mask, tcol, tri, tuv, tile = b['wb'], b['mask'], b['tcol'], b['tri'], b['tuv'], b['tile']
skin = cv2.cvtColor(cv2.imread(skin_in), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
S = skin.shape[0]
nv = len(wb)
vuv = np.full((nv, 2), np.nan)
sel = tile == 1001
for k in range(3): vuv[tri[sel, k]] = tuv[sel, k]
def lab(rgb): return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
def unlab(L): return cv2.cvtColor(L.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
ok = np.isfinite(tcol[:, 0]) & np.isfinite(vuv[:, 0]) & (wb > 0.25)
px = np.clip((vuv[ok, 0] * S).astype(int), 0, S - 1); py = np.clip(((1 - vuv[ok, 1]) * S).astype(int), 0, S - 1)
g_lab = lab(skin[py, px]); t_lab = lab(tcol[ok])
skinlike = (g_lab[:, 0] > 45) & (g_lab[:, 1] > 6) & (t_lab[:, 0] > 40) & (t_lab[:, 1] > 6)
shift = np.median(g_lab[skinlike] - t_lab[skinlike], 0) if skinlike.sum() > 30 else np.zeros(3)
ref_t = np.median(t_lab[skinlike], 0)
print('band verts', int(ok.sum()), 'skin pairs', int(skinlike.sum()), 'Tripo->face Lab shift', shift.round(1).tolist(), 'tripo skin', ref_t.round(1).tolist())
def skin_weight(L):
    d = np.sqrt(((L[:, 0] - ref_t[0]) / 2.0) ** 2 + (L[:, 1] - ref_t[1]) ** 2 * 2 + (L[:, 2] - ref_t[2]) ** 2)
    return np.clip((26 - d) / 12, 0, 1)
os.makedirs(outdir, exist_ok=True)
for ap in atlases:
    im = cv2.imread(ap, cv2.IMREAD_UNCHANGED); has_a = im.shape[2] == 4
    rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    L = lab(rgb); w = skin_weight(L)
    w = cv2.GaussianBlur(w.reshape(rgb.shape[:2]), (0, 0), 2).reshape(-1)
    L2 = L + shift[None] * w[:, None]
    o = (np.clip(unlab(L2).reshape(rgb.shape), 0, 1) * 255 + 0.5).astype(np.uint8)
    o = cv2.cvtColor(o, cv2.COLOR_RGB2BGR)
    if has_a: o = np.dstack([o, im[..., 3]])
    cv2.imwrite(outdir + '/' + os.path.basename(ap).replace('.png', '_toned.png'), o)
    print('toned', os.path.basename(ap), 'skin texels', int((w > 0.5).sum()))
# seam band: per-corner Tripo colour (toned) and weight, rasterized in the face UV
tl = lab(np.nan_to_num(tcol)); tw = skin_weight(tl)
ttone = b['tcol_tone'] if 'tcol_tone' in b.files else np.ones(len(tcol), np.float32)
tcol2 = np.where(np.isfinite(tcol[:, :1]), unlab(tl + shift[None] * (tw * ttone)[:, None]), np.nan)
acc = np.zeros((S, S, 3), np.float32); wacc = np.zeros((S, S), np.float32); hit = np.zeros((S, S), np.float32)
def bary_grid(p, w, h):
    x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, w - 1), min(y1, h - 1)
    if x1 < x0 or y1 < y0: return None
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); xs = xs.ravel(); ys = ys.ravel()
    q = np.stack([xs + 0.5, ys + 0.5], 1); a, bb, c = p
    d = (bb[1] - c[1]) * (a[0] - c[0]) + (c[0] - bb[0]) * (a[1] - c[1])
    if abs(d) < 1e-12: return None
    l0 = ((bb[1] - c[1]) * (q[:, 0] - c[0]) + (c[0] - bb[0]) * (q[:, 1] - c[1])) / d
    l1 = ((c[1] - a[1]) * (q[:, 0] - c[0]) + (a[0] - c[0]) * (q[:, 1] - c[1])) / d
    l2 = 1 - l0 - l1; m = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
    return (xs[m], ys[m], np.stack([l0[m], l1[m], l2[m]], 1)) if m.any() else None
cnt = 0
for ti in np.nonzero(sel & (wb[tri] > 0).any(1) & mask[tri].all(1))[0]:
    vs = tri[ti]
    if not np.isfinite(tcol2[vs, 0]).all(): continue
    p = np.stack([tuv[ti, :, 0] * S, (1 - tuv[ti, :, 1]) * S], 1)
    r = bary_grid(p, S, S)
    if r is None: continue
    xs, ys, bc = r
    acc[ys, xs] = bc @ tcol2[vs]; wacc[ys, xs] = bc @ wb[vs]; hit[ys, xs] = 1; cnt += 1
if 'bandcol' in b.files and b['bandcol'].shape[0] > 1:
    bc_ = b['bandcol']; okb = np.isfinite(bc_[..., 0]).astype(np.float32)
    bc_ = cv2.resize(np.nan_to_num(bc_), (S, S), interpolation=cv2.INTER_LINEAR); okb = cv2.resize(okb, (S, S), interpolation=cv2.INTER_LINEAR)
    Lb = lab(bc_.reshape(-1, 3)); wsk = skin_weight(Lb)
    btn = cv2.resize(b['bandtone'], (S, S), interpolation=cv2.INTER_NEAREST).reshape(-1) if 'bandtone' in b.files and b['bandtone'].shape[0] > 1 else 1.0
    bc_t = np.clip(unlab(Lb + shift[None] * (wsk * btn)[:, None]), 0, 1).reshape(S, S, 3)
    # where the per-texel sample exists use it; elsewhere keep the per-vertex interpolation
    acc = np.where(okb[..., None] > 0.5, bc_t, acc)
    print('band per-texel colour texels', int((okb > 0.5).sum()))
out = skin * (1 - wacc[..., None]) + acc * wacc[..., None]
print('band triangles', cnt)
cv2.imwrite(outdir + '/skin_final.png', cv2.cvtColor((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
