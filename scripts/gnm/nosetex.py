
# darken the nostril interior (low AO inside the nose region) so it reads as a dark hole, not shards of projected skin
# default: per-vertex AO weights interpolated inside triangles (smooth edges); PERFACE=1: old per-triangle fill
import numpy as np, cv2, sys, os
h = np.load(sys.argv[1]); img = cv2.imread(sys.argv[2]); out = sys.argv[3]; ao = np.load(sys.argv[4])
hi = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6; lo = float(sys.argv[6]) if len(sys.argv) > 6 else 0.35
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
tri, tuv, tile = h['tri'], h['tri_uv'], h['tri_tile']
ao = ao.reshape(-1); print('ao', ao.shape, 'nose ao pct', np.percentile(ao[grp('nose_region')], [1, 5, 10, 25, 50]).round(2).tolist())
nose = grp('nose_region')[tri].all(1) & (tile == 1001)
a = ao[tri].mean(1); w = np.clip((hi - a) / (hi - lo), 0, 1)
sel = nose & (w > 0)
S = img.shape[0]

def vraster(S, tri, tuv, faces, vval):
    """rasterize per-vertex values over the given tile-1001 faces with barycentric interpolation"""
    out = np.zeros((S, S), np.float32)
    for t in faces:
        p = np.stack([tuv[t, :, 0] * S, (1 - tuv[t, :, 1]) * S], 1)
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, S - 1), min(y1, S - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); xs = xs.ravel(); ys = ys.ravel()
        qx, qy = xs + 0.5, ys + 0.5; a, b, c = p
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12: continue
        l0 = ((b[1] - c[1]) * (qx - c[0]) + (c[0] - b[0]) * (qy - c[1])) / d
        l1 = ((c[1] - a[1]) * (qx - c[0]) + (a[0] - c[0]) * (qy - c[1])) / d
        l2 = 1 - l0 - l1; k = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        if not k.any(): continue
        v = np.clip(l0[k], 0, 1) * vval[tri[t, 0]] + np.clip(l1[k], 0, 1) * vval[tri[t, 1]] + np.clip(l2[k], 0, 1) * vval[tri[t, 2]]
        out[ys[k], xs[k]] = np.maximum(out[ys[k], xs[k]], v)
    return out

if os.environ.get('PERFACE', '0') == '1':
    m = np.zeros((S, S), np.float32)
    for t in np.nonzero(sel)[0]:
        p = np.stack([tuv[t, :, 0] * S, (1 - tuv[t, :, 1]) * S], 1).astype(np.int32)
        cv2.fillConvexPoly(m, p, float(w[t]))
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 3)[..., None]
else:
    wv = np.clip((hi - ao) / (hi - lo), 0, 1) * grp('nose_region')
    m = vraster(S, tri, tuv, np.nonzero(nose & (wv[tri].max(1) > 0))[0], wv)
    m = cv2.GaussianBlur(m, (0, 0), 2)[..., None]
res = img.astype(np.float32) * (1 - 0.9 * m) + np.array([22, 22, 38], np.float32) * 0.9 * m
cv2.imwrite(out, np.clip(res, 0, 255).astype(np.uint8)); print('nostril triangles', int(sel.sum()))
