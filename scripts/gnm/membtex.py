
# darken the lip-contact membrane in the face texture (thin dark lip line at rest, dark mouth when it folds in)
# default: per-vertex weights interpolated inside triangles (smooth edges); PERFACE=1: old per-triangle fill
import numpy as np, cv2, sys, os
h = np.load(sys.argv[1]); img = cv2.imread(sys.argv[2]); out = sys.argv[3]; thr = float(sys.argv[4]) if len(sys.argv) > 4 else 1.8
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
tri, tuv, tile = h['tri'], h['tri_uv'], h['tri_tile']; B = h['base']; jd = h['deltas'][list(h['names']).index('jaw_drop')]
def ta(P): return np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
P = B[tri]; r = ta(P + jd[tri]) / np.maximum(ta(P), 1e-14)
mc = B[grp('upper_lip') | grp('lower_lip')].mean(0)
near = (tile == 1001) & (np.linalg.norm(P.mean(1) - mc, axis=1) < 0.035)
sel = near & (r > thr)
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
        w = float(np.clip((r[t] - thr) / thr, 0.4, 1))
        p = np.stack([tuv[t, :, 0] * S, (1 - tuv[t, :, 1]) * S], 1).astype(np.int32)
        cv2.fillConvexPoly(m, p, w)
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 2)[..., None]
else:
    wf = np.where(sel, np.clip((r - thr) / thr, 0.4, 1), 0)
    acc = np.zeros(len(B)); cnt = np.zeros(len(B))
    for k in range(3): np.add.at(acc, tri[near, k], wf[near]); np.add.at(cnt, tri[near, k], 1)
    wv = acc / np.maximum(cnt, 1)
    m = vraster(S, tri, tuv, np.nonzero(near & (wv[tri].max(1) > 0))[0], wv)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)[..., None]
res = img.astype(np.float32) * (1 - 0.85 * m) + np.array([30, 22, 70], np.float32) * 0.85 * m
cv2.imwrite(out, np.clip(res, 0, 255).astype(np.uint8)); print('membrane triangles', int(sel.sum()))
