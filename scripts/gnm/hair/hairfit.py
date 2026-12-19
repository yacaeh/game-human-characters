
# hairfit.py gnm_head.npz photocams.json hairdir out.npz : per-vertex hair coverage and hair thickness (visual hull) on the GNM scalp
import numpy as np, cv2, json, sys
h = np.load(sys.argv[1]); pcs = json.load(open(sys.argv[2])); hd = sys.argv[3]
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
B = h['base'].astype(np.float64); tri = h['tri']
fn = np.cross(B[tri[:, 1]] - B[tri[:, 0]], B[tri[:, 2]] - B[tri[:, 0]])
vn = np.zeros_like(B)
for c in range(3): np.add.at(vn, tri[:, c], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
skin = grp('skin') & ~grp('mouth_sock') & ~grp('ears')
names = ['0_front', '1_q34a', '2_q34b', '3_sidea', '4_sideb']
HM = [cv2.imread(f'{hd}/{n}_hair.png', 0).astype(np.float32) / 255 for n in names]
FG = [cv2.imread(f'{hd}/{n}_fg.png', 0).astype(np.float32) / 255 for n in names]
def proj(i, P):
    pc = pcs[i]; R = np.array(pc['R']); t = np.array(pc['t'])
    c = P @ R.T + t
    u = pc['fx'] * c[:, 0] / c[:, 2] + pc['cx']; v = pc['fy'] * c[:, 1] / c[:, 2] + pc['cy']
    return u, v, c, R
def samp(img, u, v):
    H, W = img.shape
    ok = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    r = cv2.remap(img, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).reshape(-1)
    return np.where(ok, r, np.nan)
idx = np.nonzero(skin)[0]
acc = np.zeros(len(B)); wsum = np.zeros(len(B))
for i in range(5):
    u, v, c, R = proj(i, B[idx])
    nc = vn[idx] @ R.T
    facing = -(nc * c).sum(1) / np.linalg.norm(c, axis=1)
    hv = samp(HM[i], u, v)
    w = np.clip((facing - 0.1) / 0.3, 0, 1) * np.isfinite(hv)
    acc[idx] += w * np.nan_to_num(hv); wsum[idx] += w
score = np.where(wsum > 0.05, acc / np.maximum(wsum, 1e-9), np.nan)
# unseen skin (top / back): hair when above the ears
ears = grp('ears'); fg_ = B[grp('nose_region')].mean(0) - B[skin].mean(0); fg_ /= np.linalg.norm(fg_)
ug = B[grp('forehead_region')].mean(0) - B[grp('chin_region')].mean(0); ug -= fg_ * ug.dot(fg_); ug /= np.linalg.norm(ug)
earh = (B[ears] @ ug).mean()
unseen = skin & ~np.isfinite(score)
score[unseen] = np.where((B[unseen] @ ug) > earh - 0.01, 1.0, 0.0)
score = np.nan_to_num(score)
# smooth score along the mesh
adj = [[] for _ in range(len(B))]
for a, b_, c_ in tri:
    adj[a] += [b_, c_]; adj[b_] += [a, c_]; adj[c_] += [a, b_]
def smooth(x, it, mask):
    x = x.copy()
    for _ in range(it):
        y = x.copy()
        for k in np.nonzero(mask)[0]:
            nb = [j for j in adj[k] if mask[j]]
            if nb: y[k] = 0.5 * x[k] + 0.5 * np.mean(x[nb])
        x = y
    return x
score = smooth(score, 3, skin)
hairv = skin & (score > 0.5) & ~grp('hockey_mask') | (skin & (score > 0.6))
# thickness by visual hull
steps = np.arange(0, 0.050, 0.001)
hi = np.nonzero(hairv)[0]
thick = np.zeros(len(B))
inside_all = np.ones((len(hi), len(steps)), bool)
for i in range(5):
    for k, s in enumerate(steps):
        q = B[hi] + vn[hi] * s
        u, v, c, R = proj(i, q)
        f = samp(FG[i], u, v)
        inside_all[:, k] &= ~(np.isfinite(f) & (f < 0.5))
first_out = np.where(inside_all.all(1), len(steps), np.argmin(inside_all, 1))
thick[hi] = steps[np.clip(first_out - 1, 0, len(steps) - 1)]
thick = smooth(thick, 6, hairv)
np.savez(sys.argv[4], score=score.astype(np.float32), hair=hairv, thick=thick.astype(np.float32), vn=vn.astype(np.float32))
print('HAIRFIT hair verts', int(hairv.sum()), 'thickness mm pct', np.percentile(thick[hairv] * 1000, [5, 25, 50, 75, 95]).round(1).tolist())
# debug: project hair verts coloured by thickness onto the front and side refs
for i in (0, 3):
    img = cv2.imread(f'{sys.argv[5]}/{names[i]}.png')
    u, v, c, R = proj(i, B[hi])
    t = thick[hi] / 0.04
    for uu, vv, tt in zip(u, v, t):
        if 0 <= uu < img.shape[1] and 0 <= vv < img.shape[0]:
            cv2.circle(img, (int(uu), int(vv)), 2, (int(255 * (1 - tt)), int(255 * tt), 255), -1)
    cv2.imwrite(f'{hd}/dbg_{i}.jpg', cv2.resize(img, (688, 768)))
