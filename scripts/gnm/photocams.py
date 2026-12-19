
# photocams.py fit.npz gnm_head.npz out.json : one rigid transform per reference view (GNM base -> that view's posed fit),
# plus the fitted intrinsics, so Blender can re-shoot each reference photo pixel for pixel
import numpy as np, sys, json
f = np.load(sys.argv[1]); h = np.load(sys.argv[2])
gn = list(h['group_names']); hm = h['groups'][gn.index('hockey_mask')] > 0.5
B0 = h['base'][hm]
out = []
for i in range(f['verts'].shape[1]):
    V = f['verts'][0, i, 0][hm]
    ma, mb = B0.mean(0), V.mean(0); A, B = B0 - ma, V - mb
    U, s, Vt = np.linalg.svd(B.T @ A); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt
    t = mb - R @ ma
    res = np.linalg.norm(B0 @ R.T + t - V, axis=1)
    out.append(dict(R=R.tolist(), t=t.tolist(), fx=float(f['K'][0, i, 0, 0, 0]), fy=float(f['K'][0, i, 0, 1, 1]), cx=float(f['K'][0, i, 0, 0, 2]), cy=float(f['K'][0, i, 0, 1, 2]), name=str(f['names'][i])))
    print(i, 'rigid residual mm median', round(float(np.median(res) * 1000), 2), 'dist m', round(float(np.linalg.norm(t)), 3))
json.dump(out, open(sys.argv[3], 'w'))
