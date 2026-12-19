
# blender -b -P ao.py -- gnm_head.npz out.npy : per-vertex ambient occlusion of the GNM neutral head (skin tile)
import bpy, sys, numpy as np, math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
argv = sys.argv[sys.argv.index('--') + 1:]
h = np.load(argv[0]); B = h['base']; tri = h['tri']
bvh = BVHTree.FromPolygons([Vector(v) for v in B], [tuple(int(a) for a in t) for t in tri])
fn = np.cross(B[tri[:, 1]] - B[tri[:, 0]], B[tri[:, 2]] - B[tri[:, 0]])
vn = np.zeros_like(B)
for c in range(3): np.add.at(vn, tri[:, c], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
gn = list(h['group_names']); skin = h['groups'][gn.index('skin')] > 0.5
rng = np.random.default_rng(3); NS = 40
u1 = rng.random(NS); u2 = rng.random(NS)
loc = np.stack([np.sqrt(u1) * np.cos(2 * np.pi * u2), np.sqrt(u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1)], 1)
ao = np.ones(len(B), np.float32)
for i in np.nonzero(skin)[0]:
    n = vn[i]; t = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0]); t /= np.linalg.norm(t); b = np.cross(n, t)
    o = Vector(B[i] + n * 0.0004); hit = 0
    for d in loc:
        w = d[0] * t + d[1] * b + d[2] * n
        if bvh.ray_cast(o, Vector(w), 0.03)[0] is not None: hit += 1
    ao[i] = 1 - hit / NS
np.save(argv[1], ao)
print('AO done', float(ao[skin].mean()), float(np.percentile(ao[skin], 2)))
