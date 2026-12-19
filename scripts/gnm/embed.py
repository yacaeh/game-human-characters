
# MediaPipe 478 landmarks on (a) the Tripo renders (2D, for raycasting in Blender) and
# (b) the reference photos, lifted onto the fitted GNM mesh as (triangle, barycentric) -> neutral 3D.
import sys, json, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
task, fitp, headp, refdir, tvdir, out = sys.argv[1:7]
lm = FaceLandmarker.create_from_options(FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=task), num_faces=1, running_mode=RunningMode.IMAGE))
def detect(path):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    if not r.face_landmarks: return None
    h, w = im.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]])
cams = json.load(open(tvdir + '/cams.json'))
tv = {}
for c in cams['cams']:
    p = detect(tvdir + '/' + c['file']); tv[str(c['yaw'])] = None if p is None else p.tolist()
    print('tripo view', c['yaw'], 'ok' if p is not None else 'NO FACE')
f = np.load(fitp); h = np.load(headp)
tri = h['tri']; base = h['base']
V = f['verts'].reshape(-1, f['verts'].shape[-2], 3); P2 = f['v2d'].reshape(-1, f['v2d'].shape[-2], 2); W2C = f['w2c'].reshape(-1, 4, 4)
import glob, os
refs = sorted(glob.glob(refdir + '/*.png'))
emb = {}
groups = h['groups']; gn = list(h['group_names'])
cornea = groups[gn.index('eye_exteriors')] > 0.5
occ = ~cornea[tri].all(1)
for i in [0, 1, 2]:
    p = detect(refs[i])
    if p is None: print('ref', i, 'NO FACE'); continue
    R, t = W2C[i][:3, :3], W2C[i][:3, 3]; pc = V[i] @ R.T + t
    a, b, c = P2[i][tri[:, 0]], P2[i][tri[:, 1]], P2[i][tri[:, 2]]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    pts3 = np.full((len(p), 3), np.nan)
    for k, q in enumerate(p):
        l0 = ((b[:, 1] - c[:, 1]) * (q[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (q[1] - c[:, 1])) / d
        l1 = ((c[:, 1] - a[:, 1]) * (q[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (q[1] - c[:, 1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0) & occ & (np.abs(d) > 1e-9)
        if not inside.any(): continue
        ids = np.nonzero(inside)[0]
        bc = np.stack([l0[ids], l1[ids], l2[ids]], 1)
        depth = np.einsum('nk,nk->n', bc, pc[tri[ids], 2])
        j = np.argmin(depth); ti = ids[j]
        pts3[k] = bc[j] @ base[tri[ti]]
    emb[str(i)] = pts3.tolist()
    print('ref', i, 'lifted', int(np.isfinite(pts3[:, 0]).sum()))
json.dump(dict(tripo2d=tv, gnm3d=emb), open(out, 'w'))
