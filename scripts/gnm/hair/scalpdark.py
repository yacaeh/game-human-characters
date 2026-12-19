
# darken the GNM scalp texture under the strand hair (roots / scalp show through between strands)
import numpy as np, cv2, sys
h = np.load(sys.argv[1]); hz = np.load(sys.argv[2]); img = cv2.imread(sys.argv[3]); out = sys.argv[4]
k = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
tri, tuv, tile = h['tri'], h['tri_uv'], h['tri_tile']; sc = hz['score']; hv = hz['hair']
S = img.shape[0]; m = np.zeros((S, S), np.float32)
for t in np.nonzero(tile == 1001)[0]:
    w = float(np.clip((sc[tri[t]].mean() - 0.45) / 0.35, 0, 1)) * float(hv[tri[t]].mean() > 0.3)
    if w <= 0: continue
    p = np.stack([tuv[t, :, 0] * S, (1 - tuv[t, :, 1]) * S], 1).astype(np.int32)
    cv2.fillConvexPoly(m, p, w)
m = cv2.GaussianBlur(m, (0, 0), S / 500)[..., None]
dark = np.array([28, 30, 34], np.float32)
res = img.astype(np.float32) * (1 - k * m) + dark * k * m
cv2.imwrite(out, np.clip(res, 0, 255).astype(np.uint8))
print('scalp darkened texels', int((m[..., 0] > 0.2).sum()))
