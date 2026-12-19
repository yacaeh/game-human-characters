
# maps.py gnm_head.npz skin_final.png outdir  -> skin_rough.png, skin_nrm.png (tile 1001)
import numpy as np, cv2, sys
h = np.load(sys.argv[1]); img = cv2.imread(sys.argv[2]); out = sys.argv[3]
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
tri, tuv, tile = h['tri'], h['tri_uv'], h['tri_tile']
S = img.shape[0]
R = {'forehead_region': 0.40, 'middle_brow_region': 0.42, 'nose_region': 0.34, 'chin_region': 0.44,
     'left_cheek_region': 0.56, 'right_cheek_region': 0.56, 'left_zygomatic_region': 0.48, 'right_zygomatic_region': 0.48,
     'upper_lip_region': 0.50, 'lower_lip_region': 0.50, 'upper_lip': 0.30, 'lower_lip': 0.30,
     'left_orbital_region': 0.42, 'right_orbital_region': 0.42, 'left_infraorbital_region': 0.50, 'right_infraorbital_region': 0.50,
     'left_temple_region': 0.50, 'right_temple_region': 0.50, 'ears': 0.55, 'left_parotid_region': 0.56, 'right_parotid_region': 0.56}
vr = np.full(len(h['base']), 0.52, np.float32)
for n, r in R.items(): vr[grp(n)] = r
sel = np.nonzero(tile == 1001)[0]
rough = np.full((S, S), 0.52, np.float32)
for t in sel:
    p = np.stack([tuv[t, :, 0] * S, (1 - tuv[t, :, 1]) * S], 1).astype(np.int32)
    cv2.fillConvexPoly(rough, p, float(vr[tri[t]].mean()))
rough = cv2.GaussianBlur(rough, (0, 0), S / 256)
# micro detail from the photo: high-pass of luminance (pores, creases)
L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) / 255
hp = L - cv2.GaussianBlur(L, (0, 0), S / 700)
hp = np.clip(hp, -0.08, 0.08)
# no detail where the texture was filled (flat) or around eyes / lips where the photo carries lashes and lip lines
fill_mask = np.ones((S, S), np.float32)
for n in ('upper_lip', 'lower_lip', 'mouth_sock', 'eyelid_thickness', 'eye_sockets'):
    for t in sel[grp(n)[tri[sel]].any(1)]:
        p = np.stack([tuv[t, :, 0] * S, (1 - tuv[t, :, 1]) * S], 1).astype(np.int32)
        cv2.fillConvexPoly(fill_mask, p, 0.0)
fill_mask = cv2.GaussianBlur(fill_mask, (0, 0), S / 400)
hp *= fill_mask
rough = np.clip(rough - hp * 0.8, 0.2, 0.8)          # creases slightly rougher, highlights on raised bits
height = -hp                                          # dark pores/creases sink
k = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * k; gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * k
n = np.dstack([-gx, gy, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
nrm = ((n * 0.5 + 0.5) * 255).astype(np.uint8)
cv2.imwrite(out + '/skin_nrm.png', cv2.cvtColor(nrm, cv2.COLOR_RGB2BGR))
cv2.imwrite(out + '/skin_rough.png', (rough * 255).astype(np.uint8))
print('maps done rough mean', round(float(rough.mean()), 3), 'normal tilt deg p99', round(float(np.degrees(np.arccos(np.clip(n[..., 2], -1, 1))).reshape(-1)[::97].__array__().max()), 1))
