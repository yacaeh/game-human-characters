
# glasses_measure.py gnm_head.npz photocams.json deglass_dir out.json
# Measures the eyeglass rims in the front reference (glasses mask) in millimetres, using the fitted eye positions as the ruler.
import numpy as np, cv2, json, sys
h = np.load(sys.argv[1]); pcs = json.load(open(sys.argv[2])); dgd = sys.argv[3]
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
B = h['base']
eL = B[grp('left_eye')].mean(0); eR = B[grp('right_eye')].mean(0)
def proj(g, i=0):
    pc = pcs[i]; p = g @ np.array(pc['R']).T + np.array(pc['t'])
    return np.stack([pc['fx'] * p[..., 0] / p[..., 2] + pc['cx'], pc['fy'] * p[..., 1] / p[..., 2] + pc['cy']], -1)
pL, pR = proj(eL), proj(eR)
ipd_mm = float(np.linalg.norm(eL - eR) * 1000); ipd_px = float(np.linalg.norm(pL - pR)); mmpp = ipd_mm / ipd_px
m = cv2.imread(f'{dgd}/0_front_glasses.png', 0) > 0
dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
out = {'ipd_mm': round(ipd_mm, 1)}
mid = (pL + pR) / 2
for nm, pe in (('left', pL), ('right', pR)):
    ys, xs = np.nonzero(m)
    side = np.sign(pe[0] - mid[0])
    sel = (np.sign(xs - mid[0]) == side) & (np.abs(ys - pe[1]) < 0.55 * ipd_px) & (np.abs(xs - mid[0]) < 1.15 * ipd_px)
    xs, ys = xs[sel], ys[sel]
    # temple stubs stick out sideways at the hinge: trim by the 2nd/98th percentile of x
    x0, x1 = np.percentile(xs, [1, 99]); y0, y1 = np.percentile(ys, [1, 99])
    out[nm] = dict(w_mm=round(float((x1 - x0) * mmpp), 1), h_mm=round(float((y1 - y0) * mmpp), 1),
                   dx_mm=round(float((((x0 + x1) / 2) - pe[0]) * side * mmpp), 1), dy_mm=round(float(-(((y0 + y1) / 2) - pe[1]) * mmpp), 1))
rim = float(np.percentile(dt[m], 90)) * 2 * mmpp
out['rim_mm'] = round(min(max(rim, 2.5), 7.0), 1)
w = (out['left']['w_mm'] + out['right']['w_mm']) / 2; hh = (out['left']['h_mm'] + out['right']['h_mm']) / 2
out['lens'] = dict(w_mm=round(w, 1), h_mm=round(hh, 1), dx_mm=round((out['left']['dx_mm'] + out['right']['dx_mm']) / 2, 1), dy_mm=round((out['left']['dy_mm'] + out['right']['dy_mm']) / 2, 1))
json.dump(out, open(sys.argv[4], 'w')); print(json.dumps(out))
