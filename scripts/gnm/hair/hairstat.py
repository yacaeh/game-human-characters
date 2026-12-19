
# hairstat.py refs hairdir : hair colour from the reference photos (median of segmented hair pixels, linear RGB)
import cv2, sys, numpy as np, json
refs, hd = sys.argv[1:3]
px = []
for n in ['0_front', '1_q34a', '2_q34b', '3_sidea', '4_sideb']:
    img = cv2.imread(f'{refs}/{n}.png'); m = cv2.imread(f'{hd}/{n}_hair.png', 0)
    m = cv2.erode((m > 200).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    px.append(img[m][:, ::-1])
px = np.concatenate(px).astype(np.float32) / 255.0
lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
L = lin.mean(1); sat = (lin.max(1) - lin.min(1)) / np.maximum(lin.max(1), 1e-4)
grey = (L > np.percentile(L, 50) * 3.0) & (sat < 0.25) & (L > 0.08)
dark = ~grey
out = dict(col_dark=np.median(lin[dark], 0).round(4).tolist(), col_grey=(np.median(lin[grey], 0).round(4).tolist() if grey.sum() > 50 else [0.4, 0.4, 0.4]),
           grey_frac=round(float(grey.mean()), 3), n=int(len(px)), L_pct=np.percentile(L, [10, 50, 90]).round(4).tolist())
print(json.dumps(out))
