
# prep_refs.py hidir refs refs_hi : cut the turnaround sheets (turn.png: side | front | side, turn34.png: 3/4 | 3/4)
# into the five fit views, 1536 tall padded to 1376 wide (refs) and 2x that (refs_hi)
import cv2, sys, os, numpy as np
H, D1, D2 = sys.argv[1:4]
for d in (D1, D2): os.makedirs(d, exist_ok=True)
t = cv2.imread(H + '/turn.png'); q = cv2.imread(H + '/turn34.png')
w3 = t.shape[1] // 3; w2 = q.shape[1] // 2
crops = {'0_front': t[:, w3:2*w3], '1_q34a': q[:, :w2], '2_q34b': q[:, w2:], '3_sidea': t[:, :w3], '4_sideb': t[:, 2*w3:]}
for k, m in crops.items():
    bg = [float(x) for x in np.median(m[:80].reshape(-1, 3), axis=0)]
    for D, HH, WW in ((D1, 1536, 1376), (D2, 3072, 2752)):
        s = HH / m.shape[0]
        r = cv2.resize(m, (int(m.shape[1] * s), HH), interpolation=cv2.INTER_AREA)
        w = r.shape[1]
        w1536 = int(m.shape[1] * 1536 / m.shape[0])
        l = (1376 - w1536) // 2 * (HH // 1536)
        if w < WW: r = cv2.copyMakeBorder(r, 0, 0, l, WW - w - l, cv2.BORDER_CONSTANT, value=bg)
        else: r = r[:, (w - WW) // 2:(w - WW) // 2 + WW]
        cv2.imwrite(f'{D}/{k}.png', r)
    print(k, r.shape)
