
# deglass.py model refs refs_hi outdir_dbg : find eyeglasses (segmenter "others" class near the face) and inpaint them out
# of the reference views, so the frames don't get baked into the skin texture
import sys, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
model, refs, refs_hi, dbg = sys.argv[1:5]
thr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
opts = vision.ImageSegmenterOptions(base_options=mpt.BaseOptions(model_asset_path=model), output_category_mask=True, output_confidence_masks=True)
seg = vision.ImageSegmenter.create_from_options(opts)
import os; os.makedirs(dbg, exist_ok=True)
rows = []
for n in ['0_front', '1_q34a', '2_q34b', '3_sidea', '4_sideb']:
    img = cv2.imread(f'{refs}/{n}.png'); rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    conf = [np.squeeze(m.numpy_view().copy()) for m in r.confidence_masks]
    face = (conf[3] > 0.5).astype(np.uint8)
    near = cv2.dilate(face, np.ones((61, 61), np.uint8)) > 0
    acc = (conf[5] > thr) & near
    # thin dark frame lines the 256 px segmenter misses: dark pixels inside the face-skin hull that touch the accessory blobs
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32)
    dark = ((bg - g) > 35) & near
    accd = cv2.dilate(acc.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    m = (acc | (dark & accd)).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    out = cv2.inpaint(img, m, 9, cv2.INPAINT_TELEA)
    cv2.imwrite(f'{refs}/{n}.png', out)
    hi = cv2.imread(f'{refs_hi}/{n}.png')
    mh = cv2.resize(m, (hi.shape[1], hi.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f'{refs_hi}/{n}.png', cv2.inpaint(hi, mh, 15, cv2.INPAINT_TELEA))
    cv2.imwrite(f'{dbg}/{n}_glasses.png', m)
    ov = img.copy(); ov[m > 0] = (0, 0, 255)
    rows.append(np.hstack([cv2.resize(x[200:1100, 238:1138], (360, 360)) for x in (ov, out)]))
    print(n, 'glasses px', int((m > 0).sum()), 'acc', int(acc.sum()))
cv2.imwrite(f'{dbg}/deglass.jpg', np.vstack([np.hstack(rows[:3]), np.hstack(rows[3:] + [np.zeros_like(rows[0])])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
