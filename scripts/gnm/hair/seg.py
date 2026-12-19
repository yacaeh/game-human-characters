
import sys, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
model, refdir, out = sys.argv[1:4]
opts = vision.ImageSegmenterOptions(base_options=mpt.BaseOptions(model_asset_path=model), output_category_mask=True, output_confidence_masks=True)
seg = vision.ImageSegmenter.create_from_options(opts)
names = ['0_front', '1_q34a', '2_q34b', '3_sidea', '4_sideb']
for n in names:
    img = cv2.imread(f'{refdir}/{n}.png'); rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    conf = [m.numpy_view().copy() for m in r.confidence_masks]
    hair = conf[1]; fg = 1 - conf[0]
    cv2.imwrite(f'{out}/{n}_hair.png', (np.clip(hair, 0, 1) * 255).astype(np.uint8))
    cv2.imwrite(f'{out}/{n}_fg.png', (np.clip(fg, 0, 1) * 255).astype(np.uint8))
    print(n, 'hair frac', round(float((hair > 0.5).mean()), 3), 'fg frac', round(float((fg > 0.5).mean()), 3))
