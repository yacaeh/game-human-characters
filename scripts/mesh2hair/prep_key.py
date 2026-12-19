
# Make a chroma-keyed bust from a Tripo glb: hair faces keep their texture, everything else is painted pure green.
import sys, json, struct, numpy as np, io
from PIL import Image, ImageDraw
src, out, = sys.argv[1], sys.argv[2]
lum_max = float(sys.argv[3]) if len(sys.argv) > 3 else 80
b = open(src, 'rb').read(); jl = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + jl]); bin0 = b[20 + jl + 8:]
def acc(i):
    a = J['accessors'][i]; bv = J['bufferViews'][a['bufferView']]; off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a['componentType']]
    stride = bv.get('byteStride', 0); cnt = a['count']
    if stride and stride != n * np.dtype(dt).itemsize:
        raw = np.frombuffer(bin0, np.uint8, count=stride * cnt, offset=off).reshape(cnt, stride)[:, :n * np.dtype(dt).itemsize]
        return np.frombuffer(raw.tobytes(), dt).reshape(cnt, n)
    return np.frombuffer(bin0, dt, count=cnt * n, offset=off).reshape(cnt, n) if n > 1 else np.frombuffer(bin0, dt, count=cnt, offset=off)
pr = J['meshes'][0]['primitives'][0]
V = acc(pr['attributes']['POSITION']).astype(np.float64); UV = acc(pr['attributes']['TEXCOORD_0']).astype(np.float64); F = acc(pr['indices']).astype(np.int64).reshape(-1, 3)
# node transform (Tripo exports often put a matrix/scale on the node)
nd = [n for n in J['nodes'] if 'mesh' in n][0]
M = np.eye(4)
if 'matrix' in nd: M = np.array(nd['matrix']).reshape(4, 4).T
else:
    S = np.diag(nd.get('scale', [1, 1, 1]) + [1]); T = np.eye(4); T[:3, 3] = nd.get('translation', [0, 0, 0])
    x, y, z, w = nd.get('rotation', [0, 0, 0, 1]); R = np.eye(4)
    R[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    M = T @ R @ S
V = V @ M[:3, :3].T + M[:3, 3]
img_i = J['textures'][J['materials'][pr.get('material', 0)]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
bv = J['bufferViews'][J['images'][img_i]['bufferView']]; im = Image.open(io.BytesIO(bin0[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']])).convert('RGB')
W, H = im.size; A = np.asarray(im).astype(np.float32)
ymax, ymin = V[:, 1].max(), V[:, 1].min(); h = ymax - ymin; s = h / 1.75
# bust: everything above the shoulders
bust = V[F][:, :, 1].min(1) > ymax - 0.40 * s
Fb = F[bust]
# per-face colour from 4 samples (centroid + 3 shrunk corners)
uvf = UV[Fb]; cen = uvf.mean(1, keepdims=True); pts = np.concatenate([cen, cen + 0.6 * (uvf - cen)], 1)
px = np.clip((pts[..., 0] % 1) * W, 0, W - 1).astype(int); py = np.clip((pts[..., 1] % 1) * H, 0, H - 1).astype(int)
col = A[py, px].mean(1); lum = col @ np.array([0.299, 0.587, 0.114])
fy = V[Fb][:, :, 1].mean(1)
head = fy > ymax - float(sys.argv[4] if len(sys.argv) > 4 else 0.26) * s                     # hair cannot sit below the nape/jaw line for these cuts
hair = head & (lum < lum_max)
# grow/shrink once on face adjacency to drop speckles (eyes, nostrils) and fill pinholes
from collections import defaultdict
e2f = defaultdict(list)
for k, t in enumerate(Fb):
    for a_, b_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): e2f[(min(a_, b_), max(a_, b_))].append(k)
nb = [[] for _ in range(len(Fb))]
for fs in e2f.values():
    for i in fs:
        for j in fs:
            if i != j: nb[i].append(j)
for _ in range(2):
    frac = np.array([np.mean(hair[n]) if n else 0 for n in nb])
    hair = np.where(hair, frac >= 0.34, frac >= 0.67) & head
# paint: start from green, copy hair triangles from the source texture
key = Image.new('RGB', (W, H), (0, 255, 0)); mask = Image.new('L', (W, H), 0); d = ImageDraw.Draw(mask)
for t in np.nonzero(hair)[0]:
    q = UV[Fb[t]] % 1; d.polygon([(float(u * W), float(v * H)) for u, v in q], fill=255)
from PIL import ImageFilter
mask = mask.filter(ImageFilter.MaxFilter(5))
key.paste(im, (0, 0), mask)
# compact bust mesh
used = np.unique(Fb); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
Vb = V[used].astype(np.float32); UVb = UV[used].astype(np.float32); Fb2 = remap[Fb].astype(np.uint32)
key.save(out + '_key.png'); key.resize((W // 4, H // 4)).save(out + '_key_small.jpg')
np.asarray(key, np.uint8).tofile(out + '_tex.rgb')
Vb.tofile(out + '_pos.f32'); UVb.tofile(out + '_uv.f32'); Fb2.tofile(out + '_idx.u32')
json.dump(dict(nv=len(Vb), nf=len(Fb2), tw=W, th=H, hair_faces=int(hair.sum()), bust_faces=int(len(Fb)), node_matrix=M.tolist(), ymax=float(ymax), height=float(h)), open(out + '_meta.json', 'w'))
print('KEY bust faces', len(Fb), 'hair faces', int(hair.sum()), 'tex', W, H)
