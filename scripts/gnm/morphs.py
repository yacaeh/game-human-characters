
import numpy as np, sys, json
from gnm import gnm_specs
from gnm.shape import gnm_numpy
from gnm.prediction import gnm_loader
from gnm.shape.conversion.openxr import openxr_conversion
f = np.load(sys.argv[1]); out = sys.argv[2]
g = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
ident = f['identity'].reshape(-1, f['identity'].shape[-1])[0]
conv = openxr_conversion.OpenXRConversion.from_remote(gnm_specs.GNMMajorVersion.V4, pca_gnm=g)
ox = conv._openxr_gnm if hasattr(conv, '_openxr_gnm') else None
names = None
try:
    o = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.OPENXR_HEAD)
    names = list(o.expression_names)
except Exception as e: print('names err', e)
print('openxr names', names)
rot_fit = f['rotations'].reshape(-1, f['rotations'].shape[-2], 3)[0]   # front picture
rot = np.zeros_like(rot_fit); jn = list(g.joint_names)
for j in ('left_eye', 'right_eye'): rot[jn.index(j)] = rot_fit[jn.index(j)]
print('eye rotations (deg)', np.degrees(np.linalg.norm(rot, axis=1)).round(1).tolist())
# the person's own lid set and iris from the front picture; mouth and lower face stay neutral
e_fit = f['expression'].reshape(-1, f['expression'].shape[-1])[0]
e_base = np.zeros_like(e_fit); e_base[:200] = e_fit[:200]; e_base[382:] = e_fit[382:]
print('eye expression norm', round(float(np.linalg.norm(e_base)), 3))
import os
for kv in [x for x in os.environ.get('GNM_CLOSE', '').split(',') if ':' in x]:
    kn, kw = kv.split(':'); oh = np.zeros((1, 68), np.float32); oh[0, names.index(kn)] = float(kw)
    e_base = e_base + np.asarray(conv.openxr_to_pca(oh))[0]
    print('base +', kn, kw)
base = g(identity=ident, expression=e_base, rotations=rot)
gn_ = list(g.vertex_group_names); grp_ = lambda n: g.vertex_groups[gn_.index(n)] > 0.5
jawsrc = grp_('chin_region') | grp_('lower_lip')
lowT = grp_('lower_teeth_and_gums'); tng = grp_('tongue')
def rigid(a, b):
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb
    U, s, Vt = np.linalg.svd(B.T @ A); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R_ = U @ D @ Vt
    return R_, mb - R_ @ ma
deltas = {}
for i, n in enumerate(names):
    oh = np.zeros((1, 68), np.float32); oh[0, i] = 1.0
    e = np.asarray(conv.openxr_to_pca(oh))[0]
    v = g(identity=ident, expression=e_base + e, rotations=rot)
    dlt = (v - base)
    # GNM has no jaw joint: carry the lower teeth, gums and tongue with the chin
    R_, t_ = rigid(base[jawsrc], v[jawsrc])
    moved = base @ R_.T + t_ - base
    dlt[lowT] = moved[lowT]
    if not n.startswith('tongue'): dlt[tng] = dlt[tng] + 0.8 * moved[tng]
    deltas[n] = dlt.astype(np.float32)
mx = {n: float(np.linalg.norm(d, axis=1).max()) for n, d in deltas.items()}
print('max delta mm', {k: round(v * 1000, 1) for k, v in mx.items()})
names_g = g.vertex_group_names
np.savez(out, base=base.astype(np.float32), names=np.array(names), deltas=np.stack([deltas[n] for n in names]),
    tri=g.triangles, tri_uv=g.triangle_uvs_udim, tri_tile=g.triangle_udim_tiles,
    groups=g.vertex_groups, group_names=np.array(names_g), skin_w=g.skinning_weights, joint_names=np.array(g.joint_names))
print('saved')
