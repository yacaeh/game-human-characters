# Push the GNM mouth interior (mouth sock, teeth, gums, tongue) back under the outer skin where a fitted face shape makes it poke through
# (narrow mouths / full cheeks show it as dark patches beside the lip corners). Usage: desock.py head_in.npz head_out.npz [margin_mm]
import numpy as np, sys
src, dst = sys.argv[1], sys.argv[2]; MARG = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.0015
h = dict(np.load(src, allow_pickle=True)); B = h['base'].astype(np.float64); tri = h['tri']
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
ext = grp('skin_exterior') if 'skin_exterior' in gn else grp('skin')
lipv = grp('upper_lip') | grp('lower_lip')
T = tri[ext[tri].all(1)]
fn = np.cross(B[T[:, 1]] - B[T[:, 0]], B[T[:, 2]] - B[T[:, 0]])
vn = np.zeros_like(B)
for k in range(3): np.add.at(vn, T[:, k], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
ev = np.unique(T)
# reference surface: outer skin minus the middle of the red lips (the mouth opening); the lip corners stay in, teeth must not poke through them
_la = np.cross(B[grp('forehead_region')].mean(0) - B[grp('chin_region')].mean(0), B[grp('nose_region')].mean(0) - B[ext].mean(0)); _la /= np.linalg.norm(_la)
_lx = (B[lipv] - B[lipv].mean(0)) @ _la; _hw = np.abs(_lx).max()
_corner = lipv & (np.abs((B - B[lipv].mean(0)) @ _la) > float(sys.argv[5]) * _hw if len(sys.argv) > 5 else lipv & False)
ev = ev[~lipv[ev] | _corner[ev]]
inner = (grp('mouth_sock') | grp('teeth') | grp('gums') | grp('tongue')) & ~ext & ~lipv     # mouth_sock is inside 'skin' but not 'skin_exterior'
iv = np.nonzero(inner)[0]
moved = 0; maxmv = 0.0
for c in np.array_split(iv, max(1, len(iv) // 400)):
    d = np.linalg.norm(B[c][:, None] - B[ev][None], axis=2); j = ev[d.argmin(1)]
    along = ((B[c] - B[j]) * vn[j]).sum(1)
    near = d.min(1) < 0.012
    m = near & (along > -MARG)
    mv = (-MARG - along[m])[:, None] * vn[j[m]]
    B[c[m]] += mv; moved += int(m.sum()); maxmv = max(maxmv, float(np.abs(along[m] + MARG).max()) if m.any() else 0)
h['base'] = B.astype(h['base'].dtype)
# expressions: the same check on every shape key at full weight; the fix goes into that key's delta
if 'deltas' in h and len(sys.argv) > 4 and sys.argv[4] == 'keys':
    D = h['deltas'].astype(np.float64); kmoved = {}
    for k in range(len(D)):
        P = B + D[k]
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); vk = np.zeros_like(P)
        for q in range(3): np.add.at(vk, T[:, q], fn)
        vk /= np.linalg.norm(vk, axis=1, keepdims=True) + 1e-12
        n_ = 0
        for c in np.array_split(iv, max(1, len(iv) // 400)):
            d = np.linalg.norm(P[c][:, None] - P[ev][None], axis=2); j = ev[d.argmin(1)]
            along = ((P[c] - P[j]) * vk[j]).sum(1)
            m = (d.min(1) < 0.012) & (along > -MARG)
            D[k][c[m]] += (-MARG - along[m])[:, None] * vk[j[m]]; n_ += int(m.sum())
        if n_: kmoved[str(h['names'][k])] = n_
    h['deltas'] = D.astype(h['deltas'].dtype)
    print('DESOCK keys fixed', kmoved)
np.savez(dst, **h)
print('DESOCK moved', moved, 'of', len(iv), 'inner verts; max push mm', round(maxmv * 1000, 2))
