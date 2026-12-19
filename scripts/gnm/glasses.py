
# blender -b -P glasses.py -- raw.blend gnm_head.npz raw_align.npz photocams.json deglass_dir out.blend
# Finds the eyeglasses the Tripo body still carries (faces in front of the GNM eyes that project into the photo's
# glasses mask) and gives them real materials: glossy black frame (pixels on the mask) and clear lenses (inside the rims).
import bpy, sys, json, numpy as np
def imread_gray(p):
    im = bpy.data.images.load(p); w, h_ = im.size
    a = np.array(im.pixels[:], np.float32).reshape(h_, w, -1)[::-1, :, 0]
    bpy.data.images.remove(im); return (a * 255).astype(np.uint8)
def dilate(m, k):
    r = k // 2; out = m.copy()
    for dy in range(-r, r + 1, max(1, r // 3)):
        for dx in range(-r, r + 1, max(1, r // 3)):
            out = np.maximum(out, np.roll(np.roll(m, dy, 0), dx, 1))
    return out
argv = sys.argv[sys.argv.index('--') + 1:]
blend, headp, alignp, pcp, dgd, outp = argv[:6]
BUILD = argv[argv.index('--build') + 1] if '--build' in argv else None
bpy.ops.wm.open_mainfile(filepath=blend)
h = np.load(headp); al = np.load(alignp); pcs = json.load(open(pcp))
sc, R, t = float(al['sc']), np.array(al['R']), np.array(al['t'])
gn = list(h['group_names']); G = h['groups']; grp = lambda n: G[gn.index(n)] > 0.5
B = h['base']
eyes = B[grp('left_eye') | grp('right_eye')]; ec = eyes.mean(0)
nose = B[grp('nose_region')]; fwd = nose.mean(0) - B[grp('skin')].mean(0); fwd /= np.linalg.norm(fwd)
up = B[grp('forehead_region')].mean(0) - B[grp('chin_region')].mean(0); up -= fwd * (up @ fwd); up /= np.linalg.norm(up)
lat = np.cross(up, fwd)
ears = B[grp('ears')]
y_lo = (nose - ec) @ up; y_lo = float(np.percentile(y_lo, 5)) - 0.004
y_hi = float((B[grp('middle_brow_region')] - ec) @ up).max() if False else float(np.percentile((B[grp('middle_brow_region')] - ec) @ up, 95)) + 0.012
z_back = float(np.percentile((ears - ec) @ fwd, 50)) - 0.01
x_max = float(np.abs((ears - ec) @ lat).max()) + 0.012
names = ['0_front', '1_q34a', '2_q34b', '3_sidea', '4_sideb']
masks = [imread_gray(f'{dgd}/{n}_glasses.png') for n in names]
mdil = [dilate(m, 15) for m in masks]
def proj(g, i):
    pc = pcs[i]; p = g @ np.array(pc['R']).T + np.array(pc['t'])
    z = p[:, 2]; u = pc['fx'] * p[:, 0] / z + pc['cx']; v = pc['fy'] * p[:, 1] / z + pc['cy']
    return u, v, z
def look(m, u, v, z):
    H, W = m.shape; ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    r = np.zeros(len(u), bool); r[ok] = m[v[ok].astype(int), u[ok].astype(int)] > 0
    return r, ok
fr = bpy.data.materials.new('glasses_frame'); fr.use_nodes = True
b = fr.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (0.006, 0.006, 0.007, 1); b.inputs['Roughness'].default_value = 0.22
if 'Specular IOR Level' in b.inputs: b.inputs['Specular IOR Level'].default_value = 0.22
if 'Coat Weight' in b.inputs: b.inputs['Coat Weight'].default_value = 0.0
ln = bpy.data.materials.new('glasses_lens'); ln.use_nodes = True
b2 = ln.node_tree.nodes['Principled BSDF']; b2.inputs['Base Color'].default_value = (0.95, 0.97, 1.0, 1); b2.inputs['Roughness'].default_value = 0.02
b2.inputs['Transmission Weight'].default_value = 1.0; b2.inputs['IOR'].default_value = 1.05; b2.inputs['Alpha'].default_value = 0.12
try: ln.surface_render_method = 'BLENDED'
except Exception: pass
nf = nl = 0
for ob in [o for o in bpy.context.scene.objects if o.type == 'MESH']:
    me = ob.data
    tmat = [i for i, m in enumerate(me.materials) if m and m.name.startswith('tripo')]
    if not tmat: continue
    n = len(me.polygons)
    cen = np.zeros(n * 3); me.polygons.foreach_get('center', cen); cen = cen.reshape(-1, 3)
    mi = np.zeros(n, np.int32); me.polygons.foreach_get('material_index', mi)
    Mw = np.array(ob.matrix_world)
    w = cen @ Mw[:3, :3].T + Mw[:3, 3]
    g = ((w - t) @ R) / sc
    d = g - ec; x, y, zf = d @ lat, d @ up, d @ fwd
    cand = np.isin(mi, tmat) & (np.abs(x) < x_max) & (y > y_lo) & (y < y_hi) & (zf > z_back)
    votes = np.zeros(n, int); seen = np.zeros(n, int); onframe = np.zeros(n, bool)
    for i in range(5):
        u, v, z = proj(g, i)
        hit, ok = look(mdil[i], u, v, z); votes += hit & ok; seen += ok
        if i == 0:
            hf, okf = look(masks[0], u, v, z); onframe = hf
    front_part = zf > float(np.percentile((eyes - ec) @ fwd, 50))
    gl = cand & (votes >= np.maximum(1, (seen * 0.4).astype(int)))
    frame = gl & (onframe | ~front_part)
    lens = gl & ~frame
    if gl.sum() == 0: continue
    if BUILD:
        import bmesh
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(gl)[0]], context='FACES_ONLY')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        bm.to_mesh(me); bm.free(); me.update()
        print('GLASSES removed Tripo glasses faces', int(gl.sum()), 'from', ob.name); BODY = ob
        continue
    me.materials.append(fr); fi = len(me.materials) - 1
    me.materials.append(ln); li = len(me.materials) - 1
    mi[frame] = fi; mi[lens] = li
    me.polygons.foreach_set('material_index', mi); me.update()
    nf += int(frame.sum()); nl += int(lens.sum())
    print('GLASSES', ob.name, 'candidates', int(cand.sum()), 'frame', int(frame.sum()), 'lens', int(lens.sum()))
print('GLASSES total frame', nf, 'lens', nl)
if BUILD:
    import bmesh
    P = json.load(open(BUILD)); mm = 0.001
    eL = B[grp('left_eye')].mean(0); eR = B[grp('right_eye')].mean(0); O = (eL + eR) / 2
    X = eL - eR; X /= np.linalg.norm(X)
    Z = fwd - X * (fwd @ X); Z /= np.linalg.norm(Z)
    Y = np.cross(Z, X)
    if Y @ up < 0: Y = -Y
    eyev = B[grp('left_eye') | grp('right_eye')]
    zc = float(((eyev - O) @ Z).max())
    bh = float(P.get('bridge_half_mm', 9.0)) * mm
    W = float(P['lens']['w_mm']) * mm - bh; H = float(P['lens']['h_mm']) * mm - 0.001
    rim = min(float(P.get('rim_mm', 5)), 5.5) * mm; dep = float(P.get('depth_mm', 4.5)) * mm
    xc = bh + W / 2; yc = float(P['lens']['dy_mm']) * mm
    z0 = zc + float(P.get('vertex_mm', 13)) * mm
    rad = float(P.get('corner_mm', 6)) * mm
    def rrect(a, b, r, n=14):
        r = max(min(r, a * 0.95, b * 0.95), 0.0015); pts = []
        for (cx, cy, a0) in ((a - r, b - r, 0), (-(a - r), b - r, 90), (-(a - r), -(b - r), 180), (a - r, -(b - r), 270)):
            for k in range(n):
                th = np.radians(a0 + 90 * k / (n - 1)); pts.append((cx + r * np.cos(th), cy + r * np.sin(th)))
        return np.array(pts)
    def place(u, v, s, back=0.0):
        # u: outward from the nose (+ toward the temple), v: up; wrap pulls the temple side back, pantoscopic tilt pulls the bottom in
        uo = u + W / 2
        z = z0 - back - 0.004 * (max(uo, 0) / W) ** 2 + v * np.tan(np.radians(8))
        return O + X * s * (xc + u) + Y * (yc + v) + Z * z
    verts = []; faces = []; mats = []; FLAT = set()
    def addv(p): verts.append(p); return len(verts) - 1
    dtop = float(P.get('top_extra_mm', 2.0)) * mm
    outer = rrect(W / 2, H / 2, rad); inner = rrect(W / 2 - rim, H / 2 - rim - dtop / 2, rad - rim) + np.array([0.0, -dtop / 2])
    n = len(outer)
    for s in (1, -1):
        Fo = [addv(place(u, v, s)) for u, v in outer]; Fi = [addv(place(u, v, s)) for u, v in inner]
        Bo = [addv(place(u, v, s, dep)) for u, v in outer]; Bi = [addv(place(u, v, s, dep)) for u, v in inner]
        for i in range(n):
            j = (i + 1) % n
            for kk, f in enumerate(((Fo[i], Fo[j], Fi[j], Fi[i]), (Bo[i], Bi[i], Bi[j], Bo[j]), (Fo[i], Bo[i], Bo[j], Fo[j]), (Fi[i], Fi[j], Bi[j], Bi[i]))):
                faces.append(f if s > 0 else f[::-1]); mats.append(0); FLAT.add(len(faces) - 1) if kk < 2 else None
        L = [addv(place(u, v, s, dep * 0.5)) for u, v in inner]
        faces.append(tuple(L) if s > 0 else tuple(L[::-1])); mats.append(1)
    def sweep(pts, wdt, hgt):
        pts = np.array(pts); ring = []
        for i in range(len(pts)):
            T = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]; T /= np.linalg.norm(T)
            N = np.cross(T, Y); N /= np.linalg.norm(N); Bv = np.cross(N, T)
            ring.append([addv(pts[i] + N * sx * wdt / 2 + Bv * sy * hgt / 2) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
        for a, b in zip(ring[:-1], ring[1:]):
            for k in range(4): faces.append((a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k])); mats.append(0)
        faces.append(tuple(ring[0][::-1])); mats.append(0); faces.append(tuple(ring[-1])); mats.append(0)
    # bridge (arched over the nose)
    pl = place(-W / 2 + rim * 0.5, H * 0.28, 1, dep * 0.5); pr = place(-W / 2 + rim * 0.5, H * 0.28, -1, dep * 0.5)
    mid = (pl + pr) / 2 + Y * 0.0025 + Z * 0.001
    sweep([pl, (pl + mid) / 2 + Y * 0.0008, mid, (pr + mid) / 2 + Y * 0.0008, pr], 0.004, 0.0045)
    # temples: hinge -> just above the ear root -> down behind the ear
    ears_ = B[grp('ears')]
    for s in (1, -1):
        ev = ears_[np.sign((ears_ - O) @ X) == s]
        topk = ev[np.argsort(-((ev - O) @ Y))[:max(8, len(ev) // 12)]]
        E = topk[np.argmax((topk - O) @ Z)]
        hinge = place(W / 2 - rim * 0.2, H * 0.32, s, dep)
        p1 = hinge - Z * 0.012 + X * s * 0.002
        p2 = E + Y * 0.004 + X * s * 0.003
        p3 = p2 - Z * 0.012 - Y * 0.012 + X * s * (-0.002)
        sweep([hinge, p1, (p1 + p2) / 2 + X * s * 0.002, p2, p3], 0.003, 0.0055)
    Vw = sc * (np.array(verts) @ R.T) + t
    gm = bpy.data.meshes.new('glasses'); gm.from_pydata(Vw.tolist(), [], [list(f) for f in faces]); gm.update()
    gm.materials.append(fr); gm.materials.append(ln)
    gm.polygons.foreach_set('material_index', np.array(mats, np.int32))
    for p in gm.polygons: p.use_smooth = p.index not in FLAT
    go = bpy.data.objects.new('glasses', gm); bpy.context.scene.collection.objects.link(go)
    Mi = BODY.matrix_world.inverted(); go.matrix_world = BODY.matrix_world.copy()
    import mathutils
    for v in gm.vertices: v.co = Mi @ mathutils.Vector(tuple(v.co))
    bmg = bmesh.new(); bmg.from_mesh(gm); bmesh.ops.recalc_face_normals(bmg, faces=bmg.faces); bmg.to_mesh(gm); bmg.free()
    vg = go.vertex_groups.new(name='mixamorig:Head'); vg.add(list(range(len(gm.vertices))), 1.0, 'REPLACE')
    for o in bpy.context.scene.objects: o.select_set(False)
    go.select_set(True); BODY.select_set(True); bpy.context.view_layer.objects.active = BODY
    with bpy.context.temp_override(active_object=BODY, selected_editable_objects=[BODY, go], selected_objects=[BODY, go]):
        bpy.ops.object.join()
    print('GLASSES built', len(verts), 'verts', len(faces), 'faces; lens', round(W * 1000, 1), 'x', round(H * 1000, 1), 'mm rim', round(rim * 1000, 1))
bpy.ops.wm.save_as_mainfile(filepath=outp)
