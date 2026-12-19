"""Retarget existing NEGATIVE clips (Tripo / Mixamo-named rigs) onto a Humanoit game GLB.

Blender-5.2 -b --factory-startup -P retarget.py -- --char in.glb --out out.glb \
    --clips name=/abs/src.glb#index,... [--preview dir] [--tex 1024] [--zombie seed]

The Humanoit "Game-ready GLB" keeps its fitted A-pose and names its 52 joints
mixamorigHips, ...; the game rigs use mixamorig:Hips, ... with their own rest
pose. Each clip is copied as world-space rotation deltas after aligning the two
rest poses bone by bone, then baked at 30 fps on the new rig.
"""
import bpy, sys, json, struct, math, os
from mathutils import Quaternion, Vector, Matrix

def args():
    a = sys.argv[sys.argv.index('--') + 1:]
    return {a[i][2:]: a[i + 1] for i in range(0, len(a), 2)}

A = args()
scene = bpy.context.scene
scene.render.fps = 30

def glb_json(path):
    with open(path, 'rb') as f:
        f.seek(12); n = struct.unpack('<I', f.read(4))[0]; f.read(4)
        return json.loads(f.read(n))

def import_glb(path):
    before_o, before_a = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before_o], [x for x in bpy.data.actions if x not in before_a]

def clean(name):
    return name.replace('mixamorig:', '').replace('mixamorig', '')

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

objs, _ = import_glb(A['char'])
arms = [o for o in objs if o.type == 'ARMATURE']
assert len(arms) == 1, 'expected one armature, got %d' % len(arms)
T = arms[0]
meshes = [o for o in objs if o.type == 'MESH']
tb = {clean(b.name): b.name for b in T.data.bones}
print('TARGET bones', len(tb), 'meshes', len(meshes), 'verts', sum(len(m.data.vertices) for m in meshes),
      'tris', sum(len(p.vertices) - 2 for m in meshes for p in m.data.polygons))
for m in meshes:
    print('  MESH', m.name, len(m.data.vertices), [s.material.name if s.material else None for s in m.material_slots])

CHILD = {'Hips': 'Spine', 'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Neck', 'Neck': 'Head'}
for s in ('Left', 'Right'):
    CHILD.update({s + 'Shoulder': s + 'Arm', s + 'Arm': s + 'ForeArm', s + 'ForeArm': s + 'Hand', s + 'Hand': s + 'HandMiddle1',
                  s + 'UpLeg': s + 'Leg', s + 'Leg': s + 'Foot', s + 'Foot': s + 'ToeBase'})
    for d in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        CHILD[s + 'Hand' + d + '1'] = s + 'Hand' + d + '2'
        CHILD[s + 'Hand' + d + '2'] = s + 'Hand' + d + '3'

def order(arm):
    out = []
    def walk(b):
        out.append(b)
        for c in b.children: walk(c)
    for b in arm.data.bones:
        if b.parent is None: walk(b)
    return out

def rest_world(arm, bone):
    return arm.matrix_world @ bone.matrix_local

def retarget(S, action, name):
    sb = {clean(b.name): b.name for b in S.data.bones}
    common = [clean(b.name) for b in order(T) if clean(b.name) in sb]
    S.animation_data_create()
    S.animation_data.action = action
    if getattr(action, 'slots', None) and len(action.slots):
        try: S.animation_data.action_slot = action.slots[0]
        except Exception as e: print('slot', e)
    f0, f1 = (int(round(v)) for v in action.frame_range)
    Tq = T.matrix_world.to_quaternion()
    Tqi = Tq.inverted()
    tscale = T.matrix_world.to_scale().x
    # rest alignment: rotate the target rest so each limb points along the source limb
    corr, srest, trest = {}, {}, {}
    for n in common:
        srest[n] = rest_world(S, S.data.bones[sb[n]]).to_quaternion()
        trest[n] = rest_world(T, T.data.bones[tb[n]]).to_quaternion()
    def direction(arm, names, n):
        c = CHILD.get(n)
        if not c or c not in names or n not in names: return None
        a = rest_world(arm, arm.data.bones[names[n]]).translation
        b = rest_world(arm, arm.data.bones[names[c]]).translation
        d = b - a
        return d.normalized() if d.length > 1e-6 else None
    for n in common:
        ds, dt = direction(S, sb, n), direction(T, tb, n)
        if ds is not None and dt is not None:
            corr[n] = dt.rotation_difference(ds)
        else:
            p = T.data.bones[tb[n]].parent
            corr[n] = corr.get(clean(p.name), Quaternion()) if p else Quaternion()
    s_hips_rest = rest_world(S, S.data.bones[sb['Hips']]).translation.copy()
    t_hips_rest = rest_world(T, T.data.bones[tb['Hips']]).translation.copy()
    ratio = t_hips_rest.z / max(s_hips_rest.z, 1e-6)
    # sample the source
    frames = []
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        row = {n: (S.matrix_world @ S.pose.bones[sb[n]].matrix).to_quaternion() for n in common}
        frames.append((row, (S.matrix_world @ S.pose.bones[sb['Hips']].matrix).translation.copy()))
    act = bpy.data.actions.new(name)
    act['clip'] = name
    T.animation_data_create()
    T.animation_data.action = act
    for pb in T.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = Quaternion(); pb.location = Vector(); pb.scale = Vector((1, 1, 1))
    rest_arm = {n: T.data.bones[tb[n]].matrix_local.to_quaternion() for n in common}
    last = {}
    hips_rest_arm = T.data.bones[tb['Hips']].matrix_local.to_quaternion()
    for i, (row, hpos) in enumerate(frames):
        posed = {}
        for n in common:
            delta = row[n] @ srest[n].inverted()
            tw = Tqi @ (delta @ corr[n] @ trest[n])            # armature space
            posed[n] = tw
            bone = T.data.bones[tb[n]]
            p = bone.parent
            if p and clean(p.name) in posed:
                pn = clean(p.name)
                basis = rest_arm[n].inverted() @ rest_arm[pn] @ posed[pn].inverted() @ tw
            else:
                basis = rest_arm[n].inverted() @ tw
            basis.normalize()
            if n in last and last[n].dot(basis) < 0: basis.negate()
            last[n] = basis.copy()
            pb = T.pose.bones[tb[n]]
            pb.rotation_quaternion = basis
            pb.keyframe_insert('rotation_quaternion', frame=i)
        d = (hpos - s_hips_rest) * ratio
        loc = hips_rest_arm.inverted() @ (Tqi @ d) / tscale
        hp = T.pose.bones[tb['Hips']]
        hp.location = loc
        hp.keyframe_insert('location', frame=i)
    act.use_fake_user = True
    print('CLIP', name, 'frames', len(frames), 'bones', len(common), 'hips ratio %.3f' % ratio)
    return act

def side_vector(arm):
    names = {clean(b.name): b for b in arm.data.bones}
    v = rest_world(arm, names['LeftUpLeg']).translation - rest_world(arm, names['RightUpLeg']).translation
    v.z = 0
    return v.normalized()

def face_same_way(S):
    """The Tripo rigs face +X, the Humanoit rig faces -Y. Yaw the source to match."""
    a, b = side_vector(S), side_vector(T)
    yaw = math.atan2(b.y, b.x) - math.atan2(a.y, a.x)
    S.rotation_mode = 'XYZ'
    S.rotation_euler.z += yaw
    bpy.context.view_layer.update()
    print('YAW', round(math.degrees(yaw), 1))

# group requested clips by source file
want = {}
for item in A['clips'].split(','):
    name, ref = item.split('=')
    path, idx = ref.rsplit('#', 1)
    want.setdefault(path, []).append((name, int(idx)))
made = []
for path, clips in want.items():
    names = [a.get('name', '') for a in glb_json(path).get('animations', [])]
    sobjs, sacts = import_glb(path)
    S = [o for o in sobjs if o.type == 'ARMATURE'][0]
    face_same_way(S)
    for name, idx in clips:
        key = names[idx]
        cand = [a for a in sacts if a.name == key] or [a for a in sacts if a.name.startswith(key[:40])]
        if not cand:
            print('MISSING', name, key, [a.name for a in sacts]); continue
        made.append(retarget(S, cand[0], name))
    T.animation_data.action = None
    for o in sobjs: bpy.data.objects.remove(o, do_unlink=True)
    for a in sacts: bpy.data.actions.remove(a)
keep = set(made)
for a in list(bpy.data.actions):
    if a not in keep: bpy.data.actions.remove(a)
for a in made:
    a.name = a.name.split('.')[0]

def weights_on(m, bones):
    """Per vertex: summed skin weight on the named bones."""
    ids = {g.index for g in m.vertex_groups if clean(g.name) in bones}
    return [sum(g.weight for g in v.groups if g.group in ids) for v in m.data.vertices]

def tidy_body():
    """The wardrobe is cut for a slim body, so a heavy belly can push through a hoodie and short tops leave the midriff bare.
    Skin that lies under (or pokes through) opaque clothing is removed, and the torso skin that is still showing is darkened
    into a plain undershirt (vertex colour)."""
    import bmesh
    from mathutils.bvhtree import BVHTree
    body = next((m for m in meshes if 'body' in m.name.lower()), None)
    if not body: return
    skip = ('body', 'eye', 'teeth', 'lash', 'brow', 'hair', 'icosphere', 'frames', 'tights', 'stocking', 'mesh', 'lace', 'choker', 'chain', 'pendant', 'necklace', 'belt', 'garter')
    cloth = [m for m in meshes if not any(s in m.name.lower() for s in skip)]
    for m in meshes:
        if m.data.shape_keys: m.shape_key_clear()
    trees = []
    for m in cloth:
        mw = m.matrix_world
        trees.append(BVHTree.FromPolygons([mw @ v.co for v in m.data.vertices], [tuple(p.vertices) for p in m.data.polygons]))
    keep = weights_on(body, {'Head', 'Neck'} | {s + 'Hand' + d + str(i) for s in ('Left', 'Right') for d in ('', 'Thumb', 'Index', 'Middle', 'Ring', 'Pinky') for i in ('', 1, 2, 3)})
    torso = weights_on(body, {'Hips', 'Spine', 'Spine1', 'Spine2'})
    names = {clean(b.name): b for b in T.data.bones}
    z0 = rest_world(T, names['Hips']).translation.z - 0.10
    z1 = (rest_world(T, names['Spine1']).translation.z + rest_world(T, names['Spine2']).translation.z) / 2
    mw, nm = body.matrix_world, body.matrix_world.to_3x3()
    covered, shirt = [], []
    for v in body.data.vertices:
        if keep[v.index] > 0.35: covered.append(False); shirt.append(False); continue
        p, n = mw @ v.co, (nm @ v.normal).normalized()
        c = any(t.ray_cast(p - n * 0.006, n, 0.05)[0] is not None for t in trees)      # cloth lies over this skin
        covered.append(c)
        shirt.append(torso[v.index] > 0.5 and z0 < p.z < z1)      # torso band: whatever skin survives here becomes cloth
    # skin that still shows on the torso takes the top's own material: a hole in a tight hoodie or a short tee then reads as cloth
    shoes = ('high-top', 'boot', 'shoe')
    tops = [m for m in cloth if any(s in m.name.lower() for s in ('hoodie', 'knit', 'sleeve', 'tee', 'sweater', ' top', 'dress', 'tunic')) and not any(s in m.name.lower() for s in shoes)] \
        or [m for m in cloth if any(s in m.name.lower() for s in ('jacket', 'flannel'))]
    painted = 0
    if tops:
        top = max(tops, key=lambda m: len(m.data.polygons))
        count = {}
        for p in top.data.polygons: count[p.material_index] = count.get(p.material_index, 0) + 1
        mat = top.material_slots[max(count, key=count.get)].material
        body.data.materials.append(mat)
        idx = len(body.data.materials) - 1
        for p in body.data.polygons:
            if all(shirt[i] for i in p.vertices): p.material_index = idx; painted += 1
    bm = bmesh.new(); bm.from_mesh(body.data); bm.verts.ensure_lookup_table()
    dead = [f for f in bm.faces if all(covered[v.index] for v in f.verts)]
    n = len(dead)
    bmesh.ops.delete(bm, geom=dead, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(body.data); bm.free()
    print('TIDY hidden skin faces', n, 'torso faces given the top material', painted, 'garments', [m.name for m in cloth])

def wire_vertex_colour(m):
    for slot in m.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes or mat.get('vcol'): continue
        nt = mat.node_tree
        bsdf = next((x for x in nt.nodes if x.type == 'BSDF_PRINCIPLED'), None)
        if not bsdf: continue
        sock = bsdf.inputs['Base Color']
        mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'; mix.inputs[0].default_value = 1.0
        col = nt.nodes.new('ShaderNodeVertexColor'); col.layer_name = 'Col'
        if sock.is_linked: nt.links.new(sock.links[0].from_socket, mix.inputs[6])
        else: mix.inputs[6].default_value = sock.default_value
        nt.links.new(col.outputs['Color'], mix.inputs[7]); nt.links.new(mix.outputs[2], sock)
        mat['vcol'] = True


def flatten_weaves():
    """Cloth regions tile a micro-weave 25-150 times (KHR_texture_transform). At CCTV distance that is noise, and it costs
    two textures per region, so each tiled weave becomes its mean colour and the tiled normal map is dropped."""
    import numpy as np
    done = 0
    for mat in bpy.data.materials:
        if not mat.use_nodes: continue
        nt = mat.node_tree
        for tex in [n for n in nt.nodes if n.type == 'TEX_IMAGE' and n.image]:
            src = tex.inputs['Vector'].links[0].from_node if tex.inputs['Vector'].is_linked else None
            if not src or src.type != 'MAPPING' or max(abs(src.inputs['Scale'].default_value[0]), abs(src.inputs['Scale'].default_value[1])) < 8: continue
            img = tex.image
            px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32); img.pixels.foreach_get(px)
            mean = px.reshape(-1, 4)[::97].mean(axis=0)
            for link in list(tex.outputs['Color'].links):
                to = link.to_socket
                nt.links.remove(link)
                if to.node.type == 'NORMAL_MAP':
                    for l2 in list(to.node.outputs[0].links): nt.links.remove(l2)
                elif hasattr(to, 'default_value') and len(to.default_value) == 4:
                    to.default_value = (float(mean[0]), float(mean[1]), float(mean[2]), 1.0)
            for link in list(tex.outputs['Alpha'].links): nt.links.remove(link)
            nt.nodes.remove(tex); done += 1
    for img in list(bpy.data.images):
        if img.users == 0: bpy.data.images.remove(img)
    print('FLATTENED weave textures', done, 'images left', len(bpy.data.images))

def bake_weaves(size=1024):
    """Cloth regions tile a micro-weave 25-150 times (KHR_texture_transform). Bake weave x colour and the weave normal into one
    plain map per material, so the knit and denim grain survive without tiling. Metals and badly unwrapped regions are left
    to flatten_weaves()."""
    import numpy as np
    def tiled(mat):
        out = []
        for n in mat.node_tree.nodes:
            if n.type != 'TEX_IMAGE' or not n.image or not n.inputs['Vector'].is_linked: continue
            src = n.inputs['Vector'].links[0].from_node
            if src.type == 'MAPPING' and max(abs(src.inputs['Scale'].default_value[0]), abs(src.inputs['Scale'].default_value[1])) >= 8: out.append(n)
        return out
    def bsdf(mat): return next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    jobs, objs = {}, []
    for m in meshes:
        uv = m.data.uv_layers.active
        if not uv: continue
        co = np.empty(len(m.data.loops) * 2, dtype=np.float32); uv.data.foreach_get('uv', co); co = co.reshape(-1, 2)
        hit = moved = False
        for si, slot in enumerate(m.material_slots):
            mat = slot.material
            if not mat or not mat.use_nodes or not tiled(mat) or mat.name in jobs:
                if mat and mat.name in jobs: hit = True
                continue
            p = bsdf(mat)
            if not p or (not p.inputs['Metallic'].is_linked and p.inputs['Metallic'].default_value > 0.5): print('  bake skip metal', mat.name); continue
            if p.inputs['Alpha'].is_linked or p.inputs['Alpha'].default_value < 0.999: print('  bake skip sheer', mat.name); continue
            loops = [l for poly in m.data.polygons if poly.material_index == si for l in poly.loop_indices]
            if not loops: continue
            c = co[loops]
            lo, hi = c.min(axis=0), c.max(axis=0)
            if lo.min() < -0.02 or hi.max() > 1.02:
                # metric UVs laid out around zero: move this region into the 0-1 square and keep the weave density
                weave = tiled(mat)
                if any(n.type == 'TEX_IMAGE' and n.image and n not in weave and (n.outputs['Color'].is_linked or n.outputs['Alpha'].is_linked) for n in mat.node_tree.nodes):
                    print('  bake skip uv', m.name, mat.name); continue
                span = np.maximum(hi - lo, 1e-6)
                co[loops] = (c - lo) / span * 0.98 + 0.01
                for mp in {t.inputs['Vector'].links[0].from_node for t in weave}:
                    mp.inputs['Scale'].default_value[0] *= float(span[0]) / 0.98; mp.inputs['Scale'].default_value[1] *= float(span[1]) / 0.98
                moved = True
            jobs[mat.name] = mat; hit = True
        if moved: uv.data.foreach_set('uv', co.ravel())
        if hit: objs.append(m)
    if not jobs: print('BAKED 0'); return
    scene.render.engine = 'CYCLES'; scene.cycles.samples = 1; scene.cycles.device = 'CPU'
    scene.render.bake.margin = 6; scene.render.bake.use_clear = False
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    nodes, dummy = {}, bpy.data.images.new('bake_dummy', 8, 8)
    def targets(kind, fill, colorspace):
        for o in objs:
            for slot in o.material_slots:
                mat = slot.material
                if not mat or not mat.use_nodes: continue
                nt = mat.node_tree
                n = nodes.get(mat.name) or nt.nodes.new('ShaderNodeTexImage'); nodes[mat.name] = n
                if mat.name in jobs:
                    img = bpy.data.images.new('bake_%s_%s' % (kind, mat.name), size, size, alpha=False)
                    img.generated_color = fill; img.colorspace_settings.name = colorspace
                    n.image = img; mat['bake_' + kind] = img.name
                else: n.image = dummy
                for x in nt.nodes: x.select = False
                n.select = True; nt.nodes.active = n
    try:
        targets('c', (0.5, 0.5, 0.5, 1), 'sRGB')
        bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'})
        targets('n', (0.5, 0.5, 1, 1), 'Non-Color')
        bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT')
    except Exception as e:
        print('BAKE failed, flattening instead:', str(e)[:160])
        for name, n in nodes.items(): bpy.data.materials[name].node_tree.nodes.remove(n)
        scene.render.engine = 'BLENDER_EEVEE'; return
    tmp = A.get('preview') or os.path.dirname(A['out'])
    os.makedirs(tmp, exist_ok=True)
    for name, mat in jobs.items():
        nt, p = mat.node_tree, bsdf(mat)
        keep = {}
        for kind in ('c', 'n'):
            img = bpy.data.images[mat['bake_' + kind]]
            img.filepath_raw = os.path.join(tmp, '_bake_%s_%d.png' % (kind, abs(hash(name)) % 10**8)); img.file_format = 'PNG'; img.save(); img.pack()
            t = nt.nodes.new('ShaderNodeTexImage'); t.image = img; keep[kind] = t
        for sock in ('Base Color', 'Normal'):
            for l in list(p.inputs[sock].links): nt.links.remove(l)
        nt.links.new(keep['c'].outputs['Color'], p.inputs['Base Color'])
        nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(keep['n'].outputs['Color'], nm.inputs['Color']); nt.links.new(nm.outputs['Normal'], p.inputs['Normal'])
        for t in tiled(mat):                                         # whatever else the weave fed (roughness, sheen) goes flat
            for l in list(t.outputs['Color'].links) + list(t.outputs['Alpha'].links): nt.links.remove(l)
            nt.nodes.remove(t)
    for name, n in nodes.items(): bpy.data.materials[name].node_tree.nodes.remove(n)
    bpy.data.images.remove(dummy)
    for o in objs: o.select_set(False)
    scene.render.engine = 'BLENDER_EEVEE'
    print('BAKED weave materials', len(jobs), 'on', len(objs), 'meshes')

# bake on the full mesh, where UVs and tangents are still clean, then reduce
if A.get('bake', '1') != '0': bake_weaves(int(A.get('tex', '1024')))
# lighter meshes for CCTV-distance extras
ratio = float(A.get('decimate', '1'))
if ratio < 1:
    for m in meshes:
        if m.data.shape_keys: m.shape_key_clear()      # facial shapes are not exported for extras
        if len(m.data.vertices) < 6000: continue
        bpy.context.view_layer.objects.active = m
        low = m.name.lower()
        k = 0.12 if 'teeth' in low else 0.4 if any(s in low for s in ('boot', 'high-top', 'shoe')) else 1.7 if any(s in low for s in ('hair', 'brow', 'lash')) else 1.0 if 'body' in low else float(A.get('cloth', '0.7'))
        mod = m.modifiers.new('dec', 'DECIMATE'); mod.ratio = min(1.0, ratio * k)
        # the armature modifier must stay last
        while m.modifiers[0] != mod: bpy.ops.object.modifier_move_up(modifier=mod.name)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    print('DECIMATED verts', sum(len(m.data.vertices) for m in meshes), 'tris', sum(len(p.vertices) - 2 for m in meshes for p in m.data.polygons))

flatten_weaves()
tidy_body()

def hash3(x, y, z, s):
    v = math.sin(x * 127.1 + y * 311.7 + z * 74.7 + s * 53.3) * 43758.5453
    return v - math.floor(v)

def vnoise(p, f, s):
    x, y, z = p.x * f, p.y * f, p.z * f
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u, v, w = (t * t * (3 - 2 * t) for t in (xf, yf, zf))
    def h(a, b, c): return hash3(xi + a, yi + b, zi + c, s)
    def lerp(a, b, t): return a + (b - a) * t
    return lerp(lerp(lerp(h(0,0,0), h(1,0,0), u), lerp(h(0,1,0), h(1,1,0), u), v),
                lerp(lerp(h(0,0,1), h(1,0,1), u), lerp(h(0,1,1), h(1,1,1), u), v), w)

def bloody(seed):
    """Blood and grime as vertex colours (glTF COLOR_0 multiplies the base colour), placed in 3D so UV seams do not show."""
    names = {clean(b.name): b for b in T.data.bones}
    P = lambda n: rest_world(T, names[n]).translation
    head, lh, rh, chest = P('Head'), P('LeftHand'), P('RightHand'), P('Spine2')
    size = (head.z + 0.17) / 1.75                       # the head joint sits at mouth height, about 17 cm under the crown
    mouth = head + Vector((0, -0.095 * size, -0.012 * size))
    rnd = lambda k: hash3(seed, k, 1.7, 9.1)
    # two or three wounds at random body sites
    sites = ['LeftForeArm', 'RightForeArm', 'LeftArm', 'RightArm', 'Neck', 'Spine1', 'LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg', 'LeftShoulder', 'RightShoulder']
    wounds = [P(sites[int(rnd(i + 3) * len(sites)) % len(sites)]) + Vector((0, -0.05, 0)) for i in range(2 + int(rnd(1) * 2))]
    blood, grime = Vector((0.20, 0.012, 0.012)), Vector((0.42, 0.37, 0.31))
    for m in meshes:
        me = m.data
        own = len(me.color_attributes) > 0            # hair cards, brows, lashes and teeth carry their colour here
        layer = me.color_attributes.active_color if own else me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        corner = layer.domain == 'CORNER'
        stain = {}
        mw = m.matrix_world
        hairlike = any(k in m.name.lower() for k in ('hair', 'lash', 'brow', 'wisp', 'crown'))
        for v in me.vertices:
            p = mw @ v.co
            n = vnoise(p, 9.0, seed) * .6 + vnoise(p, 31.0, seed + 5) * .4
            k = 0.0
            k = max(k, 1.25 - (p - mouth).length / (0.07 * size))               # mouth and chin
            drip = 1.0 - abs(p.x - mouth.x) / 0.10
            if p.z < mouth.z and p.z > chest.z - 0.12 and p.y < head.y + 0.02: k = max(k, drip * (0.55 + 0.6 * n) * (1 - (mouth.z - p.z) / 0.5))
            for hand in (lh, rh): k = max(k, 1.1 - (p - hand).length / (0.20 + 0.12 * rnd(7)))
            for i, wpos in enumerate(wounds): k = max(k, 1.2 - (p - wpos).length / (0.13 + 0.10 * rnd(11 + i)))
            k = max(0.0, min(1.0, (k - 0.55 + (n - 0.5) * 0.9) * 2.6))
            spat = max(0.0, (vnoise(p, 46.0, seed + 9) - 0.74) * 7.0) * (0.35 + 0.65 * rnd(21))
            k = max(k, min(1.0, spat))
            g = max(0.0, min(1.0, (vnoise(p, 5.0, seed + 3) - 0.42) * 1.6)) * (0.55 if p.z < 0.6 else 0.3)
            if hairlike: k *= 0.3; g *= 0.3
            stain[v.index] = Vector((1, 1, 1)).lerp(grime, g).lerp(blood, k)
        if corner:
            for loop in me.loops:
                c, o = stain[loop.vertex_index], layer.data[loop.index].color
                layer.data[loop.index].color = (o[0] * c.x, o[1] * c.y, o[2] * c.z, o[3])
        else:
            for i, c in stain.items():
                o = layer.data[i].color if own else (1, 1, 1, 1)
                layer.data[i].color = (o[0] * c.x, o[1] * c.y, o[2] * c.z, o[3])
        if own: continue
        me.color_attributes.active_color = layer
        me.color_attributes.render_color_index = list(me.color_attributes).index(layer)
        wire_vertex_colour(m)

if A.get('zombie'):
    bloody(float(A['zombie']))
    print('BLOODY seed', A['zombie'])

# textures: cap size
cap = int(A.get('tex', '1024'))
for img in bpy.data.images:
    if img.size[0] > cap or img.size[1] > cap:
        s = cap / max(img.size)
        img.scale(max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s)))

def set_clip(act, frame):
    T.animation_data.action = act
    if getattr(act, 'slots', None) and len(act.slots):
        try: T.animation_data.action_slot = act.slots[0]
        except Exception: pass
    scene.frame_set(frame)

if A.get('preview'):
    os.makedirs(A['preview'], exist_ok=True)
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x, scene.render.resolution_y = 640, 960
    scene.render.film_transparent = False
    w = bpy.data.worlds.new('w'); scene.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (0.20, 0.215, 0.24, 1)
    w.node_tree.nodes['Background'].inputs[1].default_value = 0.55
    try:
        scene.eevee.use_raytracing = True; scene.eevee.use_shadows = True; scene.eevee.taa_render_samples = 16
        scene.view_settings.look = 'AgX - Medium High Contrast'
    except Exception as e: print('eevee setting', e)
    lamps = []
    def lamp(name, energy, size, colour):
        d = bpy.data.lights.new(name, 'AREA'); d.energy = energy; d.size = size; d.color = colour
        o = bpy.data.objects.new(name, d); scene.collection.objects.link(o); lamps.append(o); return o
    key, fill, rim = lamp('key', 300, 1.6, (1.0, 0.96, 0.90)), lamp('fill', 110, 3.0, (0.82, 0.90, 1.0)), lamp('rim', 380, 1.2, (0.9, 0.95, 1.0))
    def light_at(c):                                     # three-point rig that follows the subject
        for o, off in ((key, (1.9, -2.4, 1.5)), (fill, (-2.6, -1.8, 0.4)), (rim, (-1.2, 2.6, 1.6))):
            o.location = (c.x + off[0], c.y + off[1], c.z + off[2])
            o.rotation_euler = (Vector(c) - o.location).to_track_quat('-Z', 'Y').to_euler()
    floor_me = bpy.data.meshes.new('floor'); floor_me.from_pydata([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [], [(0, 1, 2, 3)])
    floor = bpy.data.objects.new('floor', floor_me); scene.collection.objects.link(floor)
    fm = bpy.data.materials.new('floor'); fm.use_nodes = True
    fm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.16, 0.17, 0.19, 1); fm.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.85
    floor_me.materials.append(fm)
    wall_me = bpy.data.meshes.new('wall'); wall_me.from_pydata([(-30, 0, -1), (30, 0, -1), (30, 0, 12), (-30, 0, 12)], [], [(0, 1, 2, 3)])
    wall = bpy.data.objects.new('wall', wall_me); scene.collection.objects.link(wall); wall_me.materials.append(fm)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); scene.collection.objects.link(cam); scene.camera = cam
    cam.data.lens = 50
    def look(frm, to):
        cam.location = frm
        light_at(Vector(to)); wall.location = (to[0], to[1] + 4.5, 0)
        cam.rotation_euler = (Vector(to) - Vector(frm)).to_track_quat('-Z', 'Y').to_euler()
    T.animation_data.action = None
    for pb in T.pose.bones:
        pb.rotation_quaternion = Quaternion(); pb.location = Vector()
    head_z = rest_world(T, T.data.bones[tb['Head']]).translation.z
    top = head_z + 0.17                                  # stature
    def frame_body(hp, wide=1.0):
        d = top * 2.05 * wide
        look((hp.x + d * 0.33, hp.y - d * 0.94, top * 0.62), (hp.x, hp.y, top * 0.5))
    frame_body(Vector((0, 0, 0)))
    scene.render.filepath = os.path.join(A['preview'], 'rest.png'); bpy.ops.render.render(write_still=True)
    look((0.28, -1.05, head_z + 0.07), (0, 0, head_z + 0.03))
    scene.render.filepath = os.path.join(A['preview'], 'face.png'); bpy.ops.render.render(write_still=True)
    for act in made:
        f0, f1 = act.frame_range
        set_clip(act, int(f0 + (f1 - f0) * 0.45))
        frame_body((T.matrix_world @ T.pose.bones[tb['Hips']].matrix).translation)
        scene.render.filepath = os.path.join(A['preview'], 'clip_%s.png' % act.name); bpy.ops.render.render(write_still=True)
    # short clip reel for review: about 1.3 s of each clip at 10 fps, camera follows the hips
    scene.render.resolution_x, scene.render.resolution_y = 640, 640
    n = 0
    for act in made:
        f0, f1 = (int(v) for v in act.frame_range)
        span = min(f1 - f0, 40 if act.name not in ('fall',) else 90)
        start = f0 if act.name in ('fall', 'hit_to_head', 'hit_to_body_01') else f0 + max(0, (f1 - f0 - span) // 3)
        for f in range(start, start + span, 3):
            set_clip(act, f)
            frame_body((T.matrix_world @ T.pose.bones[tb['Hips']].matrix).translation, 1.12)
            scene.render.filepath = os.path.join(A['preview'], 'reel_%04d.png' % n); bpy.ops.render.render(write_still=True); n += 1
    scene.render.resolution_x, scene.render.resolution_y = 640, 960
    for o in [floor, wall, cam] + lamps: bpy.data.objects.remove(o, do_unlink=True)

T.animation_data.action = None
for pb in T.pose.bones:
    pb.rotation_quaternion = Quaternion(); pb.location = Vector()
scene.frame_set(0)
bpy.ops.export_scene.gltf(filepath=A['out'], export_format='GLB', export_animations=True, export_animation_mode='ACTIONS',
                          export_image_format='JPEG', export_jpeg_quality=85, export_skins=True, export_morph=False,
                          export_force_sampling=True, export_optimize_animation_size=True, export_yup=True,
                          export_vertex_color='ACTIVE')
print('WROTE', A['out'], os.path.getsize(A['out']))
