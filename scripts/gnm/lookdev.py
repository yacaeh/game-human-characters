
# lookdev.py -- model.glb outprefix texdir yaw[,yaw...] [--keys k=v,..] [--samples N] [--res WxH] [--dist d]
import bpy, sys, math, os
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
glb, outp, texd, yaws = argv[0], argv[1], argv[2], [float(y) for y in argv[3].split(',')]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
F = Vector((1, 0, 0)); side = F.cross(Vector((0, 0, 1)))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and not any(m.type == 'ARMATURE' for m in o.modifiers): bpy.data.objects.remove(o, do_unlink=True)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE'); arm.data.pose_position = 'REST'
face = next(o for o in bpy.context.scene.objects if o.type == 'MESH' and o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 5)
body = max([o for o in bpy.context.scene.objects if o.type == 'MESH'], key=lambda o: len(o.data.vertices))
K = face.data.shape_keys.key_blocks
for kv in (opt('--keys', '') or '').split(','):
    if '=' in kv:
        n, v = kv.split('=')
        if n in K: K[n].value = float(v)
scn = bpy.context.scene
W = [body.matrix_world @ v.co for v in body.data.vertices]; top = max(w.z for w in W); S = (top - min(w.z for w in W)) / 1.67
hv = [w for w in W if w.z > top - 0.24 * S]; c = sum(hv, Vector()) / len(hv); eye = Vector((c.x, c.y, top - 0.118 * S))
def principled(m): return next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if m and m.use_nodes else None
def setin(b, name, v):
    if name in b.inputs: b.inputs[name].default_value = v
sss = float(opt('--sss', '0.2')); nstr = float(opt('--nstr', '0.6'))
for m in bpy.data.materials:
    b = principled(m)
    if not b: continue
    nt = m.node_tree
    if m.name.startswith('gnm_skin') and opt('--flatface', '0') == '1':
        for l in list(b.inputs['Base Color'].links): nt.links.remove(l)
        b.inputs['Base Color'].default_value = (0.8, 0.15, 0.15, 1)
    if m.name.startswith('gnm_skin'):
        setin(b, 'Subsurface Weight', sss); setin(b, 'Subsurface Radius', (1.0, 0.35, 0.2)); setin(b, 'Subsurface Scale', 0.006 * S)
        setin(b, 'Specular IOR Level', 0.5); setin(b, 'Coat Weight', 0.0)
        if os.path.exists(texd + '/skin_rough.png'):
            ir = nt.nodes.new('ShaderNodeTexImage'); ir.image = bpy.data.images.load(texd + '/skin_rough.png'); ir.image.colorspace_settings.name = 'Non-Color'
            nt.links.new(ir.outputs['Color'], b.inputs['Roughness'])
        if os.path.exists(texd + '/skin_nrm.png') and nstr > 0:
            inn = nt.nodes.new('ShaderNodeTexImage'); inn.image = bpy.data.images.load(texd + '/skin_nrm.png'); inn.image.colorspace_settings.name = 'Non-Color'
            nm = nt.nodes.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = nstr
            nt.links.new(inn.outputs['Color'], nm.inputs['Color']); nt.links.new(nm.outputs['Normal'], b.inputs['Normal'])
    elif m.name.startswith('gnm_eye'):
        setin(b, 'Roughness', 0.06); setin(b, 'Specular IOR Level', 0.6); setin(b, 'Coat Weight', 0.6); setin(b, 'Coat Roughness', 0.02)
    elif m.name.startswith('gnm_innerlip') or m.name.startswith('gnm_tongue') or m.name.startswith('gnm_gums'):
        setin(b, 'Roughness', 0.25); setin(b, 'Subsurface Weight', 0.3); setin(b, 'Subsurface Scale', 0.004 * S)
    elif m.name.startswith('tripo_head_hd'):
        setin(b, 'Subsurface Weight', sss * 0.6); setin(b, 'Subsurface Radius', (1.0, 0.35, 0.2)); setin(b, 'Subsurface Scale', 0.004 * S); setin(b, 'Roughness', 0.58)
if opt('--clay', '0') == '1':
    for m in bpy.data.materials:
        b = principled(m)
        if not b: continue
        for l in list(b.inputs['Base Color'].links): m.node_tree.links.remove(l)
        b.inputs['Base Color'].default_value = (0.6, 0.6, 0.6, 1); setin(b, 'Subsurface Weight', 0)
if opt('--matid', '0') == '1':
    import colorsys
    for i, m in enumerate(bpy.data.materials):
        if not m.use_nodes: continue
        nt = m.node_tree; out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if not out: continue
        em = nt.nodes.new('ShaderNodeEmission'); c = colorsys.hsv_to_rgb((i * 0.618) % 1, 0.9, 1.0)
        em.inputs['Color'].default_value = (*c, 1); nt.links.new(em.outputs[0], out.inputs['Surface'])
        print('MATID', m.name, [round(x, 2) for x in c])
if opt('--membmask', '1') == '1' and opt('--matid', '0') != '1':
    exec(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[sys.argv.index('-P') + 1])), 'membmask.py')).read())
    membmask_setup(face, r_thr=float(opt('--mmr', '1.6')), grow=int(opt('--mmgrow', '0')), r_grow=float(opt('--mmrg', '1.25')), allkeys=float(opt('--mmall', '0')), allkeys_r=float(opt('--mmallr', '2.0')), allkeys_rings=int(opt('--mmallrings', '3')))
if opt('--hair'):
    import json as _j
    HAIR_ARGS = _j.loads(open(opt('--hair')).read())
    exec(open(HAIR_ARGS['lib']).read())
scn.render.engine = 'CYCLES'
pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'METAL'; pr.get_devices()
for d in pr.devices: d.use = True
scn.cycles.device = 'GPU'; scn.cycles.samples = int(opt('--samples', '96')); scn.cycles.use_denoising = True
scn.view_settings.view_transform = opt('--vt', 'AgX')
scn.view_settings.exposure = float(opt('--exposure', '0'))
try: scn.view_settings.look = opt('--look', 'AgX - Medium High Contrast')
except Exception: pass
w = bpy.data.worlds.new('w'); scn.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.62, 0.64, 0.67, 1); w.node_tree.nodes['Background'].inputs[1].default_value = float(opt('--world', '0.35'))
def light(name, energy, pos, size, col=(1.0, 0.96, 0.92)):
    Lg = bpy.data.lights.new(name, 'AREA'); Lg.energy = energy * S * S; Lg.size = size * S; Lg.color = col
    o = bpy.data.objects.new(name, Lg); scn.collection.objects.link(o)
    o.location = eye + pos * S; o.rotation_euler = (eye - o.location).to_track_quat('-Z', 'Y').to_euler()
ke = float(opt('--key', '40'))
light('key', ke, F * 1.1 - side * 0.9 + Vector((0, 0, 0.7)), 1.0)
light('fill', ke * 0.35, F * 1.3 + side * 1.0 + Vector((0, 0, 0.1)), 1.6, (0.92, 0.96, 1.0))
light('rim', ke * 0.6, -F * 1.0 + side * 0.9 + Vector((0, 0, 0.6)), 0.6)
light('rim2', ke * 0.35, -F * 1.0 - side * 0.9 + Vector((0, 0, 0.5)), 0.6)
floor_ = bpy.data.lights.new('bounce', 'AREA'); floor_.energy = ke * 0.15 * S * S; floor_.size = 1.5 * S
fo = bpy.data.objects.new('bounce', floor_); scn.collection.objects.link(fo); fo.location = eye + Vector((0, 0, -0.9)) * S + F * 0.6 * S; fo.rotation_euler = (eye - fo.location).to_track_quat('-Z', 'Y').to_euler()
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); scn.collection.objects.link(cam); scn.camera = cam; cam.data.lens = 85
rx, ry = [int(x) for x in opt('--res', '860x960').split('x')]; scn.render.resolution_x, scn.render.resolution_y = rx, ry
dist = float(opt('--dist', '0.95'))
if opt('--photocam'):
    import json, numpy as np
    from mathutils import Matrix
    pcs = json.load(open(opt('--photocam'))); al = np.load(opt('--align'))
    scA, RA, tA = float(al['sc']), np.array(al['R']), np.array(al['t'])
    for pi in [int(x) for x in opt('--views', '0,1,2,3,4').split(',')]:
        pc = pcs[pi]; Ri, ti = np.array(pc['R']), np.array(pc['t'])
        M = RA @ Ri.T
        C = tA - scA * M @ ti
        rot = M @ np.diag([1.0, -1.0, -1.0])
        mw = Matrix(np.eye(4)); 
        for r_ in range(3):
            for c_ in range(3): mw[r_][c_] = rot[r_, c_]
            mw[r_][3] = C[r_]
        cam.matrix_world = mw
        W_, H_ = 1376, 1536
        _ps = float(opt('--pcscale', '1'))
        scn.render.resolution_x, scn.render.resolution_y = int(W_ * _ps), int(H_ * _ps)
        if opt('--pcbox'):
            # render only a box of the photo frame (normalised x0,y0,x1,y1 from the top-left), cropped
            _b = [float(x) for x in opt('--pcbox').split(';')[[int(v) for v in opt('--views', '0').split(',')].index(pi)].split(',')]
            scn.render.use_border = True; scn.render.use_crop_to_border = True
            scn.render.border_min_x, scn.render.border_max_x = _b[0], _b[2]
            scn.render.border_min_y, scn.render.border_max_y = 1 - _b[3], 1 - _b[1]
        cam.data.sensor_fit = 'HORIZONTAL'; cam.data.sensor_width = 36; cam.data.lens = pc['fx'] / W_ * 36
        cam.data.clip_start = 0.01
        scn.render.pixel_aspect_y = 1.0
        if opt('--albedo') == '1' and not globals().get('_alb_done'):
            # debug: every material shows only its base colour (emission), so texture steps can be told from shading steps
            for _m in bpy.data.materials:
                if not _m.use_nodes: continue
                _nt = _m.node_tree; _out = next((n for n in _nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
                _bs = next((n for n in _nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
                if _out is None or _bs is None: continue
                _em = _nt.nodes.new('ShaderNodeEmission')
                _bc = _bs.inputs['Base Color']
                if _bc.is_linked: _nt.links.new(_bc.links[0].from_socket, _em.inputs['Color'])
                else: _em.inputs['Color'].default_value = _bc.default_value
                _nt.links.new(_em.outputs['Emission'], _out.inputs['Surface'])
            globals()['_alb_done'] = True
        if opt('--covdbg') and not globals().get('_cdbg_done'):
            # faces coloured by class: photo-seen skin grey, unseen skin red, innerlip magenta, mouth cyan, teeth white, other dark
            _ci = bpy.data.images.load(opt('--covdbg')); _cw, _ch = _ci.size; _cpa = np.array(_ci.pixels[:], np.float32).reshape(_ch, _cw, 4); _cp = _cpa[..., 1]; _cr = _cpa[..., 0]
            _thr = float(opt('--covthr', '0.05'))
            for _o in [o for o in scn.objects if o.type == 'MESH']:
                _me = _o.data; _uvl = _me.uv_layers.active
                if _uvl is None: continue
                _uv = np.zeros(len(_me.loops) * 2, np.float32); _uvl.data.foreach_get('uv', _uv); _uv = _uv.reshape(-1, 2)
                _cols = []
                for _p in _me.polygons:
                    _mn = _me.materials[_p.material_index].name if _p.material_index < len(_me.materials) and _me.materials[_p.material_index] else ''
                    if _mn.startswith('gnm_skin'):
                        _c = _uv[_p.loop_start:_p.loop_start + _p.loop_total].mean(0)
                        _x = int(np.clip((_c[0] % 1) * _cw, 0, _cw - 1)); _y = int(np.clip((_c[1] % 1) * _ch, 0, _ch - 1))
                        _v = _cp[_y, _x] ** 2
                        _cols.append((0.55, 0.55, 0.55) if _v > _thr else ((0.95, 0.55, 0.0) if _cr[_y, _x] > 0.5 else (0.9, 0.08, 0.05)))
                    elif _mn.startswith('gnm_innerlip'): _cols.append((0.9, 0.1, 0.85))
                    elif _mn.startswith('gnm_mouth'): _cols.append((0.1, 0.9, 0.85))
                    elif _mn.startswith('gnm_teeth') or _mn.startswith('gnm_gums'): _cols.append((1, 1, 0.6))
                    else: _cols.append((0.1, 0.85, 0.1) if not _mn.startswith('gnm') else (0.2, 0.2, 0.9))
                _at = _me.attributes.get('fdbg') or _me.attributes.new('fdbg', 'FLOAT_COLOR', 'FACE')
                _at.data.foreach_set('color', [c for col in _cols for c in (*col, 1.0)])
            globals()['_fdbg_pending'] = True
            globals()['_cdbg_done'] = True
        if (opt('--facedbg') == '1' or globals().get('_fdbg_pending')) and not globals().get('_fdbg_done'):
            # per-face random colours, black where a back face is seen: shows topology and folds
            import random as _rnd
            for _o in ([] if globals().get('_fdbg_pending') else [o for o in scn.objects if o.type == 'MESH']):
                _me = _o.data
                _at = _me.attributes.get('fdbg') or _me.attributes.new('fdbg', 'FLOAT_COLOR', 'FACE')
                _rnd.seed(3); _at.data.foreach_set('color', [c for _ in range(len(_me.polygons)) for c in (_rnd.random(), _rnd.random(), _rnd.random(), 1.0)])
            for _m in bpy.data.materials:
                if not _m.use_nodes: continue
                _nt = _m.node_tree; _out = next((n for n in _nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
                if _out is None: continue
                _a = _nt.nodes.new('ShaderNodeAttribute'); _a.attribute_type = 'GEOMETRY'; _a.attribute_name = 'fdbg'
                _g = _nt.nodes.new('ShaderNodeNewGeometry'); _mx = _nt.nodes.new('ShaderNodeMix'); _mx.data_type = 'RGBA'
                _nt.links.new(_g.outputs['Backfacing'], _mx.inputs['Factor']); _nt.links.new(_a.outputs['Color'], _mx.inputs[6]); _mx.inputs[7].default_value = (0, 0, 0, 1)
                _e = _nt.nodes.new('ShaderNodeEmission'); _nt.links.new(_mx.outputs[2], _e.inputs['Color'])
                _nt.links.new(_e.outputs[0], _out.inputs['Surface'])
                try: _m.surface_render_method = 'DITHERED'
                except Exception: pass
            globals()['_fdbg_done'] = True
        scn.render.filepath = f'{outp}_pc{pi}.png'; bpy.ops.render.render(write_still=True)
        print('LOOKDEV', scn.render.filepath)
    yaws = []
for yw in yaws:
    a = math.radians(yw); d = (F * math.cos(a) + side * math.sin(a)).normalized()
    aim = eye + Vector((0, 0, float(opt('--aimz', '-0.06')) * S)); cam.location = aim + d * dist * S; cam.rotation_euler = (aim - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scn.render.filepath = f'{outp}_{int(yw):+d}.png'; bpy.ops.render.render(write_still=True)
    print('LOOKDEV', scn.render.filepath)
