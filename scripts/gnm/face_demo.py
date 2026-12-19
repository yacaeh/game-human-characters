
# Expression demo: the idle clip plays while the GNM face runs blink / talk / smile / angry / zombie snarl.
# blender -b -P face_demo.py -- model.glb outdir [--yaw 20]
import bpy, sys, math
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
glb, out = argv[0], argv[1]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
F = Vector((1, 0, 0)); side = F.cross(Vector((0, 0, 1)))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and not any(m.type == 'ARMATURE' for m in o.modifiers): bpy.data.objects.remove(o, do_unlink=True)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
face = next(o for o in bpy.context.scene.objects if o.type == 'MESH' and o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 5)
body = max([o for o in bpy.context.scene.objects if o.type == 'MESH'], key=lambda o: len(o.data.vertices))
act = next((a for a in bpy.data.actions if 'idle' in a.name.lower()), None)
arm.animation_data_create(); arm.animation_data.action = act
if hasattr(arm.animation_data, 'action_slot') and act.slots: arm.animation_data.action_slot = act.slots[0]
scn = bpy.context.scene
fr0, fr1 = [int(x) for x in act.frame_range]
K = face.data.shape_keys.key_blocks
for kb in K: kb.value = 0
# timeline (frame, {key: value})
L = lambda *ks: ks
plan = []
def pose(f, **kw): plan.append((f, kw))
both = lambda n, v: {n + '_l': v, n + '_r': v}
def merge(*ds):
    o = {}
    for d in ds: o.update(d)
    return o
N = {}
pose(0, **N); pose(16, **N); pose(19, **both('eyes_closed', 1.0)); pose(23, **N)
# talking
for i, j in enumerate([0.32, 0.12, 0.4, 0.05, 0.28, 0.15, 0.36, 0.0]):
    pose(30 + i * 5, **merge({'jaw_drop': j}, {'lip_funneler_lt': 0.25 * (i % 2), 'lip_funneler_rt': 0.25 * (i % 2)}, both('lip_stretcher', 0.15 * ((i + 1) % 2))))
pose(72, **N)
sm = merge(both('lip_corner_puller', 0.85), both('cheek_raiser', 0.6), {'jaw_drop': 0.06})
pose(80, **sm); pose(92, **sm); pose(95, **merge(sm, both('eyes_closed', 1.0))); pose(99, **sm); pose(104, **N)
an = merge(both('brow_lowerer', 1.0), both('lid_tightener', 0.6), both('lip_pressor', 0.6), both('nose_wrinkler', 0.3), both('lip_corner_depressor', 0.4))
pose(112, **an); pose(128, **an); pose(134, **N)
zs = merge({'jaw_drop': 0.8}, both('upper_lip_raiser', 1.0), both('lip_stretcher', 0.9), both('nose_wrinkler', 0.9), both('brow_lowerer', 0.9), both('lower_lip_depressor', 0.8), both('upper_lid_raiser', 0.7))
pose(144, **zs); pose(150, **merge(zs, {'jaw_drop': 0.55})); pose(156, **zs); pose(162, **merge(zs, {'jaw_drop': 0.6, 'jaw_sideways_left': 0.3})); pose(170, **zs); pose(180, **N)
names = set(k for _, kw in plan for k in kw)
for f, kw in plan:
    for n in names:
        if n in K: K[n].value = kw.get(n, 0.0); K[n].keyframe_insert('value', frame=f)
scn.frame_start, scn.frame_end = 0, 186; scn.render.fps = 24
# idle loops underneath
if arm.animation_data.action:
    for fc in (arm.animation_data.action.fcurves if hasattr(arm.animation_data.action, 'fcurves') else []):
        fc.modifiers.new('CYCLES')
# camera / light (same studio as portrait.py)
dg = bpy.context.evaluated_depsgraph_get(); ev = body.evaluated_get(dg); me = ev.to_mesh()
W = [body.matrix_world @ v.co for v in me.vertices]; top = max(w.z for w in W); S = (top - min(w.z for w in W)) / 1.67
hv = [w for w in W if w.z > top - 0.24 * S]; c = sum(hv, Vector()) / len(hv); eye = Vector((c.x, c.y, top - 0.118 * S)); ev.to_mesh_clear()
scn.render.engine = 'BLENDER_EEVEE'; scn.eevee.taa_render_samples = 32; scn.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); scn.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.78, 0.80, 0.82, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.30
def light(name, energy, pos, size):
    Lg = bpy.data.lights.new(name, 'AREA'); Lg.energy = energy * S * S; Lg.size = size * S; Lg.color = (1.0, 0.96, 0.92); o = bpy.data.objects.new(name, Lg); scn.collection.objects.link(o)
    o.location = eye + pos * S; o.rotation_euler = (eye - o.location).to_track_quat('-Z', 'Y').to_euler()
light('key', 26, F * 1.2 - side * 0.8 + Vector((0, 0, 0.6)), 1.2); light('fill', 10, F * 1.2 + side * 1.0 + Vector((0, 0, 0.1)), 1.5); light('rim', 14, -F * 1.0 + side * 0.6 + Vector((0, 0, 0.5)), 0.8)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); scn.collection.objects.link(cam); scn.camera = cam
cam.data.lens = float(opt('--lens', '85')); scn.render.resolution_x, scn.render.resolution_y = 720, 900
a = math.radians(float(opt('--yaw', '20'))); d = (F * math.cos(a) + side * math.sin(a)).normalized()
# follow the head bone so the idle sway stays in frame
hb = arm.pose.bones.get('mixamorig:Head')
con = cam.constraints.new('DAMPED_TRACK') if False else None
dist = float(opt('--dist', '0.85'))
cam.location = eye + d * dist * S; cam.rotation_euler = (eye + Vector((0, 0, float(opt('--aimz', '-0.03')) * S)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
hb = next((b for b in arm.pose.bones if b.name.lower().endswith('head')), None)
if hb:
    scn.frame_set(0); h0 = arm.matrix_world @ hb.head
    for f in range(scn.frame_start, scn.frame_end + 1):
        scn.frame_set(f); hp = arm.matrix_world @ hb.head
        cam.location = eye + (hp - h0) + d * dist * S; cam.keyframe_insert('location', frame=f)
    print('camera follows', hb.name)
import os
if opt('--rt', 'eevee') == 'path':
    texd = opt('--texd')
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__ if '__file__' in dir() else sys.argv[sys.argv.index('-P') + 1])), 'lookmat.py')).read())
    exec(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[sys.argv.index('-P') + 1])), 'membmask.py')).read())
    membmask_setup(face, allkeys=float(opt('--mmall', '0')) if 'opt' in globals() else 0.0)
    if opt('--hair'):
        import json as _j
        HAIR_ARGS = _j.loads(open(opt('--hair')).read())
        exec(open(HAIR_ARGS['lib']).read())
    scn.render.engine = 'CYCLES'
    pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'METAL'; pr.get_devices()
    for d_ in pr.devices: d_.use = True
    scn.cycles.device = 'GPU'; scn.cycles.samples = int(opt('--samples', '32')); scn.cycles.use_denoising = True
    scn.view_settings.view_transform = 'Standard'; scn.view_settings.look = 'None'
    scn.view_settings.exposure = float(opt('--exposure', '-0.75'))
    lm = float(opt('--lightmul', '1.0'))
    for o in scn.objects:
        if o.type == 'LIGHT': o.data.energy *= lm
    w.node_tree.nodes['Background'].inputs[1].default_value *= float(opt('--worldmul', '1.0'))
if opt('--frames'):
    a_, b_ = map(int, opt('--frames').split(',')); scn.frame_start, scn.frame_end = a_, b_
    scn.frame_step = int(opt('--step', '1'))
scn.render.filepath = out + '/f_'; scn.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(animation=True)
print('DEMO done', scn.frame_end)
