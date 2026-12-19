
# Renders the Tripo head in rest pose from 3 yaws with known cameras (for landmark alignment).
import bpy, sys, math, json
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
glb, out = argv[0], argv[1]
F = Vector((1, 0, 0)) if '--fwd' not in argv else {'+X': Vector((1,0,0)), '-Y': Vector((0,-1,0)), '+Y': Vector((0,1,0)), '-X': Vector((-1,0,0))}[argv[argv.index('--fwd') + 1]]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and not any(m.type == 'ARMATURE' for m in o.modifiers): bpy.data.objects.remove(o, do_unlink=True)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
arm.data.pose_position = 'REST'
if arm.animation_data: arm.animation_data.action = None
body = max([o for o in bpy.context.scene.objects if o.type == 'MESH'], key=lambda o: len(o.data.vertices))
scn = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get(); ev = body.evaluated_get(dg); me = ev.to_mesh()
W = [body.matrix_world @ v.co for v in me.vertices]
top = max(w.z for w in W); S = (top - min(w.z for w in W)) / 1.67
hv = [w for w in W if w.z > top - 0.24 * S]
c = sum(hv, Vector()) / len(hv)
eye = Vector((c.x, c.y, top - 0.118 * S))
ev.to_mesh_clear()
scn.render.engine = 'BLENDER_EEVEE'; scn.eevee.taa_render_samples = 32
scn.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); scn.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.78, 0.80, 0.82, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
side = F.cross(Vector((0, 0, 1)))
def light(name, energy, pos, size):
    L = bpy.data.lights.new(name, 'AREA'); L.energy = energy * S * S; L.size = size * S; o = bpy.data.objects.new(name, L); scn.collection.objects.link(o)
    o.location = eye + pos * S; o.rotation_euler = (eye - o.location).to_track_quat('-Z', 'Y').to_euler()
light('key', 20, F * 1.2 + Vector((0, 0, 0.4)), 1.5)
light('fill', 10, F * 1.0 + side * 1.0, 1.5); light('fill2', 10, F * 1.0 - side * 1.0, 1.5)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); scn.collection.objects.link(cam); scn.camera = cam
cam.data.lens = 85; cam.data.sensor_fit = 'HORIZONTAL'; cam.data.sensor_width = 36
R = 1024; scn.render.resolution_x = scn.render.resolution_y = R
cams = []
for y in [0, 30, -30]:
    a = math.radians(y); d = (F * math.cos(a) + side * math.sin(a)).normalized()
    aim = eye + Vector((0, 0, -0.04 * S)); cam.location = aim + d * 0.85 * S; cam.rotation_euler = (aim - cam.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    scn.render.filepath = out + '/tv_%d.png' % y; bpy.ops.render.render(write_still=True)
    cams.append(dict(yaw=y, file='tv_%d.png' % y, mw=[list(r) for r in cam.matrix_world], lens=85, sensor=36, res=R))
json.dump(dict(cams=cams, S=S, eye=list(eye), fwd=list(F)), open(out + '/cams.json', 'w'))
print('TV done', S)
