
# quick look at a game glb: plain PBR, sun + sky, no SSS (close to what a realtime engine shows)
import bpy, sys, math, numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
IN, OUTP = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True); scn = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=IN)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.parent is None and o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
if arm.animation_data: arm.animation_data.action = None
for b in arm.pose.bones: b.matrix_basis.identity()
bpy.context.view_layer.update()
hb = next(b for b in arm.pose.bones if b.name.lower().endswith('head'))
hp = arm.matrix_world @ hb.head; hp2 = arm.matrix_world @ hb.tail
pts = []
for o in bpy.data.objects:
    if o.type == 'MESH': pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
P = np.array(pts); lo, hi = P.min(0), P.max(0)
w = bpy.data.worlds.new('w'); scn.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.55, 0.6, 0.68, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); scn.collection.objects.link(sun); sun.data.energy = 3.2; sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
scn.render.engine = 'CYCLES'; scn.cycles.samples = 48; scn.cycles.use_denoising = True
try: scn.cycles.device = 'GPU'
except Exception: pass
scn.view_settings.view_transform = 'Standard'; scn.view_settings.look = 'None'
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); scn.collection.objects.link(cam); scn.camera = cam
ctr = (Vector(hp) + Vector(hp2)) / 2 + Vector((0, 0, 0.03))
def shoot(name, target, dist, yaw, lens, res):
    d = Vector((math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)), 0.05))
    cam.location = target + d * dist; cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler(); cam.data.lens = lens
    scn.render.resolution_x, scn.render.resolution_y = res; scn.render.filepath = OUTP + '_' + name + '.png'; bpy.ops.render.render(write_still=True)
# the glb faces -Y or +Y? use the nose direction: eyes in front of the head bone
fw = -1 if True else 1
YAW = float(argv[2]) if len(argv) > 2 else 90
shoot('face0', ctr, 0.55, YAW, 85, (640, 640))
shoot('face2', ctr, 0.55, YAW - 40, 85, (640, 640))
body_c = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))
shoot('body', body_c, 3.2, YAW - 25, 50, (480, 720))
