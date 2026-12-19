
import bpy, sys
a = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a[0])
for o in bpy.data.objects:
    if o.type == 'ARMATURE': o.data.pose_position = 'REST'
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    me.transform(o.matrix_world); n = bpy.data.objects.new(o.name + '_rest', me); bpy.context.scene.collection.objects.link(n)
    for k in list(me.shape_keys.key_blocks) if me.shape_keys else []: pass
for o in list(bpy.data.objects):
    if not o.name.endswith('_rest') or o.name.startswith('Icosphere'): bpy.data.objects.remove(o)
bpy.ops.export_scene.gltf(filepath=a[1], export_format='GLB', export_draco_mesh_compression_enable=False, export_animations=False, export_skins=False, export_morph=False, export_image_format='JPEG', export_jpeg_quality=95)
print('REST meshes', [o.name for o in bpy.data.objects])
