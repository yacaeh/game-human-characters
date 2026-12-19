
# Swaps the toned/blended textures into the assembled .blend and exports the game glb.
import bpy, sys, os
argv = sys.argv[sys.argv.index('--') + 1:]
blend, texdir, outp = argv[:3]
bpy.ops.wm.open_mainfile(filepath=blend)
for im in bpy.data.images:
    base = os.path.basename(im.filepath_raw or '')
    cand = None
    if im.name == 'skin.png' or base == 'skin.png': cand = texdir + '/skin_final.png'
    elif base.endswith('.png') and os.path.exists(texdir + '/' + base.replace('.png', '_toned.png')): cand = texdir + '/' + base.replace('.png', '_toned.png')
    if cand and os.path.exists(cand):
        im.filepath = cand; im.reload(); print('RELINK', im.name, '->', os.path.basename(cand))
bpy.ops.wm.save_as_mainfile(filepath=outp.replace('.glb', '.blend'))
bpy.ops.export_scene.gltf(filepath=outp, export_format='GLB', export_animations=True, export_skins=True, export_morph=True, export_morph_normal=False, export_apply=False)
print('RELINK done', outp)
