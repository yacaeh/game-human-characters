# skin / eye / mouth lookdev materials (shared by lookdev.py and face_demo.py); needs opt, texd, S, os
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
        if float(opt('--sssdark', '0')) > 0 and b.inputs['Base Color'].is_linked:
            # less subsurface where the albedo is dark (brows, lash line, stubble), so SSS does not wash them out
            bw_ = nt.nodes.new('ShaderNodeRGBToBW'); nt.links.new(b.inputs['Base Color'].links[0].from_socket, bw_.inputs['Color'])
            mr_ = nt.nodes.new('ShaderNodeMapRange'); mr_.inputs['From Min'].default_value = 0.04; mr_.inputs['From Max'].default_value = float(opt('--sssdark', '0.25'))
            mr_.inputs['To Min'].default_value = 0.0; mr_.inputs['To Max'].default_value = sss
            nt.links.new(bw_.outputs['Val'], mr_.inputs['Value']); nt.links.new(mr_.outputs['Result'], b.inputs['Subsurface Weight'])
            # brows are hair, not shiny skin: less specular on dark texels
            ms_ = nt.nodes.new('ShaderNodeMapRange'); ms_.inputs['From Min'].default_value = 0.04; ms_.inputs['From Max'].default_value = float(opt('--sssdark', '0.25'))
            ms_.inputs['To Min'].default_value = 0.12; ms_.inputs['To Max'].default_value = 0.5
            nt.links.new(bw_.outputs['Val'], ms_.inputs['Value']); nt.links.new(ms_.outputs['Result'], b.inputs['Specular IOR Level'])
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
        if opt('--matchneck', '1') == '1':
            # same skin shading as the face, so the face/neck seam does not show as a shading step
            setin(b, 'Subsurface Weight', sss); setin(b, 'Subsurface Radius', (1.0, 0.35, 0.2)); setin(b, 'Subsurface Scale', 0.006 * S); setin(b, 'Roughness', 0.52)
            setin(b, 'Specular IOR Level', 0.5); setin(b, 'Coat Weight', 0.0)
        else:
            setin(b, 'Subsurface Weight', sss * 0.6); setin(b, 'Subsurface Radius', (1.0, 0.35, 0.2)); setin(b, 'Subsurface Scale', 0.004 * S); setin(b, 'Roughness', 0.58)
