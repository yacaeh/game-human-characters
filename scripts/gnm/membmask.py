
# exec'd inside Blender (lookdev / face_demo): the lip-contact "membrane" of GNM is kept at rest (closed lips)
# and fades to transparent as the mouth opens, so teeth, gums and the mouth interior show through.
# mask = skin faces that stretch > MM_R under jaw_drop; opening = sum(key weight * key's membrane stretch), driven live.
import numpy as _np
def membmask_setup(face, r_thr=1.6, full_at_jaw=0.12, r_lo=None, grow=0, r_grow=1.25, allkeys=0.0, allkeys_r=2.0, allkeys_rings=3):
    r_lo = r_thr if r_lo is None else r_lo
    me = face.data; kb = me.shape_keys.key_blocks; nv = len(me.vertices)
    def co(k):
        a = _np.zeros(nv * 3, _np.float32); kb[k].data.foreach_get('co', a); return a.reshape(-1, 3)
    B = co('Basis')
    loops = _np.zeros(len(me.loops), _np.int32); me.loops.foreach_get('vertex_index', loops)
    ls = _np.zeros(len(me.polygons), _np.int32); me.polygons.foreach_get('loop_start', ls)
    T = _np.stack([loops[ls], loops[ls + 1], loops[ls + 2]], 1)
    mi = _np.zeros(len(me.polygons), _np.int32); me.polygons.foreach_get('material_index', mi)
    skin_ids = [i for i, m in enumerate(me.materials) if m and m.name.startswith('gnm_skin')]
    isskin = _np.isin(mi, skin_ids)
    def area(P): return _np.linalg.norm(_np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    a0 = _np.maximum(area(B[T]), 1e-14)
    rj = area(co('jaw_drop')[T]) / a0
    memb = isskin & (rj > r_lo)
    top = _np.argsort(-_np.where(isskin, rj, 0))[:60]
    c = B[T[top]].mean((0, 1)); spread = _np.linalg.norm(B[T[top]].mean(1) - c, axis=1).max()
    memb &= _np.linalg.norm(B[T].mean(1) - c, axis=1) < 1.6 * spread
    if allkeys > 0:
        # also faces at the lip corners that tear open under other mouth shapes (snarl, stretch), not only under jaw_drop
        near_ = isskin & (_np.linalg.norm(B[T].mean(1) - c, axis=1) < allkeys * spread)
        rmax = _np.ones(len(T))
        for k in kb:
            if k.name == 'Basis': continue
            rmax = _np.maximum(rmax, _np.where(near_, area(co(k.name)[T]) / a0, 1.0))
        cand_ = near_ & (rmax > allkeys_r) & ~memb
        # only faces connected to the jaw_drop membrane (ring by ring), so the red lips and cheeks stay opaque
        from collections import defaultdict as _dd
        v2f_ = _dd(list)
        for fi in _np.nonzero(cand_)[0]:
            for v in T[fi]: v2f_[int(v)].append(int(fi))
        cur_ = set(_np.nonzero(memb)[0].tolist()); add_ = set()
        for _ in range(int(allkeys_rings)):
            ring_ = set()
            for fi in cur_:
                for v in T[fi]: ring_.update(v2f_.get(int(v), []))
            ring_ -= cur_; add_ |= ring_; cur_ |= ring_
        print('MEMBMASK allkeys added', len(add_))
        core_memb = memb.copy()
        memb = memb.copy(); memb[list(add_)] = True
    if grow > 0:
        # grow from the core membrane over neighbouring faces that still stretch (> r_grow), ring by ring
        from collections import defaultdict
        v2f = defaultdict(list)
        for fi in _np.nonzero(isskin & (rj > r_grow))[0]:
            for v in T[fi]: v2f[int(v)].append(int(fi))
        cur = set(_np.nonzero(memb)[0].tolist())
        for _ in range(grow):
            ring = set()
            for fi in cur:
                for v in T[fi]: ring.update(v2f.get(int(v), []))
            cur |= ring
        memb = _np.zeros_like(memb); memb[list(cur)] = True
    at = me.attributes.get('memb') or me.attributes.new('memb', 'FLOAT', 'FACE')
    soft = memb.astype(_np.float32)
    at.data.foreach_set('value', soft.astype(_np.float32))
    print('MEMBMASK ratio hist (near mouth skin)', _np.histogram(rj[isskin & (_np.linalg.norm(B[T].mean(1) - c, axis=1) < 1.6 * spread)], [1, 1.1, 1.2, 1.3, 1.4, 1.6, 2, 3, 100])[0].tolist())
    coef = {}
    cm_ = locals().get('core_memb', memb)
    for k in kb:
        if k.name == 'Basis': continue
        s = float(_np.median(area(co(k.name)[T[cm_]]) / a0[cm_]) - 1.0)
        if s > 0.05: coef[k.name] = s
    sref = coef.get('jaw_drop', 1.0) * full_at_jaw
    coef = dict(sorted(coef.items(), key=lambda x: -x[1])[:12])
    print('MEMBMASK faces', int(memb.sum()), 'keys', {k: round(v / sref, 2) for k, v in coef.items()})
    for m in me.materials:
        if not (m and m.name.startswith('gnm_skin')) or 'memb_open' in m.node_tree.nodes: continue
        nt = m.node_tree
        out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
        src = out.inputs['Surface'].links[0].from_socket
        att = nt.nodes.new('ShaderNodeAttribute'); att.attribute_type = 'GEOMETRY'; att.attribute_name = 'memb'
        val = nt.nodes.new('ShaderNodeValue'); val.name = 'memb_open'
        mul = nt.nodes.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'
        nt.links.new(att.outputs['Fac'], mul.inputs[0]); nt.links.new(val.outputs[0], mul.inputs[1])
        tr = nt.nodes.new('ShaderNodeBsdfTransparent'); mx = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(mul.outputs[0], mx.inputs['Fac']); nt.links.new(src, mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs['Surface'])
        try: m.surface_render_method = 'DITHERED'
        except Exception: pass
        x_ = sum(kb[k].value * s for k, s in coef.items()) / sref; t_ = min(1.0, max(0.0, (x_ - 0.7) / 0.9))
        val.outputs[0].default_value = t_ * t_ * (3 - 2 * t_)
        fc = val.outputs[0].driver_add('default_value'); dr = fc.driver; dr.type = 'SCRIPTED'
        terms = []
        for j, (k, s) in enumerate(coef.items()):
            v = dr.variables.new(); v.name = 'k%d' % j; v.type = 'SINGLE_PROP'
            v.targets[0].id_type = 'KEY'; v.targets[0].id = me.shape_keys; v.targets[0].data_path = 'key_blocks["%s"].value' % k
            terms.append('%.4f*k%d' % (s / sref, j))
        dr.expression = 'smoothstep(0.7, 1.6, %s)' % ('+'.join(terms) or '0')
    return memb
