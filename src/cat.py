"""NIGHT SHIFT - the lighthouse cat: SDF body, groomed fur, tabby coat, slit-pupil eyes, whiskers, rig.

    Blender -b --factory-startup -P src/cat.py [-- density]

Writes build/cat.blend with one collection, CAT. Shots and look-dev append it.

Real scale: an adult cat sitting, facing -Y, paws at z=0, ~0.37 m to the ear tips. The cat's left is +X.
Controls the shots animate:
  rig bones   root, spine, chest, neck, head, ear_L/R, leg_FL/FR + paw_FL/FR (front, 2 bones),
              leg_BL/BR + foot_BL/BR (hind, 2 bones), tail1..4
  Eye_L/R     object props: 'lid' 0 open .. 1 shut, 'pupil' 0 slit .. 1 wide, 'shine' eye-shine glow
  CatBody     shape key 'inhale'
  CatFur*     FurDeform modifier inputs (wind, time): the storm ruffles the coat
  materials   node 'WET' (0..1) on CatFur: rain-darkened, clumped look (colour side only)
"""
import bpy, math, os, sys
import numpy as np
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
from bl import *


# ------------------------------------------------------------------ body
RUMP = np.array([0, 0.045, 0.085])
HEAD0 = np.array([0, -0.088, 0.288])
AXIS = unit(HEAD0 - RUMP)
NOSE0 = np.array([0, -0.1472, 0.2745])
EYE_C0 = [np.array([-0.0222, -0.1262, 0.2915]), np.array([0.0222, -0.1262, 0.2915])]   # R, L
EYE_R0 = 0.0100
PAD0 = np.array([0.0115, -0.140, 0.2615])            # whisker pad (mirrored in x)
# The head is modelled at 'design' size (the *0 names) and scaled toward the top of the neck by HS:
# a real cat's head is small for its body. H() maps design -> world, H0() world -> design.
PIV = np.array([0, -0.072, 0.258])
HS = 0.85


def H(p): return PIV + (np.asarray(p, float) - PIV) * HS
def H0(P): return PIV + (np.asarray(P, float) - PIV) / HS


HEAD, NOSE, PAD = H(HEAD0), H(NOSE0), H(PAD0)
EYE_C = [H(e) for e in EYE_C0]
EYE_R = EYE_R0 * HS


def whisker_roots():
    """(side, row, i, root) in design space: three rows of four on each pad"""
    return [(s, row, i, np.array([s * (0.0145 + 0.0035 * i), -0.1455 + 0.0035 * i, 0.2635 - 0.0035 * row + 0.0006 * i]))
            for s in (1, -1) for row in range(3) for i in range(4)]


def f_body(p):
    p = np.asarray(p, float)
    q = p.copy(); q[..., 0] = np.abs(q[..., 0])
    d = sd_ellipsoid(p, (0, 0.058, 0.080), (0.061, 0.064, 0.072))                       # rump
    d = smin(d, sd_ellipsoid(q, (0.042, 0.032, 0.066), (0.042, 0.078, 0.060)), 0.03)    # haunches
    d = smin(d, sd_ellipsoid(p, (0, 0.004, 0.120), (0.056, 0.062, 0.086)), 0.045)         # belly / flank
    d = smin(d, sd_ellipsoid(p, (0, -0.036, 0.178), (0.048, 0.046, 0.066)), 0.045)      # chest
    d = smin(d, sd_cone_capsule(p, (0, -0.044, 0.208), (0, -0.070, 0.256), 0.047, 0.043), 0.04)   # neck
    return smin(d, HS * f_head0(H0(p)), 0.03)


def f_head0(p):
    """the head at design size: rounded skull, broad cheekbones, a short muzzle with whisker pads, chin, eye sockets"""
    q = p.copy(); q[..., 0] = np.abs(q[..., 0])
    head = sd_ellipsoid(p, HEAD0, (0.053, 0.050, 0.0445))
    head = smin(head, sd_ellipsoid(q, (0.027, -0.106, 0.272), (0.029, 0.028, 0.025)), 0.018)   # cheeks
    head = smin(head, sd_cone_capsule(p, (0, -0.118, 0.294), (0, -0.142, 0.277), 0.013, 0.0092), 0.012)  # nose bridge
    head = smin(head, sd_ellipsoid(q, PAD0 - np.array([0.0020, -0.0015, 0.0005]), (0.0108, 0.0104, 0.0094)), 0.007)           # whisker pads
    head = smin(head, sd_ellipsoid(p, (0, -0.128, 0.249), (0.013, 0.0125, 0.010)), 0.008)     # chin
    head = smax(head, -sd_ellipsoid(q, (0.0222, -0.1335, 0.2925), (0.0122, 0.0082, 0.0082)), 0.005)  # eye sockets
    return head


# ------------------------------------------------------------------ coat: silver mackerel tabby, white bib / muzzle / paws
SILVER = np.array(rgb('6c665d')[:3])
PALE = np.array(rgb('9a9387')[:3])
STRIPE = np.array(rgb('121110')[:3])
WHITE = np.array(rgb('d6d1c7')[:3])
PINK = np.array(rgb('a88f8a')[:3])


def _seg_dist(P, a, b):
    ab = b - a; h = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - a - h[:, None] * ab, axis=1), h


def white_mask(P):
    P = np.asarray(P, float); q = np.abs(P[:, 0])
    bib = sstep(1.0, 0.75, np.linalg.norm((P - np.array([0, -0.085, 0.175])) / np.array([0.036, 0.04, 0.07]), axis=1))
    bib = bib * sstep(-0.03, -0.06, P[:, 1])
    belly = sstep(1.0, 0.7, np.linalg.norm((P - np.array([0, -0.04, 0.10])) / np.array([0.03, 0.05, 0.06]), axis=1))
    P0 = H0(P); q0 = np.abs(P0[:, 0])
    muzzle = sstep(1.0, 0.7, np.linalg.norm((np.stack([q0, P0[:, 1], P0[:, 2]], -1) - np.array([0.010, -0.141, 0.258])) / np.array([0.025, 0.018, 0.017]), axis=1))
    chin = sstep(1.0, 0.6, np.linalg.norm((P0 - np.array([0, -0.122, 0.240])) / np.array([0.02, 0.02, 0.022]), axis=1))
    throat = sstep(1.0, 0.7, np.linalg.norm((P - np.array([0, -0.10, 0.225])) / np.array([0.024, 0.03, 0.03]), axis=1))
    return np.clip(bib + belly + muzzle + chin + throat, 0, 1)


def body_color(P):
    """Silver ground, dark mackerel stripes down the flanks, a dorsal line, forehead 'M', cheek lines; white below."""
    P = np.asarray(P, float); q = np.abs(P[:, 0])
    n = fbm(P * 24 + 3.3, 3)
    base = lerp(SILVER * 0.82, PALE, sstep(-0.5, 0.6, n)[:, None])
    s = (P - RUMP) @ AXIS
    warp = 1.6 * fbm(P * 14 + 7.1, 3)
    # flank stripes run round the body (bands across the axis), broken a little
    flank = sstep(0.25, 0.75, np.sin(2 * math.pi * s / 0.030 + warp + 0.6 * np.sin(P[:, 2] * 60)))
    flank *= sstep(0.0, 0.08, s) * sstep(0.20, 0.15, s)                 # body only, not the head
    flank *= sstep(0.0, 0.35, fbm(P * 30 + 1.0, 2) + 0.5)
    # dorsal line down the back
    back = sstep(0.025, 0.008, q) * sstep(0.0, 0.03, P[:, 1] - (-0.05 + 0.0 * P[:, 2])) * sstep(0.03, 0.10, P[:, 2])
    # haunch swirls: rings round the thigh centre
    th = np.linalg.norm((np.stack([q, P[:, 1], P[:, 2]], -1) - np.array([0.06, 0.04, 0.07])) * np.array([1.0, 0.8, 1.0]), axis=1)
    swirl = 0.6 * sstep(0.35, 0.8, np.sin(2 * math.pi * th / 0.030 + 2.2 * warp + 3.0 * P[:, 1] / 0.05)) * sstep(0.075, 0.035, th) * sstep(0.03, 0.05, q)
    # head: forehead 'M' lines, mascara line from the outer eye corner, cheek bars
    headm = sstep(0.17, 0.20, s)
    P0 = H0(P); q0 = np.abs(P0[:, 0])
    fore = sstep(0.3, 0.8, np.sin(2 * math.pi * q0 / 0.0095 + 1.2 + 0.8 * fbm(P0 * 40, 2))) * sstep(0.300, 0.312, P0[:, 2]) * sstep(-0.075, -0.115, P0[:, 1]) * sstep(0.03, 0.015, q0)
    crown = sstep(0.3, 0.8, np.sin(2 * math.pi * (P0[:, 1] + 0.3 * q0) / 0.014 + warp)) * sstep(0.318, 0.326, P0[:, 2]) * sstep(-0.11, -0.05, P0[:, 1])
    masc = sum(sstep(0.0024, 0.0008, _seg_dist(P0, np.array([sx * 0.031, -0.124, 0.2875]), np.array([sx * 0.056, -0.094, 0.281]))[0]) for sx in (-1, 1))
    cheek = sum(sstep(0.0028, 0.0010, _seg_dist(P0, np.array([sx * 0.038, -0.112, 0.268]), np.array([sx * 0.060, -0.085, 0.262]))[0]) for sx in (-1, 1))
    neckr = sstep(0.3, 0.8, np.sin(2 * math.pi * s / 0.022 + warp)) * sstep(0.14, 0.16, s) * sstep(0.19, 0.175, s) * sstep(0.02, 0.04, q)
    stripe = np.clip(flank + back * 0.9 + swirl + (fore + crown) * headm + (masc + cheek) * 0.9 + neckr * 0.8, 0, 1)
    col = lerp(base, STRIPE, (stripe * 0.95)[:, None])
    # dark eyeliner round each eye, and the mouth line: nose -> philtrum -> along the pads
    for e in EYE_C0:
        de = np.linalg.norm((P0 - e) * np.array([1, 1, 1.12]), axis=1)
        col = lerp(col, STRIPE, (sstep(EYE_R0 + 0.0022, EYE_R0 + 0.0007, de) * 0.85)[:, None])
    mouth = np.minimum(_seg_dist(P0, np.array([0, -0.1492, 0.2685]), np.array([0, -0.1498, 0.2600]))[0],
                       np.min([_seg_dist(P0, np.array([0, -0.1498, 0.2600]), np.array([sx * 0.016, -0.1435, 0.2555]))[0] for sx in (-1, 1)], 0))
    # dark dots at the whisker roots, in rows along the pads
    wd = np.min([np.linalg.norm(P0 - r, axis=1) for _, _, _, r in whisker_roots()], 0)
    wdots = sstep(0.0013, 0.0006, wd)
    mline = sstep(0.0011, 0.0004, mouth)
    # ticked, slightly warm nose bridge / around the eyes
    col = lerp(col, col * np.array([1.08, 1.0, 0.92]), (headm * 0.4)[:, None])
    col = lerp(col, WHITE, white_mask(P)[:, None])
    col = lerp(col, np.array(rgb('3a2a28')[:3]), (mline * 0.9)[:, None])
    col = lerp(col, np.array(rgb('6a5e55')[:3]), (wdots * 0.7)[:, None])
    return col


# ------------------------------------------------------------------ materials
def _val_node(t, name):
    v = t.n('ShaderNodeValue'); v.name = name; v.label = name
    v.outputs[0].default_value = 0.0
    return v.outputs[0]


def fur_mat(name='CatFur'):
    """Principled hair from the per-strand colour. WET darkens and adds sheen (rain on the coat)."""
    m, t = new_mat(name)
    out = t.n('ShaderNodeOutputMaterial')
    col = t.n('ShaderNodeAttribute', {'attribute_name': 'col'}).outputs['Color']
    hi = t.n('ShaderNodeHairInfo')
    shade = t.maprange(hi.outputs['Intercept'], 0.0, 0.7, 0.55, 1.05)
    rnd = t.maprange(hi.outputs['Random'], 0, 1, 0.84, 1.12, smooth=False)
    c = t.vmath('SCALE', col, scale=t.math('MULTIPLY', shade, rnd))
    # agouti banding on the coloured (not white) hairs: a pale band below a dark tip
    lum = t.n('ShaderNodeRGBToBW'); t.set(lum, 'Color', col)
    banded = t.maprange(lum.outputs[0], 0.45, 0.22)
    tipd = t.maprange(hi.outputs['Intercept'], 0.72, 1.0)
    band = t.math('MULTIPLY', t.maprange(hi.outputs['Intercept'], 0.40, 0.58), t.maprange(hi.outputs['Intercept'], 0.80, 0.64))
    agouti = t.math('ADD', 1.0, t.math('MULTIPLY', banded, t.math('SUBTRACT', t.math('MULTIPLY', band, 0.35), t.math('MULTIPLY', tipd, 0.45))))
    c = t.vmath('SCALE', c, scale=agouti)
    wet = _val_node(t, 'WET')
    c = t.vmath('SCALE', c, scale=t.math('SUBTRACT', 1.0, t.math('MULTIPLY', wet, 0.45)))
    h = t.n('ShaderNodeBsdfHairPrincipled', {'parametrization': 'COLOR'})
    t.set(h, 'Color', c)
    t.set(h, 'Roughness', t.math('SUBTRACT', 0.30, t.math('MULTIPLY', wet, 0.16)))
    h.inputs['Radial Roughness'].default_value = 0.4
    h.inputs['Coat'].default_value = 0.22
    t.link(h, out.inputs['Surface'])
    return m


def skin_mat():
    m, t = new_mat('CatSkin')
    out = t.n('ShaderNodeOutputMaterial')
    col = t.n('ShaderNodeAttribute', {'attribute_name': 'col'}).outputs['Color']
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.7)
    t.set(p, 'Base Color', t.vmath('SCALE', col, scale=0.95))
    p.inputs['Specular IOR Level'].default_value = 0.2
    t.link(p, out.inputs['Surface'])
    return m


def nose_mat():
    m, t = new_mat('CatNose')
    out = t.n('ShaderNodeOutputMaterial')
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.35)
    t.set(p, 'Base Color', t.n('ShaderNodeAttribute', {'attribute_name': 'col'}).outputs['Color'])
    p.inputs['Specular IOR Level'].default_value = 0.5
    p.inputs['Subsurface Weight'].default_value = 0.15
    bump = t.n('ShaderNodeBump', Strength=0.3, Distance=0.0005)
    t.set(bump, 'Height', t.noise(None, 1800.0, 2.0).outputs[0])
    t.link(bump, p.inputs['Normal'])
    t.link(p, out.inputs['Surface'])
    return m


def whisker_mat():
    m, t = new_mat('CatWhisker')
    out = t.n('ShaderNodeOutputMaterial')
    h = t.n('ShaderNodeBsdfHairPrincipled', {'parametrization': 'COLOR'})
    h.inputs['Color'].default_value = (0.86, 0.85, 0.82, 1)
    h.inputs['Roughness'].default_value = 0.22
    h.inputs['Radial Roughness'].default_value = 0.3
    t.link(h, out.inputs['Surface'])
    return m


def eye_mat():
    """Green-gold iris facing -Y with a vertical slit pupil.
    Object props: 'pupil' 0 slit .. 1 wide round; 'lid' 0 open .. 1 shut (grey lid with a dark rim);
    'shine' 0..1 tapetum glow in the pupil (eye-shine when a light hits it)."""
    m, t = new_mat('CatEye')
    out = t.n('ShaderNodeOutputMaterial')
    tc = t.n('ShaderNodeAttribute', {'attribute_name': 'epos'}).outputs['Vector']
    prop = lambda nm: t.n('ShaderNodeAttribute', {'attribute_name': nm, 'attribute_type': 'OBJECT'}).outputs['Fac']
    lid, pupil, shine = prop('lid'), prop('pupil'), prop('shine')
    sep = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    x, y, z = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    r = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', x, x), t.math('MULTIPLY', z, z)))
    front = t.maprange(y, 0.2, -0.75)
    # slit: ellipse with half-width w (0.07 slit .. 0.58 wide) and half-height 0.80
    w = t.math('ADD', 0.07, t.math('MULTIPLY', pupil, 0.40))
    hgt = t.math('ADD', 0.80, t.math('MULTIPLY', pupil, -0.18))
    ex = t.math('DIVIDE', x, w); ez = t.math('DIVIDE', z, hgt)
    e = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', ex, ex), t.math('MULTIPLY', ez, ez)))
    pup = t.math('MULTIPLY', t.maprange(e, 1.08, 0.92), front)
    iris = t.mix(t.maprange(r, 0.10, 0.85), rgb('b58a2c'), rgb('84903c'))
    iris = t.mix(t.maprange(r, 0.82, 0.95), iris, rgb('3a3618'))                     # dark limbal ring
    fib = t.noise(tc, 22.0, 3.0, 0.6)                                                 # iris fibres
    iris = t.mix(0.25, iris, t.vmath('SCALE', iris, scale=t.maprange(fib.outputs[0], 0.3, 0.7, 0.7, 1.25)), 'MIX')
    col = t.mix(front, rgb('2a241c'), iris)
    col = t.mix(pup, col, rgb('050505'))
    # upper lid: edge height +1.05 (open) .. -0.35 (shut)
    edge = t.math('SUBTRACT', 0.86, t.math('MULTIPLY', lid, 1.02))        # upper lid: +0.86 open (almond) .. -0.16 shut
    low = t.math('ADD', -0.90, t.math('MULTIPLY', lid, 0.82))             # lower lid: -0.90 open .. -0.08 shut (overlap)
    dz = t.math('SUBTRACT', z, edge); dl = t.math('SUBTRACT', low, z)
    cover = t.math('MAXIMUM', t.maprange(dz, -0.02, 0.02), t.maprange(dl, -0.02, 0.02))
    rim = t.math('MULTIPLY', t.math('MAXIMUM', t.maprange(t.math('ABSOLUTE', dz), 0.16, 0.0), t.maprange(t.math('ABSOLUTE', dl), 0.10, 0.0)),
                 t.math('GREATER_THAN', lid, 0.05))
    lidn = t.noise(tc, 70.0, 6.0, 0.7)                                     # fur-like grain on the closed lid
    skin = t.mix(t.maprange(lidn.outputs[0], 0.35, 0.65), rgb('3e3a35'), rgb('6f695f'))
    skin = t.mix(t.maprange(z, -0.6, 0.5), t.vmath('SCALE', skin, scale=0.8), skin)
    col = t.mix(cover, col, skin)
    col = t.mix(rim, col, rgb('15120f'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', col)
    t.set(p, 'Roughness', t.math('ADD', 0.05, t.math('MULTIPLY', cover, 0.85)))
    lb = t.n('ShaderNodeBump', Strength=0.6, Distance=0.0004)
    t.set(lb, 'Height', t.math('MULTIPLY', lidn.outputs[0], cover))
    t.link(lb, p.inputs['Normal'])
    t.set(p, 'Specular IOR Level', t.math('SUBTRACT', 0.6, t.math('MULTIPLY', cover, 0.45)))
    t.set(p, 'Coat Weight', t.math('MULTIPLY', t.math('SUBTRACT', 1.0, cover), 0.8))
    p.inputs['Coat Roughness'].default_value = 0.01
    glow = t.math('MULTIPLY', t.math('MULTIPLY', pup, shine), t.math('SUBTRACT', 1.0, cover))
    p.inputs['Emission Color'].default_value = (0.55, 0.95, 0.35, 1)
    t.set(p, 'Emission Strength', t.math('MULTIPLY', glow, 0.7))
    t.link(p, out.inputs['Surface'])
    return m


# ------------------------------------------------------------------ fur deform (wind)
def fur_gn(deform=True):
    ng = bpy.data.node_groups.new('CatFurDeform' if deform else 'CatFurRigid', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for nm, d in (('WindX', 0.0), ('WindY', 0.0), ('WindZ', 0.0), ('Flutter', 0.01), ('Time', 0.0)):
        s = ng.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = d
    t = NT(ng)
    gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')
    src = gi.outputs['Geometry']
    if deform:
        dc = t.n('GeometryNodeDeformCurvesOnSurface')
        t.link(src, dc.inputs[0])
        src = dc.outputs[0]

    def named(n, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ
        nd.inputs['Name'].default_value = n
        return nd.outputs['Attribute']

    wt = named('tipw')
    wind = t.n('ShaderNodeCombineXYZ')
    t.set(wind, 0, gi.outputs['WindX']); t.set(wind, 1, gi.outputs['WindY']); t.set(wind, 2, gi.outputs['WindZ'])
    rootp = named('rroot', 'FLOAT_VECTOR')
    sh = t.vmath('SCALE', wind.outputs[0], scale=t.math('MULTIPLY', gi.outputs['Time'], -6.0))
    nz = t.n('ShaderNodeTexNoise', {'noise_dimensions': '4D'})
    t.set(nz, 'Vector', t.vmath('ADD', rootp, sh))
    nz.inputs['Scale'].default_value = 3.0
    nz.inputs['Detail'].default_value = 1.0
    t.set(nz, 'W', gi.outputs['Time'])
    gust = t.vmath('SCALE', wind.outputs[0], scale=t.math('ADD', 0.6, nz.outputs[0]))
    flut = t.vmath('SCALE', t.vmath('SUBTRACT', nz.outputs['Color'], (0.5, 0.5, 0.5)), scale=gi.outputs['Flutter'])
    off = t.vmath('SCALE', t.vmath('ADD', gust, flut), scale=wt)
    sp = t.n('GeometryNodeSetPosition')
    t.link(src, sp.inputs['Geometry'])
    t.link(off, sp.inputs['Offset'])
    t.link(sp.outputs[0], go.inputs[0])
    return ng


def add_fur(name, surf, P, N, uv, pts, rad_root, rad_tip, col, mat, ng, coll, K=5):
    n = len(P)
    tt = np.linspace(0, 1, K)
    prof = rad_tip + (rad_root - rad_tip) * (1 - tt) ** 0.7
    rng = np.random.default_rng(7)
    radius = prof[None, :] * (0.75 + 0.5 * rng.random(n))[:, None]
    L = np.linalg.norm(np.diff(pts, axis=1), axis=2).sum(1)
    tipw = (tt[None, :] ** 1.6) * L[:, None] / 0.04
    c4 = np.concatenate([col, np.ones((n, 1))], 1)
    ob = curves_obj(name, pts, radius, surf, uv, {
        'col': ('FLOAT_COLOR', 'CURVE', c4),
        'tipw': ('FLOAT', 'POINT', tipw),
        'rroot': ('FLOAT_VECTOR', 'CURVE', P),
        'rn': ('FLOAT_VECTOR', 'CURVE', N),
    }, mat, coll)
    md = ob.modifiers.new('FurDeform', 'NODES')
    md.node_group = ng
    return ob


# ------------------------------------------------------------------ tubes
def resample(P, n):
    P = np.asarray(P, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, dist[-1], n)
    return np.stack([np.interp(t, dist, P[:, i]) for i in range(3)], -1)


def _rodrigues(v, axis, ang):
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def transport(T):
    N = np.zeros_like(T)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    N[0] = unit(np.cross(T[0], ref))
    for i in range(1, len(T)):
        axis = np.cross(T[i - 1], T[i])
        s = np.linalg.norm(axis)
        if s < 1e-8:
            N[i] = N[i - 1]
        else:
            axis = axis / s
            N[i] = _rodrigues(N[i - 1], axis, math.atan2(s, float(np.dot(T[i - 1], T[i]))))
        N[i] = unit(N[i] - T[i] * np.dot(N[i], T[i]))
    return N, np.cross(T, N)


def tube(P, radii, around=12, caps=True):
    C = np.asarray(P, float); r = np.asarray(radii, float)
    if caps:
        d0 = unit(C[1] - C[0]); d1 = unit(C[-1] - C[-2])
        C = np.concatenate([[C[0] - d0 * r[0] * 0.35], C, [C[-1] + d1 * r[-1] * 0.45, C[-1] + d1 * r[-1] * 0.8]])
        r = np.concatenate([[r[0] * 0.02], r, [r[-1] * 0.82, r[-1] * 0.02]])
    T = unit(np.gradient(C, axis=0))
    N, B = transport(T)
    ang = np.linspace(0, 2 * math.pi, around, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    V = np.concatenate([c + r[i] * (ca[:, None] * N[i] + sa[:, None] * B[i]) for i, c in enumerate(C)])
    m = len(C); F, UV = [], []
    ts = np.linspace(0, 1, m)
    for i in range(m - 1):
        for j in range(around):
            j2 = (j + 1) % around
            F.append([i * around + j, i * around + j2, (i + 1) * around + j2, (i + 1) * around + j])
            u0, u1 = j / around, (j + 1) / around
            UV.append([[u0, ts[i]], [u1, ts[i]], [u1, ts[i + 1]], [u0, ts[i + 1]]])
    return V, np.array(F, np.int32), np.array(UV, np.float32), np.repeat(ts, around)


def paint(ob, rgb3):
    c = np.asarray(rgb3, np.float32)
    if c.ndim == 1: c = np.tile(c, (len(ob.data.vertices), 1))
    point_attr(ob.data, 'col', np.concatenate([c, np.ones((len(c), 1))], 1), 'FLOAT_COLOR')


def coords(ob):
    co = np.zeros(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get('co', co)
    return co.reshape(-1, 3).astype(float)


def tube_fur(name, ob, V, F, UV, n, length, flow_fn, col_fn, lean, furm, ng, coll, seed, rr=0.0011):
    S = Surf(V, F, UV)
    P, Nn, uv = S.sample(n, lambda Q: np.ones(len(Q)), np.random.default_rng(seed))
    keep = P[:, 2] > 0.0015                         # no hair growing into the floor
    P, Nn, uv = P[keep], Nn[keep], uv[keep]
    L = length(P, uv) if callable(length) else np.full(len(P), length)
    pts = groom(P, Nn, flow_fn(P, Nn), L, lean, K=5, curl=0.04, clump=0.35, clump_n=max(50, len(P) // 20),
                clump2=0.2, clump2_n=max(100, len(P) // 6), droop=0.05, seed=seed)
    return add_fur(name, ob, P, Nn, uv, pts, rr, rr * 0.25, col_fn(P, uv), furm, ng, coll)


# ------------------------------------------------------------------ rig helpers
def _bone(eb, n, h, t, par=None, connect=False):
    b = eb.new(n)
    b.head = Vector(h); b.tail = Vector(t)
    b.roll = 0
    if par: b.parent = eb[par]; b.use_connect = connect
    b.use_deform = True
    return b


def weights(ob, ao, W):
    for nm, w in W.items():
        vg = ob.vertex_groups.new(name=nm)
        idx = np.nonzero(w > 1e-3)[0]
        q = np.round(w * 200) / 200
        for val in np.unique(q[idx]):
            vg.add([int(i) for i in idx[q[idx] == val]], float(val), 'REPLACE')
    md = ob.modifiers.new('Armature', 'ARMATURE')
    md.object = ao
    md.use_deform_preserve_volume = True


def parent_bone(ob, ao, bone):
    ob.parent = ao; ob.parent_type = 'BONE'; ob.parent_bone = bone
    bl = ao.data.bones[bone]
    bm = ao.matrix_world @ bl.matrix_local @ Matrix.Translation((0, bl.length, 0))
    ob.matrix_parent_inverse = bm.inverted()


# ------------------------------------------------------------------ legs / tail / ears layout
FRONT = {sn: [np.array([s * 0.026, -0.060, 0.150]), np.array([s * 0.027, -0.077, 0.085]), np.array([s * 0.026, -0.084, 0.014])]
         for sn, s in (('L', 1), ('R', -1))}
HIP = {sn: np.array([s * 0.048, 0.035, 0.095]) for sn, s in (('L', 1), ('R', -1))}
HIND = {sn: [np.array([s * 0.066, 0.078, 0.024]), np.array([s * 0.058, 0.02, 0.016]), np.array([s * 0.050, -0.035, 0.0135])]
        for sn, s in (('L', 1), ('R', -1))}
TAIL = [(0.0, 0.118, 0.048), (-0.028, 0.150, 0.030), (-0.066, 0.158, 0.020), (-0.098, 0.122, 0.0185),
        (-0.112, 0.060, 0.0180), (-0.102, -0.002, 0.0175), (-0.074, -0.050, 0.0170)]
EARS = {sn: (H((s * 0.036, -0.080, 0.320)), H((s * 0.058, -0.083, 0.380))) for sn, s in (('L', 1), ('R', -1))}


# ------------------------------------------------------------------ creature
def build_cat(coll, dens=1.0):
    skin = skin_mat(); furm = fur_mat(); eyes = eye_mat()
    ng = fur_gn(True); ngr = fur_gn(False)
    obs = {}

    V, F, UV = sdf_mesh(f_body, (0, -0.03, 0.16), n=80, rmax=0.5, relax=30)
    body = mesh_obj('CatBody', V, F, UV, coll=coll, mats=[skin])
    paint(body, body_color(V))
    obs['body'] = body
    S = Surf(V, F, UV)
    body.shape_key_add(name='Basis')
    s_ax = (V - RUMP) @ AXIS
    breath = sstep(0.0, 0.06, s_ax) * sstep(0.15, 0.10, s_ax)
    key = body.shape_key_add(name='inhale', from_mix=False)
    key.data.foreach_set('co', (V + S.N * (breath * 0.004)[:, None]).astype(np.float32).ravel())
    key.slider_min = -0.5; key.slider_max = 1.5

    # ---- body fur: plush, a fluffy bib, short and dense on the face, none in the eyes / on the nose
    rng = np.random.default_rng(11)
    nb = int(300000 * dens)
    headw = lambda P: sstep(0.165, 0.19, (P - RUMP) @ AXIS)
    P, Nn, uv = S.sample(nb, lambda P: 0.7 + 1.6 * headw(P), rng)
    keep = np.ones(len(P), bool)
    for e in EYE_C:
        keep &= np.linalg.norm((P - e) * np.array([1, 1, 1.25]), axis=1) > EYE_R - 0.0004
    keep &= np.linalg.norm((P - NOSE) * np.array([1, 0.9, 1.1]), axis=1) > 0.0072
    keep &= P[:, 2] > 0.004
    P, Nn, uv = P[keep], Nn[keep], uv[keep]
    col = body_color(P)
    s_ax = (P - RUMP) @ AXIS; hw = headw(P); q = np.abs(P[:, 0])
    length = 0.011 + 0.003 * fbm(P * 30, 2)
    length = length + 0.010 * white_mask(P) * sstep(0.15, 0.20, P[:, 2]) * sstep(0.26, 0.22, P[:, 2])   # fluffy bib
    length = length + 0.006 * sstep(0.03, 0.06, q) * sstep(0.12, 0.05, P[:, 2])                          # britches
    length = lerp(length, 0.0034, hw)                                                                      # short on the head
    length = length + 0.002 * sstep(0.04, 0.058, q) * sstep(-0.09, -0.11, P[:, 1]) * sstep(0.28, 0.255, P[:, 2]) * hw   # cheek ruff
    dm = np.min([np.linalg.norm(P - e, axis=1) for e in EYE_C], 0)
    length = lerp(length, 0.0026, sstep(0.020, 0.013, dm))                                                # fine round the eyes
    rim = sstep(EYE_R + 0.004, EYE_R + 0.0005, dm)                                                         # lashes of fur lie over the eye's edge
    dn = np.linalg.norm((np.stack([q, P[:, 1], P[:, 2]], -1) - H((0.0, -0.141, 0.270))), axis=1)
    length = lerp(length, 0.0018, sstep(0.016, 0.008, dn))                                                # velvet nose bridge
    length = lerp(length, 0.0021, sstep(0.022, 0.012, np.linalg.norm(np.stack([q, P[:, 1], P[:, 2]], -1) - PAD, axis=1)))
    flow = np.tile(-AXIS, (len(P), 1)) + np.stack([P[:, 0] * 6.0, 0 * q, 0 * q], -1)
    face = sstep(-0.10, -0.125, P[:, 1]) * hw
    flow = lerp(flow, np.tile(np.array([0, 1.0, 0.25]), (len(P), 1)), face[:, None])        # face combs back
    flow[:, 2] -= sstep(0.20, 0.12, P[:, 2]) * 0.8                                            # body hair falls down
    guard = rng.random(len(P)) < 0.08                                                         # sparse longer guard hairs
    length = length * np.where(guard, 1.35, 1.0)
    lean = 0.82 + 0.12 * hw
    eyedir = np.stack([unit(e - P) for e in EYE_C], 0)
    toward = eyedir[np.argmin([np.linalg.norm(P - e, axis=1) for e in EYE_C], 0), np.arange(len(P))]
    flow = lerp(flow, toward, (rim * 0.9)[:, None]); lean = lean + 0.1 * rim
    pts = groom(P, Nn, flow, length, lean, K=5, curl=0.02, clump=0.20, clump_n=5000,
                clump2=0.12, clump2_n=20000, droop=0.06, seed=3, rand_dir=0.08)
    obs['fur'] = add_fur('CatFur', body, P, Nn, uv, pts, 0.00050, 0.00009, col, furm, ng, coll)

    # ---- tail: from the rump, round the cat's right side to lie by the front paws
    tail_pts = resample(TAIL, 28)
    u = np.linspace(0, 1, len(tail_pts))
    tr = 0.0145 - 0.0035 * u
    tr[-4:] *= np.linspace(1.0, 0.75, 4)
    TV, TF, TUV, tt = tube(tail_pts, tr, around=12)
    tail = mesh_obj('CatTail', TV, TF, TUV, coll=coll, mats=[skin])
    ring = lambda t: sstep(0.35, 0.7, np.sin(2 * math.pi * t * 8.5 + 0.8))

    def tail_col(P, uv):
        c = lerp(np.tile(SILVER, (len(P), 1)), np.tile(PALE, (len(P), 1)), (0.3 + 0.3 * fbm(P * 30, 2))[:, None])
        k = np.clip(ring(uv[:, 1]) * sstep(0.08, 0.2, uv[:, 1]) + sstep(0.88, 0.96, uv[:, 1]), 0, 1)
        return lerp(c, np.tile(STRIPE, (len(P), 1)), (k * 0.85)[:, None])
    paint(tail, tail_col(TV, np.stack([tt * 0, tt], -1)))
    obs['tail'] = tail; obs['tail_knots'] = tail_pts
    d_tan = unit(np.gradient(tail_pts, axis=0))
    obs['tailfur'] = tube_fur('CatTailFur', tail, TV, TF, TUV, int(45000 * dens),
                              lambda P, uv: 0.016 - 0.004 * sstep(0.9, 1.0, uv[:, 1]),
                              lambda P, N: d_tan[knn_idx(tail_pts, P)] + N * 0.2,
                              tail_col, 0.80, furm, ng, coll, 19, 0.00055)

    # ---- ears: wide-based triangles, flattened, pink inside with pale tufts
    for sn, s in (('L', 1.0), ('R', -1.0)):
        base, tipp = EARS[sn]
        C = resample([base, base * 0.5 + tipp * 0.5, tipp], 9)
        u_ = np.linspace(0, 1, len(C))
        r = 0.0025 + 0.0170 * (1 - u_ ** 1.5)                                    # convex edges, rounded tip
        EV, EF, EUV, et = tube(C, r, around=14)
        cen = np.array([np.interp(EV[:, 2], C[:, 2], C[:, k]) for k in range(3)]).T
        rel = EV - cen
        front = rel[:, 1] < 0
        rel[:, 1] *= np.where(front, 0.16, 0.30)
        rel[:, 1] += np.where(front, 0.0040 * (1 - (rel[:, 0] / 0.02) ** 2).clip(0), 0)     # cupped
        EV = cen + rel
        ear = mesh_obj('Ear_' + sn, EV, EF, EUV, coll=coll, mats=[skin])
        inner = front & (np.abs(rel[:, 0]) < 0.014) & (et > 0.12)
        ecol = np.tile(SILVER * 0.7, (len(EV), 1))
        ecol = lerp(ecol, np.tile(STRIPE, (len(EV), 1)), (sstep(0.6, 0.9, et) * 0.6)[:, None])
        ecol[inner] = PINK
        paint(ear, ecol)
        obs['ear_' + sn] = ear
        _b, _t = C[0].copy(), C[-1].copy()

        def inside(P, _b=_b, _t=_t):
            u = np.clip((P[:, 2] - _b[2]) / (_t[2] - _b[2]), 0, 1)
            return P[:, 1] < (_b[1] + (_t[1] - _b[1]) * u) - 0.001
        obs['earfur_' + sn] = tube_fur(
            'EarFur_' + sn, ear, EV, EF, EUV, int(6000 * dens),
            lambda P, uv: np.where(inside(P), 0.0035 + 0.009 * sstep(0.1, 0.4, uv[:, 1]) * sstep(0.8, 0.5, uv[:, 1]), 0.0022),
            lambda P, N: np.tile(np.array([0, 0.0, 1.0]), (len(P), 1)),
            lambda P, uv: np.where(inside(P)[:, None], np.tile(np.array(rgb('cfc8bd')[:3]), (len(P), 1)),
                                   lerp(np.tile(SILVER * 0.8, (len(P), 1)), np.tile(STRIPE, (len(P), 1)), (sstep(0.55, 0.9, uv[:, 1]) * 0.7)[:, None])),
            0.85, furm, ngr, coll, 31 + int(s), 0.0006)

    # ---- eyes (centred objects carrying the lid / pupil / shine props) and the nose leather
    for sn, c in zip('RL', EYE_C):
        EV, EF, EUV = quadsphere(12)
        eye = mesh_obj('Eye_' + sn, EV * EYE_R * np.array([1.0, 1.0, 0.9]), EF, EUV, coll=coll, mats=[eyes])
        point_attr(eye.data, 'epos', EV, 'FLOAT_VECTOR')
        eye.location = c + np.array([0, 0.0018, 0])
        eye['lid'] = 0.0; eye['pupil'] = 0.25; eye['shine'] = 0.0
        obs['eye_' + sn] = eye
    raw, nf, nu = quadsphere(8)
    nv = raw * np.array([0.0066, 0.0034, 0.0050]) * HS + np.array([0, -0.0012, 0])
    nv[:, 2] -= 0.35 * np.clip(-nv[:, 2], 0, None) * (1 - np.abs(nv[:, 0]) / 0.0064) * 0   # (kept simple)
    nv[:, 0] *= 1 - 0.45 * np.clip((0.005 - nv[:, 2]) / 0.01, 0, 1)                         # triangular: narrow at the bottom
    nose = mesh_obj('Nose', nv + NOSE, nf, nu, coll=coll, mats=[nose_mat()])
    front = raw[:, 1] < 0.2
    nostril = sstep(0.34, 0.16, np.hypot(np.abs(raw[:, 0]) - 0.42, raw[:, 2] + 0.38)) * front
    rim = sstep(0.80, 0.97, np.hypot(raw[:, 0], raw[:, 2])) * front
    ncol = lerp(np.tile(np.array(rgb('9a6a63')[:3]), (len(raw), 1)), np.array(rgb('2a1c1a')[:3]), np.clip(nostril + rim * 0.6, 0, 1)[:, None])
    paint(nose, ncol)
    obs['nose'] = nose

    # ---- whiskers: three rows from each pad, a few brow and cheek whiskers
    wpts, wrad = [], []
    wr = np.random.default_rng(5)
    for s, row, i, root in whisker_roots():                                       # design space, mapped below
        L = 0.072 + 0.014 * wr.random() - 0.007 * row
        d0 = unit(np.array([s * 1.0, -0.55 + 0.18 * i, 0.10 - 0.16 * row]))
        pts = [root]
        for k in range(1, 8):
            tk = k / 7
            d = unit(d0 + np.array([0, 0.25 * tk, -0.35 * tk ** 1.5]))
            pts.append(pts[-1] + d * L / 7)
        wpts.append(pts)
    for s in (1, -1):
        for i in range(3):                                                            # brows
            root = np.array([s * (0.014 + 0.005 * i), -0.130 + 0.003 * i, 0.304 + 0.001 * i])
            d0 = unit(np.array([s * 0.5, -0.45, 1.0])); L = 0.032 - 0.004 * i
            wpts.append([root + unit(d0 + np.array([s * 0.3 * k / 7, 0, -0.2 * (k / 7) ** 2])) * L * k / 7 for k in range(8)])
        for i in range(2):                                                            # cheeks
            root = np.array([s * 0.058, -0.094 - 0.006 * i, 0.271 - 0.004 * i])
            d0 = unit(np.array([s * 1.0, 0.1, 0.25])); L = 0.03
            wpts.append([root + unit(d0 + np.array([0, 0.2 * k / 7, -0.3 * (k / 7) ** 2])) * L * k / 7 for k in range(8)])
    wpts = H(np.array(wpts))
    wrad = np.tile(np.linspace(0.00026, 0.00004, 8), (len(wpts), 1))
    obs['whiskers'] = curves_obj('Whiskers', wpts, wrad, mat=whisker_mat(), coll=coll)

    # ---- legs: two-segment tubes that bend at elbow / hock, white paws
    def leg_tube(name, pts, r0, r1, paw_col_from, n_fur, seed):
        C = resample(pts, 14)
        r = np.linspace(r0, r1, len(C))
        r[-3:] *= np.array([1.08, 1.18, 1.22])
        C[-1] = C[-1] + np.array([0, -0.010, -0.002])
        LV, LF, LUV, lt = tube(C, r, around=12)
        LV[:, 2] = np.maximum(LV[:, 2], 0.0015 + 0.25 * np.clip(LV[:, 2] - 0.0015, None, 0))                                  # flat pads on the floor
        leg = mesh_obj(name, LV, LF, LUV, coll=coll, mats=[skin])
        wcol = lambda t: sstep(paw_col_from, paw_col_from + 0.08, t)

        def col(P, uv):
            c = lerp(np.tile(SILVER, (len(P), 1)), np.tile(PALE, (len(P), 1)), (0.3 + 0.3 * fbm(P * 30, 2))[:, None])
            band = sstep(0.4, 0.75, np.sin(2 * math.pi * uv[:, 1] * 5.0 + 1.0)) * sstep(paw_col_from, paw_col_from - 0.15, uv[:, 1])
            c = lerp(c, np.tile(STRIPE, (len(P), 1)), (band * 0.75)[:, None])
            return lerp(c, np.tile(WHITE, (len(P), 1)), wcol(uv[:, 1])[:, None])
        paint(leg, col(LV, np.stack([lt * 0, lt], -1)))
        fur = tube_fur(name.replace('Leg', 'LegFur'), leg, LV, LF, LUV, n_fur,
                       lambda P, uv: 0.0075 - 0.0035 * sstep(0.8, 1.0, uv[:, 1]),
                       lambda P, N: np.tile(np.array([0, -0.2, -1.0]), (len(P), 1)), col, 0.86, furm, ng, coll, seed, 0.00050)
        return leg, fur, C, lt

    for sn in 'LR':
        obs['legF_' + sn], obs['legfurF_' + sn], obs['legC_F' + sn], obs['legt_F' + sn] = leg_tube(
            'Leg_F' + sn, FRONT[sn], 0.0165, 0.0125, 0.80, int(15000 * dens), 40 + ord(sn))
        obs['legB_' + sn], obs['legfurB_' + sn], obs['legC_B' + sn], obs['legt_B' + sn] = leg_tube(
            'Leg_B' + sn, HIND[sn], 0.0165, 0.0130, 0.55, int(12000 * dens), 50 + ord(sn))

    rig_cat(obs)
    return obs


def rig_cat(obs):
    coll = obs['body'].users_collection[0]
    arm = bpy.data.armatures.new('CatRig')
    ao = bpy.data.objects.new('CatRig', arm)
    coll.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones
    _bone(eb, 'root', (0, 0, 0), (0, 0.08, 0))
    _bone(eb, 'spine', tuple(RUMP), (0, -0.005, 0.150), 'root')
    _bone(eb, 'chest', (0, -0.005, 0.150), (0, -0.046, 0.205), 'spine', True)
    _bone(eb, 'neck', (0, -0.046, 0.205), (0, -0.070, 0.255), 'chest', True)
    _bone(eb, 'head', (0, -0.070, 0.255), tuple(H((0, -0.128, 0.300))), 'neck', True)
    for sn in 'LR':
        b, t = EARS[sn]
        _bone(eb, 'ear_' + sn, tuple(b), tuple(t), 'head')
        f = FRONT[sn]
        _bone(eb, 'leg_F' + sn, tuple(f[0]), tuple(f[1]), 'chest')
        _bone(eb, 'paw_F' + sn, tuple(f[1]), tuple(f[2]), 'leg_F' + sn, True)
        h = HIND[sn]
        _bone(eb, 'leg_B' + sn, tuple(HIP[sn]), tuple(h[0]), 'spine')
        _bone(eb, 'foot_B' + sn, tuple(h[0]), tuple(h[2]), 'leg_B' + sn, True)
    tp = obs['tail_knots']
    knots = [tp[0], tp[7], tp[14], tp[21], tp[-1]]
    prev = 'spine'
    for i in range(4):
        _bone(eb, f'tail{i + 1}', tuple(knots[i]), tuple(knots[i + 1]), prev, i > 0)
        prev = f'tail{i + 1}'
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ao.pose.bones: pb.rotation_mode = 'XYZ'
    obs['rig'] = ao

    body = obs['body']
    co = coords(body)
    sa = (co - RUMP) @ AXIS
    wh = sstep(0.168, 0.19, sa)
    wn = sstep(0.125, 0.155, sa) * (1 - wh)
    wc = sstep(0.04, 0.10, sa) * (1 - wh - wn)
    wb = np.clip(1 - wh - wn - wc, 0, 1)
    qx = np.abs(co[:, 0])
    thigh = sstep(0.022, 0.045, qx) * sstep(0.15, 0.09, co[:, 2]) * sstep(-0.035, 0.0, co[:, 1]) * wb
    W = {'spine': wb - thigh, 'chest': wc, 'neck': wn, 'head': wh,
         'leg_BL': thigh * (co[:, 0] > 0), 'leg_BR': thigh * (co[:, 0] <= 0)}
    weights(body, ao, W)
    body.parent = ao; obs['fur'].parent = ao

    tail = obs['tail']; tc = coords(tail)
    d = np.stack([_seg_dist(tc, knots[i], knots[i + 1])[0] for i in range(4)], 0)
    w = np.exp(-(d / 0.03) ** 2); w /= np.maximum(w.sum(0), 1e-6)
    weights(tail, ao, {f'tail{i + 1}': w[i] for i in range(4)})
    tail.parent = ao; obs['tailfur'].parent = ao

    for sn in 'LR':
        for fb, up, lo in (('F', 'leg_F', 'paw_F'), ('B', 'leg_B', 'foot_B')):
            leg = obs[f'leg{fb}_' + sn]
            t = coords(leg)
            C = obs[f'legC_{fb}' + sn]
            # split at the middle knot (elbow / hock) along the tube
            _, h = _seg_dist(t, C[0], C[-1])
            j = sstep(0.38, 0.52, h) if fb == 'F' else sstep(0.0, 0.12, h)
            weights(leg, ao, {up + sn: 1 - j, lo + sn: j})
            leg.parent = ao; obs[f'legfur{fb}_' + sn].parent = ao
        parent_bone(obs['ear_' + sn], ao, 'ear_' + sn)
        obs['earfur_' + sn].parent = obs['ear_' + sn]
        parent_bone(obs['eye_' + sn], ao, 'head')
    parent_bone(obs['nose'], ao, 'head')
    parent_bone(obs['whiskers'], ao, 'head')
    return ao


if __name__ == '__main__':
    dens = 1.0
    if '--' in sys.argv:
        rest = sys.argv[sys.argv.index('--') + 1:]
        if rest: dens = float(rest[0])
    reset()
    coll = bpy.data.collections.new('CAT')
    bpy.context.scene.collection.children.link(coll)
    cat = build_cat(coll, dens)
    n = sum(len(o.data.curves) for o in coll.objects if o.type == 'CURVES')
    print('OK cat verts', len(cat['body'].data.vertices), 'strands', n)
    os.makedirs(os.path.join(ROOT, 'build'), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'build', 'cat.blend'), compress=True)
    print('SAVED build/cat.blend')
