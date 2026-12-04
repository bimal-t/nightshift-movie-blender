"""NIGHT SHIFT - sets and props, all procedural.

Exterior (sea level z = 0): a headland ridge running along +X, the lighthouse at the origin on the plateau
(base z = ZB), the keeper's cottage, rocks at the waterline, an Ocean-modifier sea, storm or dawn sky,
rotating lamp beams, rain, lightning, a small fishing boat, a stone jetty.

Interior (tower axis at the origin, watch-room floor z = 0, lantern-room floor z = ZL): the watch room with
stove, armchair, the sleeping keeper, side table, mug, ladder to the hatch; the lantern room above with the
lamp, lens, lever, and the ledge where the cat keeps watch.
Animated values live on named nodes (LAMP, BEAM, FLASH, GLOW, RAINT ...) baked by the shots.
"""
import bpy, math, numpy as np
from mathutils import Vector, Matrix
from bl import *
from geo import *
from anim import bake, PAD
from cat import tube, resample, paint, coords

ZB = 14.0                 # headland plateau / tower base height above the sea
TOWER_H = 17.0
ZL = 2.9                  # interior: lantern-room floor above the watch-room floor
HATCH = np.array([-0.60, 0.72])        # hatch centre (x, y) in the lantern floor / watch-room ceiling
HATCH_HALF = 0.36
LEDGE_Z = ZL + 0.95                    # top of the lantern-room ledge the cat sits on
GLASS_R = 2.0


# ================================================================== mesh builders
def lathe(name, prof, coll, mats=(), around=48, loc=(0, 0, 0), smooth=True):
    """prof [(r, z)] bottom -> top; start / end with r ~ 0 to close the ends"""
    prof = np.asarray(prof, float); m = len(prof)
    a = np.linspace(0, 2 * math.pi, around, endpoint=False)
    V = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.full(around, z)], -1) for r, z in prof]) + np.asarray(loc, float)
    F, UV = [], []
    for i in range(m - 1):
        for j in range(around):
            j2 = (j + 1) % around
            F.append([i * around + j, i * around + j2, (i + 1) * around + j2, (i + 1) * around + j])
            u0, u1, v0, v1 = j / around, (j + 1) / around, i / (m - 1), (i + 1) / (m - 1)
            UV.append([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    return mesh_obj(name, V, np.array(F), np.array(UV), smooth=smooth, coll=coll, mats=mats)


def box(name, c, size, coll, mats=(), rot_z=0.0):
    hx, hy, hz = np.asarray(size, float) / 2
    V = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz], [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]])
    cz, sz = math.cos(rot_z), math.sin(rot_z)
    V = V @ np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]]) + np.asarray(c, float)
    F = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    UV = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), (6, 1, 1))
    return mesh_obj(name, V, F, UV, smooth=False, coll=coll, mats=mats)


def sd_rbox(p, c, half, r):
    q = np.abs(np.asarray(p, float) - np.asarray(c, float)) - (np.asarray(half, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def sdf_obj(name, f, center, coll, mats=(), n=40, rmax=2.0, relax=20):
    V, F, UV = sdf_mesh(f, center, n=n, rmax=rmax, relax=relax)
    return mesh_obj(name, V, F, UV, coll=coll, mats=mats)


def tube_obj(name, pts, r, coll, mats=(), around=10, n=None):
    P = resample(pts, n or max(4, len(pts) * 4))
    rr = np.broadcast_to(np.asarray(r, float), (len(P),)) if np.ndim(r) == 0 else np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(r)), r)
    V, F, UV, _ = tube(P, rr, around=around)
    return mesh_obj(name, V, F, UV, coll=coll, mats=mats)


def ring_pts(r, z, n=64, cx=0.0, cy=0.0):
    a = np.linspace(0, 2 * math.pi, n + 1)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.full(n + 1, z)], -1)


def empty(name, coll, loc=(0, 0, 0)):
    e = bpy.data.objects.new(name, None); coll.objects.link(e); e.location = loc
    return e


def parent(child, par):
    """parent keeping the child's current world transform"""
    bpy.context.view_layer.update()
    child.parent = par
    child.matrix_parent_inverse = par.matrix_world.inverted()
    return child


# ================================================================== materials
def _val(t, name, v=0.0):
    nd = t.n('ShaderNodeValue'); nd.name = name; nd.label = name; nd.outputs[0].default_value = v
    return nd.outputs[0]


def _out(t): return t.n('ShaderNodeOutputMaterial')


def plain(name, col, rough=0.5, metal=0.0, spec=0.5, bump=0.0, bscale=40.0):
    m, t = new_mat(name)
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=rough, Metallic=metal)
    p.inputs['Base Color'].default_value = col if len(col) == 4 else tuple(col) + (1,)
    p.inputs['Specular IOR Level'].default_value = spec
    if bump:
        b = t.n('ShaderNodeBump', Strength=bump, Distance=0.01)
        t.set(b, 'Height', t.noise(t.n('ShaderNodeTexCoord').outputs['Object'], bscale, 6.0, 0.6).outputs[0])
        t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def noisy(name, c1, c2, scale=6.0, rough=(0.6, 0.85), bump=0.3, bscale=30.0, metal=0.0, coord='Object'):
    """two-colour noise mix with matching roughness and bump: stone, plaster, rust, worn paint"""
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs[coord]
    nz = t.noise(tc, scale, 8.0, 0.62)
    f = t.maprange(nz.outputs[0], 0.35, 0.68)
    p = t.n('ShaderNodeBsdfPrincipled', Metallic=metal)
    t.set(p, 'Base Color', t.mix(f, c1, c2))
    t.set(p, 'Roughness', t.maprange(f, 0, 1, rough[0], rough[1]))
    b = t.n('ShaderNodeBump', Strength=bump, Distance=0.02)
    t.set(b, 'Height', t.noise(tc, bscale, 8.0, 0.65).outputs[0])
    t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def wood_mat(name='Wood', c1=rgb('4a3020'), c2=rgb('7a5434'), scale=3.0, axis=0):
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    w = t.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': 'XYZ'[axis]}, Scale=scale, Distortion=6.0, Detail=4.0)
    t.set(w, 'Vector', tc)
    nz = t.noise(tc, 60.0, 4.0)
    f = t.math('MULTIPLY', w.outputs['Fac'], t.maprange(nz.outputs[0], 0.3, 0.7, 0.7, 1.0))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.55)
    t.set(p, 'Base Color', t.mix(f, c1, c2))
    b = t.n('ShaderNodeBump', Strength=0.15, Distance=0.005); t.set(b, 'Height', f); t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def planks_mat(name='Planks', w=0.16):
    """floor boards along X: board index from y, per-board tint, dark seams"""
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    yb = t.math('DIVIDE', sp.outputs[1], w)
    fr = t.math('FRACT', yb)
    seam = t.math('MULTIPLY', t.maprange(fr, 0.0, 0.04), t.maprange(fr, 1.0, 0.96))
    idx = t.math('FLOOR', yb)
    wn = t.n('ShaderNodeTexWhiteNoise', {'noise_dimensions': '1D'}); t.set(wn, 'W', idx)
    grain = t.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': 'Y'}, Scale=6.0, Distortion=8.0, Detail=3.0)
    gx = t.n('ShaderNodeCombineXYZ'); t.set(gx, 0, sp.outputs[0]); t.set(gx, 1, t.math('ADD', sp.outputs[1], t.math('MULTIPLY', idx, 3.7)))
    t.set(grain, 'Vector', gx.outputs[0])
    base = t.mix(wn.outputs[0], rgb('3c2616'), rgb('6a4626'))
    col = t.mix(t.math('MULTIPLY', grain.outputs['Fac'], 0.5), base, rgb('2a1a10'))
    col = t.mix(seam, rgb('100a06'), col)
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.6)
    t.set(p, 'Base Color', col)
    b = t.n('ShaderNodeBump', Strength=0.4, Distance=0.004); t.set(b, 'Height', seam); t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def tower_mat(bands):
    """white-painted masonry with red bands (list of (z0, z1)), weathered streaks running down"""
    m, t = new_mat('TowerPaint')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    red = None
    for z0, z1 in bands:
        b = t.math('MULTIPLY', t.math('GREATER_THAN', sp.outputs[2], z0), t.math('LESS_THAN', sp.outputs[2], z1))
        red = b if red is None else t.math('MAXIMUM', red, b)
    col = t.mix(red, rgb('d9d4c8'), rgb('8e1f18'))
    st = t.n('ShaderNodeCombineXYZ'); t.set(st, 0, sp.outputs[0]); t.set(st, 1, sp.outputs[1]); t.set(st, 2, t.math('MULTIPLY', sp.outputs[2], 0.08))
    streak = t.maprange(t.noise(st.outputs[0], 3.0, 6.0, 0.6).outputs[0], 0.45, 0.75)
    col = t.mix(t.math('MULTIPLY', streak, 0.45), col, rgb('4a463c'))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.7)
    t.set(p, 'Base Color', col)
    b = t.n('ShaderNodeBump', Strength=0.25, Distance=0.02); t.set(b, 'Height', t.noise(tc, 25.0, 6.0, 0.6).outputs[0]); t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def glass_mat(name='Glass', rain=True, tint=(0.9, 0.95, 0.97)):
    """thin window glass: mostly see-through, Fresnel reflection; RAINT (s) slides drops and runnels down"""
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    lw = t.n('ShaderNodeLayerWeight', Blend=0.12)
    tr = t.n('ShaderNodeBsdfTransparent'); tr.inputs[0].default_value = tuple(tint) + (1,)
    gl = t.n('ShaderNodeBsdfGlossy', Roughness=0.02)
    mixs = t.n('ShaderNodeMixShader'); t.set(mixs, 0, t.math('ADD', 0.06, t.math('MULTIPLY', lw.outputs['Fresnel'], 0.8)))
    t.link(tr, mixs.inputs[1]); t.link(gl, mixs.inputs[2])
    if rain:
        rt = _val(t, 'RAINT', 0.0)
        sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
        q = t.n('ShaderNodeCombineXYZ')
        t.set(q, 0, t.math('MULTIPLY', sp.outputs[0], 1.0)); t.set(q, 1, t.math('MULTIPLY', sp.outputs[1], 1.0))
        t.set(q, 2, t.math('ADD', t.math('MULTIPLY', sp.outputs[2], 0.35), t.math('MULTIPLY', rt, 0.9)))
        vor = t.n('ShaderNodeTexVoronoi', {'feature': 'SMOOTH_F1'}, Scale=30.0); t.set(vor, 'Vector', q.outputs[0])
        drop = t.maprange(vor.outputs['Distance'], 0.18, 0.05)
        b = t.n('ShaderNodeBump', Strength=0.8, Distance=0.002); t.set(b, 'Height', drop)
        t.link(b, gl.inputs['Normal'])
        mx2 = t.n('ShaderNodeMixShader'); t.set(mx2, 0, t.math('MULTIPLY', drop, 0.35))
        gl2 = t.n('ShaderNodeBsdfGlossy', Roughness=0.15); t.link(b, gl2.inputs['Normal'])
        t.link(mixs, mx2.inputs[1]); t.link(gl2, mx2.inputs[2])
        mixs = mx2
    t.link(mixs, _out(t).inputs['Surface'])
    return m


def emit_mat(name, col, strength=1.0, node='EMIT'):
    m, t = new_mat(name)
    em = t.n('ShaderNodeEmission'); em.inputs[0].default_value = tuple(col[:3]) + (1,)
    t.set(em, 'Strength', _val(t, node, strength))
    t.link(em, _out(t).inputs['Surface'])
    return m


def fabric_plaid(name='Blanket'):
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    def stripes(c, period, width):
        return t.maprange(t.math('ABSOLUTE', t.math('SUBTRACT', t.math('FRACT', t.math('DIVIDE', c, period)), 0.5)), width, width - 0.04)
    a = stripes(sp.outputs[0], 0.16, 0.12); b = stripes(t.math('ADD', sp.outputs[1], sp.outputs[2]), 0.16, 0.12)
    a2 = stripes(sp.outputs[0], 0.16, 0.03); b2 = stripes(t.math('ADD', sp.outputs[1], sp.outputs[2]), 0.16, 0.03)
    col = t.mix(t.math('MULTIPLY', t.math('ADD', a, b), 0.5), rgb('5a1410'), rgb('1c2a1a'))
    col = t.mix(t.math('MAXIMUM', a2, b2), col, rgb('b08a3a'))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.9)
    t.set(p, 'Base Color', col)
    p.inputs['Sheen Weight'].default_value = 0.5
    bb = t.n('ShaderNodeBump', Strength=0.3, Distance=0.003); t.set(bb, 'Height', t.noise(tc, 400.0, 2.0).outputs[0]); t.link(bb, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def knit_mat(name='Knit', col=rgb('b8ab90')):
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    rib = t.math('ABSOLUTE', t.math('SINE', t.math('MULTIPLY', t.math('ADD', sp.outputs[0], sp.outputs[1]), 140.0)))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.95)
    t.set(p, 'Base Color', t.vmath('SCALE', tuple(col[:3]), scale=t.maprange(rib, 0, 1, 0.75, 1.0)))
    p.inputs['Sheen Weight'].default_value = 0.6
    b = t.n('ShaderNodeBump', Strength=0.5, Distance=0.004); t.set(b, 'Height', rib); t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def skin_mat(name='Skin'):
    m, t = new_mat(name)
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.5)
    t.set(p, 'Base Color', t.mix(t.maprange(t.noise(tc, 30.0, 4.0).outputs[0], 0.3, 0.7), rgb('8a7c74'), rgb('a0928a')))
    p.inputs['Subsurface Weight'].default_value = 0.05
    p.inputs['Subsurface Radius'].default_value = (0.006, 0.003, 0.002)
    b = t.n('ShaderNodeBump', Strength=0.25, Distance=0.001); t.set(b, 'Height', t.noise(tc, 300.0, 6.0).outputs[0]); t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def mug_mat():
    """white enamel tin mug with a blue rim and chips (object z: 0 base .. 0.095 rim)"""
    m, t = new_mat('Mug')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    rim = t.maprange(sp.outputs[2], 0.086, 0.09)
    chip = t.maprange(t.noise(tc, 60.0, 3.0).outputs[0], 0.68, 0.72)
    col = t.mix(rim, rgb('e8e6df'), rgb('1d3a6a'))
    col = t.mix(chip, col, rgb('15130f'))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.22)
    t.set(p, 'Base Color', col); t.set(p, 'Metallic', t.math('MULTIPLY', chip, 0.8))
    t.link(p, _out(t).inputs['Surface'])
    return m


def iron_mat(name='Iron', col=rgb('1d1c1a'), rust=0.35):
    return noisy(name, col, rgb('5a3420'), scale=8.0, rough=(0.45, 0.8), bump=0.25, bscale=60.0, metal=0.6 - 0.3 * rust)


def brass_mat(name='Brass'):
    return plain(name, rgb('b08a4a'), rough=0.28, metal=1.0, bump=0.05, bscale=80)


# ================================================================== exterior: headland
def ground_h(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    half = 15.0 + np.clip((x - 40.0) * 0.8, 0, 200)
    s = np.maximum(np.maximum(np.abs(y) - half, -x - 24.0), 0.0)
    P = np.stack([x * 0.05, y * 0.05, x * 0 + 1.3], -1)
    s = s + 3.0 * fbm(P * 1.6, 3)
    cliff = 1.0 - sstep(0.0, 9.0, s)
    top = ZB + 0.9 * fbm(np.stack([x * 0.03, y * 0.03, x * 0 + 7.0], -1), 3) + np.clip(x - 30, 0, None) * 0.06
    rock = 2.2 * ridged(np.stack([x * 0.11, y * 0.11, x * 0.0 + 3.0], -1), 4) * sstep(0.02, 0.4, cliff) * sstep(0.98, 0.7, cliff)
    h = lerp(-5.0, top, cliff) + rock
    r = np.hypot(x, y)
    return lerp(h, ZB, sstep(9.0, 4.5, r))


def terrain_mat():
    """grass on the flat top, wet dark rock on the faces, black and shiny near the water"""
    m, t = new_mat('Headland')
    geo = t.n('ShaderNodeNewGeometry')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    nz = t.n('ShaderNodeSeparateXYZ', Vector=geo.outputs['Normal']).outputs[2]
    z = t.n('ShaderNodeSeparateXYZ', Vector=geo.outputs['Position']).outputs[2]
    n1 = t.noise(tc, 0.6, 6.0, 0.6)
    flat = t.math('MULTIPLY', t.maprange(nz, 0.72, 0.9), t.maprange(z, ZB - 2.5, ZB - 1.0))
    grass = t.mix(t.maprange(n1.outputs[0], 0.35, 0.7), rgb('2a3318'), rgb('4a5228'))
    rock = t.mix(t.maprange(t.noise(tc, 2.0, 8.0, 0.65).outputs[0], 0.3, 0.7), rgb('1c1b19'), rgb('4a4640'))
    wet = t.maprange(z, 3.0, 0.4)
    rock = t.mix(wet, rock, rgb('0c0c0b'))
    col = t.mix(flat, rock, grass)
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', col)
    t.set(p, 'Roughness', t.math('ADD', t.math('MULTIPLY', t.maprange(flat, 0, 1, 0.75, 0.9), t.math('SUBTRACT', 1.0, wet)), t.math('MULTIPLY', wet, 0.22)))
    b = t.n('ShaderNodeBump', Strength=0.5, Distance=0.15); t.set(b, 'Height', t.noise(tc, 4.0, 10.0, 0.7).outputs[0]); t.link(b, p.inputs['Normal'])
    t.link(p, _out(t).inputs['Surface'])
    return m


def build_headland(coll, res=300, extent=((-90, 150), (-120, 120))):
    (x0, x1), (y0, y1) = extent
    xs = np.linspace(x0, x1, res); ys = np.linspace(y0, y1, res)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    Z = ground_h(X.ravel(), Y.ravel()).reshape(X.shape)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(res - 1), np.arange(res - 1), indexing='ij')
    a = (i * res + j).ravel()
    F = np.stack([a, a + res, a + res + 1, a + 1], -1)
    ob = mesh_obj('Headland', V, F, coll=coll, mats=[terrain_mat()])
    # boulders where the cliffs meet the sea
    rng = np.random.default_rng(3)
    rm = noisy('Boulder', rgb('141413'), rgb('3a3733'), 1.5, (0.3, 0.8), 0.6, 6.0)
    D, Fq, UVq = quadsphere(6)
    Vs, Fs, off = [], [], 0
    cand = V[(V[:, 2] > -1.5) & (V[:, 2] < 1.2) & (np.hypot(V[:, 0], V[:, 1]) < 70)]
    for p in cand[rng.choice(len(cand), size=min(70, len(cand)), replace=False)]:
        r = 0.8 + 2.4 * rng.random() ** 2
        v = D * (1 + 0.35 * fbm(D * 1.3 + rng.random() * 50, 3))[:, None] * np.array([1.0, 0.8 + 0.4 * rng.random(), 0.6 + 0.3 * rng.random()]) * r
        Vs.append(v + p + np.array([0, 0, -0.3 * r])); Fs.append(Fq + off); off += len(v)
    mesh_obj('Boulders', np.concatenate(Vs), np.concatenate(Fs), coll=coll, mats=[rm])
    return ob


# ================================================================== exterior: lighthouse, cottage, jetty
def lamp_mat(name='LampCore'):
    return emit_mat(name, (1.0, 0.86, 0.6), 0.0, 'LAMP')


def lens_mat():
    """Fresnel lens: clear glass with horizontal prism ridges catching the lamp"""
    m, t = new_mat('Lens')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    z = t.n('ShaderNodeSeparateXYZ', Vector=tc).outputs[2]
    rid = t.math('FRACT', t.math('MULTIPLY', z, 28.0))
    gl = t.n('ShaderNodeBsdfGlass', Roughness=0.03, IOR=1.5)
    b = t.n('ShaderNodeBump', Strength=1.0, Distance=0.01); t.set(b, 'Height', rid); t.link(b, gl.inputs['Normal'])
    t.link(gl, _out(t).inputs['Surface'])
    return m


def beam_mat():
    """additive light shaft: brightest along its axis, fading along its length; BEAM scales it"""
    m, t = new_mat('Beam')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    lw = t.n('ShaderNodeLayerWeight', Blend=0.5)
    core = t.math('POWER', t.math('SUBTRACT', 1.0, lw.outputs['Facing']), 2.0)      # bright along the axis, soft edges
    along = t.math('POWER', t.maprange(sp.outputs[2], 0.0, 140.0, 1.0, 0.0, smooth=False), 1.8)   # cone axis is local Z
    st = t.math('MULTIPLY', t.math('MULTIPLY', core, along), _val(t, 'BEAM', 0.0))
    em = t.n('ShaderNodeEmission'); em.inputs[0].default_value = (1.0, 0.9, 0.72, 1); t.set(em, 'Strength', st)
    tr = t.n('ShaderNodeBsdfTransparent')
    ad = t.n('ShaderNodeAddShader'); t.link(tr, ad.inputs[0]); t.link(em, ad.inputs[1])
    t.link(ad, _out(t).inputs['Surface'])
    m.cycles.emission_sampling = 'NONE'
    return m


def build_lighthouse(coll, z0=ZB, lit=True):
    """returns dict: beam_rig (empty to rotate), lamp material, lens object, window material"""
    H = TOWER_H
    out = {}
    bands = [(z0 + 4.0, z0 + 6.5), (z0 + 11.0, z0 + 13.5)]
    prof = [(1e-3, z0 - 1.0), (3.3, z0 - 1.0)] + [(3.2 - 0.8 * u ** 1.15, z0 + H * u) for u in np.linspace(0, 1, 18)] + [(1e-3, z0 + H)]
    lathe('Tower', prof, coll, [tower_mat(bands)], around=72)
    dark = plain('Recess', rgb('0e0c0a'), 0.8)
    box('Door', (0, -3.18, z0 + 1.1), (1.0, 0.18, 2.2), coll, [wood_mat('DoorWood', rgb('1e2a30'), rgb('2e3c44'), 8.0, 2)])
    for k, zz in enumerate((z0 + 5.2, z0 + 9.5)):
        r = 3.2 - 0.8 * ((zz - z0) / H) ** 1.15
        box(f'Win{k}', (0, -r - 0.02, zz), (0.55, 0.12, 0.9), coll, [dark])
    zz = z0 + 15.2; r = 3.2 - 0.8 * ((zz - z0) / H) ** 1.15
    out['watch_win'] = box('WatchWin', (0, -r - 0.02, zz), (0.7, 0.12, 1.0), coll, [emit_mat('WatchWinGlow', (1.0, 0.55, 0.25), 1.5, 'GLOW')])
    # gallery deck + railing
    lathe('Gallery', [(1e-3, z0 + H - 0.25), (3.55, z0 + H - 0.25), (3.6, z0 + H), (1e-3, z0 + H)], coll, [iron_mat('GalleryIron', rgb('20201e'))], around=72)
    iron = iron_mat('Rail', rgb('151514'), 0.5)
    posts = []
    for a in np.linspace(0, 2 * math.pi, 40, endpoint=False):
        p = np.array([3.45 * math.cos(a), 3.45 * math.sin(a)])
        posts.append(np.array([[p[0], p[1], z0 + H], [p[0], p[1], z0 + H + 1.05]]))
    V, F, off = [], [], 0
    for pp in posts:
        tv, tf, _, _ = tube(resample(pp, 3), np.full(3, 0.025), around=6)
        V.append(tv); F.append(tf + off); off += len(tv)
    mesh_obj('RailPosts', np.concatenate(V), np.concatenate(F), coll=coll, mats=[iron])
    for zz in (0.5, 1.05):
        tube_obj(f'Rail{zz}', ring_pts(3.45, z0 + H + zz, 80), 0.03, coll, [iron], 6, 160)
    # lantern: base wall, glazing, astragals, dome, vent ball, rod
    zl = z0 + H
    lathe('LanternBase', [(1e-3, zl), (2.15, zl), (2.15, zl + 1.0), (1e-3, zl + 1.0)], coll, [iron_mat('LanternRed', rgb('5a1410'), 0.25)], around=64)
    out['glass'] = lathe('LanternGlass', [(GLASS_R, zl + 1.0), (GLASS_R, zl + 3.4)], coll, [glass_mat('LanternGlassMat', rain=False)], around=64)
    frame = iron_mat('Astragal', rgb('111110'), 0.2)
    V, F, off = [], [], 0
    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
        p = np.array([2.02 * math.cos(a), 2.02 * math.sin(a)])
        tv, tf, _, _ = tube(resample([[p[0], p[1], zl + 1.0], [p[0], p[1], zl + 3.4]], 4), np.full(4, 0.035), around=6)
        V.append(tv); F.append(tf + off); off += len(tv)
    mesh_obj('Mullions', np.concatenate(V), np.concatenate(F), coll=coll, mats=[frame])
    for zz in (1.0, 2.2, 3.4):
        tube_obj(f'Astr{zz}', ring_pts(2.02, zl + zz, 64), 0.04, coll, [frame], 6, 128)
    dome = [(2.35, zl + 3.4), (2.3, zl + 3.55)] + [(2.25 * math.cos(a) + 0.05, zl + 3.55 + 1.3 * math.sin(a)) for a in np.linspace(0.05, math.pi / 2, 10)] + [(1e-3, zl + 4.9)]
    lathe('Dome', [(1e-3, zl + 3.4)] + dome, coll, [iron_mat('DomeMetal', rgb('1a1414'), 0.4)], around=64)
    D, Fq, UVq = quadsphere(6)
    mesh_obj('VentBall', D * 0.35 + np.array([0, 0, zl + 5.15]), Fq, UVq, coll=coll, mats=[frame])
    tube_obj('Rod', [[0, 0, zl + 5.4], [0, 0, zl + 6.6]], 0.03, coll, [frame], 6)
    # the lamp and its lens
    lm = lamp_mat(); out['lamp_mat'] = lm
    mesh_obj('LampCore', D * 0.22 + np.array([0, 0, zl + 2.0]), Fq, UVq, coll=coll, mats=[lm])
    out['lens'] = lathe('Lens', [(0.55, zl + 1.35), (0.68, zl + 2.0), (0.55, zl + 2.65)], coll, [lens_mat()], around=40)
    # beams: two opposite cones along +X / -X from the lamp, parented to a rig that turns about Z
    rig = empty('BeamRig', coll, (0, 0, zl + 2.0)); out['beam_rig'] = rig
    bm = beam_mat(); out['beam_mat'] = bm
    for k, s in enumerate((1, -1)):
        u = np.linspace(0, 1, 24)
        prof = [(0.25 + 9.0 * uu ** 1.1, 140.0 * uu) for uu in u]
        ob = lathe(f'Beam{k}', prof, coll, [bm], around=24)
        ob.rotation_euler = (0, math.pi / 2 * s, 0)
        ob.location = (0, 0, zl + 2.0)
        for v in ('visible_shadow', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter'):
            setattr(ob, v, False)
        parent(ob, rig)
        sl = bpy.data.lights.new(f'BeamSpot{k}', 'SPOT'); sl.energy = 0.0; sl.spot_size = math.radians(9); sl.spot_blend = 0.6
        sl.color = (1.0, 0.88, 0.7); sl.shadow_soft_size = 0.3
        so = bpy.data.objects.new(f'BeamSpot{k}', sl); coll.objects.link(so); so.location = (0, 0, zl + 2.0)
        so.rotation_euler = (0, -math.pi / 2 * s, 0); parent(so, rig)
        out.setdefault('spots', []).append(sl)
    return out


def build_cottage(coll, c=(7.5, -7.0), z0=ZB):
    cx, cy = c
    wall = noisy('Whitewash', rgb('cfcabd'), rgb('9a958a'), 3.0, (0.75, 0.9), 0.2, 20.0)
    box('CottageWalls', (cx, cy, z0 + 1.5), (6.0, 4.6, 3.4), coll, [wall])
    hx, hy = 3.3, 2.6
    V = np.array([[cx - hx, cy - hy, z0 + 3.2], [cx + hx, cy - hy, z0 + 3.2], [cx + hx, cy + hy, z0 + 3.2], [cx - hx, cy + hy, z0 + 3.2],
                  [cx - hx, cy, z0 + 5.0], [cx + hx, cy, z0 + 5.0]])
    F = np.array([[0, 1, 5, 4], [3, 4, 5, 2], [0, 4, 4, 3], [1, 2, 5, 5]])
    roof = mesh_obj('CottageRoof', V, F[:2], coll=coll, mats=[noisy('Slate', rgb('15171a'), rgb('2c3036'), 8.0, (0.4, 0.7), 0.4, 30.0)], smooth=False)
    mesh_obj('CottageGable', V, np.array([[0, 4, 3], [1, 2, 5]]), coll=coll, mats=[wall], smooth=False)
    box('Chimney', (cx + 2.2, cy, z0 + 5.0), (0.6, 0.6, 1.8), coll, [noisy('Brick', rgb('3a1c14'), rgb('6a3424'), 10.0, (0.7, 0.9), 0.4, 40.0)])
    glow = emit_mat('CottageWin', (1.0, 0.6, 0.3), 2.0, 'GLOW')
    for dx in (-1.5, 1.5):
        box(f'CottageWin{dx}', (cx + dx, cy - hy + 0.33, z0 + 1.8), (0.8, 0.08, 0.9), coll, [glow])
    return roof


def build_jetty(coll, base=(38.0, -23.0), length=13.0):
    st = noisy('JettyStone', rgb('2a2824'), rgb('5a554c'), 4.0, (0.6, 0.9), 0.5, 15.0)
    bx, by = base
    box('Jetty', (bx, by - length / 2, 0.7), (3.0, length, 2.6), coll, [st])
    box('JettyCap', (bx, by - length / 2, 2.05), (3.2, length + 0.2, 0.2), coll, [plain('JettyTop', rgb('3a3630'), 0.85, bump=0.3, bscale=20)])
    wood = wood_mat('Bollard', rgb('231a12'), rgb('3a2c1e'), 6.0, 2)
    for k in range(3):
        tube_obj(f'Bollard{k}', [[bx - 1.2, by - 3 - k * 4.5, 2.1], [bx - 1.2, by - 3 - k * 4.5, 2.6]], 0.12, coll, [wood], 10)
    return np.array([bx - 1.2, by - 7.5, 2.4])


# ================================================================== sea, sky, rain, lightning, boat
def ocean_mat():
    m, t = new_mat('Ocean')
    foam = t.n('ShaderNodeAttribute', {'attribute_name': 'foam'}).outputs['Fac']
    f = t.maprange(foam, 0.15, 0.7)
    lw = t.n('ShaderNodeLayerWeight', Blend=0.3)
    deep = t.mix(lw.outputs['Facing'], rgb('0a1a22'), rgb('0b1e24'))
    p = t.n('ShaderNodeBsdfPrincipled')
    t.set(p, 'Base Color', t.mix(f, deep, rgb('b8c2c4')))
    t.set(p, 'Roughness', t.maprange(f, 0, 1, 0.06, 0.6))
    p.inputs['Specular IOR Level'].default_value = 0.5
    t.link(p, _out(t).inputs['Surface'])
    return m


def build_ocean(coll, clip, storm=1.0, size=420.0, res=13, seed=1, loc=(0, 0, 0)):
    """Blender Ocean modifier (computed per frame on the farm, nothing to bake). storm 0 = dawn calm, 1 = gale"""
    me = bpy.data.meshes.new('Sea'); ob = bpy.data.objects.new('Sea', me); coll.objects.link(ob)
    md = ob.modifiers.new('Ocean', 'OCEAN')
    md.geometry_mode = 'GENERATE'; md.spatial_size = int(size / 3); md.repeat_x = 3; md.repeat_y = 3
    md.resolution = res; md.viewport_resolution = 6
    md.wave_scale = lerp(0.35, 2.6, storm); md.choppiness = lerp(0.6, 1.7, storm); md.wind_velocity = lerp(6, 26, storm)
    md.wave_scale_min = 0.02; md.wave_alignment = lerp(0.2, 0.55, storm); md.wave_direction = math.radians(120)
    md.random_seed = seed; md.depth = 60
    md.use_normals = True; md.use_foam = True; md.foam_layer_name = 'foam'; md.foam_coverage = lerp(-0.3, 0.35, storm)
    ob.data.materials.append(ocean_mat())
    ob.location = (loc[0] - size / 2, loc[1] - size / 2, loc[2])
    bake(ob, 'modifiers["Ocean"].time', clip.bf, clip.t * lerp(0.6, 1.0, storm) + 10.0)
    ob.cycles.use_motion_blur = False
    return ob


def storm_world(sc):
    """dark rolling cloud sky; FLASH (0..1) lights the clouds from within; CLOUDT moves them"""
    w = bpy.data.worlds.new('Storm'); sc.world = w; w.use_nodes = True
    t = NT(w.node_tree); w.node_tree.nodes.clear()
    out = t.n('ShaderNodeOutputWorld')
    geo = t.n('ShaderNodeNewGeometry')
    d = t.vmath('SCALE', geo.outputs['Incoming'], scale=-1.0)
    z = t.n('ShaderNodeSeparateXYZ', Vector=d).outputs[2]
    ct = _val(t, 'CLOUDT', 0.0)
    nz = t.n('ShaderNodeTexNoise', {'noise_dimensions': '4D'}, Scale=2.2, Detail=10.0, Roughness=0.62)
    t.set(nz, 'Vector', t.vmath('ADD', d, (0.0, 0.0, 0.0))); t.set(nz, 'W', ct)
    cl = t.maprange(nz.outputs[0], 0.38, 0.72)
    sky = t.mix(t.math('POWER', t.math('MAXIMUM', z, 0.0), 0.5), rgb('2c3644'), rgb('10151d'))
    sky = t.mix(cl, sky, rgb('46505e'))
    fl = _val(t, 'FLASH', 0.0)
    flash = t.vmath('SCALE', t.vmath('SCALE', (0.55, 0.62, 0.85), scale=t.math('ADD', 0.35, cl)), scale=t.math('MULTIPLY', fl, 6.0))
    sky = t.vmath('ADD', sky, flash)
    below = t.maprange(z, 0.0, -0.1)
    sky = t.mix(below, sky, rgb('05070a'))
    b = t.n('ShaderNodeBackground'); b.name = 'BG'; t.set(b, 'Color', sky); b.inputs['Strength'].default_value = 1.0
    t.link(b, out.inputs['Surface'])
    return w


def dawn_world(sc, sun_dir):
    w = bpy.data.worlds.new('Dawn'); sc.world = w; w.use_nodes = True
    t = NT(w.node_tree); w.node_tree.nodes.clear()
    out = t.n('ShaderNodeOutputWorld')
    geo = t.n('ShaderNodeNewGeometry')
    d = t.vmath('SCALE', geo.outputs['Incoming'], scale=-1.0)
    z = t.n('ShaderNodeSeparateXYZ', Vector=d).outputs[2]
    sky = t.mix(t.math('POWER', t.math('MAXIMUM', z, 0.0), 0.45), rgb('f0a08a'), rgb('5a78a8'))
    mu = t.math('MAXIMUM', t.vmath('DOT_PRODUCT', d, tuple(unit(np.asarray(sun_dir, float)))), 0.0)
    glow = t.vmath('SCALE', (1.0, 0.62, 0.38), scale=t.math('ADD', t.math('POWER', mu, 6.0), t.math('MULTIPLY', t.math('POWER', mu, 80.0), 4.0)))
    sky = t.vmath('ADD', sky, glow)
    nz = t.noise(d, 3.0, 6.0, 0.6)
    wisp = t.math('MULTIPLY', t.maprange(nz.outputs[0], 0.55, 0.75), t.maprange(z, 0.02, 0.3))
    sky = t.mix(t.math('MULTIPLY', wisp, 0.6), sky, rgb('f6b49a'))
    below = t.maprange(z, 0.0, -0.1)
    sky = t.mix(below, sky, rgb('3a3440'))
    b = t.n('ShaderNodeBackground'); t.set(b, 'Color', sky); b.inputs['Strength'].default_value = 1.0
    t.link(b, out.inputs['Surface'])
    return w


def rain_mat():
    m, t = new_mat('Rain')
    tr = t.n('ShaderNodeBsdfTransparent')
    gl = t.n('ShaderNodeBsdfGlossy', Roughness=0.1)
    em = t.n('ShaderNodeEmission'); em.inputs[0].default_value = (0.75, 0.82, 0.95, 1); t.set(em, 'Strength', _val(t, 'RAINGLOW', 0.016))
    mx = t.n('ShaderNodeMixShader'); mx.inputs[0].default_value = 0.18
    t.link(tr, mx.inputs[1]); t.link(gl, mx.inputs[2])
    ad = t.n('ShaderNodeAddShader'); t.link(mx, ad.inputs[0]); t.link(em, ad.inputs[1])
    t.link(ad, _out(t).inputs['Surface'])
    m.cycles.emission_sampling = 'NONE'
    return m


def rain_proto(L=0.35, w=0.0012):
    V = np.array([[-w, 0, 0], [w, 0, 0], [w, 0, L], [-w, 0, L], [0, -w, 0], [0, w, 0], [0, w, L], [0, -w, L]])
    return V, np.array([[0, 1, 2, 3], [4, 5, 6, 7]])


def build_fall(coll, name, n, box_min, box_max, rmin, rmax, proto, mat, seed=1, spin=0.0, align=None):
    """n points in a box moved by the animated OffX/Y/Z + wobble, wrapped back into the box (from First Snow).
    align: a fixed rotation (euler) for every instance (rain leans with the wind) instead of tumbling."""
    rng = np.random.default_rng(seed)
    bmin, bmax = np.array(box_min, float), np.array(box_max, float)
    P = bmin + rng.random((n, 3)) * (bmax - bmin)
    me = bpy.data.meshes.new(name); me.vertices.add(n)
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    point_attr(me, 'sz', rmin + (rmax - rmin) * rng.random(n) ** 2.2)
    point_attr(me, 'sp', 0.8 + 0.4 * rng.random(n))
    point_attr(me, 'pick', rng.random(n))
    ph = rng.random((n, 3)) * 6.28
    point_attr(me, 'ph', ph, 'FLOAT_VECTOR')
    rot = np.tile(np.asarray(align, float), (n, 1)) if align is not None else ph
    point_attr(me, 'rot', rot, 'FLOAT_VECTOR')
    point_attr(me, 'rate', rng.normal(size=(n, 3)), 'FLOAT_VECTOR')
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    pc = bpy.data.collections.new(name + '_PROTO')
    V, F = proto
    pr = mesh_obj(name + '_proto', V, F, None, coll=pc, mats=[mat], smooth=False)
    ng = bpy.data.node_groups.new(name + 'GN', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for nm in ('OffX', 'OffY', 'OffZ', 'Turb', 'Time', 'Amount', 'Spin'):
        ng.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocketFloat')
    t = NT(ng); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')

    def named(nm, typ='FLOAT'):
        nd = t.n('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = nm
        return nd.outputs['Attribute']
    pos = t.n('GeometryNodeInputPosition').outputs[0]
    cb = t.n('ShaderNodeCombineXYZ')
    for i, nm in enumerate(('OffX', 'OffY', 'OffZ')): t.set(cb, i, gi.outputs[nm])
    mv = t.vmath('SCALE', cb.outputs[0], scale=named('sp'))
    phn = named('ph', 'FLOAT_VECTOR')
    tt = t.n('ShaderNodeCombineXYZ')
    t.set(tt, 0, t.math('MULTIPLY', gi.outputs['Time'], 1.7)); t.set(tt, 1, t.math('MULTIPLY', gi.outputs['Time'], 1.3)); t.set(tt, 2, t.math('MULTIPLY', gi.outputs['Time'], 2.1))
    wob = t.vmath('SCALE', t.vmath('SINE', t.vmath('ADD', phn, tt.outputs[0])), scale=gi.outputs['Turb'])
    q = t.vmath('ADD', t.vmath('ADD', pos, mv), wob)
    size = bmax - bmin
    wr = t.n('ShaderNodeVectorMath', {'operation': 'WRAP'})
    t.set(wr, 0, t.vmath('SUBTRACT', q, tuple(bmin))); wr.inputs[1].default_value = tuple(size); wr.inputs[2].default_value = (0, 0, 0)
    final = t.vmath('ADD', wr.outputs[0], tuple(bmin))
    nrm = t.vmath('DIVIDE', wr.outputs[0], tuple(size))
    sp = t.n('ShaderNodeSeparateXYZ'); t.set(sp, 0, nrm)
    fade = None
    for i in range(3):
        c = sp.outputs[i]
        f = t.math('MULTIPLY', t.math('MULTIPLY', t.math('MULTIPLY', c, t.math('SUBTRACT', 1.0, c)), 4.0), 9.0, clamp=True)
        fade = f if fade is None else t.math('MULTIPLY', fade, f)
    show = t.math('LESS_THAN', named('pick'), gi.outputs['Amount'])
    sps = t.n('GeometryNodeSetPosition'); t.link(gi.outputs[0], sps.inputs[0]); t.link(final, sps.inputs['Position'])
    mp = t.n('GeometryNodeMeshToPoints'); t.link(sps.outputs[0], mp.inputs[0])
    oi = t.n('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = pr
    ip = t.n('GeometryNodeInstanceOnPoints')
    t.link(mp.outputs[0], ip.inputs['Points']); t.link(oi.outputs['Geometry'], ip.inputs['Instance'])
    rot = t.vmath('ADD', named('rot', 'FLOAT_VECTOR'), t.vmath('SCALE', named('rate', 'FLOAT_VECTOR'), scale=t.math('MULTIPLY', gi.outputs['Time'], gi.outputs['Spin'])))
    t.link(rot, ip.inputs['Rotation'])
    t.link(t.math('MULTIPLY', t.math('MULTIPLY', named('sz'), fade), show), ip.inputs['Scale'])
    t.link(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('gn', 'NODES'); md.node_group = ng
    ob['ids'] = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, 'in_out', '') == 'INPUT' and it.name != 'Geometry'}
    return ob


def animate_fall(ob, clip, vel, turb, amount=1.0, spin=0.0):
    ids = ob['ids'].to_dict()
    off = np.cumsum(np.asarray(vel, float), 0) / 24.0
    off -= off[PAD]
    for j, nm in enumerate(('OffX', 'OffY', 'OffZ')):
        bake(ob, f'modifiers["gn"]["{ids[nm]}"]', clip.bf, off[:, j])
    for nm, v in (('Turb', turb), ('Amount', amount), ('Spin', spin)):
        bake(ob, f'modifiers["gn"]["{ids[nm]}"]', clip.bf, np.broadcast_to(np.asarray(v, float), (clip.n,)))
    bake(ob, f'modifiers["gn"]["{ids["Time"]}"]', clip.bf, clip.t)


def rain(coll, clip, n, box_min, box_max, vel=(-3.0, 2.0, -11.0), amount=1.0, seed=5, L=0.35):
    """wind-blown rain: streaks lean along their velocity; motion blur stretches them further"""
    v = np.asarray(vel, float)
    tilt = math.atan2(math.hypot(v[0], v[1]), -v[2]); head = math.atan2(v[1], v[0])
    # instance points along +Z; tilt it so +Z points back along -velocity
    align = (Matrix.Rotation(head, 3, 'Z') @ Matrix.Rotation(-tilt, 3, 'Y')).to_euler()
    ob = build_fall(coll, 'Rain', n, box_min, box_max, 0.8, 1.2, rain_proto(L), rain_mat(), seed, 0.0, tuple(align))
    animate_fall(ob, clip, np.tile(v, (clip.n, 1)), 0.02, amount, 0.0)
    return ob


def bolt(coll, start, end, seed=0, r=0.35, branches=3):
    """a jagged lightning bolt (and a few forks) as one emissive tube mesh; strength via node BOLT"""
    rng = np.random.default_rng(seed)
    m = emit_mat('Bolt%d' % seed, (0.75, 0.82, 1.0), 0.0, 'BOLT')
    def zig(a, b, n, amp):
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = np.linspace(0, 1, n)[:, None]
        P = a + (b - a) * u
        d = unit(b - a); s1 = unit(np.cross(d, [0, 0, 1]) + 1e-6); s2 = np.cross(d, s1)
        off = np.cumsum(rng.normal(size=(n, 2)), 0); off -= u * off[-1]
        return P + (off[:, :1] * s1 + off[:, 1:] * s2) * amp
    main = zig(start, end, 40, np.linalg.norm(np.asarray(end) - np.asarray(start)) * 0.012)
    paths = [(main, r)]
    for k in range(branches):
        i = rng.integers(8, 30)
        a = main[i]; b = a + np.array([rng.normal() * 25, rng.normal() * 25, -30 - 30 * rng.random()])
        paths.append((zig(a, b, 18, 0.6), r * 0.5))
    V, F, off = [], [], 0
    for P, rr in paths:
        tv, tf, _, _ = tube(P, np.linspace(rr, rr * 0.4, len(P)), around=6)
        V.append(tv); F.append(tf + off); off += len(tv)
    ob = mesh_obj('Bolt%d' % seed, np.concatenate(V), np.concatenate(F), coll=coll, mats=[m])
    ob.cycles.use_motion_blur = False
    for v in ('visible_shadow',):
        setattr(ob, v, False)
    return ob


def flash_curve(clip, frames, strength=1.0):
    """lightning flicker: each strike = a bright double pulse with a fast decay"""
    f = clip.f; out = np.zeros(clip.n)
    for f0 in frames:
        for dt, a in ((0, 1.0), (2.2, 0.75), (4.0, 0.35)):
            x = f - (f0 + dt)
            out = np.maximum(out, a * np.where(x >= 0, np.exp(-x / 1.1), 0) * (x > -0.5))
    return out * strength


def hull_sdf(p):
    """fishing-boat hull 7.2 m along local +X (bow), beam 2.5, deck at z = 0.9, keel below 0"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u = np.clip((x + 3.6) / 7.2, 0, 1)
    halfb = 1.25 * np.sqrt(np.clip(np.sin(math.pi * np.clip(u * 0.92 + 0.04, 0, 1)), 0, 1)) * np.where(u < 0.15, 0.8 + 1.33 * u, 1.0)
    bottom = -0.9 * (1 - (y / np.maximum(halfb, 1e-3)) ** 2).clip(0) ** 0.7 + 0.25 * u ** 3
    d_side = np.abs(y) - halfb
    d_bot = bottom - z
    d_top = z - (0.9 + 0.35 * u ** 2.5)
    d_len = np.abs(x) - 3.6
    return np.maximum.reduce([d_side, d_bot, d_top, d_len]) * 0.7


def build_boat(coll):
    rig = empty('Boat', coll)
    paint_m, t = new_mat('Hull')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    z = t.n('ShaderNodeSeparateXYZ', Vector=tc).outputs[2]
    col = t.mix(t.maprange(z, 0.05, 0.12), rgb('6a1812'), rgb('d8d2c4'))
    col = t.mix(t.maprange(z, 0.78, 0.82), col, rgb('1a3a5a'))
    col = t.mix(t.maprange(t.noise(tc, 6.0, 6.0).outputs[0], 0.55, 0.75), col, rgb('3a2e24'))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.45); t.set(p, 'Base Color', col); t.link(p, _out(t).inputs['Surface'])
    hull = sdf_obj('Hull', hull_sdf, (0.0, 0.0, 0.3), coll, [paint_m], n=36, rmax=6.0, relax=16)
    parent(hull, rig)
    house = box('Wheelhouse', (-1.2, 0, 1.75), (1.6, 1.5, 1.6), coll, [plain('HouseWhite', rgb('c8c2b4'), 0.6)])
    parent(house, rig)
    glow = emit_mat('WheelhouseGlow', (1.0, 0.62, 0.3), 3.0, 'GLOW')
    for dy in (-0.76, 0.76):
        parent(box(f'HouseWin{dy}', (-1.0, dy, 2.0), (0.9, 0.04, 0.5), coll, [glow]), rig)
    parent(box('HouseWinF', (-0.39, 0, 2.0), (0.04, 1.1, 0.5), coll, [glow]), rig)
    parent(box('HouseRoof', (-1.2, 0, 2.6), (1.8, 1.7, 0.1), coll, [plain('Tar', rgb('151515'), 0.7)]), rig)
    mast = tube_obj('Mast', [[0.6, 0, 0.9], [0.6, 0, 5.0]], 0.07, coll, [wood_mat('MastWood')], 8)
    parent(mast, rig)
    D, Fq, UVq = quadsphere(5)
    lan = mesh_obj('BoatLantern', D * 0.12 + np.array([0.6, 0, 4.4]), Fq, UVq, coll=coll, mats=[emit_mat('BoatLamp', (1.0, 0.8, 0.5), 25.0, 'GLOW')])
    parent(lan, rig)
    l = bpy.data.lights.new('BoatLight', 'POINT'); l.energy = 60; l.color = (1.0, 0.75, 0.45); l.shadow_soft_size = 0.1
    lo = bpy.data.objects.new('BoatLight', l); coll.objects.link(lo); lo.location = (0.6, 0, 4.25); parent(lo, rig)
    return rig


def boat_motion(clip, path, storm=1.0, seed=0):
    """path: N x 4 (x, y, z, heading deg) over clip.bf -> loc (N x 3), rot (N x 3 radians) with heave / pitch / roll"""
    t = clip.t; r = np.random.default_rng(seed); ph = r.random(4) * 6.28
    heave = storm * (0.9 * np.sin(2 * math.pi * 0.16 * t + ph[0]) + 0.4 * np.sin(2 * math.pi * 0.31 * t + ph[1]))
    pitch = storm * (11 * np.sin(2 * math.pi * 0.16 * t + ph[0] + 1.2) + 4 * np.sin(2 * math.pi * 0.43 * t + ph[2]))
    roll = storm * (14 * np.sin(2 * math.pi * 0.12 * t + ph[3]) + 5 * np.sin(2 * math.pi * 0.37 * t + ph[1]))
    loc = path[:, :3] + np.stack([0 * t, 0 * t, heave], -1)
    rot = np.radians(np.stack([roll, pitch, path[:, 3]], -1))
    return loc, rot


# ================================================================== interior: watch room + lantern room
def build_interior(coll, storm=True):
    """returns dict of handles: lamp_mat, lens, lever, stove glow, window glass mat, hatch light, beam lights"""
    out = {}
    R = 2.4
    plaster = noisy('Plaster', rgb('b9b2a2'), rgb('8a8170'), 2.5, (0.8, 0.95), 0.35, 12.0)
    # watch room: wall, floor, ceiling (with the hatch hole)
    lathe('WatchWall', [(R, -0.05), (R, ZL)], coll, [plaster], around=72)
    lathe('WatchFloor', [(1e-3, 0.0), (R + 0.05, 0.0)], coll, [planks_mat()], around=72)
    beams = wood_mat('Beams', rgb('2a1c12'), rgb('3e2a1a'), 2.0)
    # ceiling = underside of the lantern floor, a ring of boards with a square hole at HATCH
    hx, hy = HATCH
    res = 80
    xs = np.linspace(-R, R, res); X, Y = np.meshgrid(xs, xs, indexing='ij')
    inside = (X ** 2 + Y ** 2 <= (R + 0.05) ** 2) & ~((np.abs(X - hx) < HATCH_HALF) & (np.abs(Y - hy) < HATCH_HALF))
    V = np.stack([X, Y, np.full_like(X, ZL - 0.02)], -1).reshape(-1, 3)
    F = []
    for i in range(res - 1):
        for j in range(res - 1):
            if inside[i, j] and inside[i + 1, j] and inside[i, j + 1] and inside[i + 1, j + 1]:
                a = i * res + j; F.append([a, a + 1, a + res + 1, a + res])
    ceil = mesh_obj('Ceiling', V, np.array(F), coll=coll, mats=[beams], smooth=False)
    Vt = V.copy(); Vt[:, 2] = ZL
    mesh_obj('LanternFloor', Vt, np.array(F)[:, ::-1], coll=coll, mats=[iron_mat('FloorPlate', rgb('24221f'), 0.25)], smooth=False)
    for k in range(-2, 3):
        if abs(k * 0.9 - hy) < HATCH_HALF + 0.1: continue
        box(f'Joist{k}', (0, k * 0.9, ZL - 0.12), (2 * math.sqrt(max(R * R - (k * 0.9) ** 2, 0.1)), 0.14, 0.2), coll, [beams])
    # hatch frame + ladder
    for dx, dy, sx, sy in ((0, -1, 2, 0.08), (0, 1, 2, 0.08), (-1, 0, 0.08, 2), (1, 0, 0.08, 2)):
        box(f'HatchRim{dx}{dy}', (hx + dx * HATCH_HALF, hy + dy * HATCH_HALF, ZL - 0.05), (sx * HATCH_HALF + 0.08, sy * HATCH_HALF + 0.08 if sy < 1 else 2 * HATCH_HALF + 0.08, 0.14), coll, [beams])
    lad = wood_mat('Ladder', rgb('3a2818'), rgb('5a4028'), 5.0, 2)
    lx = hx - HATCH_HALF + 0.05
    for dy in (-0.22, 0.22):
        tube_obj(f'LadderRail{dy}', [[lx - 0.55, hy + dy, 0.0], [lx, hy + dy, ZL + 0.05]], 0.025, coll, [lad], 6)
    for k in range(1, 10):
        u = k / 10
        tube_obj(f'Rung{k}', [[lx - 0.55 * (1 - u), hy - 0.22, ZL * u], [lx - 0.55 * (1 - u), hy + 0.22, ZL * u]], 0.016, coll, [lad], 6)
    # window (seaward, -Y): deep reveal, rain glass, dark storm beyond; a cool light outside for lightning
    wa = -math.pi / 2
    wx, wy = R * math.cos(wa), R * math.sin(wa)
    box('WinReveal', (wx, wy + 0.02, 1.45), (0.9, 0.5, 1.3), coll, [plain('RevealDark', rgb('2a2620'), 0.9)])
    out['win_glass'] = box('WinGlass', (wx, wy + 0.05, 1.45), (0.8, 0.02, 1.15), coll, [glass_mat('WindowGlass', rain=storm)])
    box('WinSill', (wx, wy + 0.18, 0.86), (1.0, 0.32, 0.06), coll, [wood_mat('Sill')])
    for dx in (-0.2, 0.2):
        box(f'WinBar{dx}', (wx + dx, wy + 0.04, 1.45), (0.03, 0.04, 1.15), coll, [plain('WinFrame', rgb('d8d2c4'), 0.6)])
    box('WinBarH', (wx, wy + 0.04, 1.6), (0.8, 0.04, 0.03), coll, [plain('WinFrame2', rgb('d8d2c4'), 0.6)])
    box('WinOutside', (wx, wy - 0.6, 1.45), (3.0, 0.05, 2.5), coll, [emit_mat('NightOutside', (0.05, 0.06, 0.09), 0.4, 'FLASHOUT')])
    fl = bpy.data.lights.new('LightningWin', 'AREA'); fl.energy = 0.0; fl.size = 1.2; fl.color = (0.72, 0.8, 1.0)
    fo = bpy.data.objects.new('LightningWin', fl); coll.objects.link(fo); fo.location = (wx, wy - 0.35, 1.7)
    fo.rotation_euler = (Vector((0, 0, 0.9)) - Vector(fo.location)).to_track_quat('-Z', 'Y').to_euler()
    out['lightning_win'] = fl
    # stove (+X wall) with a glowing door, pipe up into the ceiling
    sx, sy = 1.75, 0.55
    iron = iron_mat('StoveIron', rgb('121110'), 0.3)
    lathe('Stove', [(1e-3, 0.12), (0.27, 0.12), (0.27, 0.75), (0.24, 0.8), (1e-3, 0.8)], coll, [iron], 32, loc=(sx, sy, 0))
    for a in np.linspace(0, 2 * math.pi, 4, endpoint=False):
        tube_obj(f'StoveLeg{a:.1f}', [[sx + 0.2 * math.cos(a), sy + 0.2 * math.sin(a), 0], [sx + 0.2 * math.cos(a), sy + 0.2 * math.sin(a), 0.13]], 0.02, coll, [iron], 6)
    tube_obj('StovePipe', [[sx, sy, 0.8], [sx, sy, 1.9], [sx + 0.25, sy, 2.3], [sx + 0.45, sy, ZL]], 0.07, coll, [iron], 10)
    gm = emit_mat('StoveGlow', (1.0, 0.38, 0.08), 6.0, 'GLOW'); out['stove_mat'] = gm
    box('StoveDoor', (sx - 0.262, sy, 0.42), (0.02, 0.2, 0.09), coll, [gm])
    sl = bpy.data.lights.new('StoveLight', 'POINT'); sl.energy = 60; sl.color = (1.0, 0.45, 0.15); sl.shadow_soft_size = 0.15
    so = bpy.data.objects.new('StoveLight', sl); coll.objects.link(so); so.location = (sx - 0.35, sy, 0.42)
    out['stove_light'] = sl
    # a little oil lamp on a wall shelf (warm fill)
    shelf = wood_mat('Shelf')
    box('Shelf', (1.25, -1.9, 1.5), (0.8, 0.22, 0.04), coll, [shelf])
    D, Fq, UVq = quadsphere(5)
    mesh_obj('OilLampGlass', D * np.array([0.05, 0.05, 0.08]) + np.array([1.1, -1.85, 1.62]), Fq, UVq, coll=coll, mats=[emit_mat('OilFlame', (1.0, 0.6, 0.25), 3.0, 'GLOW')])
    ol = bpy.data.lights.new('OilLamp', 'POINT'); ol.energy = 14; ol.color = (1.0, 0.62, 0.3); ol.shadow_soft_size = 0.05
    oo = bpy.data.objects.new('OilLamp', ol); coll.objects.link(oo); oo.location = (1.1, -1.75, 1.66)
    for k, c in enumerate((rgb('3a2a1a'), rgb('5a3a24'), rgb('283038'))):
        box(f'Book{k}', (1.4 + k * 0.05, -1.92, 1.6), (0.04, 0.16, 0.2 - 0.02 * k), coll, [plain(f'BookC{k}', c, 0.8)])
    lathe('Rug', [(1e-3, 0.004), (0.85, 0.004)], coll, [fabric_plaid('Rug')], 48, loc=(0.2, -0.3, 0))
    # lantern room: parapet, ledge (the cat's spot), glazing, roof, lamp pedestal, lens, lever
    rl = GLASS_R
    lathe('Parapet', [(rl + 0.06, ZL), (rl + 0.06, LEDGE_Z)], coll, [iron_mat('ParapetIron', rgb('2e1a14'), 0.4)], 72)
    lathe('Ledge', [(rl - 0.36, LEDGE_Z - 0.04), (rl - 0.36, LEDGE_Z), (rl + 0.08, LEDGE_Z), (rl + 0.08, LEDGE_Z - 0.04)], coll, [wood_mat('LedgeWood', rgb('3a2a1c'), rgb('5a4430'), 4.0)], 72)
    lathe('LedgeFront', [(rl - 0.36, ZL), (rl - 0.36, LEDGE_Z - 0.04)], coll, [iron_mat('LedgeIron', rgb('241c18'), 0.3)], 72)
    gm2 = glass_mat('LanternGlassIn', rain=storm); out['glass_mat'] = gm2
    lathe('GlassIn', [(rl, LEDGE_Z), (rl, ZL + 3.2)], coll, [gm2], 72)
    fr = iron_mat('AstragalIn', rgb('111110'), 0.2)
    V, F, off = [], [], 0
    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False) + math.pi / 12:
        p = np.array([(rl + 0.01) * math.cos(a), (rl + 0.01) * math.sin(a)])
        tv, tf, _, _ = tube(resample([[p[0], p[1], LEDGE_Z], [p[0], p[1], ZL + 3.2]], 4), np.full(4, 0.03), around=6)
        V.append(tv); F.append(tf + off); off += len(tv)
    mesh_obj('MullionsIn', np.concatenate(V), np.concatenate(F), coll=coll, mats=[fr])
    tube_obj('AstrMid', ring_pts(rl + 0.01, ZL + 2.1, 72), 0.03, coll, [fr], 6, 144)
    lathe('RoofIn', [(rl + 0.1, ZL + 3.2), (0.25, ZL + 4.4), (1e-3, ZL + 4.45)], coll, [iron_mat('RoofIron', rgb('161412'), 0.3)], 72)
    # outside the glass: the gallery rail and the storm (the world sky shows through)
    rail = iron_mat('RailOut', rgb('101010'), 0.4)
    for zz in (ZL + 0.55, ZL + 1.05):
        tube_obj(f'RailOut{zz}', ring_pts(3.3, zz, 80), 0.03, coll, [rail], 6, 160)
    lathe('GalleryOut', [(rl + 0.1, ZL - 0.05), (3.6, ZL - 0.05)], coll, [iron_mat('GalleryOutIron', rgb('1a1a18'), 0.4)], 72)
    # the lamp
    ped = iron_mat('Pedestal', rgb('1e2a22'), 0.2)
    lathe('Pedestal', [(1e-3, ZL), (0.42, ZL), (0.38, ZL + 0.1), (0.3, ZL + 0.85), (0.4, ZL + 0.9), (1e-3, ZL + 0.92)], coll, [ped], 40)
    brass = brass_mat()
    lm = emit_mat('LampCoreIn', (1.0, 0.88, 0.64), 0.0, 'LAMP'); out['lamp_mat'] = lm
    mesh_obj('LampCoreIn', D * 0.07 + np.array([0, 0, ZL + 1.55]), Fq, UVq, coll=coll, mats=[lm])
    lens = lathe('LensIn', [(1e-3, ZL + 0.95), (0.5, ZL + 0.98), (0.6, ZL + 1.55), (0.5, ZL + 2.12), (1e-3, ZL + 2.15)], coll, [lens_mat()], 40)
    out['lens'] = lens
    for zz in (ZL + 0.95, ZL + 1.55, ZL + 2.15):
        tube_obj(f'LensBand{zz:.2f}', ring_pts(0.6 if zz == ZL + 1.55 else 0.5, zz, 48), 0.015, coll, [brass], 6, 96)
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        tube_obj(f'LensRib{a:.2f}', [[0.5 * math.cos(a), 0.5 * math.sin(a), ZL + 0.95], [0.61 * math.cos(a), 0.61 * math.sin(a), ZL + 1.55], [0.5 * math.cos(a), 0.5 * math.sin(a), ZL + 2.15]], 0.012, coll, [brass], 6, 12)
    # the lever on the pedestal (pivot at its foot, handle up; the shots rotate it about local X)
    lev = empty('LeverPivot', coll, (0.0, -0.34, ZL + 0.55)); out['lever'] = lev
    rod = tube_obj('LeverRod', [[0, -0.34, ZL + 0.55], [0, -0.46, ZL + 0.95]], 0.016, coll, [brass], 8)
    knob = mesh_obj('LeverKnob', D * 0.035 + np.array([0, -0.46, ZL + 0.97]), Fq, UVq, coll=coll, mats=[plain('KnobBlack', rgb('0a0908'), 0.4)])
    parent(rod, lev); parent(knob, lev)
    # lamp light: a soft core light + two beam spots turning with the lens
    cl = bpy.data.lights.new('LampGlow', 'POINT'); cl.energy = 0.0; cl.color = (1.0, 0.85, 0.6); cl.shadow_soft_size = 0.35
    co = bpy.data.objects.new('LampGlow', cl); coll.objects.link(co); co.location = (0, 0, ZL + 1.55); out['lamp_light'] = cl
    co.visible_camera = False; co.visible_transmission = False   # light the room, never seen as a disc
    rig = empty('LensRig', coll, (0, 0, ZL + 1.55)); out['lens_rig'] = rig
    parent(lens, rig)
    for k, s in enumerate((1, -1)):
        sl = bpy.data.lights.new(f'LensSpot{k}', 'SPOT'); sl.energy = 0.0; sl.spot_size = math.radians(22); sl.spot_blend = 0.8
        sl.color = (1.0, 0.88, 0.66); sl.shadow_soft_size = 0.3
        so = bpy.data.objects.new(f'LensSpot{k}', sl); coll.objects.link(so); so.location = (0, 0, ZL + 1.55)
        so.rotation_euler = (0, -math.pi / 2 * s, 0); parent(so, rig)
        out.setdefault('lens_spots', []).append(sl)
    # light falling through the hatch from the lamp above (switched with the lamp)
    hl = bpy.data.lights.new('HatchLight', 'AREA'); hl.energy = 0.0; hl.size = 0.7; hl.color = (1.0, 0.86, 0.62)
    ho = bpy.data.objects.new('HatchLight', hl); coll.objects.link(ho); ho.location = (hx, hy, ZL + 0.1)
    out['hatch_light'] = hl
    # lightning through the lantern glass
    nf = bpy.data.lights.new('NightFill', 'AREA'); nf.energy = 25.0; nf.size = 3.0; nf.color = (0.55, 0.65, 0.9)
    no = bpy.data.objects.new('NightFill', nf); coll.objects.link(no); no.location = (0.6, -1.0, ZL + 3.0)
    out['night_fill'] = nf
    ll = bpy.data.lights.new('LightningTop', 'SUN'); ll.energy = 0.0; ll.angle = math.radians(8); ll.color = (0.72, 0.8, 1.0)
    lo = bpy.data.objects.new('LightningTop', ll); coll.objects.link(lo); lo.rotation_euler = (math.radians(55), 0, math.radians(20))
    out['lightning_top'] = ll
    return out


# ================================================================== the keeper (never his face)
def hand_mesh(name, coll, mats, curl=0.6, spread=0.08, side=1):
    """a man's hand at the origin (wrist), fingers along -Z, palm facing +X*side; curl 0 flat .. 1 fist"""
    parts = []
    D, Fq, UVq = quadsphere(6)
    palm = D * np.array([0.022, 0.044, 0.050]) + np.array([0, 0, -0.055])
    parts.append((palm, Fq))
    for k, (dy, L) in enumerate(((0.030, 0.080), (0.010, 0.090), (-0.011, 0.085), (-0.030, 0.068))):
        base = np.array([0.0, dy, -0.100])
        segs = [base]; d = np.array([0, 0, -1.0]); a = 0.0
        for j, ln in enumerate((0.45, 0.32, 0.23)):
            a += curl * (0.55 + 0.25 * j) + spread * 0.1 * k
            d = np.array([math.sin(a) * side, 0.02 * (k - 1.5) * spread, -math.cos(a)])
            segs.append(segs[-1] + d * L * ln)
        P = resample(np.array(segs), 10)
        r = np.linspace(0.0095, 0.0075, len(P)) * (1 - 0.1 * k / 3)
        tv, tf, _, _ = tube(P, r, around=8)
        parts.append((tv, tf))
    th = [np.array([0.012 * side, 0.036, -0.040]), np.array([0.030 * side, 0.050, -0.068]), np.array([0.040 * side, 0.052, -0.095 + 0.02 * curl])]
    tv, tf, _, _ = tube(resample(np.array(th), 8), np.linspace(0.011, 0.0085, 8), around=8)
    parts.append((tv, tf))
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + off); off += len(v)
    return mesh_obj(name, np.concatenate(V), np.concatenate(F), coll=coll, mats=mats)


def arm(name, coll, pts, hand_curl, knit, skin, side=1, r=(0.065, 0.05)):
    """sleeve tube through pts (shoulder -> elbow -> wrist), then the hand at the wrist pointing along the forearm"""
    root = empty(name, coll, tuple(pts[0]))
    P = resample(np.array(pts, float), 16)
    sl = tube_obj(name + 'Sleeve', P, np.linspace(r[0], r[1], 16), coll, [knit], 12)
    parent(sl, root)
    cuff = tube_obj(name + 'Cuff', [P[-1] - unit(P[-1] - P[-3]) * 0.04, P[-1] + unit(P[-1] - P[-3]) * 0.01], r[1] * 1.08, coll, [knit], 12)
    parent(cuff, root)
    h = hand_mesh(name + 'Hand', coll, [skin], hand_curl, side=side)
    fwd = Vector(tuple(unit(P[-1] - P[-3])))
    q = fwd.to_track_quat('-Z', 'X')
    h.rotation_mode = 'QUATERNION'; h.rotation_quaternion = q; h.location = tuple(P[-1] + unit(P[-1] - P[-3]) * 0.005)
    parent(h, root)
    return root, h


def build_chair_keeper(coll, loc=(-0.45, -0.05, 0.0), heading=0.0):
    """armchair facing local +X with the keeper asleep in it. Returns handles for the shots."""
    out = {}
    rig = empty('ChairRig', coll, (0, 0, 0))            # built at the origin, placed at the end
    leather = noisy('ChairLeather', rgb('2a1a12'), rgb('4a2e1e'), 6.0, (0.35, 0.6), 0.3, 50.0)
    pieces = [
        ('Seat', lambda p: sd_rbox(p, (0.02, 0, 0.40), (0.30, 0.30, 0.07), 0.05), (0.02, 0, 0.40)),
        ('Base', lambda p: sd_rbox(p, (0.0, 0, 0.18), (0.34, 0.40, 0.16), 0.04), (0.0, 0, 0.18)),
        ('Back', lambda p: sd_rbox(p, (-0.32, 0, 0.80), (0.09, 0.40, 0.38), 0.07), (-0.32, 0, 0.80)),
        ('ArmL', lambda p: sd_rbox(p, (0.0, 0.34, 0.50), (0.34, 0.07, 0.16), 0.06), (0.0, 0.34, 0.50)),
        ('ArmR', lambda p: sd_rbox(p, (0.0, -0.34, 0.50), (0.34, 0.07, 0.16), 0.06), (0.0, -0.34, 0.50)),
    ]
    for nm, f, c in pieces:
        parent(sdf_obj('Chair' + nm, f, c, coll, [leather], n=24, rmax=1.2, relax=12), rig)
    knit = knit_mat('Sweater', rgb('2a3242')); skin = skin_mat()
    plaid = fabric_plaid()
    body = empty('KeeperBody', coll, (-0.10, 0, 0.48)); parent(body, rig); out['body'] = body
    torso = sdf_obj('Torso', lambda p: smin(sd_cone_capsule(p, (-0.10, 0, 0.55), (-0.22, 0, 0.92), 0.17, 0.19),
                                             sd_ellipsoid(p, (-0.18, 0, 0.82), (0.15, 0.23, 0.15)), 0.08), (-0.16, 0, 0.75), coll, [knit], n=28, rmax=1.0, relax=12)
    parent(torso, body); out['torso'] = torso
    head = empty('KeeperHead', coll, (-0.23, 0, 1.02)); parent(head, body); out['head'] = head
    D, Fq, UVq = quadsphere(8)
    hm = sdf_obj('HeadSkin', lambda p: smin(smin(sd_ellipsoid(p, (-0.27, 0, 1.12), (0.09, 0.085, 0.105)),
                                                   sd_cone_capsule(p, (-0.19, 0, 1.13), (-0.165, 0, 1.105), 0.014, 0.012), 0.012),
                                              smin(sd_ellipsoid(p, (-0.28, 0.085, 1.12), (0.018, 0.012, 0.028)),
                                                   sd_ellipsoid(p, (-0.28, -0.085, 1.12), (0.018, 0.012, 0.028)), 0.01), 0.01),
                 (-0.26, 0, 1.12), coll, [skin], n=24, rmax=0.5, relax=8)
    parent(hm, head)
    beard = sdf_obj('Beard', lambda p: smin(sd_ellipsoid(p, (-0.19, 0, 1.06), (0.06, 0.075, 0.07)), sd_ellipsoid(p, (-0.16, 0, 1.0), (0.05, 0.06, 0.06)), 0.03),
                    (-0.18, 0, 1.04), coll, [noisy('BeardGrey', rgb('8a8680'), rgb('c8c4bc'), 60.0, (0.8, 0.95), 0.9, 300.0)], n=20, rmax=0.5, relax=8)
    parent(beard, head)
    cap = empty('CapRig', coll, (-0.24, 0, 1.2)); parent(cap, head); out['cap'] = cap
    wool = noisy('CapWool', rgb('141820'), rgb('262c38'), 40.0, (0.85, 0.95), 0.5, 200.0)
    crown = sdf_obj('CapCrown', lambda p: sd_ellipsoid(p, (-0.24, 0, 1.19), (0.115, 0.11, 0.075)), (-0.24, 0, 1.19), coll, [wool], n=18, rmax=0.5, relax=8)
    brim = sdf_obj('CapBrim', lambda p: sd_ellipsoid(p, (-0.15, 0, 1.15), (0.085, 0.105, 0.013)), (-0.15, 0, 1.15), coll, [wool], n=18, rmax=0.5, relax=8)
    for o in (crown, brim):
        parent(o, cap)
    # legs under the blanket, boots on a stool
    stool = sdf_obj('Stool', lambda p: sd_rbox(p, (0.78, 0, 0.17), (0.18, 0.22, 0.17), 0.04), (0.78, 0, 0.17), coll, [leather], n=18, rmax=0.8, relax=8)
    parent(stool, rig)
    legs = sdf_obj('Blanket', lambda p: smin(smin(sd_cone_capsule(p, (-0.05, 0.1, 0.52), (0.38, 0.11, 0.53), 0.12, 0.10),
                                                   sd_cone_capsule(p, (-0.05, -0.1, 0.52), (0.38, -0.11, 0.53), 0.12, 0.10), 0.06),
                                              smin(sd_cone_capsule(p, (0.38, 0.11, 0.53), (0.66, 0.1, 0.42), 0.10, 0.075),
                                                   sd_cone_capsule(p, (0.38, -0.11, 0.53), (0.66, -0.1, 0.42), 0.10, 0.075), 0.05), 0.06),
                   (0.25, 0, 0.5), coll, [plaid], n=30, rmax=1.0, relax=12)
    parent(legs, rig)
    boot = noisy('BootLeather', rgb('0e0b09'), rgb('2a2018'), 20.0, (0.3, 0.6), 0.3, 80.0)
    for s in (1, -1):
        b = sdf_obj(f'Boot{s}', lambda p, s=s: smin(sd_ellipsoid(p, (0.70, 0.1 * s, 0.42), (0.055, 0.048, 0.07)),
                                                    sd_ellipsoid(p, (0.76, 0.1 * s, 0.48), (0.045, 0.042, 0.10)), 0.03),
                    (0.76, 0.1 * s, 0.46), coll, [boot], n=18, rmax=0.5, relax=8)
        parent(b, rig)
    # right arm resting on the lap, left arm hanging over the armrest toward the side table
    ar, hr = arm('ArmR', coll, [(-0.20, -0.21, 0.90), (-0.04, -0.27, 0.68), (0.20, -0.19, 0.62)], 0.5, knit, skin, side=-1)
    parent(ar, body)
    al, hl = arm('ArmL', coll, [(-0.20, 0.22, 0.90), (-0.02, 0.36, 0.70), (0.10, 0.43, 0.60), (0.13, 0.45, 0.52)], 0.35, knit, skin, side=1)
    parent(al, body); out['arm_l'] = al; out['hand_l'] = hl
    out['rig'] = rig
    rig.location = loc; rig.rotation_euler = (0, 0, heading)
    bpy.context.view_layer.update()
    return out


def build_table_mug(coll, c=(-0.55, 0.72), top=0.62):
    out = {}
    wood = wood_mat('TableWood', rgb('3a2416'), rgb('6a4428'), 3.0)
    lathe('TableTop', [(1e-3, top - 0.03), (0.26, top - 0.03), (0.27, top - 0.015), (0.26, top), (1e-3, top)], coll, [wood], 40, loc=(c[0], c[1], 0))
    lathe('TableLeg', [(0.03, 0.0), (0.06, 0.03), (0.035, 0.1), (0.04, top - 0.1), (0.03, top - 0.03)], coll, [wood], 16, loc=(c[0], c[1], 0))
    for a in (0, 2.09, 4.19):
        tube_obj(f'TableFoot{a}', [[c[0], c[1], 0.05], [c[0] + 0.2 * math.cos(a), c[1] + 0.2 * math.sin(a), 0.0]], 0.02, coll, [wood], 6)
    out['mug'] = build_mug(coll)
    out['top'] = top; out['c'] = np.array(c)
    return out


MUG_PROF = [(1e-3, 0.0), (0.038, 0.0), (0.040, 0.004), (0.041, 0.09), (0.0385, 0.092), (0.037, 0.09), (0.036, 0.006), (1e-3, 0.006)]


def build_mug(coll, name='Mug'):
    m = mug_mat()
    body = lathe(name, MUG_PROF, coll, [m], 28)
    h = tube_obj(name + 'Handle', [[0.040, 0, 0.075], [0.065, 0, 0.07], [0.068, 0, 0.035], [0.040, 0, 0.025]], 0.006, coll, [m], 6, 16)
    parent(h, body)
    tea = lathe(name + 'Tea', [(1e-3, 0.07), (0.036, 0.07)], coll, [plain('Tea', rgb('2a1206'), 0.05)], 24)
    parent(tea, body)
    return body


def mug_shards(coll, n=12, seed=4):
    """the mug broken into n curved shards (each a separate object, centred on its own middle)"""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, 28, endpoint=False)
    zs = np.linspace(0.0, 0.09, 8)
    seeds = np.stack([rng.random(n) * 2 * math.pi, rng.random(n) * 0.09], -1)
    m = mug_mat()
    obs = []
    for k in range(n):
        Vs, Fs, nv = [], [], 0
        for i in range(len(zs) - 1):
            for j in range(len(a)):
                ac, zc = a[j] + math.pi / 28, (zs[i] + zs[i + 1]) / 2
                d = np.hypot(np.angle(np.exp(1j * (seeds[:, 0] - ac))) * 0.04, seeds[:, 1] - zc)
                if np.argmin(d) != k: continue
                j2 = (j + 1) % len(a)
                q = [[0.04 * math.cos(a[j]), 0.04 * math.sin(a[j]), zs[i]], [0.04 * math.cos(a[j2]), 0.04 * math.sin(a[j2]), zs[i]],
                     [0.04 * math.cos(a[j2]), 0.04 * math.sin(a[j2]), zs[i + 1]], [0.04 * math.cos(a[j]), 0.04 * math.sin(a[j]), zs[i + 1]]]
                Fs.append(np.arange(4) + nv); Vs.append(np.array(q)); nv += 4
        if not Vs: continue
        V = np.concatenate(Vs); F = np.array(Fs)
        c = V.mean(0)
        ob = mesh_obj(f'Shard{k}', V - c, F, coll=coll, mats=[m])
        ob['rest'] = c.tolist()
        obs.append(ob)
    return obs
