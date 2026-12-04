"""NIGHT SHIFT - shot assembly + animation.   Blender -b --factory-startup -P src/film.py -- <shot> [...] [--preview]

On a stormy night the lighthouse lamp dies while the old keeper sleeps. Only his cat sees the fishing boat
heading for the rocks. It drops through the hatch, can't wake him, pushes his mug off the table. The crash
wakes him; he relights the lamp; the beam turns the boat away. Dawn: the cat asleep in the warm spot.
"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
from geo import sstep, lerp, unit, fbm, quadsphere
from anim import Clip, bake, smooth, PAD
from mathutils import Vector, Euler, Matrix
import sets as S
import catctl as K

LEN = {1: 96, 2: 96, 3: 72, 4: 96, 5: 96, 6: 96, 7: 120, 8: 72, 9: 96, 10: 120, 11: 72, 12: 96, 13: 120, 14: 96, 15: 96}   # 1440 = 60 s
SAMPLES = {k: 48 for k in LEN}
LENS_PERIOD = 8.0           # s per turn of the lens (two beams: a flash every 4 s)
CAT_LEDGE = np.array([0.0, -1.83, S.LEDGE_Z])
TABLE = np.array([-0.55, 0.72, 0.62])
MUG0 = np.array([-0.35, 0.82, 0.62])
PREVIEW = '--preview' in sys.argv


class Ctx: pass


# =================================================================== bases
def _base(shot):
    reset()
    c = Ctx(); c.shot = shot; c.N = LEN[shot]
    sc = bpy.context.scene; c.sc = sc
    render_setup(sc, 1920, 804, SAMPLES[shot])
    sc.frame_start = 1; sc.frame_end = c.N
    c.clip = Clip(c.N)
    c.set = bpy.data.collections.new('SET'); sc.collection.children.link(c.set)
    cam = bpy.data.cameras.new('Cam'); co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co
    cam.clip_start = 0.02; cam.clip_end = 1500; cam.sensor_width = 36
    c.cam = cam; c.co = co
    return c


def ext_base(shot, storm=1.0, dawn=False):
    c = _base(shot); k = c.clip
    S.build_headland(c.set, res=420)
    c.lh = S.build_lighthouse(c.set)
    S.build_cottage(c.set)
    c.moor = S.build_jetty(c.set)
    c.sea = S.build_ocean(c.set, k, 0.0 if dawn else storm, res=11, seed=shot)
    if dawn:
        sd = unit(np.array([-0.2, 1.0, 0.12]))
        S.dawn_world(c.sc, sd)
        c.sun = add_sun(c.set, sd, 4.0, (1.0, 0.72, 0.5), 1.5)
    else:
        S.storm_world(c.sc)
        c.sun = add_sun(c.set, unit(np.array([0.3, 0.5, 1.0])), 0.3, (0.6, 0.7, 0.9), 6.0)
        bake(c.sc.world.node_tree, 'nodes["CLOUDT"].outputs[0].default_value', k.bf, k.t * 0.05 + shot)
    return c


def int_base(shot, storm=True, cat=True):
    c = _base(shot); k = c.clip
    c.room = S.build_interior(c.set, storm)
    c.kp = S.build_chair_keeper(c.set)
    c.tb = S.build_table_mug(c.set)
    c.mug = c.tb['mug']; c.mug.location = tuple(MUG0 - np.array([0, 0, 0]))
    if storm:
        S.storm_world(c.sc)
        bake(c.sc.world.node_tree, 'nodes["CLOUDT"].outputs[0].default_value', k.bf, k.t * 0.05 + shot)
        bake(c.room['glass_mat'].node_tree, 'nodes["RAINT"].outputs[0].default_value', k.bf, k.t)
        bake(c.room['win_glass'].data.materials[0].node_tree, 'nodes["RAINT"].outputs[0].default_value', k.bf, k.t)
    if cat:
        with bpy.data.libraries.load(ROOT + '/build/cat.blend') as (src, dst):
            dst.collections = ['CAT']
        cc = dst.collections[0]; c.sc.collection.children.link(cc); c.cc = cc
        c.ctl = K.CatCtl(k, list(cc.objects))
    stove_flicker(c)
    keeper_breath(c, snore=True)
    return c


def add_sun(coll, d, e, col, angle=2.0):
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = e; l.color = col; l.angle = math.radians(angle)
    o = bpy.data.objects.new('Sun', l); coll.objects.link(o)
    o.rotation_euler = Vector(tuple(-np.asarray(d, float))).to_track_quat('-Z', 'Y').to_euler()
    return o


# =================================================================== animation helpers
def camera(c, pos, tgt, lens, focus, fstop, roll=None):
    k = c.clip
    c.co.rotation_mode = 'QUATERNION'
    qs = np.zeros((k.n, 4)); prev = None; fd = np.zeros(k.n)
    for i in range(k.n):
        d = Vector(tgt[i]) - Vector(pos[i])
        q = d.to_track_quat('-Z', 'Y')
        if roll is not None:
            q = q @ Euler((0, 0, math.radians(roll[i]))).to_quaternion()
        if prev is not None and prev.dot(q) < 0: q.negate()
        prev = q; qs[i] = q
        fd[i] = max(0.05, (Vector(focus[i]) - Vector(pos[i])).dot(d.normalized()))
    bake(c.co, 'location', k.bf, pos); bake(c.co, 'rotation_quaternion', k.bf, qs)
    bake(c.cam, 'lens', k.bf, np.broadcast_to(np.asarray(lens, float), (k.n,)))
    c.cam.dof.use_dof = True; c.cam.dof.aperture_blades = 7
    bake(c.cam, 'dof.focus_distance', k.bf, fd)
    bake(c.cam, 'dof.aperture_fstop', k.bf, np.broadcast_to(np.asarray(fstop, float), (k.n,)))


def handheld(k, amp=0.006, hz=0.35, seed=0):
    return np.stack([k.drift(amp, hz, seed), k.drift(amp, hz, seed + 1), k.drift(amp * 0.7, hz, seed + 2)], -1)


def tile(v, k): return np.tile(np.asarray(v, float), (k.n, 1))


def lens_angle(k, phase=0.0):
    return 2 * math.pi * k.t / LENS_PERIOD + phase


def lamp_ext(c, level, phase=0.0):
    """exterior lamp: core, beams, beam spots; level 0..1 over clip.bf"""
    k = c.clip; lv = np.asarray(level, float)
    bake(c.lh['lamp_mat'].node_tree, 'nodes["LAMP"].outputs[0].default_value', k.bf, 60.0 * lv)
    bake(c.lh['beam_mat'].node_tree, 'nodes["BEAM"].outputs[0].default_value', k.bf, 0.3 * lv)
    for sl in c.lh['spots']: bake(sl, 'energy', k.bf, 4.0e6 * lv)
    rig = c.lh['beam_rig']; rig.rotation_mode = 'XYZ'
    bake(rig, 'rotation_euler', k.bf, np.stack([0 * k.t, 0 * k.t, lens_angle(k, phase)], -1))


def lamp_int(c, level, phase=0.0, spin=None):
    """interior lamp: core glow, lens spots turning with the lens, light down the hatch"""
    k = c.clip; lv = np.asarray(level, float); r = c.room
    bake(r['lamp_mat'].node_tree, 'nodes["LAMP"].outputs[0].default_value', k.bf, 9.0 * lv)
    bake(r['lamp_light'], 'energy', k.bf, 320.0 * lv)
    for sl in r['lens_spots']: bake(sl, 'energy', k.bf, 2600.0 * lv)
    bake(r['hatch_light'], 'energy', k.bf, 60.0 * lv)
    ang = lens_angle(k, phase) if spin is None else spin
    rig = r['lens_rig']; rig.rotation_mode = 'XYZ'
    bake(rig, 'rotation_euler', k.bf, np.stack([0 * k.t, 0 * k.t, ang], -1))


def lightning_int(c, frames, strength=1.0):
    k = c.clip; f = S.flash_curve(k, frames, strength)
    bake(c.sc.world.node_tree, 'nodes["FLASH"].outputs[0].default_value', k.bf, f)
    bake(c.room['lightning_win'], 'energy', k.bf, 380.0 * f)
    bake(c.room['lightning_top'], 'energy', k.bf, 6.0 * f)
    m = bpy.data.materials['NightOutside']
    bake(m.node_tree, 'nodes["FLASHOUT"].outputs[0].default_value', k.bf, 0.4 + 4.5 * f)
    return f


def lightning_ext(c, frames, bolt_at=None, strength=1.0):
    k = c.clip; f = S.flash_curve(k, frames, strength)
    bake(c.sc.world.node_tree, 'nodes["FLASH"].outputs[0].default_value', k.bf, f)
    bake(c.sun.data, 'energy', k.bf, 0.3 + 3.5 * f)
    if bolt_at is not None:
        b = S.bolt(c.set, bolt_at + np.array([0, 0, 160.0]), bolt_at, seed=c.shot)
        bake(b.data.materials[0].node_tree, 'nodes["BOLT"].outputs[0].default_value', k.bf, 80.0 * f)
        bake(b, 'scale', k.bf, np.tile(np.where(f > 0.02, 1.0, 1e-4)[:, None], (1, 3)))
    return f


def front_fill(c, loc, tgt, e, col=(0.6, 0.7, 0.95), size=1.0):
    l = bpy.data.lights.new('FrontFill', 'AREA'); l.energy = e; l.size = size; l.color = col
    o = bpy.data.objects.new('FrontFill', l); c.set.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(tuple(tgt)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return l


def body_profile(ctl, y_plane, frame=1, half=0.025):
    """top of the cat (with its fur) across X in a slice at world y: returns (xs, zs)"""
    bpy.context.scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ctl.body.evaluated_get(dg); me = ev.to_mesh()
    co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    Mw = np.array(ev.matrix_world); co = co @ Mw[:3, :3].T + Mw[:3, 3]; ev.to_mesh_clear()
    sl = co[np.abs(co[:, 1] - y_plane) < half]
    xs = np.linspace(sl[:, 0].min(), sl[:, 0].max(), 25)
    zs = np.array([sl[np.abs(sl[:, 0] - x) < 0.012, 2].max() for x in xs]) + 0.014
    return xs, smooth(zs, 2)


def stove_flicker(c):
    k = c.clip
    fl = 1.0 + 0.18 * k.drift(1.0, 1.7, 9) + 0.08 * np.sin(k.t * 23.0)
    bake(c.room['stove_light'], 'energy', k.bf, 60.0 * fl)
    bake(c.room['stove_mat'].node_tree, 'nodes["GLOW"].outputs[0].default_value', k.bf, 6.0 * fl)


def keeper_breath(c, snore=True, extra=None):
    """slow snoring breath: the body swells and settles (scale on the torso about the hips)"""
    k = c.clip
    br = 0.5 + 0.5 * np.sin(2 * math.pi * k.t / 3.4)
    t = c.kp['torso']
    s = 1.0 + 0.018 * br
    bake(t, 'scale', k.bf, np.stack([s, 1.0 + 0.012 * br, s], -1))


def rain_box_ext(c, cam_mid, near=True):
    k = c.clip; m = np.asarray(cam_mid, float)
    S.rain(c.set, k, 90000, m + np.array([-45, -45, -10]), m + np.array([45, 45, 35]), (-4.0, 3.0, -12.0), 1.0, 11, 1.6)
    if near:
        r2 = S.rain(c.set, k, 9000, m + np.array([-6, -6, -4]), m + np.array([6, 6, 6]), (-4.0, 3.0, -12.0), 1.0, 12, 1.0)
        r2.name = 'RainNear'


def rain_outside(c, box_min, box_max, n=12000):
    S.rain(c.set, c.clip, n, box_min, box_max, (-2.0, 1.5, -11.0), 1.0, 13, 0.8)


def cat_at(ctl, p, heading=0.0):
    k = ctl.k
    ctl.ch['x'] = ctl.ch['x'] + p[0]; ctl.ch['y'] = ctl.ch['y'] + p[1]; ctl.ch['z'] = ctl.ch['z'] + p[2]
    ctl.ch['heading'] = ctl.ch['heading'] + heading


def cat_eyes(c):
    return cat_head(c, (0, -0.138, 0.292))


def cat_head(c, rest=(0, -0.11, 0.285)):
    return np.array([K.head_point(c.ctl, rest, int(f)) for f in c.clip.bf])


def life(ctl, seed=0, breath=True, tail=True):
    """small idle motion so a still cat is never frozen"""
    k = ctl.k
    if breath: K.breathe(ctl, 0.32, 0.45, 0.35)
    if tail:
        ctl.add('tail4.y', 10 * np.sin(2 * math.pi * 0.35 * k.t + seed) + k.drift(6, 0.3, seed))
        ctl.add('tail3.y', 4 * np.sin(2 * math.pi * 0.35 * k.t + seed - 0.6))
    ctl.add('head.y', k.drift(1.5, 0.25, seed + 1)); ctl.add('head.p', k.drift(1.0, 0.3, seed + 2))


def ear_flick(ctl, frames, side='L', amt=18):
    k = ctl.k; s = 1 if side == 'L' else -1
    x = sum(np.exp(-((k.f - f0) / 1.8) ** 2) for f0 in frames)
    ctl.add(f'ear_{side}.r', -s * amt * x); ctl.add(f'ear_{side}.p', -8 * x)


# =================================================================== shots
def shot1():
    """The Light: the lighthouse on its headland as the storm rolls in; the lamp comes on, the beam starts to turn."""
    c = ext_base(1, storm=0.75); k = c.clip
    lv = sstep(14, 34, k.f) * (1 - 0.15 * np.exp(-((k.f - 24) / 3) ** 2))
    lamp_ext(c, lv, phase=math.radians(200))
    lightning_ext(c, [78], np.array([-260.0, 230.0, 0.0]), 0.6)
    pos = k.v((1, (-95, -120, 22)), (96, (-80, -103, 20))) + handheld(k, 0.15, 0.2)
    tgt = k.v((1, (0, 0, 24)), (96, (0, 0, 23)))
    camera(c, pos, tgt, 32, tgt, 8.0)
    rain_box_ext(c, (-85, -110, 18), near=False)
    return c


def shot2():
    """On Watch: the cat on the ledge, looking out at the storm; the turning lens sweeps light over its fur."""
    c = int_base(2); k = c.clip; ctl = c.ctl
    ctl.pose_keys([(1, 'watch'), (60, 'watch'), (70, dict(K.WATCH, head=(2, 0, 8))), (96, dict(K.WATCH, head=(2, 0, 8)))])
    cat_at(ctl, CAT_LEDGE)
    life(ctl, 2); ear_flick(ctl, [30, 74], 'L'); ctl.blink([46])
    ctl.bake_all()
    lamp_int(c, k.const(1.0), phase=math.radians(70))
    lightning_int(c, [], 0)
    head = cat_head(c)
    pos = k.v((1, (1.05, -0.55, S.LEDGE_Z + 0.42)), (96, (0.92, -0.72, S.LEDGE_Z + 0.38))) + handheld(k, 0.004, 0.3, 2)
    tgt = smooth(head, 8) + np.array([0, -0.15, -0.05])
    camera(c, pos, tgt, 38, head, 2.4)
    rain_outside(c, (-3.5, -9.0, S.ZL - 2), (3.5, -2.1, S.ZL + 6))
    return c


def shot3():
    """The Keeper: asleep in his armchair by the stove. Up through the hatch, a small face peers down."""
    c = int_base(3); k = c.clip; ctl = c.ctl
    hx, hy = S.HATCH
    peer = dict(K.PEER)
    ctl.pose_keys([(1, 'peer'), (40, 'peer'), (52, dict(K.PEER, head=(30, 0, 10))), (72, dict(K.PEER, head=(30, 0, 10)))])
    cat_at(ctl, np.array([hx, hy + S.HATCH_HALF + 0.12, S.ZL]))
    life(ctl, 3, tail=False); ctl.blink([20, 58]); ear_flick(ctl, [44], 'R')
    ctl.bake_all()
    lamp_int(c, k.const(1.0))
    lightning_int(c, [], 0)
    head = cat_head(c)
    pos = k.v((1, (1.25, -1.25, 0.55)), (30, (1.2, -1.2, 0.58)), (72, (1.05, -1.0, 0.62))) + handheld(k, 0.004, 0.3, 3)
    tgt = k.v((1, (-0.35, -0.05, 0.78)), (32, (-0.35, -0.05, 0.78)), (60, (hx, hy, 2.6)), (72, (hx, hy, 2.65)))
    foc = k.v((1, (-0.35, -0.05, 0.8)), (38, (-0.35, -0.05, 0.8)), (56, tuple(head[-1])), (72, tuple(head[-1])))
    camera(c, pos, tgt, 30, foc, 3.2)
    return c


def shot4():
    """Storm: waves burst on the rocks below the tower; rain sweeps across; lightning."""
    c = ext_base(4, storm=1.0); k = c.clip
    lamp_ext(c, k.const(1.0), phase=math.radians(40))
    lightning_ext(c, [30], np.array([-120.0, -160.0, 0.0]), 1.0)
    pos = k.v((1, (-44, -52, 7.0)), (96, (-41, -49, 7.4))) + handheld(k, 0.08, 0.5, 4)
    tgt = k.v((1, (-6, -8, 13)), (96, (-5, -7, 15)))
    camera(c, pos, tgt, 22, tgt, 6.0)
    rain_box_ext(c, (-30, -36, 4))
    return c


def shot5():
    """The Glass: rain lashes the glass, lightning; the cat's ears flatten, it flinches, then holds its ground."""
    c = int_base(5); k = c.clip; ctl = c.ctl
    eb = K.EARSBACK
    ctl.pose_keys([(1, 'watch'), (38, 'watch'), (42, dict(eb, neck=(14, 0, 0), head=(14, 0, 0))), (50, eb), (70, eb),
                   (88, dict(K.WATCH, ear_L=(-20, 30, 0), ear_R=(-20, -30, 0))), (96, dict(K.WATCH, ear_L=(-20, 30, 0), ear_R=(-20, -30, 0)))])
    ctl.set('pupil', k.c((1, 0.55), (39, 0.55), (43, 0.08), (60, 0.2), (96, 0.45)))
    ctl.blink([40.5], 3.0); ctl.blink([72])
    cat_at(ctl, CAT_LEDGE)
    life(ctl, 5)
    ctl.set('flutter', k.const(0.004))
    ctl.bake_all()
    lamp_int(c, k.const(1.0), phase=math.radians(130))
    lightning_int(c, [39, 62], 1.0)
    head = cat_head(c)
    pos = tile((0.78, -2.55, S.LEDGE_Z + 0.33), k) + handheld(k, 0.003, 0.4, 5)
    tgt = smooth(head, 6)
    camera(c, pos, tgt, 60, cat_eyes(c), 4.0)
    front_fill(c, (0.9, -3.1, S.LEDGE_Z + 0.7), head[0], 10.0)
    rain_outside(c, (-1.5, -3.6, S.LEDGE_Z - 1.0), (1.5, -2.08, S.LEDGE_Z + 2.0), 6000)
    return c


def shot6():
    """Dark: the lamp stutters and dies. Darkness; lightning shows the cat at the glass, turning toward the dead lamp."""
    c = int_base(6); k = c.clip; ctl = c.ctl
    ctl.pose_keys([(1, 'watch'), (46, 'watch'), (56, dict(K.ALERT, head=(-4, 0, 70), neck=(-4, 0, 30))), (96, dict(K.ALERT, head=(-4, 0, 70), neck=(-4, 0, 30)))])
    ctl.set('pupil', k.c((1, 0.3), (46, 0.3), (70, 0.95), (96, 1.0)))
    cat_at(ctl, CAT_LEDGE)
    life(ctl, 6)
    ctl.bake_all()
    stut = 1 - 0.85 * (np.abs(np.sin(k.f * 1.9)) > 0.55) * sstep(20, 24, k.f)
    lv = np.clip(np.where(k.f < 44, stut, 0.0) * (1 - sstep(40, 46, k.f)) + 0.08 * np.exp(-((k.f - 47) / 1.5) ** 2), 0, 1)
    spin = lens_angle(k, math.radians(240))
    spin = np.where(k.f < 44, spin, spin[np.searchsorted(k.f, 44)] + np.cumsum(np.where(k.f >= 44, 0.012 * np.exp(-(k.f - 44) / 20), 0)))
    lamp_int(c, lv, spin=spin)
    lightning_int(c, [72], 1.0)
    head = cat_head(c)
    pos = k.v((1, (1.35, -0.35, S.ZL + 1.45)), (96, (1.25, -0.5, S.ZL + 1.4))) + handheld(k, 0.004, 0.3, 6)
    tgt = k.v((1, (-0.1, -1.75, S.LEDGE_Z + 0.2)), (96, (-0.1, -1.75, S.LEDGE_Z + 0.22)))
    camera(c, pos, tgt, 30, head, 4.0)
    rain_outside(c, (-3.5, -9.0, S.ZL - 2), (3.5, -2.1, S.ZL + 6))
    return c


def boat_path_storm(k, f_turn=None, start=(-118.0, -88.0), head=36.0, speed=2.2, turn_to=-70.0):
    h = np.full(k.n, head)
    if f_turn is not None:
        h = k.c((1, head), (f_turn, head), (f_turn + 50, turn_to), (10 ** 4, turn_to))
    hr = np.radians(h)
    v = np.stack([np.cos(hr), np.sin(hr)], -1) * speed / 24.0
    xy = np.asarray(start, float) + np.cumsum(v, 0) - np.cumsum(v, 0)[PAD]
    return np.concatenate([xy, np.zeros((k.n, 1)), h[:, None]], 1)


def shot7():
    """The Boat: a small fishing boat, one lantern on its mast, pitching in huge seas, heading for the rocks."""
    c = ext_base(7, storm=1.0); k = c.clip
    lamp_ext(c, k.const(0.0))
    lightning_ext(c, [64], np.array([60.0, 140.0, 0.0]), 1.2)
    boat = S.build_boat(c.set)
    path = boat_path_storm(k, start=(-80.0, -60.0))
    loc, rot = S.boat_motion(k, path, 1.0, 7)
    bake(boat, 'location', k.bf, loc); boat.rotation_mode = 'XYZ'; bake(boat, 'rotation_euler', k.bf, rot)
    b = smooth(loc, 12)
    pos = b + k.v((1, (-16, -15, 3.2)), (120, (-13, -16, 3.6))) + handheld(k, 0.12, 0.45, 7) + np.stack([0 * k.t, 0 * k.t, 0.6 * np.sin(2 * math.pi * 0.16 * k.t + 1.0)], -1)
    tgt = b + k.v((1, (8, 8, 2.0)), (120, (12, 10, 3.0)))
    camera(c, pos, tgt, 32, b + np.array([0, 0, 2.0]), 5.6)
    rain_box_ext(c, b[k.n // 2] + np.array([-14, -15, 3]))
    return c


def shot8():
    """Eyes: in the dark, the pupils open wide; a tiny light out at sea glints in them. The cat decides."""
    c = int_base(8); k = c.clip; ctl = c.ctl
    ctl.pose_keys([(1, 'watch'), (36, 'watch'), (48, dict(K.ALERT, head=(-8, 0, -4))), (58, dict(K.ALERT, head=(-8, 0, -4))),
                   (68, dict(K.ALERT, head=(0, 0, 55), neck=(0, 0, 25))), (72, dict(K.ALERT, head=(0, 0, 60), neck=(0, 0, 28)))])
    ctl.set('pupil', k.c((1, 0.45), (8, 0.45), (30, 1.0), (72, 1.0)))
    ctl.set('shine', k.c((1, 0.0), (20, 0.0), (34, 0.12), (60, 0.12), (72, 0.06)))
    ctl.blink([52])
    cat_at(ctl, CAT_LEDGE)
    life(ctl, 8, tail=False)
    ctl.bake_all()
    lamp_int(c, k.const(0.0), spin=k.const(0.3))
    lightning_int(c, [], 0)
    # the boat's lantern, far out at sea, seen through the glass (a warm point the eyes can reflect)
    D, Fq, UVq = quadsphere(4)
    bl_ = mesh_obj('BoatLightFar', D * 0.6 + np.array([18.0, -140.0, -18.0]), Fq, UVq, coll=c.set, mats=[S.emit_mat('FarLamp', (1.0, 0.7, 0.4), 40.0)])
    bake(bl_, 'location', k.bf, np.stack([0 * k.t, 0 * k.t, 1.2 * np.sin(2 * math.pi * 0.16 * k.t)], -1))
    fill = bpy.data.lights.new('MoonFill', 'AREA'); fill.energy = 14.0; fill.size = 2.0; fill.color = (0.55, 0.65, 0.9)
    fo = bpy.data.objects.new('MoonFill', fill); c.set.objects.link(fo); fo.location = (0.6, -3.5, S.LEDGE_Z + 1.2)
    fo.rotation_euler = (Vector((0, -1.9, S.LEDGE_Z + 0.25)) - Vector(fo.location)).to_track_quat('-Z', 'Y').to_euler()
    head = cat_head(c)
    pos = tile((0.06, -2.42, S.LEDGE_Z + 0.29), k) + handheld(k, 0.0015, 0.4, 8)
    camera(c, pos, smooth(head, 4) + np.array([0, 0, 0.004]), 110, cat_eyes(c), 6.3)
    rain_outside(c, (-1.0, -3.2, S.LEDGE_Z - 1.0), (1.0, -2.08, S.LEDGE_Z + 1.5), 3000)
    return c


def shot9():
    """Down: from the watch room, the hatch above. The cat appears, gathers, and drops onto the table."""
    c = int_base(9); k = c.clip; ctl = c.ctl
    hx, hy = S.HATCH
    p0 = np.array([hx, hy + S.HATCH_HALF + 0.10, S.ZL]); p1 = TABLE + np.array([0.02, -0.02, 0.0])
    ctl.pose_keys([(1, 'peer'), (14, 'peer'), (22, 'crouch'), (30, 'crouch'), (34, 'stretch'), (40, 'tuck'), (46, 'tuck'),
                   (50, 'land'), (58, 'land'), (72, 'alert'), (96, dict(K.ALERT, head=(6, 0, 10)))])
    P = K.leap(ctl, 31, 49, p0 + np.array([0, -0.05, 0]), p1, 0.06)
    pre = (k.f < 31)[:, None]
    P = np.where(pre, p0 + np.stack([0 * k.t, -0.05 * sstep(14, 30, k.f), 0 * k.t], -1), P)
    ctl.ch['x'] += P[:, 0]; ctl.ch['y'] += P[:, 1]; ctl.ch['z'] += P[:, 2]
    ctl.ch['heading'] += k.c((1, 0), (46, 0), (60, 38), (96, 38))
    ctl.add('z', -0.012 * np.exp(-((k.f - 50) / 2.0) ** 2))
    life(ctl, 9, breath=False)
    ctl.blink([64])
    ctl.bake_all()
    lamp_int(c, k.const(0.0), spin=k.const(0.3))
    lightning_int(c, [84], 0.8)
    mf = bpy.data.lights.new('MoonFill', 'AREA'); mf.energy = 40.0; mf.size = 1.2; mf.color = (0.55, 0.65, 0.95)
    mo = bpy.data.objects.new('MoonFill', mf); c.set.objects.link(mo); mo.location = (hx + 0.1, hy, S.ZL + 0.9)
    mo.rotation_euler = (0, 0, 0)
    front_fill(c, (0.9, -0.6, 1.6), (TABLE[0], TABLE[1], 1.2), 30.0, (0.6, 0.7, 0.95), 1.5)
    head = cat_head(c)
    pos = k.v((1, (1.05, -1.05, 1.05)), (96, (0.95, -0.95, 1.0))) + handheld(k, 0.004, 0.35, 9)
    tgt = k.v((1, (hx, hy, 2.2)), (26, (hx, hy, 2.2)), (48, (TABLE[0], TABLE[1], 1.2)), (96, (TABLE[0], TABLE[1], 1.0)))
    camera(c, pos, tgt, 22, head, 5.6)
    return c


def shot10():
    """Wake Up: the cat paws the keeper's hanging hand. A snore. It looks at the mug... and pushes it off."""
    c = int_base(10); k = c.clip; ctl = c.ctl
    hand = np.array(c.kp['hand_l'].matrix_world.translation)
    root = TABLE + np.array([0.08, -0.06, 0.0])
    ctl.pose_keys([(1, 'alert'), (14, dict(K.ALERT, head=(24, 0, -10), neck=(10, 0, 0))), (24, 'paw'), (30, dict(K.PAW, leg_FL=(-40, 6, 8), paw_FL=(10, 0, 0))),
                   (36, 'paw'), (42, dict(K.ALERT, head=(24, 0, -10), neck=(10, 0, 0))), (52, dict(K.ALERT, head=(-12, 0, 0), neck=(-6, 0, 0), ear_L=(-25, 20, 0), ear_R=(-25, -20, 0))),
                   (60, dict(K.ALERT, head=(-12, 0, 0))), (70, dict(K.ALERT, head=(10, 0, 50), neck=(4, 0, 22))),
                   (84, dict(K.PAW, head=(14, 0, 40), neck=(4, 0, 22), leg_FL=(-60, -10, 60), paw_FL=(30, 0, 0))),
                   (94, dict(K.PAW, head=(14, 0, 30), neck=(4, 0, 22), leg_FL=(-58, -10, 30), paw_FL=(28, 0, 0))),
                   (104, dict(K.ALERT, head=(20, 0, 30), neck=(6, 0, 16))), (120, dict(K.ALERT, head=(30, 0, 20), neck=(8, 0, 10)))])
    cat_at(ctl, root, 36)
    life(ctl, 10, breath=True)
    ctl.blink([62, 108])
    ctl.bake_all()
    # the hand twitches at the taps but sleeps on
    al = c.kp['arm_l']; al.rotation_mode = 'XYZ'
    tw = 4 * (np.exp(-((k.f - 31) / 2.0) ** 2) + np.exp(-((k.f - 37) / 2.0) ** 2))
    bake(al, 'rotation_euler', k.bf, np.radians(np.stack([tw, 0 * tw, 0 * tw], -1)))
    # the mug: pushed toward the edge, tips and falls
    mug = c.mug
    push = k.c((1, 0), (86, 0), (96, 0.075), (104, 0.11), (120, 0.11))
    g = np.clip(k.f - 104, 0, None) / 24.0
    pos = MUG0 + np.stack([push + 0.25 * g, 0.03 * g, -4.9 * g ** 2], -1)
    bake(mug, 'location', k.bf, pos)
    mug.rotation_mode = 'XYZ'
    bake(mug, 'rotation_euler', k.bf, np.stack([0 * g, np.minimum(g * 9.0, 1.6), 0 * g], -1))
    lamp_int(c, k.const(0.0), spin=k.const(0.3))
    lightning_int(c, [], 0)
    head = cat_head(c)
    mid = (TABLE + hand) / 2
    pos = k.v((1, (0.45, 1.55, 0.95)), (120, (0.35, 1.45, 0.92))) + handheld(k, 0.004, 0.3, 10)
    tgt = k.v((1, tuple(mid + np.array([0, 0, 0.12]))), (60, tuple(mid + np.array([0, 0, 0.1]))), (90, tuple(MUG0 + np.array([-0.05, -0.05, 0.08]))), (120, tuple(MUG0 + np.array([0, -0.05, 0.02]))))
    camera(c, pos, tgt, 34, head, 3.2)
    return c


def shot11():
    """Crash: the mug shatters on the floor; the keeper jolts awake, his cap tumbles off; he sees the dark window."""
    c = int_base(11, cat=True); k = c.clip; ctl = c.ctl
    ctl.pose_keys([(1, dict(K.ALERT, head=(30, 0, 20), neck=(8, 0, 10))), (12, dict(K.ALERT, head=(10, 0, 0))), (72, dict(K.ALERT, head=(10, 0, 0)))])
    cat_at(ctl, TABLE + np.array([0.08, -0.06, 0.0]), 36)
    life(ctl, 11)
    ctl.bake_all()
    floor = np.array([-0.18, 0.86, 0.0])
    mug = c.mug
    g = np.clip(k.f + 1, 0, None) / 24.0
    mp = MUG0 + np.array([0.11, 0, 0]) + np.stack([0.25 * (g + 0.67), 0.03 * g, -4.9 * (g + 0.4) ** 2 + 4.9 * 0.16], -1)
    hit = 8
    mp[k.f >= hit] = floor
    bake(mug, 'location', k.bf, mp)
    bake(mug, 'scale', k.bf, np.tile(np.where(k.f < hit, 1.0, 1e-4)[:, None], (1, 3)))
    mug.rotation_mode = 'XYZ'; bake(mug, 'rotation_euler', k.bf, np.stack([0 * g, 1.6 + 3 * g, 0 * g], -1))
    mug.cycles.use_motion_blur = False
    rng = np.random.default_rng(11)
    for sh in S.mug_shards(c.set, 12, 4):
        rest = np.array(sh['rest'])
        v0 = np.array([rng.normal() * 0.9, rng.normal() * 0.9, 0.8 + 1.2 * rng.random()])
        tt = np.clip(k.f - hit, 0, None) / 24.0
        z = np.maximum(v0[2] * tt - 4.9 * tt ** 2, 0)
        land = (2 * v0[2] / 9.8)
        xy = np.outer(np.minimum(tt, land), v0[:2]) + np.outer(np.clip(tt - land, 0, 0.3), v0[:2] * 0.15)
        p = floor + rest * 0.6 + np.stack([xy[:, 0], xy[:, 1], z + 0.004], -1)
        p[k.f < hit] = floor + np.array([0, 0, -2.0])
        bake(sh, 'location', k.bf, p)
        sh.rotation_mode = 'XYZ'
        spin = rng.normal(size=3) * 12
        ang = np.minimum(tt, land)[:, None] * spin + np.array([1.4, 0, 0])
        bake(sh, 'rotation_euler', k.bf, ang)
    # the keeper jolts up, the cap slides off, he leans forward toward the window
    body = c.kp['body']; body.rotation_mode = 'XYZ'
    jolt = k.c((1, 0), (12, 0), (15, 12), (19, 9), (40, 9), (60, 20), (72, 22))
    turn = k.c((1, 0), (40, 0), (60, -16), (72, -18))
    bake(body, 'rotation_euler', k.bf, np.radians(np.stack([0 * jolt, jolt, turn], -1)))
    cap = c.kp['cap']; cap.rotation_mode = 'XYZ'
    u = np.exp(-((k.f - 16) / 3.0) ** 2)                     # the cap jerks up with the jolt, then settles askew
    sk = sstep(14, 22, k.f)
    bake(cap, 'location', k.bf, np.stack([0.01 * sk, 0 * u, 0.02 * u], -1) + np.array(cap.location))
    bake(cap, 'rotation_euler', k.bf, np.stack([0.08 * sk, -0.25 * u - 0.06 * sk, 0.12 * sk], -1))
    al = c.kp['arm_l']; al.rotation_mode = 'XYZ'
    bake(al, 'rotation_euler', k.bf, np.radians(np.stack([k.c((1, 0), (13, 0), (17, -20), (72, -30)), k.c((1, 0), (13, 0), (17, -25), (72, -40)), 0 * k.t], -1)))
    lamp_int(c, k.const(0.0), spin=k.const(0.3))
    lightning_int(c, [52], 1.0)
    pos = k.v((1, (0.25, 1.65, 0.22)), (14, (0.25, 1.62, 0.24)), (40, (0.35, 1.75, 0.75)), (72, (0.35, 1.8, 0.85))) + handheld(k, 0.004, 0.4, 11)
    tgt = k.v((1, tuple(floor + np.array([0, 0, 0.06]))), (14, tuple(floor + np.array([0, 0, 0.08]))), (36, (-0.4, -0.1, 0.85)), (72, (-0.45, -0.35, 1.0)))
    foc = k.v((1, tuple(floor)), (14, tuple(floor)), (24, (-0.45, -0.1, 0.9)), (72, (-0.5, -0.2, 0.9)))
    camera(c, pos, tgt, 26, foc, 3.5)
    return c


def shot12():
    """Hands: the keeper's hands throw the lever; the lamp sputters, then flares back to life."""
    c = int_base(12, cat=False); k = c.clip
    lev = c.room['lever']; lev.rotation_mode = 'XYZ'
    ang = k.c((1, 0), (24, 0), (38, -55), (96, -55))
    bake(lev, 'rotation_euler', k.bf, np.radians(np.stack([ang, 0 * ang, 0 * ang], -1)))
    knob0 = np.array([0, -0.46, S.ZL + 0.97]); piv = np.array(lev.location)
    def knob(a):
        r = Matrix.Rotation(math.radians(a), 3, 'X')
        return piv + np.array(r @ Vector(tuple(knob0 - piv)))
    kp = np.array([knob(a) for a in ang])
    knit = bpy.data.materials['Sweater']; skin = bpy.data.materials['Skin']
    for nm, side, off, sh in (('ArmGrab', 1, np.array([0.03, 0.0, 0.0]), np.array([0.55, -0.95, S.ZL + 1.35])),
                              ('ArmSteady', -1, np.array([-0.15, -0.02, -0.3]), np.array([-0.45, -1.0, S.ZL + 1.25]))):
        wrist = knob0 + off + np.array([0, -0.02, 0.06])
        root, hand = S.arm(nm, c.set, [sh, (sh + wrist) / 2 + np.array([0, -0.05, -0.12]), wrist], 0.75, knit, skin, side=side, r=(0.07, 0.05))
        reach = sstep(6, 20, k.f)
        follow = kp - knob0 if side == 1 else (kp - knob0) * 0.3
        away = np.array([0.35, -0.6, 0.2]) * (1 - reach)[:, None]
        bake(root, 'location', k.bf, np.array(root.location) + away + follow * sstep(20, 24, k.f)[:, None])
    stut = (np.abs(np.sin(k.f * 2.3)) > 0.4) * sstep(38, 40, k.f) * (1 - sstep(48, 52, k.f)) * 0.5
    lv = np.clip(stut + sstep(50, 60, k.f) * (1 + 0.6 * np.exp(-((k.f - 56) / 3) ** 2)), 0, 1.6)
    spin = np.cumsum(sstep(52, 80, k.f) * 2 * math.pi / LENS_PERIOD / 24.0) + 0.3
    lamp_int(c, lv, spin=spin)
    lightning_int(c, [], 0)
    front_fill(c, (0.9, -1.9, S.ZL + 1.6), (0.05, -0.45, S.ZL + 0.9), 22.0, (0.55, 0.65, 0.95), 1.5)
    pos = k.v((1, (0.62, -1.12, S.ZL + 1.02)), (96, (0.55, -1.05, S.ZL + 1.08))) + handheld(k, 0.003, 0.4, 12)
    tgt = k.v((1, (0.05, -0.45, S.ZL + 0.85)), (50, (0.05, -0.45, S.ZL + 0.88)), (96, (0.02, -0.35, S.ZL + 1.05)))
    camera(c, pos, tgt, 32, kp, 2.8)
    rain_outside(c, (-3.5, -9.0, S.ZL - 2), (3.5, -2.1, S.ZL + 6))
    return c


def shot13():
    """The Beam: the beam sweeps through the rain and finds the boat. The boat turns away from the rocks."""
    c = ext_base(13, storm=1.0); k = c.clip
    boat = S.build_boat(c.set)
    path = boat_path_storm(k, f_turn=56, start=(-62.0, -50.0), speed=2.4)
    loc, rot = S.boat_motion(k, path, 1.0, 13)
    bake(boat, 'location', k.bf, loc); boat.rotation_mode = 'XYZ'; bake(boat, 'rotation_euler', k.bf, rot)
    i50 = int(np.searchsorted(k.f, 50))
    want = math.atan2(loc[i50, 1], loc[i50, 0])
    phase = want - 2 * math.pi * k.t[i50] / LENS_PERIOD
    lamp_ext(c, k.const(1.0), phase=phase)
    lightning_ext(c, [], None)
    b = smooth(loc, 30)
    pos = b + k.v((1, (22, 20, 15)), (120, (20, 22, 13))) + handheld(k, 0.05, 0.3, 13)
    tgt = b + np.array([0, 0, 1.5])
    camera(c, pos, tgt, 35, smooth(loc, 10), 8.0)
    rain_box_ext(c, (10, 10, 30), near=True)
    return c


def shot14():
    """Dawn: the storm is gone; pink dawn and a calm sea; the boat tied up safe at the jetty below the lighthouse."""
    c = ext_base(14, dawn=True); k = c.clip
    lamp_ext(c, k.const(0.0))
    boat = S.build_boat(c.set)
    m = c.moor
    path = np.concatenate([np.tile(np.array([m[0] + 4.0, m[1], 0.0]), (k.n, 1)), np.full((k.n, 1), 90.0)], 1)
    loc, rot = S.boat_motion(k, path, 0.08, 14)
    bake(boat, 'location', k.bf, loc); boat.rotation_mode = 'XYZ'; bake(boat, 'rotation_euler', k.bf, rot)
    for nm in ('WheelhouseGlow', 'BoatLamp'):
        bpy.data.materials[nm].node_tree.nodes['GLOW'].outputs[0].default_value = 0.3
    bpy.data.lights['BoatLight'].energy = 0.0
    for nm in ('WatchWinGlow', 'CottageWin'):
        bpy.data.materials[nm].node_tree.nodes['GLOW'].outputs[0].default_value = 0.6
    pos = k.v((1, (58, -50, 3.2)), (96, (56.5, -49, 3.4)))
    tgt = k.v((1, (28, -20, 9.5)), (96, (27.5, -19.5, 10)))
    camera(c, pos, tgt, 30, np.tile(np.array([m[0] + 4.0, m[1], 2.0]), (k.n, 1)), 8.0)
    return c


def scarf(c, cat_back, drape, prof=None):
    """a hand-knitted red scarf: hanging from the hand at its middle (shape 0) -> draped over the cat (shape 1)"""
    n, w = 60, 0.075
    FUR = 0.02                                   # sit on top of the coat, not inside it
    u = np.linspace(-1, 1, n)
    xs = u * 0.36
    if prof is not None:
        px, pz = prof
        zd = np.interp(xs + cat_back[0], px, pz, left=S.LEDGE_Z, right=S.LEDGE_Z)
        edge = (xs + cat_back[0] < px[0]) | (xs + cat_back[0] > px[-1])
        zd = np.where(edge, S.LEDGE_Z + 0.006, zd)
        zd = smooth(np.maximum(zd + FUR, S.LEDGE_Z + 0.006), 3)
    else:
        zd = np.maximum(cat_back[2] + 0.02 - 1.76 * np.clip(np.abs(xs) - 0.07, 0, None) ** 1.3, S.LEDGE_Z + 0.006)
    C1 = np.stack([cat_back[0] + xs, cat_back[1] + 0.01 * np.cos(u * 2), zd], -1)
    # hanging: an inverted U from the hand holding its middle
    C0 = np.stack([cat_back[0] + xs * 0.18 + 0.012 * np.sin(u * 9.0), cat_back[1] + 0.02 + 0.018 * np.sin(u * 6.5 + 0.7),
                   cat_back[2] + 0.47 - 0.42 * u ** 2 - 0.1 * np.abs(u)], -1)
    def strip(C, curl):
        side = np.array([0, 1.0, 0]); up = np.array([0, 0, 1.0])
        sag = curl[:, None] * up                 # the long edges droop: a soft fold, not a plank
        return np.concatenate([C - side * w - sag, C + side * w - sag])
    V0, V1 = strip(C0, 0.0 * u), strip(C1, 0.022 * np.clip((np.abs(u) - 0.1) / 0.3, 0, 1))
    F = np.array([[i, i + 1, n + i + 1, n + i] for i in range(n - 1)])
    m, t = new_mat('Scarf')
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    sp = t.n('ShaderNodeSeparateXYZ', Vector=tc)
    st = t.math('ABSOLUTE', t.math('SINE', t.math('MULTIPLY', sp.outputs[0], 60.0)))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.95)
    t.set(p, 'Base Color', t.mix(t.maprange(st, 0.6, 1.0), rgb('7a1410'), rgb('5a0c0a')))
    p.inputs['Sheen Weight'].default_value = 0.8
    b = t.n('ShaderNodeBump', Strength=0.6, Distance=0.004); t.set(b, 'Height', st); t.link(b, p.inputs['Normal'])
    t.link(p, t.n('ShaderNodeOutputMaterial').inputs['Surface'])
    ob = mesh_obj('Scarf', V0, F, coll=c.set, mats=[m])
    sol = ob.modifiers.new('Solid', 'SOLIDIFY'); sol.thickness = 0.008
    sub = ob.modifiers.new('Sub', 'SUBSURF'); sub.levels = 2; sub.render_levels = 2
    ob.shape_key_add(name='Basis')
    key = ob.shape_key_add(name='drape', from_mix=False); key.data.foreach_set('co', V1.astype(np.float32).ravel())
    bake(ob.data.shape_keys, 'key_blocks["drape"].value', c.clip.bf, drape)
    return ob


def shot15():
    """Warm: dawn in the lantern room. The cat asleep in the warm spot; the keeper's hand lays his scarf over it."""
    c = int_base(15, storm=False); k = c.clip; ctl = c.ctl
    ctl.pose_keys([(1, 'sleep'), (96, 'sleep')])
    cat_at(ctl, CAT_LEDGE + np.array([0, 0.08, 0]), 0)
    K.breathe(ctl, 0.28, 0.6, 0.4)
    ear_flick(ctl, [52], 'R', 14)
    ctl.add('tail4.y', 6 * sstep(50, 60, k.f) * np.sin(k.t * 3))
    ctl.bake_all()
    sd = unit(np.array([0.4, -1.0, 0.18]))
    S.dawn_world(c.sc, sd)
    sun = add_sun(c.set, sd, 3.5, (1.0, 0.72, 0.5), 1.0)
    lamp_int(c, k.const(0.0), spin=k.const(0.3))
    back = K.bone_point(ctl, 'chest', (0, -0.02, 0.21), 1)
    prof = body_profile(ctl, back[1], 1)
    back[2] = float(np.interp(back[0], *prof))
    drape = k.c((1, 0), (22, 0), (52, 1.0), (96, 1.0))
    sc_ = scarf(c, back, drape, prof)
    lower = k.c((1, 0.25), (22, 0.18), (52, 0.0), (96, 0.0))
    bake(sc_, 'location', k.bf, np.stack([0 * lower, 0 * lower, lower], -1))
    knit = bpy.data.materials['Sweater']; skin = bpy.data.materials['Skin']
    wrist = back + np.array([0.0, 0.03, 0.50])
    root, hand = S.arm('ArmScarf', c.set, [wrist + np.array([0.55, 0.35, 0.30]), wrist + np.array([0.25, 0.12, 0.08]), wrist], 0.55, knit, skin, side=1)
    away = k.c((1, 0.0), (54, 0.0), (70, 1.0), (96, 1.0))
    dn = k.c((1, 0.25), (22, 0.18), (52, 0.0), (56, 0.0), (96, 0.0))
    bake(root, 'location', k.bf, np.array(root.location) + np.stack([0.35 * away, 0.25 * away, dn - 0.22 * sstep(22, 52, k.f) + 0.45 * away], -1))
    head = cat_head(c)
    pos = k.v((1, (0.85, -1.02, S.LEDGE_Z + 0.55)), (96, (0.72, -1.12, S.LEDGE_Z + 0.42))) + handheld(k, 0.003, 0.3, 15)
    tgt = k.v((1, tuple(back + np.array([0, 0, 0.12]))), (60, tuple(back + np.array([0, 0, 0.0]))), (96, tuple(back + np.array([0, -0.03, -0.02]))))
    camera(c, pos, tgt, 40, np.tile(back, (k.n, 1)), 2.6)
    return c


def finish(c):
    sc = c.sc
    for o in bpy.data.objects:
        if o.name.startswith(('Headland', 'Boulders', 'Tower', 'Cottage', 'Jetty', 'Watch', 'Ceiling', 'LanternFloor', 'Ledge', 'Parapet', 'Glass', 'Rug', 'Stove')):
            o.cycles.use_motion_blur = False
    if PREVIEW:
        sc.render.resolution_percentage = 50
        sc.cycles.samples = 12
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=f'{ROOT}/build/shot{c.shot}.blend', compress=True)
    print('SAVED shot', c.shot, 'frames', c.N)


if __name__ == '__main__':
    which = [int(a) for a in sys.argv[sys.argv.index('--') + 1:] if a.isdigit()]
    for s in which:
        t0 = time.time()
        c = globals()[f'shot{s}']()
        finish(c)
        print('built in %.1fs' % (time.time() - t0))
