"""High-level pose channels for the cat -> baked bones, eyes, breathing, fur wind.

Angles are degrees about world axes at each bone's rest orientation (the cat faces -Y):
  pitch + = tip goes down / back         yaw + = turns to the cat's left (+X)       roll + = tilts toward its right
Pitch accumulates down the chain (spine -> chest -> neck -> head).
Root channels: x, y, z (m), heading (deg about Z), rpitch (deg, + = nose down), rroll.
Every channel is a numpy array over clip.bf.
"""
import bpy, math, numpy as np
from mathutils import Matrix, Vector
from anim import Clip, bake, smooth

BONES = ('spine', 'chest', 'neck', 'head', 'ear_L', 'ear_R', 'leg_FL', 'leg_FR', 'paw_FL', 'paw_FR',
         'leg_BL', 'leg_BR', 'foot_BL', 'foot_BR', 'tail1', 'tail2', 'tail3', 'tail4')


def Rx(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def Ry(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def Rz(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


# ------------------------------------------------------------------ named poses
# keys: root (x, y, z, heading, rpitch); <bone> (pitch, roll, yaw); lid; pupil; gaze (yaw, pitch)
SIT = dict()
ALERT = dict(neck=(-6, 0, 0), head=(-6, 0, 0), ear_L=(-6, -4, 0), ear_R=(-6, 4, 0))
WATCH = dict(neck=(-4, 0, 0), head=(4, 0, 0), ear_L=(-4, -6, 0), ear_R=(-4, 6, 0))            # gazing out at the sea
EARSBACK = dict(neck=(4, 0, 0), head=(6, 0, 0), ear_L=(-35, 55, 0), ear_R=(-35, -55, 0), tail3=(0, 0, 14), tail4=(0, 0, 20))
PEER = dict(root=(0, -0.03, 0, 0, 0), spine=(16, 0, 0), chest=(18, 0, 0), neck=(22, 0, 0), head=(24, 0, 0),
            leg_FL=(-8, 0, 0), leg_FR=(-8, 0, 0), ear_L=(-10, -4, 0), ear_R=(-10, 4, 0))
CROUCH = dict(root=(0, 0, -0.03, 0, 18), spine=(8, 0, 0), chest=(10, 0, 0), neck=(-14, 0, 0), head=(-18, 0, 0),
              leg_FL=(-10, 0, 0), leg_FR=(-10, 0, 0), paw_FL=(14, 0, 0), paw_FR=(14, 0, 0),
              ear_L=(-10, -4, 0), ear_R=(-10, 4, 0), tail2=(-10, 0, 0), tail3=(-14, 0, 0))
STRETCH = dict(root=(0, 0, 0, 0, 52), spine=(-6, 0, 0), chest=(-8, 0, 0), neck=(-22, 0, 0), head=(-24, 0, 0),
               leg_FL=(-62, 0, 0), leg_FR=(-58, 0, 0), paw_FL=(-10, 0, 0), paw_FR=(-12, 0, 0),
               leg_BL=(40, 0, 0), leg_BR=(40, 0, 0), foot_BL=(70, 0, 0), foot_BR=(70, 0, 0),
               ear_L=(-20, 10, 0), ear_R=(-20, -10, 0), tail1=(-30, 0, 0), tail2=(-10, 0, 0))
TUCK = dict(root=(0, 0, 0, 0, 40), spine=(4, 0, 0), chest=(4, 0, 0), neck=(-10, 0, 0), head=(-6, 0, 0),
            leg_FL=(-40, 0, 0), leg_FR=(-36, 0, 0), paw_FL=(20, 0, 0), paw_FR=(20, 0, 0),
            leg_BL=(10, 0, 0), leg_BR=(10, 0, 0), foot_BL=(20, 0, 0), foot_BR=(20, 0, 0), tail1=(-20, 0, 0))
LAND = dict(root=(0, 0, -0.03, 0, 24), spine=(10, 0, 0), chest=(14, 0, 0), neck=(-16, 0, 0), head=(-14, 0, 0),
            leg_FL=(-6, 0, 0), leg_FR=(-6, 0, 0), ear_L=(-8, -6, 0), ear_R=(-8, 6, 0), tail2=(-16, 0, 0))
PAW = dict(spine=(6, 0, 0), chest=(10, 0, 0), neck=(6, 0, 0), head=(14, 0, -6),
           leg_FL=(-72, 6, 8), paw_FL=(36, 0, 0), ear_L=(-8, -6, 0), ear_R=(-8, 6, 0))
SLEEP = dict(root=(0, 0, -0.012, 0, 0), spine=(6, 0, 0), chest=(10, 0, 0), neck=(26, 0, -6), head=(22, 4, -10),
             ear_L=(8, -16, 0), ear_R=(8, 16, 0), tail4=(0, 0, 10), lid=1.0, pupil=0.2)
POSES = dict(sit=SIT, alert=ALERT, watch=WATCH, earsback=EARSBACK, peer=PEER, crouch=CROUCH, stretch=STRETCH,
             tuck=TUCK, land=LAND, paw=PAW, sleep=SLEEP)
ROOT = ('x', 'y', 'z', 'heading', 'rpitch')


class CatCtl:
    def __init__(self, clip, coll_objects):
        self.k = clip
        ob = {o.name: o for o in coll_objects}
        self.rig = ob['CatRig']; self.body = ob['CatBody']
        self.eyes = {s: ob['Eye_' + s] for s in 'LR'}
        self.furs = [o for o in coll_objects if o.type == 'CURVES' and 'FurDeform' in o.modifiers]
        self.rest = {b: np.array(self.rig.data.bones[b].matrix_local.to_3x3()) for b in BONES}
        z = clip.const(0)
        self.ch = {}
        for n in ROOT + ('rroll', 'lid', 'gyaw', 'gpitch', 'conv', 'inhale', 'windx', 'windy', 'windz', 'shine'):
            self.ch[n] = z.copy()
        self.ch['pupil'] = clip.const(0.25)
        self.ch['flutter'] = clip.const(0.01)
        for b in BONES:
            for a in ('p', 'r', 'y'):
                self.ch[f'{b}.{a}'] = z.copy()

    # -- authoring
    def pose_keys(self, keys):
        """[(frame, pose dict or name)] through the monotone spline; channels no pose names stay as they are"""
        keys = [(f, POSES[p] if isinstance(p, str) else p) for f, p in keys]
        names = set()
        for f, p in keys: names |= set(self.flatten(p))
        for name in names:
            dflt = 0.25 if name == 'pupil' else 0.0
            self.ch[name] = self.k.c(*[(f, self.flatten(p).get(name, dflt)) for f, p in keys])

    @staticmethod
    def flatten(p):
        out = {}
        for k, v in p.items():
            if k == 'root':
                for n, x in zip(ROOT, v): out[n] = x
            elif k in ('lid', 'pupil', 'shine'):
                out[k] = v
            elif k == 'gaze':
                out['gyaw'], out['gpitch'] = v
            else:
                for a, x in zip('pry', v): out[f'{k}.{a}'] = x
        return out

    def add(self, name, arr): self.ch[name] = self.ch[name] + arr

    def set(self, name, arr): self.ch[name] = arr if isinstance(arr, np.ndarray) else self.k.const(arr)

    def blink(self, frames, dur=5.0):
        b = np.zeros(self.k.n)
        for f0 in frames:
            x = (self.k.f - f0) / (dur * 0.5)
            b = np.maximum(b, np.clip(1 - np.abs(x), 0, 1) ** 0.6)
        self.ch['lid'] = np.maximum(self.ch['lid'], b)

    # -- bake
    def _rot(self, b, p, r, y):
        Q = Rz(y) @ Rx(p) @ Ry(r)
        R = self.rest[b]
        L = R.T[None] @ Q @ R[None]
        qs = np.zeros((self.k.n, 4)); prev = None
        for i in range(self.k.n):
            q = Matrix(L[i].tolist()).to_quaternion()
            if prev is not None and prev.dot(q) < 0: q.negate()
            prev = q; qs[i] = q
        self.rig.pose.bones[b].rotation_mode = 'QUATERNION'
        bake(self.rig, f'pose.bones["{b}"].rotation_quaternion', self.k.bf, qs)

    def bake_all(self):
        k, c = self.k, self.ch
        f = k.bf
        self.rig.rotation_mode = 'XYZ'
        bake(self.rig, 'location', f, np.stack([c['x'], c['y'], c['z']], -1))
        bake(self.rig, 'rotation_euler', f, np.radians(np.stack([c['rpitch'], c['rroll'], c['heading']], -1)))
        for b in BONES:
            self._rot(b, c[b + '.p'], c[b + '.r'], c[b + '.y'])
        lid = np.clip(c['lid'], 0, 1)
        for s in 'LR':
            e = self.eyes[s]; e.rotation_mode = 'XYZ'
            bake(e, '["lid"]', f, lid)
            bake(e, '["pupil"]', f, np.clip(c['pupil'], 0, 1))
            bake(e, '["shine"]', f, np.clip(c['shine'], 0, 1))
            bake(e, 'scale', f, np.stack([1 + 0 * lid, 1 - 0.2 * lid, 1 - 0.12 * lid], -1))
            bake(e, 'delta_location', f, np.stack([0 * lid, 0.0012 * lid, 0 * lid], -1))
            yaw = c['gyaw'] + (-1 if s == 'L' else 1) * c['conv']
            bake(e, 'rotation_euler', f, np.radians(np.stack([-c['gpitch'], 0 * lid, yaw], -1)))
        bake(self.body.data.shape_keys, 'key_blocks["inhale"].value', f, c['inhale'])
        h = np.radians(c['heading'])
        wx = c['windx'] * np.cos(h) + c['windy'] * np.sin(h); wy = -c['windx'] * np.sin(h) + c['windy'] * np.cos(h)
        for fo in self.furs:
            ng = fo.modifiers['FurDeform'].node_group
            ids = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, 'in_out', '') == 'INPUT'}
            for nm, a in (('WindX', wx), ('WindY', wy), ('WindZ', c['windz']), ('Flutter', c['flutter']), ('Time', k.t + 2.0)):
                bake(fo, f'modifiers["FurDeform"]["{ids[nm]}"]', f, a)


def bone_point(ctl, bone, rest_pt, frame):
    """world position of a rest-pose point carried by a bone at a frame"""
    bpy.context.scene.frame_set(int(frame))
    pb = ctl.rig.pose.bones[bone]
    M = ctl.rig.matrix_world @ pb.matrix @ ctl.rig.data.bones[bone].matrix_local.inverted()
    return np.array(M @ Vector(rest_pt))


def head_point(ctl, rest_pt, frame): return bone_point(ctl, 'head', rest_pt, frame)


def track(ctl, bone, rest_pt, frames=None):
    k = ctl.k
    return np.array([bone_point(ctl, bone, rest_pt, f) for f in (k.bf if frames is None else frames)])


def aim_eyes(ctl, target, weight=1.0, maxyaw=26, maxpitch=22):
    """Point both eyes at a world target (N x 3 over clip.bf). Run after bake_all; re-bakes."""
    from cat import EYE_C
    k = ctl.k
    w = np.broadcast_to(np.asarray(weight, float), (k.n,))
    yaw = np.zeros(k.n); pit = np.zeros(k.n)
    mid = Vector(tuple((EYE_C[0] + EYE_C[1]) / 2))
    for i, fr in enumerate(k.bf):
        bpy.context.scene.frame_set(int(fr))
        pb = ctl.rig.pose.bones['head']
        M = ctl.rig.matrix_world @ pb.matrix @ ctl.rig.data.bones['head'].matrix_local.inverted()
        d = M.inverted() @ Vector(target[i]) - mid
        yaw[i] = math.degrees(math.atan2(d.x, -d.y))
        pit[i] = math.degrees(math.atan2(d.z, math.hypot(d.x, d.y)))
    yaw = smooth(np.clip(yaw, -maxyaw, maxyaw)); pit = smooth(np.clip(pit, -maxpitch, maxpitch))
    ctl.ch['gyaw'] = ctl.ch['gyaw'] * (1 - w) + yaw * w
    ctl.ch['gpitch'] = ctl.ch['gpitch'] * (1 - w) + pit * w
    ctl.bake_all()


def breathe(ctl, hz=0.4, amp=0.5, base=0.4):
    ctl.add('inhale', base + amp * np.sin(2 * math.pi * hz * ctl.k.t))


def leap(ctl, f0, f1, p0, p1, apex):
    """ballistic root path from p0 (take-off) to p1 (landing) between frames f0 and f1, apex height above the higher end"""
    k = ctl.k
    u = np.clip((k.f - f0) / (f1 - f0), 0, 1)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    top = max(p0[2], p1[2]) + apex
    # parabola through p0.z at u=0, top at u=um, p1.z at u=1
    a0, a1 = top - p0[2], top - p1[2]
    um = 1 / (1 + math.sqrt(a1 / a0)) if a0 > 0 else 0.0
    zc = np.where(u < um, top - a0 * ((u - um) / max(um, 1e-6)) ** 2, top - a1 * ((u - um) / max(1 - um, 1e-6)) ** 2)
    xy = p0[:2] + (p1[:2] - p0[:2]) * u[:, None]
    P = np.concatenate([xy, zc[:, None]], 1)
    P[k.f < f0] = p0; P[k.f > f1] = p1
    return P
