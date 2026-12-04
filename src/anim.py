"""Animation toolkit: monotone spline channels, springs, follow-through, baking to layered actions."""
import bpy, math, numpy as np
from mathutils import Matrix, Vector, Quaternion

PAD = 6


class Clip:
    def __init__(self, N, off=0):
        self.N = N
        self.bf = np.arange(1 - PAD, N + PAD + 1).astype(float)   # frames written to the scene
        self.f = self.bf + off                                     # authored timeline
        self.n = len(self.f)
        self.t = (self.f - 1) / 24.0

    # -- channels
    def c(self, *keys):
        """monotone cubic through (frame, value) keys: eased extremes, smooth breakdowns, never overshoots"""
        keys = sorted(keys)
        x = np.array([k[0] for k in keys], float); y = np.array([k[1] for k in keys], float)
        f = np.clip(self.f, x[0], x[-1])
        if len(x) == 1: return np.full(self.n, y[0])
        h = np.diff(x); d = np.diff(y) / h
        m = np.zeros(len(x))
        for i in range(1, len(x) - 1):
            if d[i - 1] * d[i] > 0:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        i = np.clip(np.searchsorted(x, f, side='right') - 1, 0, len(x) - 2)
        s = (f - x[i]) / h[i]
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2; h11 = s ** 3 - s ** 2
        return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]

    def v(self, *keys):
        return np.stack([self.c(*[(k[0], k[1][j]) for k in keys]) for j in range(len(keys[0][1]))], -1)

    def const(self, v):
        return np.full(self.n, float(v))

    def drift(self, amp, hz, seed=0):
        """slow organic moving-hold noise (sum of incommensurate sines)"""
        r = np.random.default_rng(seed); o = 0
        for k, a in ((1.0, 1.0), (1.73, 0.5), (2.91, 0.22)):
            o = o + a * np.sin(2 * math.pi * hz * k * self.t + r.random() * 6.28)
        return amp * o / 1.4

    def delay(self, a, frames):
        return np.interp(self.f - frames, self.f, a)

    def spring(self, x, hz=3.0, z=0.35, sub=16):
        """second-order follow-through of x"""
        x = np.asarray(x, float)
        w = 2 * math.pi * hz; dt = 1 / 24 / sub
        out = np.zeros_like(x); p = x[0].copy() if x.ndim > 1 else x[0]; vel = p * 0
        for i in range(self.n):
            a = x[max(i - 1, 0)]; b = x[i]
            for k in range(sub):
                tgt = a + (b - a) * (k + 1) / sub
                acc = w * w * (tgt - p) - 2 * z * w * vel
                vel = vel + acc * dt; p = p + vel * dt
            out[i] = p
        return out


def smooth(a, n=1):
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(n):
        if a.ndim == 1:
            a = np.convolve(np.pad(a, 1, mode='edge'), k, 'valid')
        else:
            a = np.stack([np.convolve(np.pad(a[:, j], 1, mode='edge'), k, 'valid') for j in range(a.shape[1])], -1)
    return a


# ------------------------------------------------------------------ baking
def channelbag(idb):
    ad = idb.animation_data_create()
    if ad.action is None:
        act = bpy.data.actions.new(idb.name + '_act')
        slot = act.slots.new(id_type=idb.id_type, name=idb.name)
        ad.action = act
        ad.action_slot = slot
        layer = act.layers.new('L')
        layer.strips.new(type='KEYFRAME')
    act = ad.action
    return act.layers[0].strips[0].channelbag(ad.action_slot, ensure=True)


def bake(idb, path, frames, arr, index=-1):
    cb = channelbag(idb)
    arr = np.asarray(arr, float)
    if arr.ndim == 1:
        arr = arr[:, None]; idxs = [max(index, 0)]
    else:
        idxs = range(arr.shape[1])
    for j, i in enumerate(idxs):
        for old in [c for c in cb.fcurves if c.data_path == path and c.array_index == i]:
            cb.fcurves.remove(old)
        fc = cb.fcurves.new(path, index=i)
        n = len(frames)
        fc.keyframe_points.add(n)
        co = np.empty(n * 2, np.float32); co[0::2] = frames; co[1::2] = arr[:, j]
        fc.keyframe_points.foreach_set('co', co)
        fc.keyframe_points.foreach_set('interpolation', np.ones(n, np.int32))
        fc.update()
