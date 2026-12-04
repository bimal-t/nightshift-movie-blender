"""Geometry + noise + grooming toolkit (numpy only, runs inside Blender's python)."""
import numpy as np, math

# ------------------------------------------------------------------ noise
_rng = np.random.default_rng(1234)
_perm = _rng.permutation(256)
_perm = np.concatenate([_perm, _perm, _perm])
_g = _rng.normal(size=(256, 3)); _g /= np.linalg.norm(_g, axis=1, keepdims=True)


def perlin(p):
    """p (...,3) -> (...) gradient noise approx [-1,1]"""
    p = np.asarray(p, np.float64)
    pi = np.floor(p).astype(np.int64)
    pf = p - pi
    pi &= 255
    u = pf * pf * pf * (pf * (pf * 6 - 15) + 10)
    X, Y, Z = pi[..., 0], pi[..., 1], pi[..., 2]
    out = 0
    for dx in (0, 1):
        wx = u[..., 0] if dx else 1 - u[..., 0]
        for dy in (0, 1):
            wy = u[..., 1] if dy else 1 - u[..., 1]
            for dz in (0, 1):
                wz = u[..., 2] if dz else 1 - u[..., 2]
                h = _perm[_perm[_perm[(X + dx) & 255] + ((Y + dy) & 255)] + ((Z + dz) & 255)] & 255
                g = _g[h]
                d = g[..., 0] * (pf[..., 0] - dx) + g[..., 1] * (pf[..., 1] - dy) + g[..., 2] * (pf[..., 2] - dz)
                out = out + wx * wy * wz * d
    return out * 1.5


def fbm(p, octaves=4, lac=2.03, gain=0.5):
    p = np.asarray(p, np.float64)
    a, s, t = 1.0, 0.0, 0.0
    for i in range(octaves):
        s = s + a * perlin(p + i * 17.3)
        t += a
        a *= gain
        p = p * lac
    return s / t


def ridged(p, octaves=4, lac=2.05, gain=0.5):
    p = np.asarray(p, np.float64)
    a, s, t = 1.0, 0.0, 0.0
    for i in range(octaves):
        s = s + a * (1 - np.abs(perlin(p + i * 31.7))) ** 2
        t += a
        a *= gain
        p = p * lac
    return s / t


def noise_vec(p):
    return np.stack([perlin(p + 11.1), perlin(p + 47.7), perlin(p + 93.3)], -1)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ------------------------------------------------------------------ quad sphere
def quadsphere(n):
    """Returns verts (unit), quads (idx), face-corner uvs (nf,4,2). Welded cube-sphere -> no poles, no seams."""
    g = np.tan(np.linspace(-1, 1, n + 1) * math.pi / 4)
    A, B = np.meshgrid(g, g, indexing='ij')
    ONE = np.ones_like(A)
    faces = [(ONE, A, B), (-ONE, -A, B), (-A, ONE, B), (A, -ONE, B), (-B, A, ONE), (B, A, -ONE)]
    V, F, UV = [], [], []
    iu = np.linspace(0, 1, n + 1)
    U0, V0 = np.meshgrid(iu, iu, indexing='ij')
    for k, (x, y, z) in enumerate(faces):
        base = k * (n + 1) ** 2
        V.append(np.stack([x, y, z], -1).reshape(-1, 3))
        idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1) + base
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        F.append(q)
        cu, cv = k % 3, k // 3
        m = 0.03
        uu = (cu + m + (1 - 2 * m) * U0) / 3
        vv = (cv + m + (1 - 2 * m) * V0) / 2
        uvg = np.stack([uu, vv], -1).reshape(-1, 2)
        UV.append(uvg[q - base])
    V = np.concatenate(V); F = np.concatenate(F); UV = np.concatenate(UV)
    V = unit(V)
    key = np.round(V * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    V = V[first]
    F = inv[F]
    # fix orientation to point outward
    c = V[F].mean(1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (nrm * c).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    UV[flip] = UV[flip][:, ::-1]
    return V, F, UV


def vnormals(V, F):
    if F.shape[1] == 4:
        n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
    else:
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(F.shape[1]):
        np.add.at(out, F[:, k], n)
    return unit(out)


def edges_of(F):
    k = F.shape[1]
    e = np.concatenate([F[:, [i, (i + 1) % k]] for i in range(k)])
    e = np.unique(np.sort(e, 1), axis=0)
    return e


def laplacian(V, E):
    acc = np.zeros_like(V)
    cnt = np.zeros(len(V))
    np.add.at(acc, E[:, 0], V[E[:, 1]]); np.add.at(acc, E[:, 1], V[E[:, 0]])
    np.add.at(cnt, E[:, 0], 1); np.add.at(cnt, E[:, 1], 1)
    return acc / cnt[:, None] - V


# ------------------------------------------------------------------ SDF helpers
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def sd_sphere(p, c, r):
    return np.linalg.norm(p - np.asarray(c), axis=-1) - r


def sd_ellipsoid(p, c, r):
    q = p - np.asarray(c); r = np.asarray(r, float)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_cone_capsule(p, a, b, ra, rb):
    a = np.asarray(a, float); b = np.asarray(b, float)
    pa = p - a; ba = b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - (ra + (rb - ra) * h)


def sd_grad_raw(f, p, e=1e-4):
    ex = np.array([e, 0, 0]); ey = np.array([0, e, 0]); ez = np.array([0, 0, e])
    return np.stack([f(p + ex) - f(p - ex), f(p + ey) - f(p - ey), f(p + ez) - f(p - ez)], -1) / (2 * e)


def sd_grad(f, p, e=1e-4):
    return unit(sd_grad_raw(f, p, e))


def project_sdf(f, V, it=6):
    for _ in range(it):
        g = sd_grad_raw(f, V)
        step = f(V)[..., None] * g / np.maximum((g * g).sum(-1, keepdims=True), 1e-3)
        sl = np.linalg.norm(step, axis=-1, keepdims=True)
        step = step * np.minimum(1, 0.05 / np.maximum(sl, 1e-9))
        V = V - step
    return V


def sdf_mesh(f, center, n=48, rmax=3.0, relax=60):
    """Quad-sphere shrink-wrapped on an SDF, with tangential relaxation -> clean even quads."""
    D, F, UV = quadsphere(n)
    center = np.asarray(center, float)
    # outside->in ray bisect for star-shaped start
    lo = np.zeros(len(D)); hi = np.full(len(D), rmax)
    # march outward to find the last inside point
    ts = np.linspace(0, rmax, 160)
    last = np.zeros(len(D))
    for t in ts:
        ins = f(center + D * t) < 0
        last[ins] = t
    lo = last; hi = last + rmax / 159
    for _ in range(24):
        m = (lo + hi) / 2
        ins = f(center + D * m[:, None]) < 0
        lo = np.where(ins, m, lo); hi = np.where(ins, hi, m)
    V = center + D * lo[:, None]
    E = edges_of(F)
    for i in range(relax):
        L = laplacian(V, E)
        N = vnormals(V, F)
        L = L - (L * N).sum(1, keepdims=True) * N
        V = V + 0.6 * L
        if i % 4 == 3 or i == relax - 1:
            V = project_sdf(f, V, 2)
    V = project_sdf(f, V, 4)
    return V, F, UV


# ------------------------------------------------------------------ surface sampling / grooming
class Surf:
    """Triangulated view on a quad mesh with corner uvs for hair rooting."""

    def __init__(self, V, F, UV):
        self.V = V
        self.T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        self.TUV = np.concatenate([UV[:, [0, 1, 2]], UV[:, [0, 2, 3]]])
        self.N = vnormals(V, F)
        a, b, c = V[self.T[:, 0]], V[self.T[:, 1]], V[self.T[:, 2]]
        self.area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        self.cent = (a + b + c) / 3

    def sample(self, n, density, rng):
        w = self.area * density(self.cent)
        cdf = np.cumsum(w); cdf /= cdf[-1]
        # stratified in cdf for evenness
        u = (np.arange(n) + rng.random(n)) / n
        t = np.searchsorted(cdf, u)
        t = np.clip(t, 0, len(w) - 1)
        r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
        b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], -1)
        P = (self.V[self.T[t]] * b[..., None]).sum(1)
        N = unit((self.N[self.T[t]] * b[..., None]).sum(1))
        uv = (self.TUV[t] * b[..., None]).sum(1)
        # thin out by density again (rejects area-edge bleed)
        return P, N, uv


def knn_idx(points, queries):
    from mathutils.kdtree import KDTree
    kd = KDTree(len(points))
    for i, p in enumerate(points):
        kd.insert(p, i)
    kd.balance()
    return np.fromiter((kd.find(q)[1] for q in queries), dtype=np.int64, count=len(queries))


def groom(P, N, flow, length, lean, K=6, curl=0.12, clump=0.5, clump_n=2500, clump_pow=1.2,
          clump2=0.35, clump2_n=14000, rand_dir=0.16, rand_len=0.22, droop=0.0, seed=0, wave=0.0):
    """Returns pts (n,K,3).
    flow : (n,3) preferred tangent dir, lean: 0=straight out .. 1=flat along flow
    """
    rng = np.random.default_rng(seed)
    n = len(P)
    flow = flow - (flow * N).sum(1, keepdims=True) * N
    flow = unit(flow)
    lean = np.broadcast_to(np.asarray(lean, float), (n,))[:, None]
    length = length * (1 + rand_len * (rng.random(n) * 2 - 1.2))
    t = np.linspace(0, 1, K)
    d0 = unit(N * (1 - 0.75 * lean) + flow * 0.75 * lean)
    d1 = unit(N * np.maximum(1 - lean * 1.15, 0.06) + flow * lean * 1.15)
    jit = rng.normal(size=(n, 3)) * rand_dir
    jit -= (jit * N).sum(1, keepdims=True) * N * 0.7
    low = noise_vec(P * 4.0 + 3.1) * 0.35
    low -= (low * N).sum(1, keepdims=True) * N
    d0 = unit(d0 + 0.3 * jit + 0.5 * low); d1 = unit(d1 + jit + low)
    pts = np.zeros((n, K, 3))
    cur = P.copy()
    pts[:, 0] = cur
    phase = rng.random(n) * 6.28
    side = unit(np.cross(d1, N) + 1e-6)
    for k in range(1, K):
        tm = (t[k] + t[k - 1]) / 2
        d = unit(d0 * (1 - tm) + d1 * tm + np.array([0, 0, -droop]) * tm)
        cur = cur + d * (length * (t[k] - t[k - 1]))[:, None]
        off = 0
        if curl:
            off = side * (np.sin(phase + t[k] * 5.0) * curl * length * t[k])[:, None]
        pts[:, k] = cur + off
    # hierarchical clumping
    for amt, cn, pw, sd in ((clump2, clump2_n, 1.0, 5), (clump, clump_n, clump_pow, 9)):
        if amt <= 0: continue
        r2 = np.random.default_rng(seed + sd)
        gi = r2.choice(n, size=min(cn, n), replace=False)
        near = gi[knn_idx(P[gi], P)]
        gp = pts[near]
        ca = amt * (0.65 + 0.7 * r2.random(len(gi)))
        camt = ca[np.searchsorted(np.sort(gi), near)] if False else amt
        rnd = (0.55 + 0.6 * rng.random(n))[:, None]
        for k in range(1, K):
            a = np.clip(camt * rnd * t[k] ** pw, 0, 0.92)
            # target: guide point + small residual so clumps stay volumetric
            pts[:, k] = pts[:, k] * (1 - a) + gp[:, k] * a
    return pts
