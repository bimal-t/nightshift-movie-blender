"""final.py renders_dir out_dir [shots...]   (Night Shift)  : stabilise + grade every frame, write 16-bit PNGs with running index"""
import sys, os, numpy as np, cv2, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comp as C
from concurrent.futures import ProcessPoolExecutor
LEN = {1: 96, 2: 96, 3: 72, 4: 96, 5: 96, 6: 96, 7: 120, 8: 72, 9: 96, 10: 120, 11: 72, 12: 96, 13: 120, 14: 96, 15: 96}   # 1440 = 60 s, keep in step with src/film.py
START = {}; _n = 0
for s in LEN: START[s] = _n; _n += LEN[s]
TOTAL = _n
TAIL = 0


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def gain(shot, f):
    g = 1.0
    if shot == 1: g *= ss(0.0, 20, f)                         # up from black
    if shot == 15: g *= 1 - ss(70, 96.5, f)                   # the cat sleeps, the film fades
    return float(g)


def enc(x): return np.log2(np.maximum(x, 0) * 64 + 1) / 8.0
def dec(y): return (np.exp2(y * 8.0) - 1) / 64


def gray8(e):
    g = (e * np.array([.2126, .7152, .0722], np.float32)).sum(-1)
    return np.clip(g * 330, 0, 255).astype(np.uint8)


def warp(nb, ref_g, nb_g, dis):
    fl = dis.calc(ref_g, nb_g, None)
    h, w = ref_g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(nb, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), np.linalg.norm(fl, axis=2)


def stabilise(prev, cur, nxt, sigma=0.016, w_n=0.62):
    """motion compensated, edge-stopping 3-tap temporal filter in log space (kills denoiser boil, never ghosts)"""
    e0 = enc(cur); g0 = gray8(e0)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    acc = e0.copy(); ws = np.ones(e0.shape[:2] + (1,), np.float32)
    for nb in (prev, nxt):
        if nb is None: continue
        e = enc(nb); wv, mag = warp(e, g0, gray8(e), dis)
        d = np.abs(wv - e0).max(-1)
        d = cv2.GaussianBlur(d, (0, 0), 1.3)
        w = w_n * np.exp(-(d / sigma) ** 2) * np.clip(1.4 - mag / 22.0, 0, 1)
        w = w[..., None].astype(np.float32)
        acc += wv * w; ws += w
    return dec(acc / ws)


def load(rd, shot, k):
    return C.load(f'{rd}/s{shot}_{k:04d}.exr')


def job(a):
    rd, od, shot, f = a
    idx = START[shot] + f
    out = f'{od}/f_{idx:04d}.png'
    p = lambda k: f'{rd}/s{shot}_{k:04d}.exr'
    cv2.setNumThreads(1)
    cur = load(rd, shot, f)
    prv = load(rd, shot, f - 1) if f > 1 else None
    nx = load(rd, shot, f + 1) if f < LEN[shot] else None
    x = stabilise(prv, cur, nx)
    y = C.grade(x, shot, gain(shot, f))
    if shot == 1: y = C.title(y, ss(30, 46, f) * (1 - ss(78, 94, f)))
    y = C.grain(y, idx)
    cv2.imwrite(out, (y[..., ::-1] * 65535 + 0.5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return idx


if __name__ == '__main__':
    rd, od = sys.argv[1], sys.argv[2]
    shots = [int(s) for s in sys.argv[3:]] or list(LEN)
    os.makedirs(od, exist_ok=True)
    jobs = [(rd, od, s, f) for s in shots for f in range(1, LEN[s] + 1) if os.path.exists(f'{rd}/s{s}_{f:04d}.exr')]
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            if i % 60 == 0: print('comp', i, '/', len(jobs), '%.0fs' % (time.time() - t0), flush=True)
    print('COMP DONE', len(jobs), '%.0fs' % (time.time() - t0))
