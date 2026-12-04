"""Per-frame QC on the finished frames: fireflies, dead/black pixels, frame-to-frame pops, duplicate frames."""
import cv2, numpy as np, sys
sys.path.insert(0, 'src'); import final as F
from concurrent.futures import ProcessPoolExecutor
def st(i):
    cv2.setNumThreads(1)
    x = cv2.imread(f'renders/graded/f_{i:04d}.png', -1).astype(np.float32) / 65535
    g = x.mean(-1); med = cv2.medianBlur((g * 255).astype(np.uint8), 5).astype(np.float32) / 255
    d = g - med
    hot = int(((d > 0.45)).sum())
    s = cv2.resize(g, (240, 100), interpolation=cv2.INTER_AREA)
    return i, float(g.mean()), hot, int((x >= 0.9995).all(-1).sum()), s
def main():
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(st, range(1, F.TOTAL + 1), chunksize=8))
    m = np.array([r[1] for r in R]); hot = np.array([r[2] for r in R]); clip = np.array([r[3] for r in R]); S = [r[4] for r in R]
    cuts = {F.START[s] + 1 for s in F.LEN}
    diff = np.array([0] + [np.abs(S[i] - S[i - 1]).mean() * 255 for i in range(1, len(S))])
    print('frames', len(R), ' mean brightness min/max %.3f %.3f' % (m.min(), m.max()))
    print('isolated hot pixels/frame: median %d max %d (f%d)' % (np.median(hot), hot.max(), hot.argmax() + 1))
    print('pure-white clipped pixels: max %d (f%d)' % (clip.max(), clip.argmax() + 1))
    print('near-duplicate frames:', [i + 1 for i in range(1, len(S)) if diff[i] < 0.02 and m[i] > 0.01][:10])
    pops = []
    for i in range(2, len(S) - 1):
        if i + 1 in cuts or i in cuts or i + 2 in cuts: continue
        nb = (diff[i - 1] + diff[i + 1]) / 2
        if diff[i] > 2.2 * nb + 0.6: pops.append((i + 1, round(float(diff[i]), 2), round(float(nb), 2)))
    print('brightness/structure pops (not cuts):', pops)


if __name__ == '__main__':
    main()
