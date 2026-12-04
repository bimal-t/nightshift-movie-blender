"""peek.py -- quick shape / coat check WITHOUT rendering: orthographic point splats of every mesh vertex
and fur strand point (with their 'col' colours) from four sides, written as one PNG.

    Blender -b --factory-startup build/cat.blend -P src/peek.py -- lookdev/peek_cat.png [px_per_m] [frame]
(curves are shown at rest: fur does not follow a pose here, meshes do)
"""
import bpy, sys, os, math
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:]
out = argv[0]
ppm = float(argv[1]) if len(argv) > 1 else 1000.0
if len(argv) > 2: bpy.context.scene.frame_set(int(argv[2]))
OBJS = bpy.data.collections['CAT'].all_objects if 'CAT' in bpy.data.collections else bpy.context.scene.objects
CROP = [float(v) for v in argv[3:7]] if len(argv) > 6 else None      # cx cy cz radius: only points inside
dg = bpy.context.evaluated_depsgraph_get()
pts, cols = [], []
for ob in OBJS:
    if ob.type == 'MESH':
        me = ob.evaluated_get(dg).to_mesh()
        n = len(me.vertices)
        co = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        M = np.array(ob.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
        a = me.attributes.get('col')
        if a is not None and a.domain == 'POINT':
            c = np.zeros(n * 4, np.float32); a.data.foreach_get('color', c); c = c.reshape(-1, 4)[:, :3]
        else:
            c = np.tile([0.85, 0.75, 0.2] if ob.name.startswith('Eye') else [0.7, 0.45, 0.45], (n, 1))
        ob.evaluated_get(dg).to_mesh_clear()
        pts.append(co); cols.append(c)
    elif ob.type == 'CURVES':
        cv = ob.data
        n = len(cv.points)
        co = np.zeros(n * 3, np.float32); cv.attributes['position'].data.foreach_get('vector', co); co = co.reshape(-1, 3)
        M = np.array(ob.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
        a = cv.attributes.get('col')
        if a is not None:
            c = np.zeros(len(cv.curves) * 4, np.float32); a.data.foreach_get('color', c); c = c.reshape(-1, 4)[:, :3]
            sizes = np.zeros(len(cv.curves), np.int32); cv.curves.foreach_get('points_length', sizes) if hasattr(cv.curves[0], 'points_length') else None
            c = np.repeat(c, n // len(cv.curves), 0)
        else:
            c = np.tile([0.95, 0.95, 0.92], (n, 1))
        pts.append(co); cols.append(c)
P = np.concatenate(pts); C = np.concatenate(cols)
if CROP:
    keep = np.linalg.norm(P - np.array(CROP[:3]), axis=1) < CROP[3]
    P, C = P[keep], C[keep]
lo = P.min(0); hi = P.max(0); ctr = (lo + hi) / 2
print('bounds', lo.round(3), hi.round(3))


def view(yaw, pitch, W=440, H=440):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Q = (P - ctr) @ (Rx @ Rz).T            # camera looks along +Y after rotation
    x = (Q[:, 0] * ppm + W / 2).astype(int); y = (H / 2 - Q[:, 2] * ppm).astype(int); d = Q[:, 1]
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    o = np.argsort(-d[ok])                 # far first, near overwrite
    img = np.full((H, W, 3), 0.18)
    xx, yy, dd, cc = x[ok][o], y[ok][o], d[ok][o], C[ok][o]
    shade = np.clip(1.0 - (dd - dd.min()) / (np.ptp(dd) + 1e-9) * 0.55, 0, 1)[:, None]
    img[yy, xx] = cc ** (1 / 2.2) * shade
    return img


# front (camera at -Y), 3/4 front-left, side (from +X, the cat's left), top
row = np.concatenate([view(0, 0), view(math.radians(-40), math.radians(-12)), view(math.radians(-90), 0), view(0, math.radians(89))], 1)
H, W, _ = row.shape
im = bpy.data.images.new('peek', W, H, alpha=False)
rgba = np.concatenate([row[::-1], np.ones((H, W, 1))], 2).astype(np.float32)
im.pixels.foreach_set(rgba.ravel())
im.filepath_raw = os.path.abspath(out); im.file_format = 'PNG'; im.save()
print('WROTE', out)
