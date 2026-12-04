"""camview.py -- composition check WITHOUT rendering: splat every visible mesh vertex (and fur point) through the
shot camera at a few frames, coloured by 'col' or a per-object tint, nearest point wins. Writes one PNG strip.

    Blender -b --factory-startup build/shotN.blend -P src/camview.py -- out.png f1 f2 f3 ...
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:]
out = argv[0]; frames = [int(a) for a in argv[1:]] or [1]
sc = bpy.context.scene
W, H = 480, 201
SKIP = ('Sea', 'Rain', 'Beam', 'Bolt', 'WinOutside', 'GlassIn', 'LanternGlass', 'WinGlass', 'Backdrop')
tiles = []
for f in frames:
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    cam = sc.camera; cd = cam.data
    M = np.array(cam.matrix_world.inverted())
    fx = cd.lens / cd.sensor_width * W
    P, C = [], []
    for ob in sc.objects:
        if not ob.visible_get() or ob.name.startswith(SKIP): continue
        if ob.type == 'MESH':
            ev = ob.evaluated_get(dg); me = ev.to_mesh()
            n = len(me.vertices)
            if n == 0: ev.to_mesh_clear(); continue
            co = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
            a = me.attributes.get('col')
            if a is not None and a.domain == 'POINT':
                c = np.zeros(n * 4, np.float32); a.data.foreach_get('color', c); c = c.reshape(-1, 4)[:, :3] ** (1 / 2.2)
            else:
                h = (hash(ob.name) % 1000) / 1000.0
                c = np.tile(np.array([0.35 + 0.4 * h, 0.35 + 0.4 * ((h * 7) % 1), 0.35 + 0.4 * ((h * 13) % 1)]), (n, 1))
            Mw = np.array(ev.matrix_world); co = co @ Mw[:3, :3].T + Mw[:3, 3]
            ev.to_mesh_clear()
        elif ob.type == 'CURVES':
            cv = ob.evaluated_get(dg).data
            n = len(cv.points)
            if n == 0: continue
            co = np.zeros(n * 3, np.float32); cv.attributes['position'].data.foreach_get('vector', co); co = co.reshape(-1, 3)
            Mw = np.array(ob.matrix_world); co = co @ Mw[:3, :3].T + Mw[:3, 3]
            c = np.tile([0.7, 0.68, 0.62], (n, 1))
        else:
            continue
        if len(co) > 400000:
            sel = np.random.default_rng(0).choice(len(co), 400000, replace=False); co, c = co[sel], c[sel]
        P.append(co); C.append(c)
    P = np.concatenate(P); C = np.concatenate(C)
    Q = P @ M[:3, :3].T + M[:3, 3]
    z = -Q[:, 2]; ok = z > cd.clip_start
    x = (Q[ok, 0] / z[ok] * fx + W / 2).astype(int); y = (H / 2 - Q[ok, 1] / z[ok] * fx).astype(int)
    zz = z[ok]; cc = C[ok]
    keep = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x, y, zz, cc = x[keep], y[keep], zz[keep], cc[keep]
    o = np.argsort(-zz)
    img = np.full((H, W, 3), 0.12)
    shade = np.clip(1.2 - np.log1p(zz[o]) * 0.18, 0.25, 1)[:, None]
    img[y[o], x[o]] = cc[o] * shade
    img[:, :2] = 1; img[:, -2:] = 1
    tiles.append(img)
strip = np.concatenate(tiles, 1)
Hh, Ww, _ = strip.shape
im = bpy.data.images.new('cv', Ww, Hh, alpha=False)
im.pixels.foreach_set(np.concatenate([strip[::-1], np.ones((Hh, Ww, 1))], 2).astype(np.float32).ravel())
im.filepath_raw = os.path.abspath(out); im.file_format = 'PNG'; im.save()
print('WROTE', out)
