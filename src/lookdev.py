"""lookdev.py -- builds build/lookdev_cat.blend: the cat in a grey studio, one check per frame, for FXRender.

    Blender -b --factory-startup -P src/lookdev.py

Frames (the camera and the eye controls are stepped, one setup per frame):
  1 front   2 three-quarter   3 side   4 three-quarter back (tail, stripes)
  5 face    6 face, night eyes (pupils wide + eye-shine)   7 face, asleep (lids shut)
  8 rig test: head turned up to its left, ears flattened back, tail tip lifted
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *

bpy.ops.wm.open_mainfile(filepath=ROOT + '/build/cat.blend')
sc = bpy.context.scene
render_setup(sc, 1600, 1200, 128)
sc.render.use_motion_blur = False
sc.frame_start, sc.frame_end = 1, 8
ob = {o.name: o for o in bpy.data.collections['CAT'].objects}
rig = ob['CatRig']

# ---- studio: curved grey backdrop, key / fill / rim
w = bpy.data.worlds.new('studio'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.36, 0.37, 0.39, 1); bg.inputs[1].default_value = 0.22
n = 48
xs = np.linspace(-1.5, 1.5, 2)
prof = [(y, 0.0) for y in np.linspace(-1.5, 0.35, 6)] + [(0.35 + 0.4 * math.sin(a), 0.4 - 0.4 * math.cos(a)) for a in np.linspace(0.1, math.pi / 2, 10)] + [(0.75, 1.8)]
V = [(x, y, z) for (y, z) in prof for x in xs]
F = [(i * 2, i * 2 + 1, i * 2 + 3, i * 2 + 2) for i in range(len(prof) - 1)]
cyc = mesh_obj('Backdrop', np.array(V), np.array(F))
m, t = new_mat('Backdrop'); p = t.n('ShaderNodeBsdfPrincipled', Roughness=0.9)
p.inputs['Base Color'].default_value = (0.16, 0.165, 0.17, 1); t.link(p, t.n('ShaderNodeOutputMaterial').inputs[0])
cyc.data.materials.append(m)


def area(name, loc, tgt, e, size, col):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = e; l.size = size; l.color = col
    o = bpy.data.objects.new(name, l); sc.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


area('Key', (0.55, -0.75, 0.75), (0, -0.05, 0.2), 11, 0.5, (1.0, 0.94, 0.86))
area('Fill', (-0.8, -0.55, 0.35), (0, -0.05, 0.2), 3.5, 0.9, (0.85, 0.9, 1.0))
area('Rim', (-0.35, 0.65, 0.65), (0, -0.02, 0.25), 22, 0.35, (0.8, 0.88, 1.0))

# ---- camera, one setup per frame
cam = bpy.data.cameras.new('Cam'); co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co
cam.clip_start = 0.01
cam.dof.use_dof = True
VIEWS = {1: ((0, -1.25, 0.21), (0, -0.03, 0.18), 70, 4.0), 2: ((0.85, -0.95, 0.32), (0, -0.02, 0.18), 70, 4.0),
         3: ((1.25, -0.04, 0.20), (0, 0.0, 0.18), 70, 4.0), 4: ((0.85, -0.95, 0.32), (0, 0.02, 0.17), 70, 4.0),
         5: ((0.11, -0.60, 0.31), (0, -0.105, 0.290), 90, 5.6), 6: ((0.11, -0.60, 0.31), (0, -0.105, 0.290), 90, 5.6),
         7: ((0.11, -0.60, 0.31), (0, -0.105, 0.290), 90, 5.6), 8: ((0.75, -0.90, 0.33), (0, -0.03, 0.20), 60, 4.0)}
EYES = {6: dict(pupil=1.0, shine=1.0), 7: dict(lid=1.0, pupil=0.25)}
for f, (loc, tgt, lens, fst) in VIEWS.items():
    co.location = loc; co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    cam.lens = lens; cam.dof.aperture_fstop = fst; cam.dof.focus_distance = (Vector(tgt) - Vector(loc)).length
    for path in ('location', 'rotation_euler'): co.keyframe_insert(path, frame=f)
    for path in ('lens', 'dof.aperture_fstop', 'dof.focus_distance'): cam.keyframe_insert(path, frame=f)
    for s in 'LR':
        e = ob['Eye_' + s]
        v = dict(lid=0.0, pupil=0.25, shine=0.0); v.update(EYES.get(f, {}))
        for k, x in v.items():
            e[k] = x; e.keyframe_insert(f'["{k}"]', frame=f)
        lid = v['lid']                                    # a shut eye keeps filling its socket; the shader draws the lids
        e.scale = (1.0, 1 - 0.2 * lid, 1 - 0.12 * lid); e.keyframe_insert('scale', frame=f)
        e.delta_location = (0, 0.0012 * lid, 0); e.keyframe_insert('delta_location', frame=f)
    # frame 4 shows the back: turn the cat round (the backdrop stays behind it)
    rig.rotation_euler = (0, 0, math.radians(200 if f == 4 else 0)); rig.keyframe_insert('rotation_euler', frame=f)


# ---- pose test on frame 8 (rotations given about world axes at each bone's rest orientation)
def Rq(axis, deg): return Matrix.Rotation(math.radians(deg), 3, axis)


POSE8 = {'head': Rq('Z', 32) @ Rq('X', -22), 'neck': Rq('X', -8),
         'ear_L': Rq('Y', 55) @ Rq('X', -35), 'ear_R': Rq('Y', -55) @ Rq('X', -35),
         'tail3': Rq('Z', 20), 'tail4': Matrix.Rotation(math.radians(-45), 3, Vector((0.86, 0.5, 0.0)))}
for pb in rig.pose.bones: pb.rotation_mode = 'QUATERNION'
for f in (7, 8):
    for pb in rig.pose.bones:
        Q = POSE8.get(pb.name) if f == 8 else None
        if Q is None:
            pb.rotation_quaternion = (1, 0, 0, 0)
        else:
            R = rig.data.bones[pb.name].matrix_local.to_3x3()
            pb.rotation_quaternion = (R.transposed() @ Q @ R).to_quaternion()
        pb.keyframe_insert('rotation_quaternion', frame=f)

for a in bpy.data.actions:
    for fc in getattr(a, 'fcurves', []):
        for k in fc.keyframe_points: k.interpolation = 'CONSTANT'
# Blender 5 layered actions keep their curves in channelbags
for a in bpy.data.actions:
    for layer in getattr(a, 'layers', []):
        for strip in layer.strips:
            for cb in getattr(strip, 'channelbags', []):
                for fc in cb.fcurves:
                    for k in fc.keyframe_points: k.interpolation = 'CONSTANT'

sc.render.image_settings.file_format = 'PNG'
bpy.ops.file.pack_all()
out = ROOT + '/build/lookdev_cat.blend'
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
print('SAVED', out)
