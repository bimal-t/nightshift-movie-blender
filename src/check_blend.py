"""check_blend.py : fail if a shot .blend depends on anything outside itself (the farm only gets the .blend)."""
import bpy, sys
bad = []
for lib in bpy.data.libraries: bad.append('linked library ' + lib.filepath)
for im in bpy.data.images:
    if im.source == 'FILE' and not im.packed_file: bad.append('external image ' + im.filepath)
for o in bpy.data.objects:
    for m in o.modifiers:
        if m.type == 'NODES' and m.node_group is None: bad.append(f'{o.name}: empty geometry nodes modifier')
sc = bpy.context.scene
if sc.camera is None: bad.append('no camera')
print('CHECK', bpy.data.filepath.split('/')[-1], 'frames', sc.frame_start, '-', sc.frame_end, 'OK' if not bad else 'FAIL')
for b in bad: print('  ', b)
sys.exit(1 if bad else 0)
