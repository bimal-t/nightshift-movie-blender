"""settest.py -- build a set into build/test_<what>.blend for the point-plot check (no rendering).
    Blender -b --factory-startup -P src/settest.py -- exterior|interior"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import *
from anim import Clip
import sets as S
what = sys.argv[sys.argv.index('--') + 1]
reset()
sc = bpy.context.scene
coll = bpy.data.collections.new('SET'); sc.collection.children.link(coll)
k = Clip(24)
if what == 'exterior':
    S.build_headland(coll, res=200)
    S.build_lighthouse(coll)
    S.build_cottage(coll)
    S.build_jetty(coll)
    b = S.build_boat(coll); b.location = (-30, -60, 0)
    S.storm_world(sc)
else:
    S.build_interior(coll)
    S.build_chair_keeper(coll)
    S.build_table_mug(coll)
    S.mug_shards(coll)
bpy.ops.wm.save_as_mainfile(filepath=ROOT + f'/build/test_{what}.blend')
print('SAVED', what, len(coll.objects))
