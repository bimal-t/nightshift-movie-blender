"""Blender helpers shared by all build / render scripts."""
import bpy, math, numpy as np, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gpu():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'METAL')
    prefs.metalrt = 'ON'


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gpu()


def render_setup(sc, W=1920, H=804, spp=32, pct=100):
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'GPU'
    sc.cycles.samples = spp
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.denoising_use_gpu = True
    sc.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    sc.cycles.denoising_prefilter = 'ACCURATE'
    sc.cycles.denoising_quality = 'HIGH'
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 4
    sc.cycles.volume_bounces = 0
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.blur_glossy = 0.6
    sc.cycles.sample_clamp_indirect = 4.0
    sc.cycles.sample_clamp_direct = 0.0
    sc.cycles.use_animated_seed = True
    sc.cycles.filter_width = 1.5
    sc.cycles_curves.shape = 'RIBBONS'
    sc.cycles_curves.subdivisions = 2
    sc.render.use_persistent_data = True
    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.resolution_percentage = pct
    sc.render.fps = 24
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5
    sc.render.film_transparent = False
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'


def mesh_obj(name, V, F, UV=None, smooth=True, coll=None, mats=()):
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    k = F.shape[1]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32))
    me.update(calc_edges=True)
    if UV is not None:
        uvl = me.uv_layers.new(name='UVMap')
        uvl.uv.foreach_set('vector', np.asarray(UV, np.float32).reshape(-1, 2).ravel())
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.validate()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    for m in mats:
        me.materials.append(m)
    return ob


def point_attr(me, name, arr, typ='FLOAT'):
    a = me.attributes.get(name) or me.attributes.new(name, typ, 'POINT')
    arr = np.asarray(arr, np.float32)
    if typ == 'FLOAT':
        a.data.foreach_set('value', arr.ravel())
    elif typ == 'FLOAT_COLOR':
        a.data.foreach_set('color', arr.ravel())
    else:
        a.data.foreach_set('vector', arr.ravel())


def curves_obj(name, pts, radius, surf=None, uv=None, attrs=None, mat=None, coll=None):
    n, K, _ = pts.shape
    hc = bpy.data.hair_curves.new(name)
    hc.add_curves([K] * n)
    hc.attributes['position'].data.foreach_set('vector', pts.astype(np.float32).ravel())
    r = hc.attributes.get('radius') or hc.attributes.new('radius', 'FLOAT', 'POINT')
    r.data.foreach_set('value', radius.astype(np.float32).ravel())
    if uv is not None:
        a = hc.attributes.get('surface_uv_coordinate') or hc.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE')
        a.data.foreach_set('vector', uv.astype(np.float32).ravel())
    for nm, (typ, dom, arr) in (attrs or {}).items():
        a = hc.attributes.get(nm) or hc.attributes.new(nm, typ, dom)
        key = {'FLOAT': 'value', 'FLOAT_COLOR': 'color', 'FLOAT_VECTOR': 'vector'}[typ]
        a.data.foreach_set(key, np.asarray(arr, np.float32).ravel())
    ob = bpy.data.objects.new(name, hc)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if surf is not None:
        hc.surface = surf
        hc.surface_uv_map = 'UVMap'
        surf.add_rest_position_attribute = True
    if mat:
        hc.materials.append(mat)
    return ob


# ------------------------------------------------------------------ node helpers
class NT:
    def __init__(self, tree):
        self.t = tree

    def n(self, typ, _props=None, **inputs):
        nd = self.t.nodes.new(typ)
        for k, v in (_props or {}).items():
            setattr(nd, k, v)
        for k, v in inputs.items():
            key = k.replace('_', ' ')
            self.set(nd, key, v)
        return nd

    def set(self, nd, key, v):
        sock = None
        if isinstance(key, int):
            sock = nd.inputs[key]
        else:
            for s in nd.inputs:
                if s.name == key and s.enabled:
                    sock = s; break
            if sock is None:
                sock = nd.inputs[key]
        if hasattr(v, 'links') or isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.t.links.new(v.outputs[0], sock)
        else:
            sock.default_value = v

    def link(self, a, b):
        if isinstance(a, bpy.types.Node): a = a.outputs[0]
        self.t.links.new(a, b)

    def math(self, op, a, b=None, c=None, clamp=False):
        nd = self.t.nodes.new('ShaderNodeMath'); nd.operation = op; nd.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None: self.set(nd, i, v)
        return nd.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        nd = self.t.nodes.new('ShaderNodeVectorMath'); nd.operation = op
        self.set(nd, 0, a)
        if b is not None: self.set(nd, 1, b)
        if scale is not None: self.set(nd, 3, scale)
        return nd.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else nd.outputs[0]

    def maprange(self, v, a, b, c=0.0, d=1.0, smooth=True):
        nd = self.t.nodes.new('ShaderNodeMapRange')
        nd.interpolation_type = 'SMOOTHSTEP' if smooth else 'LINEAR'
        for i, x in enumerate((v, a, b, c, d)):
            self.set(nd, i, x)
        return nd.outputs[0]

    def mix(self, f, a, b, blend='MIX'):
        nd = self.t.nodes.new('ShaderNodeMix'); nd.data_type = 'RGBA'; nd.blend_type = blend
        nd.clamp_result = False
        self.set(nd, 0, f); self.set(nd, 6, a); self.set(nd, 7, b)
        return nd.outputs[2]

    def noise(self, vec, scale=5.0, detail=4.0, rough=0.5, dim='3D', dist=0.0):
        nd = self.t.nodes.new('ShaderNodeTexNoise'); nd.noise_dimensions = dim
        if vec is not None: self.set(nd, 'Vector', vec)
        nd.inputs['Scale'].default_value = scale
        nd.inputs['Detail'].default_value = detail
        nd.inputs['Roughness'].default_value = rough
        nd.inputs['Distortion'].default_value = dist
        return nd

    def ramp(self, f, stops):
        nd = self.t.nodes.new('ShaderNodeValToRGB')
        self.set(nd, 0, f)
        el = nd.color_ramp.elements
        while len(el) < len(stops): el.new(0.5)
        for e, (p, c) in zip(el, stops):
            e.position = p
            e.color = tuple(c) + ((1,) if len(c) == 3 else ())
        return nd.outputs[0]


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NT(m.node_tree)


def rgb(h):
    """sRGB hex -> linear tuple"""
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple((x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c) + (1,)
