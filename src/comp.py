"""Final comp: temporal stabilise -> bloom -> grade -> AgX tonemap -> grain/dither.  Linear EXR in, 16-bit RGB out."""
import numpy as np, cv2, OpenEXR, sys, os, math
import PyOpenColorIO as ocio
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, os
_cfgs = sorted(glob.glob('/Applications/Blender.app/Contents/Resources/*/datafiles/colormanagement/config.ocio'))
CFG = ocio.Config.CreateFromFile(os.environ.get('OCIO_CONFIG') or _cfgs[-1])
W, H = 1920, 804


def view_proc(look):
    dv = ocio.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
    g = ocio.GroupTransform()
    vp = ocio.LegacyViewingPipeline()
    vp.setDisplayViewTransform(dv)
    if look:
        vp.setLooksOverrideEnabled(True); vp.setLooksOverride(look)
    return vp.getProcessor(CFG).getDefaultCPUProcessor()


_P = {}


def agx(img, look='AgX - Punchy'):
    if look not in _P: _P[look] = view_proc(look)
    out = np.ascontiguousarray(img.astype(np.float32))
    _P[look].applyRGB(out)
    return out


def load(p):
    with OpenEXR.File(p) as f:
        ch = f.channels()
        if 'RGB' in ch: a = ch['RGB'].pixels
        elif 'RGBA' in ch: a = ch['RGBA'].pixels[..., :3]
        else: a = np.stack([ch[c].pixels for c in 'RGB'], -1)
    return np.nan_to_num(np.asarray(a, np.float32), nan=0, posinf=50, neginf=0)


# per shot grade: exposure (stops), saturation, bloom, temperature tint gain
GRADE = {
    1: dict(ev=0.10, sat=1.00, con=1.08, bloom=0.10),
    2: dict(ev=0.05, sat=1.02, con=1.06, bloom=0.09),
    3: dict(ev=0.15, sat=0.94, con=1.06, bloom=0.08),
    4: dict(ev=0.10, sat=0.96, con=1.10, bloom=0.10),
    5: dict(ev=0.05, sat=1.00, con=1.08, bloom=0.10),
    6: dict(ev=0.15, sat=0.96, con=1.06, bloom=0.10),
    7: dict(ev=0.12, sat=0.96, con=1.10, bloom=0.10),
    8: dict(ev=0.15, sat=1.00, con=1.06, bloom=0.10),
    9: dict(ev=0.40, sat=0.90, con=1.06, bloom=0.08),
    10: dict(ev=0.25, sat=0.90, con=1.06, bloom=0.08),
    11: dict(ev=0.30, sat=0.90, con=1.08, bloom=0.09),
    12: dict(ev=0.20, sat=0.98, con=1.06, bloom=0.12),
    13: dict(ev=0.12, sat=0.98, con=1.10, bloom=0.11),
    14: dict(ev=0.05, sat=1.06, con=1.05, bloom=0.08),
    15: dict(ev=0.05, sat=1.06, con=1.05, bloom=0.08),
}


def bloom(x, amt):
    """physically-plausible veiling glare: energy conserving multi-scale PSF"""
    s = np.minimum(x, 12.0)
    acc = np.zeros_like(x); tw = 0
    base = cv2.resize(s, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    for sig, w in ((2.0, 0.34), (6, 0.26), (16, 0.20), (42, 0.13), (100, 0.07)):
        k = max(1, int(sig / 8)); small = cv2.resize(base, (base.shape[1] // k, base.shape[0] // k), interpolation=cv2.INTER_AREA) if k > 1 else base
        b = cv2.GaussianBlur(small, (0, 0), sig / k, borderType=cv2.BORDER_REFLECT)
        acc += w * cv2.resize(b, (W, H), interpolation=cv2.INTER_CUBIC); tw += w
    return x * (1 - amt) + acc / tw * amt


_vig = None


def vignette():
    global _vig
    if _vig is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.86)) ** 2)
        _vig = (1 - 0.30 * np.clip(r - 0.35, 0, 1) ** 1.7)[..., None]
    return _vig


def grade(x, shot, gain=1.0):
    g = GRADE[shot]
    x = bloom(x, g['bloom']) * vignette()
    x = x * (2 ** g['ev']) * gain
    lum = (x * np.array([.2126, .7152, .0722], np.float32)).sum(-1, keepdims=True)
    x = np.maximum(lum + (x - lum) * g['sat'], 0)
    piv = 0.16
    x = piv * np.power(np.maximum(x, 1e-6) / piv, g['con'])
    y = agx(x, 'AgX - Medium High Contrast')
    l2 = (y * np.array([.2126, .7152, .0722], np.float32)).sum(-1, keepdims=True)
    sat2 = 1.07
    y = l2 + (y - l2) * sat2
    return np.clip(y, 0, 1)


_TITLE = None


def title_mask():
    """'NIGHT SHIFT' in letter-spaced Didot, white on black, as a float mask (cached)"""
    global _TITLE
    if _TITLE is None:
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im)
        try: font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Didot.ttc', 96)
        except OSError: font = ImageFont.load_default()
        text = 'NIGHT SHIFT'; track = 26
        widths = [d.textlength(ch, font=font) for ch in text]
        total = sum(widths) + track * (len(text) - 1)
        x = (W - total) / 2; y = H * 0.40
        for ch, w in zip(text, widths):
            d.text((x, y), ch, fill=255, font=font); x += w + track
        _TITLE = np.asarray(im, np.float32)[..., None] / 255.0
    return _TITLE


def title(y, a):
    """lay the title over a graded frame with opacity a (0..1): soft dark halo, then the letters"""
    if a <= 0: return y
    m = title_mask()
    halo = cv2.GaussianBlur(m[..., 0], (0, 0), 14)[..., None]
    y = y * (1 - 0.35 * a * np.clip(halo * 1.6, 0, 1))
    return y * (1 - a * m) + a * m * np.array([0.93, 0.92, 0.88], np.float32)


def grain(y, idx, amt=0.0075):
    r = np.random.default_rng(1000 + idx)
    n = r.normal(size=(H, W, 1)).astype(np.float32) * 0.75 + r.normal(size=(H, W, 3)).astype(np.float32) * 0.25
    n = cv2.GaussianBlur(n, (0, 0), 0.55) * 1.6
    l = y.mean(-1, keepdims=True)
    y = y + n * amt * (0.35 + 1.3 * np.sqrt(np.clip(l * (1 - l), 0, 1)))
    return np.clip(y, 0, 1)


if __name__ == '__main__':
    for p in sys.argv[2:]:
        shot = int(os.path.basename(p).split('_')[0][1:]); idx = int(p[-8:-4])
        y = grain(grade(load(p), shot), idx)
        o = os.path.join(sys.argv[1], os.path.basename(p)[:-4] + '.png')
        cv2.imwrite(o, (y[..., ::-1] * 65535 + 0.5).astype(np.uint16)); print(o)
