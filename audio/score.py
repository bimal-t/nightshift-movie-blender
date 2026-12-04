"""NIGHT SHIFT - original score (own sampler over VSCO 2 CE, CC0), synthesised storm / lamp / cat / keeper SFX, mix -> audio/mix.wav.

Run from inside audio/ :  ../.venv/bin/python score.py   (needs audio/samples, see fetch.py). No rendering involved.
Timing follows src/film.py: LEN per shot at 24 fps, 1440 frames = 60.0 s.
Plan: D minor, the cat's watch theme (A D F E D C D); the storm grows, the lamp dies, music thins to a drone;
the decision, the drop, the comic beat with the mug, the crash; the lamp flares in D major and the theme returns
full and major as the beam finds the boat; dawn and a lullaby to end.
"""
import numpy as np, soundfile as sf, glob, os, re, math
from scipy.signal import resample, butter, sosfilt, fftconvolve
from pedalboard import Pedalboard, Compressor, HighpassFilter, HighShelfFilter, PeakFilter
SR = 48000
FPS = 24.0
LEN = {1: 96, 2: 96, 3: 72, 4: 96, 5: 96, 6: 96, 7: 120, 8: 72, 9: 96, 10: 120, 11: 72, 12: 96, 13: 120, 14: 96, 15: 96}
DUR = sum(LEN.values()) / FPS
N = int(SR * DUR)
rng = np.random.default_rng(1440)
NN = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11, 'Bb': 10, 'Eb': 3, 'Ab': 8, 'Db': 1, 'Gb': 6}
START = {}
_t = 0
for _s in LEN:
    START[_s] = _t / FPS; _t += LEN[_s]
ST = START


def T(shot, frame):
    return START[shot] + (frame - 1) / FPS


def midi(n):
    m = re.match(r'([A-G](?:#|b)?)(-?\d)', n)
    return (int(m[2]) + 1) * 12 + NN[m[1]]


# ---------------------------------------------------------------- sampler
class Inst:
    cache = {}

    def __init__(self, pattern, offset, name_re=r'_([A-G]#?)(\d)(?:_|\.)', thr=0.012, pre=0.0, mode='rms'):
        self.mode = mode
        self.s = {}
        for p in sorted(glob.glob('samples/' + pattern)):
            m = re.search(name_re, os.path.basename(p))
            if not m: continue
            k = (int(m[2]) + 1) * 12 + NN[m[1]] + offset
            self.s.setdefault(k, p)
        self.thr = thr; self.pre = pre
        assert self.s, pattern

    def get(self, k):
        p = self.s[k]
        if p not in Inst.cache:
            x, sr = sf.read(p, always_2d=True)
            if x.shape[1] == 1: x = np.repeat(x, 2, 1)
            x = x[:, :2]
            e = np.abs(x).max(1); pk = e.max()
            i0 = int(np.argmax(e > self.thr * pk * 2))
            x = x[max(0, i0 - int(0.004 * sr)):]
            ref = np.sqrt(np.mean(x[int(0.1 * sr):int(1.5 * sr)] ** 2)) + 1e-6
            Inst.cache[p] = (x / pk * 0.34, sr) if self.mode == 'peak' else (x / ref * 0.08, sr)
        return Inst.cache[p]

    def note(self, pitch, dur, gain=1.0, att=0.02, rel=0.25, cents=0.0, start=0.0, dyn=None):
        k = min(self.s, key=lambda q: abs(q - pitch) + (0.01 if q > pitch else 0))
        x, sr = self.get(k)
        ratio = 2 ** ((pitch - k + cents / 100) / 12) * sr / SR
        need = int((dur + rel + 0.05) * SR)
        src = int(need * ratio) + 8
        a = int(start * sr)
        seg = x[a:a + src]
        n_out = int(len(seg) / ratio)
        pad = 256
        segp = np.concatenate([np.zeros((pad, 2)), seg, np.zeros((pad, 2))])
        pos = pad + np.arange(n_out) * ratio
        i = pos.astype(int); f = (pos - i)[:, None]
        y0, y1, y2, y3 = segp[i - 1], segp[i], segp[i + 1], segp[i + 2]
        y = y1 + 0.5 * f * (y2 - y0 + f * (2 * y0 - 5 * y1 + 4 * y2 - y3 + f * (3 * (y1 - y2) + y3 - y0)))
        n = min(len(y), need); y = y[:n]
        t = np.arange(n) / SR
        env = np.clip(t / max(att, 1e-3), 0, 1); env = env * env * (3 - 2 * env)
        r = np.clip((dur + rel - t) / rel, 0, 1); env = env * r * r * (3 - 2 * r)
        if dyn is not None:
            env = env * np.interp(t / max(dur, 1e-3), np.linspace(0, 1, len(dyn)), dyn)
        tail = min(n, 400); env[-tail:] *= np.linspace(1, 0, tail)
        return y * env[:, None] * gain


def place(bus, y, t, pan=0.0):
    i = int(round(t * SR))
    if i < 0: y = y[-i:]; i = 0
    n = min(len(y), len(bus) - i)
    if n <= 0: return
    a = (pan + 1) * math.pi / 4
    bus[i:i + n, 0] += y[:n, 0] * math.cos(a) * 1.414
    bus[i:i + n, 1] += y[:n, 1] * math.sin(a) * 1.414


S = 'Strings/'
violin = Inst(S + 'Violin Section/susVib/*_v1.wav', 12)
violinF = Inst(S + 'Violin Section/susVib/*_v2.wav', 12)
vtrem = Inst(S + 'Violin Section/Trem/*_v1.wav', 12)
viola = Inst(S + 'Viola Section/susvib/*_v1_1.wav', 12)
violaF = Inst(S + 'Viola Section/susvib/*_v2_1.wav', 12)
cello = Inst(S + 'Cello Section/susvib/*_v1_1.wav', 12)
celloF = Inst(S + 'Cello Section/susvib/*_v3_1.wav', 12)
ctrem = Inst(S + 'Cello Section/trem/*_v1_1.wav', 12)
bass = Inst(S + 'Solo Contrabass/SusVib/*.wav', 12)
harp = Inst(S + 'Harp/*.wav', 0, mode='peak')
flute = Inst('Woodwinds/Flute/susvib/*_1.wav', 12)
oboe = Inst('Woodwinds/Oboe/Vib/*.wav', 12)
horn = Inst('Brass/F Horn/sus/*_v1_1.wav', 12)
hornF = Inst('Brass/F Horn/sus/*_v2_1.wav', 12)
glock = Inst('Percussion/Glock/*.wav', 12, mode='peak')


def piano_inst():
    fs = sorted(glob.glob('samples/Keys/Upright Piano/*dyn1*.wav'))
    it = Inst.__new__(Inst); it.s = {}; it.thr = 0.012; it.pre = 0; it.mode = 'peak'
    import numpy as _n
    for p in fs:
        m = re.search(r'_(\d{3})\.wav', p); it.s[int(m[1]) * 2 + 21] = p
    return it


piano = piano_inst()

BUS = {k: np.zeros((N, 2)) for k in ('str', 'low', 'wood', 'brass', 'harp', 'glock', 'piano', 'perc')}
PAN = {'violin': -0.38, 'viola': 0.16, 'cello': 0.36, 'bass': 0.46, 'harp': -0.30, 'flute': -0.08, 'oboe': 0.10, 'horn': -0.22, 'glock': 0.22, 'piano': 0.05}


def hum(x=0.008): return rng.normal() * x


def ens(inst, bus, who, n, t, d, g=1.0, att=0.10, rel=0.35, dyn=None, layers=2, start=0.0):
    for j in range(layers):
        y = inst.note(midi(n), d, g / math.sqrt(layers), att, rel, cents=(j * 2 - layers + 1) * 5 + rng.normal() * 1.5, start=start + 0.02 * j, dyn=dyn)
        place(BUS[bus], y, t + hum(0.006) + 0.008 * j, PAN[who] + (j - (layers - 1) / 2) * 0.22)


def hp(n, t, g=1.0, d=2.2): place(BUS['harp'], harp.note(midi(n), d, g, 0.001, 0.9, cents=rng.normal() * 1.2), t + hum(0.004), PAN['harp'] + (midi(n) - 70) * 0.008)
def gl(n, t, g=1.0, d=2.4): place(BUS['glock'], glock.note(midi(n), d, g, 0.001, 0.8), t + hum(0.002), PAN['glock'])
def pn(n, t, d, g=1.0): place(BUS['piano'], piano.note(midi(n), d, g, 0.002, 0.5), t + hum(0.006), PAN['piano'] + (midi(n) - 66) * 0.01)


def chord(notes, t, d, g=1.0, att=0.2, rel=0.5, dyn=None, forte=False):
    """voiced low->high across bass / cello / viola / violins"""
    for n in notes:
        m = midi(n)
        if m < 41: ens(bass, 'low', 'bass', n, t, d, g * 1.0, att, rel, dyn, 1)
        elif m < 53: ens(celloF if forte else cello, 'low', 'cello', n, t, d, g, att, rel, dyn)
        elif m < 65: ens(violaF if forte else viola, 'str', 'viola', n, t, d, g * 0.9, att, rel, dyn)
        else: ens(violinF if forte else violin, 'str', 'violin', n, t, d, g * 0.85, att, rel, dyn)





# ================================================================= KEY MOMENTS (from src/film.py)
t_lampon = T(1, 24)
FLASHES = [(T(1, 78), 0.35, 2.6), (T(4, 30), 1.0, 0.25), (T(5, 39), 0.9, 0.4), (T(5, 62), 0.6, 1.2), (T(6, 72), 0.9, 0.6),
           (T(7, 64), 1.0, 0.5), (T(9, 84), 0.5, 1.5), (T(11, 52), 0.8, 0.8)]     # (time, loudness, distance s)
t_peek = T(3, 52)
t_stutter, t_dead = T(6, 20), T(6, 44)
t_dilate = T(8, 8)
t_jump, t_land = T(9, 31), T(9, 50)
TAPS = [T(10, 31), T(10, 37)]
t_meow = T(10, 52)
t_push0, t_push1, t_fall = T(10, 86), T(10, 104), T(10, 104)
t_shatter, t_jolt = T(11, 8), T(11, 15)
t_lever0, t_lever1 = T(12, 24), T(12, 38)
t_sput0, t_flare = T(12, 38), T(12, 56)
t_found, t_turn = T(13, 50), T(13, 60)
t_scarf = T(15, 30)
LAMP_ON = [(t_lampon, t_dead), (t_flare, DUR)]           # when the lens clockwork runs


def fl(n, t, d, g=0.5, att=0.04, rel=0.2):
    place(BUS['wood'], flute.note(midi(n), d, g, att, rel), t - 0.03, PAN['flute'])


def ob(n, t, d, g=0.4, att=0.02, rel=0.12):
    place(BUS['wood'], oboe.note(midi(n), d, g, att, rel), t - 0.02, PAN['oboe'])


def theme(t0, notes, inst='flute', g=0.5, oct_=0):
    """the watch theme: list of (note, start offset, duration)"""
    for n, dt, d in notes:
        nn = re.sub(r'\d', lambda m: str(int(m[0]) + oct_), n)
        if inst == 'flute': fl(nn, t0 + dt, d, g)
        elif inst == 'violin': ens(violinF, 'str', 'violin', nn, t0 + dt - 0.04, d + 0.05, g, 0.08, 0.25, [0.85, 1.05, 0.95], 3)
        elif inst == 'horn': ens(hornF, 'brass', 'horn', nn, t0 + dt - 0.04, d + 0.05, g, 0.1, 0.3, [0.9, 1.0, 0.9], 2)
        elif inst == 'piano': pn(nn, t0 + dt, d, g)


WATCH = [('A4', 0.0, 0.45), ('D5', 0.5, 0.45), ('F5', 1.0, 0.7), ('E5', 1.75, 0.3), ('D5', 2.1, 0.35), ('C5', 2.5, 0.45), ('D5', 3.0, 0.9)]
WATCH_MAJ = [('A4', 0.0, 0.45), ('D5', 0.5, 0.45), ('F#5', 1.0, 0.7), ('E5', 1.75, 0.3), ('D5', 2.1, 0.35), ('C#5', 2.5, 0.45), ('D5', 3.0, 1.3)]


def score():
    # ---------------------------------------------------------- 1. THE LIGHT  (D minor drone, horn call as the lamp lights)
    ens(ctrem, 'low', 'cello', 'D2', -0.05, ST[2] + 0.1, 0.55, 1.2, 0.6, [0.3, 0.8, 1.1])
    ens(ctrem, 'low', 'cello', 'A2', 0.3, ST[2] - 0.2, 0.40, 1.2, 0.6, [0.3, 0.8, 1.0])
    ens(bass, 'low', 'bass', 'D2', 0.0, ST[2] + 0.2, 0.7, 1.0, 0.6, [0.5, 0.9, 1.0], 1)
    for i, n in enumerate(('D3', 'A3', 'D4', 'F4', 'A4', 'D5')): hp(n, t_lampon + 0.06 * i, 0.32 + 0.03 * i, 1.6)
    ens(hornF, 'brass', 'horn', 'A3', t_lampon + 0.1, 0.7, 0.5, 0.12, 0.3, None, 2)
    ens(hornF, 'brass', 'horn', 'D4', t_lampon + 0.85, 1.6, 0.55, 0.12, 0.6, [0.9, 1.0, 0.7], 2)
    ens(vtrem, 'str', 'violin', 'A4', 1.6, ST[2] - 1.4, 0.18, 0.8, 0.5, [0.3, 0.8, 0.9])
    # ---------------------------------------------------------- 2. ON WATCH  (the cat's theme on the flute)
    chord(['D3', 'A3', 'F4'], ST[2] - 0.05, 2.05, 0.30, 0.6, 0.5, [0.7, 1.0, 0.9])
    chord(['A#2', 'F3', 'D4'], ST[2] + 2.0, 2.05, 0.30, 0.4, 0.5, [0.8, 1.0, 0.8])
    theme(ST[2] + 0.25, WATCH, 'flute', 0.48)
    for k_ in range(2): hp('A5', ST[2] + 0.9 + 2.0 * k_, 0.18, 1.5)
    # ---------------------------------------------------------- 3. THE KEEPER  (sleepy piano; a glint when the cat peeks)
    for notes, dt, d in ((('D3', 'A3', 'F4'), 0.05, 1.4), (('A#2', 'F3', 'D4'), 1.5, 1.4)):
        for j, n in enumerate(notes): pn(n, ST[3] + dt + 0.03 * j, d, 0.42)
    pn('A4', ST[3] + 0.8, 0.6, 0.38); pn('F4', ST[3] + 2.2, 0.6, 0.34)
    gl('A6', t_peek, 0.16, 1.6); hp('D6', t_peek + 0.02, 0.32, 1.2)
    # ---------------------------------------------------------- 4. STORM
    ens(ctrem, 'low', 'cello', 'D2', ST[4] - 0.2, 4.2, 0.75, 0.4, 0.4, [0.6, 1.0, 1.1])
    ens(bass, 'low', 'bass', 'D2', ST[4] - 0.1, 4.1, 0.85, 0.3, 0.4, [0.8, 1.0, 1.0], 1)
    ens(vtrem, 'str', 'violin', 'A#4', ST[4] + 0.3, 3.6, 0.28, 0.5, 0.4, [0.4, 0.9, 1.1])
    ens(vtrem, 'str', 'violin', 'A4', ST[4] + 0.3, 3.6, 0.24, 0.5, 0.4, [0.4, 0.9, 1.1])
    tf = FLASHES[1][0]
    chord(['D2', 'A2', 'D3', 'F3', 'A3', 'D4'], tf, 0.5, 0.75, 0.01, 0.6, [1.0, 0.7], True)
    for n in ('F3', 'A3', 'D4'): ens(hornF, 'brass', 'horn', n, tf, 0.45, 0.55, 0.01, 0.5, None, 2)
    # ---------------------------------------------------------- 5. THE GLASS  (tremolo tension, a stab with the flash)
    ens(vtrem, 'str', 'violin', 'E5', ST[5], 4.0, 0.20, 1.0, 0.3, [0.3, 0.8, 1.0])
    ens(vtrem, 'str', 'violin', 'F5', ST[5] + 0.4, 3.6, 0.16, 1.0, 0.3, [0.3, 0.8, 1.0])
    ens(ctrem, 'low', 'cello', 'A#2', ST[5], 4.0, 0.45, 0.6, 0.3, [0.5, 0.8, 0.9])
    tf = FLASHES[2][0]
    chord(['A#2', 'E3', 'A#3', 'E4'], tf, 0.45, 0.7, 0.01, 0.4, [1.0, 0.6], True)
    # ---------------------------------------------------------- 6. DARK  (a single high note left alone, then only the drone)
    ens(violin, 'str', 'violin', 'A5', ST[6], t_dead - ST[6] + 0.1, 0.22, 0.3, 0.25, [0.9, 0.9, 0.6])
    ens(cello, 'low', 'cello', 'D2', t_dead - 0.2, ST[7] - t_dead + 0.4, 0.40, 1.5, 0.6, [0.2, 0.6, 0.9])
    # ---------------------------------------------------------- 7. THE BOAT  (low ostinato, a horn line, building)
    pat = ['D3', 'A2', 'C3', 'A2', 'A#2', 'A2', 'A2', 'G#2']
    for i in range(16):
        tt = ST[7] + 0.1 + i * 0.3
        ens(celloF, 'low', 'cello', pat[i % 8], tt, 0.22, 0.55 + 0.02 * i, 0.02, 0.12, None, 2)
    ens(bass, 'low', 'bass', 'D2', ST[7], 5.0, 0.6, 0.5, 0.5, [0.6, 0.9, 1.1], 1)
    for n, dt, d in (('D3', 0.4, 0.9), ('F3', 1.4, 0.9), ('E3', 2.4, 0.5), ('A2', 3.0, 1.8)):
        ens(horn, 'brass', 'horn', n, ST[7] + dt, d, 0.45, 0.12, 0.3, None, 2)
    ens(vtrem, 'str', 'violin', 'D5', ST[7] + 2.0, 3.0, 0.18, 1.0, 0.4, [0.2, 0.7, 1.2])
    # ---------------------------------------------------------- 8. EYES  (glock opens up with the pupils; A major: decided)
    for i, n in enumerate(('D6', 'F6', 'A6', 'D7')): gl(n, t_dilate + 0.25 * i, 0.10 + 0.02 * i, 1.6)
    hp('A5', t_dilate + 1.2, 0.3, 1.4)
    chord(['A2', 'E3', 'C#4', 'E4', 'A4'], T(8, 50), ST[9] - T(8, 50) + 0.1, 0.5, 0.35, 0.3, [0.4, 1.1], False)
    # ---------------------------------------------------------- 9. DOWN  (a flute run as it drops; landing)
    for i, n in enumerate(('A5', 'F5', 'D5', 'A4', 'F4', 'D4')): fl(n, t_jump + 0.05 * i, 0.06 if i < 5 else 0.25, 0.45, 0.01, 0.06)
    hp('D2', t_land, 0.55, 1.4); hp('A2', t_land + 0.01, 0.45, 1.4)
    ens(celloF, 'low', 'cello', 'D3', t_land, 0.14, 0.6, 0.01, 0.12, None, 2)
    chord(['D3', 'A3', 'F4'], t_land + 0.3, ST[10] - t_land, 0.26, 0.4, 0.4, [0.6, 0.9, 0.8])
    # ---------------------------------------------------------- 10. WAKE UP  (tap, tap; meow; a creeping push; then nothing)
    ob('D5', TAPS[0], 0.12); ob('E5', TAPS[1], 0.12)
    ob('F5', t_meow + 0.6, 0.2); ob('E5', t_meow + 0.85, 0.3)
    for i, n in enumerate(('A4', 'A#4', 'B4', 'C5', 'C#5', 'D5')): hp(n, t_push0 + i * (t_push1 - t_push0) / 6, 0.32, 0.6)
    ens(vtrem, 'str', 'violin', 'D5', t_push0, t_fall - t_push0, 0.14, 0.4, 0.05, [0.3, 1.2])
    # ---------------------------------------------------------- 11. CRASH  (hit on the shatter, tremolo while he wakes)
    chord(['D2', 'A2', 'D3', 'F3', 'A3'], t_shatter, 0.4, 0.7, 0.01, 0.5, [1.0, 0.6], True)
    for n in ('A3', 'D4', 'F4'): ens(hornF, 'brass', 'horn', n, t_shatter, 0.35, 0.5, 0.01, 0.4, None, 2)
    ens(vtrem, 'str', 'violin', 'A4', t_shatter + 0.4, ST[12] - t_shatter, 0.22, 0.5, 0.3, [0.4, 0.8, 1.1])
    ens(ctrem, 'low', 'cello', 'D3', t_shatter + 0.4, ST[12] - t_shatter, 0.35, 0.5, 0.3, [0.4, 0.8, 1.1])
    # ---------------------------------------------------------- 12. HANDS  (rising; the lamp flares in D MAJOR)
    for n in ('D3', 'A3', 'D4', 'F#4'):
        ens(vtrem if midi(n) > 55 else ctrem, 'str' if midi(n) > 55 else 'low', 'violin' if midi(n) > 55 else 'cello', n, t_lever0, t_flare - t_lever0, 0.32, 1.2, 0.1, [0.2, 0.6, 1.2])
    chord(['D2', 'A2', 'D3', 'F#3', 'A3', 'D4', 'F#4'], t_flare - 0.02, ST[13] - t_flare + 0.1, 0.8, 0.05, 0.4, [1.1, 0.9, 0.8], True)
    for n in ('D3', 'F#3', 'A3', 'D4'): ens(hornF, 'brass', 'horn', n, t_flare, ST[13] - t_flare, 0.5, 0.05, 0.4, [1.0, 0.8, 0.7], 2)
    for i, n in enumerate(('D4', 'F#4', 'A4', 'D5', 'F#5', 'A5', 'D6')): hp(n, t_flare - 0.25 + 0.035 * i, 0.4, 1.4)
    # ---------------------------------------------------------- 13. THE BEAM  (the watch theme, major and full)
    prog = [(ST[13], ['D2', 'A2', 'D3', 'F#3', 'A3']), (ST[13] + 1.25, ['G2', 'D3', 'G3', 'B3']), (ST[13] + 2.5, ['A2', 'E3', 'A3', 'C#4']), (ST[13] + 3.75, ['D2', 'A2', 'D3', 'F#3', 'A3', 'D4'])]
    for i, (t0, nn) in enumerate(prog):
        chord(nn, t0 - 0.03, 1.3 if i < 3 else ST[14] - t0, 0.55, 0.12, 0.4, [0.9, 1.0, 0.9], i == 3)
    theme(ST[13] + 0.3, WATCH_MAJ, 'violin', 0.7)
    theme(ST[13] + 0.3, WATCH_MAJ, 'horn', 0.32, -1)
    theme(ST[13] + 0.3, WATCH_MAJ, 'flute', 0.18, 1)
    gl('A6', t_found, 0.18, 1.8); gl('D7', t_found + 0.1, 0.12, 1.8)
    # ---------------------------------------------------------- 14. DAWN  (calm harp, soft strings)
    chord(['D3', 'A3', 'F#4', 'A4'], ST[14], 4.1, 0.28, 0.9, 0.6, [0.5, 0.9, 0.8])
    for k_, base in enumerate((0.0, 1.0, 2.0, 3.0)):
        for i, n in enumerate(('D4', 'F#4', 'A4', 'D5') if k_ % 2 == 0 else ('B3', 'D4', 'G4', 'B4')):
            hp(n, ST[14] + base + 0.12 * i, 0.26, 1.2)
    fl('F#5', ST[14] + 1.6, 0.8, 0.24); fl('E5', ST[14] + 2.5, 0.9, 0.22)
    # ---------------------------------------------------------- 15. WARM  (lullaby: piano and flute, end in D major)
    for notes, dt, d in ((('D3', 'A3', 'F#4'), 0.0, 1.9), (('G2', 'D3', 'B3'), 1.9, 0.9), (('D3', 'A3', 'F#4', 'D5'), 2.8, 1.3)):
        for j, n in enumerate(notes): pn(n, ST[15] + dt + 0.03 * j, d, 0.38)
    theme(ST[15] + 0.3, WATCH_MAJ[:5], 'flute', 0.32)
    gl('F#6', T(15, 70), 0.1, 2.0); gl('D7', T(15, 74), 0.08, 2.0)
    # percussion: cymbal swells and timpani on the big moments
    cy = 'samples/VSCO 1 Percussion/varMetal/Cymbals/susp/susp_hit_softmall_roll2_cresc.wav'

    def swell(peak, dur, g):
        x, sr = sf.read(cy, always_2d=True)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        x = resample(x, int(len(x) * SR / sr))
        ee = np.convolve(np.abs(x).max(1), np.ones(4800) / 4800, 'same'); ip = int(np.argmax(ee))
        a0 = max(0, ip - int(dur * SR)); y = x[a0:ip + int(1.5 * SR)].copy()
        tt = np.arange(len(y)) / SR - (ip - a0) / SR
        env = np.where(tt < 0, np.clip(1 + tt / dur, 0, 1) ** 1.8, np.exp(-np.maximum(tt, 0) * 2.6))
        y = y / np.abs(y).max() * env[:, None] * g
        y[-2000:] *= np.linspace(1, 0, 2000)[:, None]
        place(BUS['perc'], y, peak - (ip - a0) / SR, 0.1)
    swell(ST[2], 1.2, 0.10); swell(t_flare, 1.0, 0.24); swell(ST[13], 0.8, 0.14)

    def timp(t, g):
        tp = sorted(glob.glob('samples/Percussion/Timpani/Timpani1_Hit_v3*'))
        x, sr = sf.read(tp[0], always_2d=True)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        x = resample(x, int(len(x) * SR / sr))[:int(2.5 * SR)]; x = x / np.abs(x).max()
        x[-int(0.8 * SR):] *= np.linspace(1, 0, int(0.8 * SR))[:, None]
        place(BUS['perc'], x * g, t, 0.1)
    for t, g in ((FLASHES[1][0], 0.45), (FLASHES[2][0], 0.35), (t_shatter, 0.45), (t_flare, 0.4), (ST[13], 0.3)): timp(t, g)


def noise(n, seed): return np.random.default_rng(seed).normal(size=n)
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, min(hi, SR / 2 - 100)], 'band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def hpf(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)


def slow(n, hz, seed, lo=0, hi=1):
    r = np.random.default_rng(seed); k = int(n / SR * hz) + 6
    p = r.random(k); x = np.linspace(0, k - 4, n); i = x.astype(int); f = x - i
    p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
    y = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
    return lo + (hi - lo) * np.clip(y, 0, 1)



def tone(dur, f_pts, a_pts, harm=(1, .25, .1), vib=0.0, vibhz=7, noise_amt=0.0, seed=0):
    n = int(dur * SR); t = np.arange(n) / SR
    f = np.interp(t / dur, *zip(*f_pts)); f = np.convolve(np.pad(f, 200, mode='edge'), np.hanning(401) / np.hanning(401).sum(), 'valid')[:n]
    f = f * (1 + vib * np.sin(2 * np.pi * vibhz * t))
    ph = np.cumsum(2 * np.pi * f / SR)
    a = np.interp(t / dur, *zip(*a_pts)); a = np.convolve(np.pad(a, 60, mode='edge'), np.ones(121) / 121, 'valid')[:n]
    y = sum(h * np.sin((i + 1) * ph + i * 0.4) for i, h in enumerate(harm))
    if noise_amt:
        y = y + noise_amt * bp(noise(n, seed), 2200, 6500)
    y = y * a
    k = min(200, n // 4); y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k)
    return np.stack([y, y], 1)


def peep(t, f0=2100, f1=2900, f2=2400, dur=0.13, g=0.5, pan=0.0, vib=0.0, rasp=0.05):
    y = tone(dur, [(0, f0), (0.35, f1), (1, f2)], [(0, 0), (0.12, 1), (0.6, 0.8), (1, 0)], (1, .20, .10, .04), vib, 24, rasp, int(t * 1000))
    place(SF['voice'], y * g * 0.13, t, pan)



def whoosh(t0, t1, g, p0, p1, lo=500, hi=5000, seed=5, peak=0.8):
    n = int((t1 - t0) * SR); u = np.arange(n) / n
    e = np.where(u < peak, (u / peak) ** 2.2, np.clip((1 - u) / (1 - peak), 0, 1) ** 1.5)
    y = bp(noise(n, seed), lo, hi) * e; y2 = bp(noise(n, seed + 1), 120, 700) * e * 1.2
    y = (y + y2) * g * 0.16
    pan = (p0 + (p1 - p0) * u + 1) * np.pi / 4
    st = np.stack([y * np.cos(pan), y * np.sin(pan)], 1) * 1.414
    i = int(t0 * SR); SF['fx'][i:i + n] += st[:max(0, N - i)]


# ================================================================= reverb + mix
def hall(x, rt=2.2, pre=0.022, seed=1, bright=5200, wet=1.0):
    n = int(rt * 1.15 * SR); t = np.arange(n) / SR
    out = np.zeros((len(x), 2))
    for ch in (0, 1):
        r = np.random.default_rng(seed + ch).normal(size=n)
        hi = sosfilt(butter(1, bright, 'low', fs=SR, output='sos'), r) * np.exp(-6.9 * t / rt)
        dk = sosfilt(butter(1, 1500, 'low', fs=SR, output='sos'), r) * np.exp(-6.9 * t / (rt * 1.1)) * 0.6
        ir = hi * np.exp(-t * 1.5) + dk
        ir = sosfilt(butter(1, 160, 'high', fs=SR, output='sos'), ir)
        ir *= np.clip(t / 0.012, 0, 1)
        rr = np.random.default_rng(seed + 50 + ch)
        for k in range(9):
            i = int((0.008 + 0.065 * rr.random()) * SR); ir[i] += (rr.random() * 2 - 1) * 2.4
        ir /= np.sqrt((ir ** 2).sum())
        ir = np.concatenate([np.zeros(int(pre * SR)), ir])
        src = x[:, ch] * 0.75 + x[:, 1 - ch] * 0.25
        out[:, ch] = fftconvolve(src, ir)[:len(x)]
    return out * wet




SF = {k: np.zeros((N, 2)) for k in ('amb', 'fx', 'voice')}
EXT = {1: 0.7, 4: 1.0, 7: 1.0, 13: 1.0}                     # exterior storm shots (how exposed the mic is)
LANTERN = {2, 5, 6, 8, 12}                                    # inside the lantern room, rain on the glass
WATCHRM = {3, 9, 10, 11}                                      # the watch room below, muffled
DAWN = {14, 15}


def env_pts(*pts):
    t = np.arange(N) / SR
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])


def per_shot(vals, default=0.0, xf=0.06):
    """a level per shot with short crossfades at the cuts"""
    pts = []
    for s in LEN:
        v = vals.get(s, default) if isinstance(vals, dict) else vals(s)
        pts += [(ST[s] + (xf if s > 1 else 0), v), (ST[s] + LEN[s] / FPS - xf, v)]
    return env_pts(*pts)


def grains(t, dur, g, pan, seed, lo, hi, count, decay, body=0.0, bus='fx'):
    r = np.random.default_rng(seed); n = int(dur * SR); t_ = np.arange(n) / SR
    y = np.zeros(n)
    for j in range(count):
        i = int(min(0.999, r.beta(1.4, 2.6)) * (n - 400)); k = 60 + int(r.random() * 260)
        y[i:i + k] += (r.normal(size=k) * np.hanning(k) * (0.3 + r.random()))[:max(0, n - i)]
    y = bp(y, lo, hi)
    if body: y = y + body * bp(noise(n, seed + 1), 90, 400) * np.exp(-t_ * 30)
    y *= np.clip(t_ / 0.004, 0, 1) * np.exp(-t_ * decay)
    y[-300:] *= np.linspace(1, 0, 300)
    place(SF[bus], np.stack([y, np.roll(y, 40)], 1) * g * 0.16, t - 0.01, pan)


def thump(t, g=1.0, f0=90, f1=45, dec=18, bus='fx'):
    n = int(0.4 * SR); tt = np.arange(n) / SR
    y = np.sin(np.cumsum(2 * np.pi * (f1 + (f0 - f1) * np.exp(-tt * 30)) / SR)) * np.exp(-tt * dec) * np.clip(tt / 0.003, 0, 1)
    y[-400:] *= np.linspace(1, 0, 400)
    place(SF[bus], np.stack([y, y], 1) * g * 0.4, t)


def weather():
    t = np.arange(N) / SR
    wind_l = per_shot(lambda s: EXT.get(s, 0.34 if s in LANTERN else 0.16 if s in WATCHRM else 0.05))
    bright = per_shot(lambda s: 1.0 if s in EXT else 0.45 if s in LANTERN else 0.15 if s in WATCHRM else 0.3)
    rain_l = per_shot(lambda s: EXT.get(s, 0.0) if s in EXT else 0.0)
    glass_l = per_shot(lambda s: 1.0 if s in LANTERN and s != 12 else 0.7 if s == 12 else 0.0)
    roof_l = per_shot(lambda s: 0.5 if s in WATCHRM else 0.0)
    surf_l = per_shot({1: 0.5, 4: 1.0, 7: 1.0, 13: 0.8, 14: 0.25})
    lap_l = per_shot({14: 1.0, 15: 0.15})
    for ch in (0, 1):
        low = bp(noise(N, 10 + ch), 60, 400) * slow(N, 0.6, 20, 0.4, 1.0) * 1.6
        mid = bp(noise(N, 12 + ch), 400, 1600) * slow(N, 1.3, 22 + ch, 0.1, 1.0) * 0.9
        hi = bp(noise(N, 14 + ch), 1800, 7000) * slow(N, 2.2, 24 + ch, 0.1, 1.0) * 0.35
        howl = np.zeros(N)
        for j, (f0, f1) in enumerate(((260, 480), (520, 900))):
            fr = slow(N, 0.7, 40 + j, f0, f1) * (1 + 0.004 * ch)
            howl += np.sin(np.cumsum(2 * np.pi * fr / SR)) * lp(noise(N, 60 + j + ch), 24) * 5.0 * slow(N, 0.8, 70 + j, 0, 1) ** 2
        wind = (low + (mid + hi + howl * 0.4) * bright) * wind_l
        rainb = (bp(noise(N, 80 + ch), 2500, 11000) * 0.6 + bp(noise(N, 82 + ch), 500, 2500) * 0.5) * slow(N, 0.5, 84, 0.7, 1.0) * rain_l
        # rain on glass: a dense patter of tiny ticks
        tk = np.zeros(N); r = np.random.default_rng(90 + ch)
        idx = r.integers(0, N - 200, int(DUR * 900))
        tk[idx] = r.normal(size=len(idx)) * r.random(len(idx)) ** 2
        tk = bp(tk, 1800, 9000) * 2.2 + bp(noise(N, 92 + ch), 1500, 6000) * 0.25
        roof = lp(bp(noise(N, 94 + ch), 200, 1500), 900) * 0.9
        sl = np.zeros(N)
        for k in range(int(DUR / 2.6) + 2):                      # surf: slow swells, the rocks take a pounding
            t0 = k * 2.6 + r.random() * 1.2; n = int(3.5 * SR); i = int(t0 * SR)
            if i >= N: break
            e = np.sin(np.pi * np.clip(np.arange(n) / n, 0, 1)) ** 2 * (0.5 + 0.5 * r.random())
            seg = e[:max(0, min(n, N - i))]
            sl[i:i + len(seg)] += seg
        surf = (lp(noise(N, 96 + ch), 300) * 3.0 + bp(noise(N, 98 + ch), 300, 2500) * 0.6) * sl * surf_l
        lap = bp(noise(N, 99 + ch), 300, 3000) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.35 * t + ch)) ** 3 * 0.5 * lap_l
        SF['amb'][:, ch] += (wind * 0.14 + rainb * 0.16 + tk * glass_l * 0.06 + roof * roof_l * 0.05 + surf * 0.10 + lap * 0.07)
    # big waves on the rocks in the storm shot
    for tt, g in ((ST[4] + 0.6, 1.0), (ST[4] + 2.6, 0.8), (ST[7] + 1.5, 0.6), (ST[7] + 3.8, 0.7)):
        n = int(2.5 * SR); u = np.arange(n) / SR
        y = (lp(noise(n, int(tt * 10)), 500) * 2.5 + bp(noise(n, int(tt * 10) + 1), 800, 6000) * 0.8) * np.clip(u / 0.08, 0, 1) * np.exp(-u * 1.6)
        y[-2000:] *= np.linspace(1, 0, 2000)
        place(SF['amb'], np.stack([y, np.roll(y, 300)], 1) * g * 0.22, tt, 0.1)


def thunder():
    for i, (t0, g, dist) in enumerate(FLASHES):
        n = int((3.5 + dist) * SR); u = np.arange(n) / SR
        rumble = lp(noise(n, 300 + i), 160) * 4.0 * np.exp(-u / (1.2 + dist * 0.6)) * (0.6 + 0.4 * slow(n, 3.0, 310 + i, 0, 1))
        crack = bp(noise(n, 320 + i), 600, 7000) * np.exp(-u * (9 - 2.5 * dist)) * (1 - min(dist, 2) / 2.2)
        y = (rumble + crack * 1.3) * np.clip(u / (0.01 + 0.15 * dist), 0, 1)
        y[-3000:] *= np.linspace(1, 0, 3000)
        muff = 0.35 if any(ST[s] <= t0 < ST[s] + LEN[s] / FPS for s in WATCHRM) else 1.0
        if muff < 1: y = lp(y, 500)
        place(SF['amb'], np.stack([y, np.roll(y, 500)], 1) * g * muff * 0.42, t0 + dist * 0.6, 0.2 * (-1) ** i)


def lamp_sfx():
    for t0, t1 in LAMP_ON:
        heard = [s for s in LEN if s in LANTERN or s in WATCHRM]
        for k in range(int((t1 - t0) / 0.25)):
            tt = t0 + 0.25 + k * 0.25
            if not any(ST[s] <= tt < ST[s] + LEN[s] / FPS for s in heard): continue
            g = 0.10 if any(ST[s] <= tt < ST[s] + LEN[s] / FPS for s in LANTERN) else 0.03
            grains(tt, 0.03, g * (1.0 if k % 2 else 0.7), 0.1, 400 + k, 2500, 8000, 4, 120)     # clockwork
    # winding down when it dies: ticks slowing
    tt = t_stutter
    for k in range(18):
        tt += 0.12 + 0.03 * k
        if tt > t_dead + 1.6: break
        grains(tt, 0.03, 0.09 * (1 - k / 20), 0.1, 450 + k, 2500, 8000, 4, 120)
    for k in range(10):                                                       # flicker crackle
        tk = t_stutter + rng.random() * (t_dead - t_stutter)
        grains(tk, 0.05, 0.12, 0.0, 470 + k, 2000, 9000, 10, 60)
    thump(t_dead, 0.35, 140, 60, 20)
    # the lever, the sputter, the flare
    thump(t_lever0, 0.5, 200, 90, 25); grains(t_lever0, 0.12, 0.5, 0.0, 500, 1500, 6000, 20, 25)
    thump(t_lever1, 0.8, 160, 70, 18); grains(t_lever1, 0.15, 0.8, 0.0, 501, 1200, 6000, 30, 20)
    for k in range(9): grains(t_sput0 + k * (t_flare - t_sput0) / 9, 0.06, 0.25, 0.0, 510 + k, 1500, 8000, 10, 50)
    n = int(1.6 * SR); u = np.arange(n) / SR
    y = bp(noise(n, 520), 150, 3000) * np.clip(u / 0.12, 0, 1) * np.exp(-u * 2.0) * 1.2 + np.sin(2 * np.pi * 70 * u) * np.exp(-u * 3) * 0.3
    y[-2000:] *= np.linspace(1, 0, 2000)
    place(SF['fx'], np.stack([y, y], 1) * 0.35, t_flare - 0.05)


def meow(t, g=1.0, pan=0.0):
    """'mi-aow': a rising then falling voiced tone with an opening formant"""
    d = 0.62; n = int(d * SR); u = np.arange(n) / n
    f0 = np.interp(u, [0, 0.25, 0.55, 1.0], [520, 780, 700, 430])
    ph = np.cumsum(2 * np.pi * f0 / SR)
    src = sum((0.75 ** k) * np.sin((k + 1) * ph) for k in range(10))
    fm = np.interp(u, [0, 0.3, 0.7, 1], [900, 1600, 1300, 700])
    y = np.zeros(n)
    for i0 in range(0, n, 256):
        seg = src[i0:i0 + 256]
        y[i0:i0 + len(seg)] = bp(np.concatenate([src[max(0, i0 - 512):i0], seg]), fm[i0] * 0.7, fm[i0] * 1.6)[-len(seg):]
    y = y * np.sin(np.pi * u) ** 0.8 + 0.08 * bp(noise(n, 600), 2000, 6000) * np.sin(np.pi * u)
    place(SF['voice'], np.stack([y, y], 1) * g * 0.10, t, pan)


def purr(t0, t1, g=1.0):
    n = int((t1 - t0) * SR); u = np.arange(n) / SR
    am = (0.5 + 0.5 * np.sin(2 * np.pi * 26 * u)) ** 2 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.35 * u) ** 2)
    y = lp(noise(n, 610), 300) * am * 3.0 * np.clip(u / 0.5, 0, 1) * np.clip((u[-1] - u) / 0.8, 0, 1)
    place(SF['voice'], np.stack([y, y], 1) * g * 0.08, t0)


def snore(t0, t1, g=1.0, period=3.4):
    t = t0
    while t < t1:
        n = int(1.3 * SR); u = np.arange(n) / n
        f = 70 + 25 * np.sin(np.pi * u)
        buzz = np.sign(np.sin(np.cumsum(2 * np.pi * f / SR))) * 0.3
        y = (bp(noise(n, int(t * 7)), 200, 1400) * 0.8 + lp(buzz, 600)) * np.sin(np.pi * u) ** 2
        place(SF['voice'], np.stack([y, y], 1) * g * 0.09, t, -0.1)
        ex = int(1.4 * SR); v = np.arange(ex) / ex
        y2 = bp(noise(ex, int(t * 11)), 300, 2500) * np.sin(np.pi * v) ** 1.5 * 0.6
        place(SF['voice'], np.stack([y2, y2], 1) * g * 0.05, t + 1.4, -0.1)
        t += period


def shatter(t):
    n = int(1.8 * SR); u = np.arange(n) / SR
    y = bp(noise(n, 700), 1500, 10000) * np.exp(-u * 14) * 1.6 + lp(noise(n, 701), 400) * np.exp(-u * 25) * 2.0
    r = np.random.default_rng(702)
    for k in range(40):                                                         # shards: little ringing tinkles
        tk = r.gamma(1.6, 0.09); f = 2200 + 4500 * r.random()
        m = int(0.25 * SR); v = np.arange(m) / SR
        ring = np.sin(2 * np.pi * f * v) * np.exp(-v * (20 + 30 * r.random())) * (0.3 + 0.7 * r.random())
        i = int(tk * SR)
        if i + m < n: y[i:i + m] += ring * 0.25
    y[-2000:] *= np.linspace(1, 0, 2000)
    place(SF['fx'], np.stack([y, np.roll(y, 120)], 1) * 0.32, t, -0.15)
    grains(t + 0.02, 0.3, 0.6, -0.1, 703, 300, 3000, 30, 12)                    # tea splash


def creak(t, g=1.0, seed=0):
    n = int(0.9 * SR); u = np.arange(n) / n
    f = 95 + 40 * u + 10 * np.sin(u * 40)
    src = np.sign(np.sin(np.cumsum(2 * np.pi * f / SR))) * np.random.default_rng(seed).random(n) ** 0.3
    y = bp(src, 300, 1800) * np.sin(np.pi * u) ** 1.5
    place(SF['fx'], np.stack([y, y], 1) * g * 0.05, t, 0.2)


def boat_horn(t, d=1.8):
    n = int(d * SR); u = np.arange(n) / SR
    f = 98 * (1 + 0.004 * np.sin(2 * np.pi * 5 * u))
    y = sum((0.7 ** k) * np.sin(2 * np.pi * f * (k + 1) * u) for k in range(8)) * np.clip(u / 0.15, 0, 1) * np.clip((d - u) / 0.4, 0, 1)
    place(SF['fx'], np.stack([lp(y, 1200), lp(y, 1200)], 1) * 0.07, t, -0.3)


def gull(t, pan=0.0):
    for k in range(3):
        place(SF['fx'], tone(0.28, [(0, 1500), (0.3, 2300), (1, 1300)], [(0, 0), (0.15, 1), (1, 0)], (1, .3, .15, .05), 0.01, 9, 0.2, int(t * 100) + k) * 0.03,
              t + k * 0.32, pan)


def sfx():
    weather(); thunder(); lamp_sfx()
    # 3: the keeper snores; the cat chirps at the hatch
    snore(ST[3] + 0.2, ST[4] - 0.5, 1.0)
    place(SF['voice'], tone(0.18, [(0, 900), (0.4, 1500), (1, 1350)], [(0, 0), (0.2, 1), (1, 0)], (1, .3, .1), 0.03, 22, 0.1, 5) * 0.05, t_peek + 0.1, -0.3)
    # 5: a small hiss as the flash hits
    grains(FLASHES[2][0] + 0.12, 0.35, 0.35, 0.0, 800, 3000, 9000, 60, 6, bus='voice')
    # 7 / 13: the boat creaks; 13: its horn as it turns away
    for i, tt in enumerate((ST[7] + 0.6, ST[7] + 2.2, ST[7] + 3.7, ST[13] + 0.8, ST[13] + 3.6)): creak(tt, 1.0, 900 + i)
    boat_horn(t_turn, 2.0)
    # 9: the drop and the landing on the table
    whoosh(t_jump - 0.05, t_land + 0.02, 0.4, -0.2, 0.1, 700, 5000, 31, 0.6)
    thump(t_land, 0.9, 120, 55, 22); grains(t_land, 0.12, 0.6, 0.0, 32, 600, 4000, 20, 25)
    grains(t_land + 0.03, 0.08, 0.35, 0.1, 33, 2500, 8000, 6, 60)                 # the mug rattles
    snore(ST[9] + 2.6, ST[10] + 5.0, 0.9)
    # 10: taps on the hand, the meow, the mug sliding
    for i, tt in enumerate(TAPS): grains(tt, 0.05, 0.4, 0.15, 40 + i, 300, 2500, 8, 60)
    meow(t_meow, 1.0, 0.1)
    place(SF['voice'], tone(0.16, [(0, 600), (0.5, 760), (1, 640)], [(0, 0), (0.3, 1), (1, 0)], (1, .4, .2), 0.02, 20, 0.1, 6) * 0.04, t_meow + 1.0, 0.1)
    n = int((t_push1 - t_push0) * SR)
    r_ = np.random.default_rng(50); sc = np.zeros(n)
    for i in r_.integers(0, n - 400, 260): sc[i] += r_.normal()
    sc = bp(sc, 900, 5000) * 2.0 * (r_.random(n) > 0.6)
    place(SF['fx'], np.stack([sc, sc], 1) * 0.05, t_push0, 0.1)
    whoosh(t_fall, t_shatter, 0.15, 0.1, -0.1, 1200, 6000, 51, 0.9)
    # 11: the crash; the keeper's grunt
    shatter(t_shatter)
    place(SF['voice'], tone(0.32, [(0, 140), (0.4, 115), (1, 90)], [(0, 0), (0.15, 1), (1, 0)], (1, .5, .3, .15), 0.0, 7, 0.5, 7) * 0.08, t_jolt, -0.2)
    grains(t_jolt + 0.05, 0.5, 0.5, -0.2, 52, 300, 3000, 40, 5)                     # the chair, the blanket
    thump(T(11, 31), 0.25, 160, 80, 28)                                                # the cap hits the floor
    # 14: gulls; 15: the cat purrs under the scarf
    gull(ST[14] + 1.0, -0.5); gull(ST[14] + 2.9, 0.4)
    grains(t_scarf, 0.6, 0.25, 0.0, 60, 400, 3000, 40, 3)
    purr(ST[15] + 1.0, DUR, 1.0)


# ================================================================= mix
def lufs(x):
    y = sosfilt(butter(1, 1500, 'high', fs=SR, output='sos'), x, axis=0) * 0.58 + sosfilt(butter(2, 40, 'high', fs=SR, output='sos'), x, axis=0)
    b = int(.4 * SR); h = b // 4
    p = np.array([(y[i:i + b] ** 2).mean(0).sum() for i in range(0, len(y) - b, h)])
    L = -0.691 + 10 * np.log10(p + 1e-12); p = p[L > -70]
    r = -0.691 + 10 * np.log10(p.mean()) - 10
    p = p[-0.691 + 10 * np.log10(p) > r]
    return -0.691 + 10 * np.log10(p.mean())


def main():
    score(); sfx()
    for k, b in BUS.items(): print('bus %-6s rms %.4f peak %.3f' % (k, np.sqrt((b ** 2).mean()), np.abs(b).max()))
    for k, b in SF.items(): print('sfx %-6s rms %.4f peak %.3f' % (k, np.sqrt((b ** 2).mean()), np.abs(b).max()))
    g = dict(str=1.10, low=0.85, wood=1.15, brass=0.80, harp=1.0, glock=0.95, piano=1.25, perc=0.95)
    send = dict(str=0.50, low=0.36, wood=0.55, brass=0.60, harp=0.55, glock=0.70, piano=0.45, perc=0.42)
    dry = sum(BUS[k] * g[k] for k in BUS)
    wet = hall(sum(BUS[k] * g[k] * send[k] for k in BUS), 2.6, 0.026, 3)
    music = dry + wet
    music = Pedalboard([HighpassFilter(32), PeakFilter(320, -1.5, 0.8), PeakFilter(2600, -1.2, 0.8), HighShelfFilter(8500, 1.8, 0.7)])(music.astype(np.float32).T, SR).T
    roomy = lambda s: 0.35 if s in WATCHRM else 0.2 if s in LANTERN else 0.08
    rv = per_shot(roomy)[:, None]
    voice = SF['voice'] + hall(SF['voice'], 1.0, 0.010, 9, 4200, 1.0) * rv
    fx = SF['fx'] + hall(SF['fx'], 1.3, 0.012, 12, 5200, 1.0) * rv
    amb = SF['amb']
    tt = np.arange(N) / SR
    mus = env_pts((0, .85), (ST[4], .85), (ST[4] + 0.1, .78), (ST[6], .78), (t_dead, .6), (ST[7], .78), (ST[12], .9), (ST[13], 1.0), (ST[14], 0.9), (DUR, 0.9))[:, None]
    AG = per_shot(lambda s: 1.25 if s in EXT else 1.0)[:, None]
    mix = music * 0.95 * mus + amb * 1.5 * AG + fx * 1.15 + voice * 1.9
    fade = np.interp(tt, [0, 0.6, T(15, 70), DUR - 0.02], [0, 1, 1, 0]) ** 1.3
    mix = mix * fade[:, None]
    stems = dict(music=music * 0.95 * mus, amb=amb * 1.5 * AG, fx=fx * 1.15, voice=voice * 1.9)
    pre = mix / (np.abs(mix).max() + 1e-9)
    x = pre * 10 ** ((-17.0 - lufs(pre)) / 20)
    x = Pedalboard([Compressor(threshold_db=-17, ratio=1.8, attack_ms=20, release_ms=220)])(x.astype(np.float32).T, SR).T
    x = x * 10 ** ((-16.0 - lufs(x)) / 20)
    ceil = 10 ** (-1.2 / 20)
    pk = np.abs(x).max(1)
    need = np.minimum(1, ceil / np.maximum(pk, 1e-9))
    L_ = int(0.004 * SR)
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    gr = np.minimum(uniform_filter1d(minimum_filter1d(need, 2 * L_ + 1), L_), need)
    x = x * gr[:, None]
    print('LUFS %.1f  peak %.2f dBFS  max GR %.1f dB  dur %.2f s' % (lufs(x), 20 * np.log10(np.abs(x).max()), 20 * np.log10(gr.min()), len(x) / SR))
    sf.write('mix.wav', x, SR, subtype='PCM_24')
    for k, v in stems.items(): sf.write(f'stem_{k}.wav', v / max(1, np.abs(v).max() / .98), SR, subtype='PCM_24')
    win = int(1.0 * SR)
    print('level per 1 s:', ' '.join('%d' % (20 * np.log10(np.sqrt((x[i:i + win] ** 2).mean()) + 1e-6)) for i in range(0, len(x) - win, win)))
    for k, v in stems.items():
        print('  %-5s' % k, ' '.join('%3d' % (20 * np.log10(np.sqrt((v[i:i + win] ** 2).mean()) + 1e-6)) for i in range(0, len(v) - win, win)))


if __name__ == '__main__':
    main()
