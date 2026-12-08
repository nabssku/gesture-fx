"""Cek cepat deteksi gerakan + efek tanpa kamera: .venv/bin/python test_gesture.py"""
from types import SimpleNamespace as P

import numpy as np

import gesture_fx as g

# tangan tegak: pergelangan di bawah, jari ke atas (y gambar ke bawah)
BASE = {0: (0.50, 0.80), 1: (0.42, 0.75), 2: (0.38, 0.70), 5: (0.44, 0.60),
        9: (0.50, 0.58), 13: (0.56, 0.60), 17: (0.61, 0.63)}
UP = {"index": [(0.44, 0.52), (0.44, 0.46), (0.44, 0.40)], "middle": [(0.50, 0.50), (0.50, 0.44), (0.50, 0.38)],
      "ring": [(0.56, 0.52), (0.56, 0.46), (0.56, 0.40)], "pinky": [(0.61, 0.56), (0.61, 0.51), (0.61, 0.46)]}
# jari menekuk: ujungnya balik ke telapak
DOWN = {"index": [(0.44, 0.54), (0.45, 0.62), (0.46, 0.66)], "middle": [(0.50, 0.52), (0.51, 0.61), (0.51, 0.65)],
        "ring": [(0.56, 0.54), (0.56, 0.62), (0.55, 0.66)], "pinky": [(0.61, 0.58), (0.60, 0.64), (0.59, 0.67)]}
START = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}


def hand(up=(), thumb=((0.40, 0.68), (0.44, 0.66))):
    pts = dict(BASE)
    pts[3], pts[4] = thumb
    for f, i in START.items():
        for k, xy in enumerate((UP if f in up else DOWN)[f]):
            pts[i + k] = xy
    return [P(x=x, y=y) for x, y in (pts[i] for i in range(21))]


fist = hand()
metal = hand(up=("index", "pinky"))
thumbs_down = hand(thumb=((0.38, 0.80), (0.38, 0.90)))
thumbs_up = hand(thumb=((0.36, 0.58), (0.35, 0.48)))
palm = hand(up=("index", "middle", "ring", "pinky"))
# finger heart: telunjuk setengah naik, ujungnya bersilang dengan ujung jempol
fh = hand(thumb=((0.42, 0.58), (0.44, 0.53)))
fh[6], fh[7], fh[8] = P(x=0.44, y=0.55), P(x=0.445, y=0.52), P(x=0.45, y=0.52)

assert g.detect([metal]) == "metal"
assert g.detect([thumbs_down]) == "rain"
assert g.detect([thumbs_up]) == "fireworks"
assert g.detect([fh]) == "love"
assert g.detect([fist]) is None, g.detect([fist])
assert g.detect([palm]) is None
assert g.detect([]) is None

# efek tidak crash dan benar-benar menggambar
frame = np.full((360, 640, 3), 128, np.uint8)
r = g.Rain()
f = frame.copy()
for _ in range(5):
    r.step(f, True)
assert not np.array_equal(f, frame)
f = frame.copy()
r.step(f, False)  # tidak ada gerakan: hujan langsung hilang
assert np.array_equal(f, frame) and not r.drops

# love: hati di tangan + di atas kepala, dibatasi biar tidak lag
spot = g.love_spot([fh])
assert spot and abs(spot[0] - 0.44) < 0.05, spot
hs = g.Hearts()
f = frame.copy()
for i in range(50):
    hs.step(f, spot, (0.5, 0.2, 0.25), 1.0, True)
assert len(hs.items) <= g.MAX_FLOAT_HEARTS and not np.array_equal(f, frame)
f = frame.copy()
hs.step(f, None, None)
assert np.array_equal(f, frame) and not hs.items
assert g.love_spot([fist]) is None
assert g.Disco().background(360, 640).shape == (360, 640, 3)

fw = g.Fireworks()
back = np.zeros((360, 640, 3), np.uint8)
for i in range(40):
    fw.background(back, 1.0, True)
assert back.any() and len(fw.p) <= g.MAX_SPARKS + 10 and fw.rockets
fw.clear()
assert not len(fw.p) and not fw.rockets
import time
t0 = time.perf_counter()
fw2, big = g.Fireworks(), np.zeros((720, 1280, 3), np.uint8)
for i in range(60):
    fw2.background(big, 1.0, i % 8 == 0, i // 8)
ms = (time.perf_counter() - t0) / 60 * 1000
assert ms < 25, f"kembang api terlalu berat: {ms:.1f} ms/frame"
print(f"kembang api 720p: {ms:.1f} ms/frame, partikel {len(fw2.p)}")

# jam beat: tepat di beat pulse ~1, di tengah beat pulse kecil, hit sekali per beat
b = g.Beat()
b.start -= g.BEAT_OFFSET + b.period * 3 + 0.001  # tanpa play(): jam cadangan
pulse, hit, idx = b.update()
assert idx == 3 and hit and pulse > 0.95
assert b.update()[1] is False  # beat yang sama tidak memicu dua kali
b.start -= b.period / 2
assert b.update()[0] < 0.1
assert b.done() is False  # tanpa lagu tidak pernah menutup sendiri
print("OK: metal, hujan, love, kepalan & telapak tidak memicu efek, efek tergambar")
