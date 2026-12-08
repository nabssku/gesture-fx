"""Efek kamera dari gerakan tangan, ikut beat lagu song.wav.
  jempol ke bawah  -> hujan
  love (finger heart / dua tangan bentuk hati) -> hati di dalam tangan + hati di atas kepala
  jempol ke atas   -> kembang api di belakang badan; tetap menyala sampai ganti ke metal
  metal (telunjuk + kelingking) -> lampu diskotik di belakang badan; tetap menyala
                                   sampai ganti ke jempol ke atas
  tidak ada gerakan -> hujan & love hilang; latar disko / kembang api tetap
Tekan q untuk keluar.
"""
import math
import random
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HOLD_FRAMES = 3      # gerakan harus terdeteksi sekian frame berturut-turut
LINGER_FRAMES = 4    # toleransi deteksi kedip sesaat (~0,15 dtk), lalu efek hilang
SONG = Path(__file__).with_name("song.wav")  # salinan WAV dari lagu mp3
BPM = 145.0          # hasil deteksi beat dari song.mp3
BEAT_OFFSET = 0.0    # dentuman pertama di detik 0; naikkan (mis. 0.05) kalau efek masih terasa duluan
MAX_FLOAT_HEARTS = 8
MAX_DROPS = 350
MAX_SPARKS = 1500
PINK = (150, 60, 255)  # BGR


class Beat:
    """Jam beat dari posisi lagu yang benar-benar keluar di speaker.
    pulse 1.0 tepat di beat lalu turun ke 0; hit True sekali per beat."""

    def __init__(self):
        self.period = 60.0 / BPM
        self.stream = None
        self.audio = None
        self.pos = 0  # frame lagu yang sudah dikirim ke speaker
        self.start = time.monotonic()  # cadangan kalau tidak ada lagu / speaker
        self.last_idx = -1

    def play(self):
        if not SONG.exists():
            print(f"Lagu {SONG.name} tidak ada; efek tetap jalan tanpa suara. Lihat README untuk membuatnya dari song.mp3.")
            return
        import wave
        import sounddevice as sd
        with wave.open(str(SONG)) as f:
            self.sr, ch = f.getframerate(), f.getnchannels()
            self.audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).reshape(-1, ch)

        def feed(out, frames, _time, _status):
            chunk = self.audio[self.pos:self.pos + frames]
            out[:len(chunk)] = chunk
            out[len(chunk):] = 0  # lagu habis: diam, program ditutup oleh loop
            self.pos += frames

        self.stream = sd.OutputStream(samplerate=self.sr, channels=self.audio.shape[1],
                                      dtype="int16", callback=feed)
        self.stream.start()

    def song_time(self):
        if self.stream is None:
            return time.monotonic() - self.start
        # frame yang sudah dikirim dikurangi jeda speaker = yang sedang terdengar sekarang
        return self.pos / self.sr - self.stream.latency

    def done(self):
        return self.stream is not None and self.song_time() >= len(self.audio) / self.sr

    def update(self):
        t = self.song_time() - BEAT_OFFSET
        idx = int(t // self.period) if t >= 0 else -1
        frac = (t % self.period) / self.period
        hit = idx != self.last_idx and idx >= 0
        self.last_idx = idx
        return math.exp(-frac * 5), hit, idx

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()


# ---------- deteksi gerakan ----------
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_up(lm, tip, pip):
    # jari lurus kalau ujungnya lebih jauh dari pergelangan daripada sendi tengahnya
    return dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]) * 1.15


def fingers(lm):
    return {
        "index": finger_up(lm, 8, 6),
        "middle": finger_up(lm, 12, 10),
        "ring": finger_up(lm, 16, 14),
        "pinky": finger_up(lm, 20, 18),
    }


def hand_size(lm):
    return dist(lm[0], lm[9])  # pergelangan ke pangkal jari tengah


def is_thumbs_down(lm):
    f = fingers(lm)
    if any(f.values()):
        return False
    s = hand_size(lm)
    # ujung jempol jauh di bawah pangkal jempol (y gambar ke bawah)
    return lm[4].y - lm[2].y > 0.6 * s and dist(lm[4], lm[5]) > 0.5 * s


def is_thumbs_up(lm):
    f = fingers(lm)
    if any(f.values()):
        return False
    s = hand_size(lm)
    # ujung jempol jauh di atas pangkal jempol
    return lm[2].y - lm[4].y > 0.6 * s and dist(lm[4], lm[5]) > 0.5 * s


def is_metal(lm):
    f = fingers(lm)
    return f["index"] and f["pinky"] and not f["middle"] and not f["ring"]


def is_finger_heart(lm):
    # gaya Korea: ujung jempol & telunjuk bersilang, jari lain menekuk
    f = fingers(lm)
    if f["middle"] or f["ring"] or f["pinky"]:
        return False
    knuckle = dist(lm[5], lm[0])
    # ujung jempol & telunjuk harus di atas buku jari, biar kepalan biasa tidak terbaca love
    raised = dist(lm[8], lm[0]) > knuckle and dist(lm[4], lm[0]) > knuckle * 0.9
    return raised and dist(lm[4], lm[8]) < 0.35 * hand_size(lm)


def is_two_hand_heart(hands):
    if len(hands) < 2:
        return False
    a, b = hands[0], hands[1]
    s = (hand_size(a) + hand_size(b)) / 2
    return dist(a[8], b[8]) < 0.5 * s and dist(a[4], b[4]) < 0.5 * s


def love_spot(hands):
    """Titik tengah hati di tangan (x, y, ukuran) dalam koordinat 0..1, atau None."""
    if is_two_hand_heart(hands):
        a, b = hands[0], hands[1]
        pts = (a[4], a[8], b[4], b[8])
        x = sum(p.x for p in pts) / 4
        y = sum(p.y for p in pts) / 4
        return x, y, (hand_size(a) + hand_size(b)) / 2 * 0.55
    for lm in hands:
        if is_finger_heart(lm):
            s = hand_size(lm)
            # hati muncul sedikit di atas titik silang jempol & telunjuk
            return (lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2 - 0.35 * s, s * 0.4
    return None


def detect(hands):
    if is_two_hand_heart(hands):
        return "love"
    for lm in hands:
        if is_metal(lm):
            return "metal"
        if is_thumbs_down(lm):
            return "rain"
        if is_thumbs_up(lm):
            return "fireworks"
        if is_finger_heart(lm):
            return "love"
    return None


# ---------- efek ----------
HEART_SHAPE = np.array(
    [(16 * math.sin(t) ** 3,
      -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)))
     for t in np.linspace(0, 2 * math.pi, 32)], dtype=np.float32) / 16.0


def draw_heart(frame, x, y, size, color=PINK, outline=True):
    pts = (HEART_SHAPE * size + (x, y)).astype(np.int32)
    cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)
    if outline:
        cv2.polylines(frame, [pts], True, (255, 255, 255), max(1, int(size / 12)), cv2.LINE_AA)


class Rain:
    def __init__(self):
        self.drops = []

    def step(self, frame, active, pulse=0.0, hit=False, idx=0):
        if not active:
            self.drops.clear()
            return
        h, w = frame.shape[:2]
        for _ in range(8 + (30 if hit else 0)):
            if len(self.drops) < MAX_DROPS:
                self.drops.append([random.uniform(0, w), random.uniform(-h * 0.2, 0),
                                   random.uniform(18, 32), random.uniform(10, 22)])
        frame[:] = (frame * (0.6 + 0.15 * pulse)).astype(np.uint8)  # langit mendung, berdenyut
        if hit and idx % 4 == 0:  # petir tiap 4 beat
            cv2.add(frame, (110, 110, 110, 0), dst=frame)
        alive = []
        for d in self.drops:  # gambar langsung tanpa salin frame, biar ringan
            d[1] += d[2]
            d[0] -= d[2] * 0.15
            if d[1] < h:
                cv2.line(frame, (int(d[0]), int(d[1])),
                         (int(d[0] + d[3] * 0.15), int(d[1] - d[3])), (235, 200, 160), 1, cv2.LINE_AA)
                alive.append(d)
        self.drops = alive


class Hearts:
    """Satu hati besar di dalam tangan, sedikit hati kecil naik dari situ, dan mahkota hati di atas kepala."""

    def __init__(self):
        self.items = []
        self.t = 0

    def step(self, frame, spot, head, pulse=0.0, hit=False):
        if spot is None and head is None:
            self.items.clear()
            return
        h, w = frame.shape[:2]
        self.t += 1
        if spot:
            x, y, s = spot[0] * w, spot[1] * h, spot[2] * h
            if hit and len(self.items) < MAX_FLOAT_HEARTS:
                self.items.append([x + random.uniform(-s, s) * 0.5, y, random.uniform(-1, 1),
                                   random.uniform(0.3, 0.5) * s, 22])
            draw_heart(frame, x, y, s * (1 + 0.3 * pulse))
        alive = []
        for p in self.items:  # hati kecil melayang naik lalu hilang
            p[0] += p[2]
            p[1] -= 4
            p[4] -= 1
            if p[4] > 0:
                draw_heart(frame, p[0], p[1], p[3], (180, 130, 255), outline=False)
                alive.append(p)
        self.items = alive
        if head:
            cx, top, fw = head[0] * w, head[1] * h, head[2] * w
            for i in range(5):  # 5 hati melengkung di atas kepala, bergoyang & berdenyut ikut beat
                a = math.radians(-60 + i * 30)
                hx = cx + math.sin(a) * fw * 0.6
                hy = top - math.cos(a) * fw * 0.25 + 4 * math.sin(self.t * 0.2 + i)
                draw_heart(frame, hx, hy, fw * 0.09 * (1 + 0.35 * pulse))


class Disco:
    COLORS = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (0, 128, 255), (0, 255, 0), (255, 0, 128)]
    SCALE = 4  # gambar latar di resolusi 1/4 lalu diperbesar, biar tidak lag

    def __init__(self):
        self.t = 0

    def background(self, h, w, pulse=0.0, idx=0):
        self.t += 1
        sh, sw = h // self.SCALE, w // self.SCALE
        bg = np.zeros((sh, sw, 3), np.uint8)
        for i in range(len(self.COLORS)):  # sorot lampu berputar dari atas
            ang = math.radians(90 + 50 * math.sin(self.t * 0.05 + i * 1.1))
            ox = int(sw * (i + 0.5) / len(self.COLORS))
            ex, ey = ox + int(math.cos(ang) * sh * 1.4), int(math.sin(ang) * sh * 1.4)
            perp = (-ey, ex - ox)
            n = math.hypot(*perp) or 1
            k = 0.18 * sh
            p1 = (int(ex + perp[0] / n * k), int(ey + perp[1] / n * k))
            p2 = (int(ex - perp[0] / n * k), int(ey - perp[1] / n * k))
            c = self.COLORS[(i + idx) % len(self.COLORS)]  # warna geser tiap beat
            cv2.fillPoly(bg, [np.array([(ox, 0), p1, p2])], c, cv2.LINE_AA)
        bg = cv2.GaussianBlur(bg, (0, 0), 4)
        for _ in range(40):  # bintik bola disko
            cv2.circle(bg, (random.randrange(sw), random.randrange(sh)), 1,
                       random.choice(self.COLORS), -1)
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        # strobo menyala tepat di beat
        return cv2.addWeighted(bg, 0.6 + 0.6 * pulse, bg, 0, 255 * 0.35 * pulse)


class Fireworks:
    """Roket naik selama satu beat lalu DUAR tepat di beat berikutnya. Tiap 4 beat 3 roket sekaligus."""
    COLORS = np.array([(80, 200, 255), (255, 110, 255), (110, 255, 140), (255, 230, 120),
                       (80, 80, 255), (255, 255, 255), (60, 170, 255)], np.float32)  # BGR
    GOLD = 6

    def __init__(self):
        self.period = 60.0 / BPM
        self.rockets = []  # [x0, x1, y1, waktu luncur]
        self.flashes = []  # [x, y, sisa frame]
        # partikel: x, y, vx, vy, umur, umur_maks, warna, hambatan, gravitasi, kelap-kelip
        self.p = np.zeros((0, 10), np.float32)

    def clear(self):
        self.rockets.clear()
        self.flashes.clear()
        self.p = self.p[:0]

    def burst(self, x, y, w):
        kind = random.choice(["peony", "peony", "ring", "willow", "double", "crackle"])
        ci = random.randrange(len(self.COLORS) - 1)
        base = w * random.uniform(0.016, 0.022)
        shells = [(110, base, ci)]
        if kind == "double":
            shells.append((60, base * 0.5, (ci + 3) % (len(self.COLORS) - 1)))
        for n, spd, c in shells:
            if kind == "ring":
                ang, v = np.linspace(0, 2 * np.pi, n, endpoint=False), np.full(n, spd)
            else:
                ang, v = np.random.uniform(0, 2 * np.pi, n), spd * np.sqrt(np.random.uniform(0.15, 1, n))
            part = np.zeros((n, 10), np.float32)
            part[:, 0], part[:, 1] = x, y
            part[:, 2], part[:, 3] = np.cos(ang) * v, np.sin(ang) * v
            part[:, 4] = part[:, 5] = np.random.uniform(45, 60, n) if kind == "willow" else np.random.uniform(26, 38, n)
            part[:, 6] = self.GOLD if kind == "willow" else c
            part[:, 7] = 0.96 if kind == "willow" else 0.92  # hambatan udara
            part[:, 8] = 0.12 if kind == "willow" else 0.22  # gravitasi
            part[:, 9] = 1.0 if kind == "crackle" else (np.random.rand(n) < 0.25)
            self.p = np.vstack([self.p, part])
        self.flashes.append([x, y, 4])
        if len(self.p) > MAX_SPARKS:
            self.p = self.p[-MAX_SPARKS:]

    def background(self, back, pulse=0.0, hit=False, idx=0):
        h, w = back.shape[:2]
        now = time.monotonic()
        if hit:
            for r in self.rockets:  # DUAR tepat di beat
                self.burst(r[1], r[2], w)
            if not self.rockets:  # baru mulai: langsung satu ledakan biar tidak menunggu
                self.burst(random.uniform(0.25, 0.75) * w, random.uniform(0.15, 0.35) * h, w)
            n = 3 if idx % 4 == 3 else random.randint(1, 2)
            self.rockets = [[x, x + random.uniform(-0.05, 0.05) * w, random.uniform(0.1, 0.38) * h, now]
                            for x in np.random.uniform(0.12, 0.88, n) * w]

        layer = np.zeros_like(back)
        for x0, x1, y1, t0 in self.rockets:  # roket naik melambat, dengan ekor percikan
            e = 1 - (1 - min(1.0, (now - t0) / self.period)) ** 2
            rx, ry = x0 + (x1 - x0) * e, h + (y1 - h) * e
            cv2.circle(layer, (int(rx), int(ry)), 3, (200, 240, 255), -1, cv2.LINE_AA)
            t = np.zeros((3, 10), np.float32)
            t[:, 0], t[:, 1] = rx + np.random.uniform(-2, 2, 3), ry + 6
            t[:, 2], t[:, 3] = np.random.uniform(-0.6, 0.6, 3), np.random.uniform(0.5, 2, 3)
            t[:, 4] = t[:, 5] = 10
            t[:, 6], t[:, 7], t[:, 8] = self.GOLD, 0.9, 0.1
            self.p = np.vstack([self.p, t])

        P = self.p
        if len(P):
            P[:, 0:2] += P[:, 2:4]
            P[:, 2:4] *= P[:, 7:8]
            P[:, 3] += P[:, 8]
            P[:, 4] -= 1
            P = self.p = P[P[:, 4] > 0]
            fade = P[:, 4] / P[:, 5]
            tail = P[:, 0:2] - P[:, 2:4] * 2.5  # garis ekor biar terlihat melesat
            seg = np.stack([tail, P[:, 0:2]], 1).astype(np.int32)
            level = np.ceil(fade * 3).astype(int)
            twinkle = (P[:, 9] > 0) & (fade < 0.6) & (np.random.rand(len(P)) < 0.5)
            for ci in np.unique(P[:, 6]).astype(int):  # gambar per warna & terang, biar cepat
                for lv in (1, 2, 3):
                    m = (P[:, 6] == ci) & (level == lv) & ~twinkle
                    if m.any():
                        col = tuple(float(v) * lv / 3 for v in self.COLORS[ci])
                        cv2.polylines(layer, list(seg[m]), False, col, 2 if lv == 3 else 1, cv2.LINE_AA)
            for x, y in P[twinkle, 0:2].astype(int):  # kelap-kelip putih
                cv2.circle(layer, (int(x), int(y)), 2, (255, 255, 255), -1)

        glow = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        for f in self.flashes:  # kilatan bulat saat DUAR
            cv2.circle(glow, (int(f[0] / 4), int(f[1] / 4)), int(w * 0.03 * f[2] / 4) + 2,
                       (230, 240, 255), -1, cv2.LINE_AA)
            f[2] -= 1
        if self.flashes and self.flashes[-1][2] >= 3:  # langit ikut terang
            cv2.add(back, (45, 45, 45, 0), dst=back)
        self.flashes = [f for f in self.flashes if f[2] > 0]
        glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 3), (w, h))
        cv2.add(back, layer, dst=back)
        cv2.addWeighted(back, 1.0, glow, 1.6, 0, dst=back)


def head_top(face_model, rgb):
    """(x tengah, y atas kepala, lebar wajah) dalam 0..1, atau None."""
    res = face_model.process(rgb)
    if not res.detections:
        return None
    b = res.detections[0].location_data.relative_bounding_box
    return b.xmin + b.width / 2, b.ymin - b.height * 0.25, b.width


def main():
    cam_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cam = cv2.VideoCapture(cam_id)
    for _ in range(30):  # pertama kali: tunggu user menjawab dialog izin kamera macOS
        if cam.isOpened():
            break
        time.sleep(1)
        cam = cv2.VideoCapture(cam_id)
    if not cam.isOpened():
        sys.exit("Kamera tidak bisa dibuka. Cek izin Kamera untuk Terminal di System Settings > Privacy & Security.")

    beat = Beat()
    beat.play()
    try:
        loop(cam, beat)
    finally:
        beat.stop()
        cam.release()
        cv2.destroyAllWindows()


def loop(cam, beat):
    hands_model = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6,
                                           min_tracking_confidence=0.5)
    seg_model = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    face_model = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    rain, hearts, disco, fireworks = Rain(), Hearts(), Disco(), Fireworks()
    current, streak, linger, last = None, 0, 0, None
    backdrop = None  # "disco" / "fireworks": latar menempel, metal & jempol ke atas saling ganti
    spot = head = None

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mode cermin
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        res = hands_model.process(rgb)
        hands = [x.landmark for x in res.multi_hand_landmarks] if res.multi_hand_landmarks else []
        g = detect(hands)

        streak = streak + 1 if g and g == last else (1 if g else 0)
        last = g
        if g and streak >= HOLD_FRAMES:
            current, linger = g, LINGER_FRAMES
        elif g != current and linger > 0:
            linger -= 1
        elif g != current:
            current = None

        if current == "metal":
            backdrop = "disco"
        elif current == "fireworks":
            backdrop = "fireworks"

        pulse, hit, idx = beat.update()
        if backdrop:
            mask = seg_model.process(rgb).segmentation_mask
            mask = cv2.GaussianBlur(mask, (0, 0), 3)[..., None]
            back = (frame * 0.35).astype(np.uint8)
            if backdrop == "disco":
                back = cv2.addWeighted(back, 1.0, disco.background(h, w, pulse, idx), 0.9, 0)
            else:
                fireworks.background(back, pulse, hit, idx)
            frame = (frame * mask + back * (1 - mask)).astype(np.uint8)
        if backdrop != "fireworks":
            fireworks.clear()

        if current == "love":
            spot = love_spot(hands) or spot  # pegang posisi terakhir kalau deteksi kedip
            if hit or head is None:  # cari kepala tiap beat saja, biar ringan
                head = head_top(face_model, rgb) or head
        else:
            spot = head = None

        rain.step(frame, current == "rain", pulse, hit, idx)
        hearts.step(frame, spot, head, pulse, hit)

        cv2.imshow("Gesture FX  (q = keluar)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Keluar: tombol q")
            break
        if beat.done():  # lagu selesai = tutup
            print(f"Keluar: lagu selesai ({beat.song_time():.1f} dtk)")
            break


if __name__ == "__main__":
    main()
