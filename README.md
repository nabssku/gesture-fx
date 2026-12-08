# Gesture FX

Efek kamera dari gerakan tangan yang ikut beat lagu trend kau goreskan luka hati.

| Gerakan | Efek |
|---|---|
| Jempol ke bawah 👎 | Hujan, ada kilat tiap 4 beat |
| Love (finger heart / dua tangan bentuk hati) | Hati di tangan + hati di atas kepala |
| Jempol ke atas 👍 | Kembang api di belakang badan, tetap menyala sampai ganti ke metal |
| Metal 🤘 | Lampu disko di belakang badan, tetap menyala sampai ganti ke jempol ke atas |

Hujan dan love hilang begitu gerakan tidak terbaca. Program tutup sendiri saat lagu selesai, atau tekan `q`.

## Pasang

Butuh Python 3.11 dan `ffmpeg` (atau `afconvert` di Mac).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
afconvert -f WAVE -d LEI16@44100 song.mp3 song.wav   # atau: ffmpeg -i song.mp3 song.wav
```

## Jalankan

```bash
.venv/bin/python gesture_fx.py
```

Di Mac bisa juga klik dua kali `jalankan.command`. Pertama kali, izinkan akses kamera untuk Terminal.

Kalau efek terasa duluan dari musik, naikkan `BEAT_OFFSET` di atas `gesture_fx.py` (mis. `0.05`).

## Tes

```bash
.venv/bin/python test_gesture.py
```
