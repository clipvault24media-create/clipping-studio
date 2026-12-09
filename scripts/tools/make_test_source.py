"""Synthetic 16:9 two-person 'podcast' with speech-like audio + matching SRT, for pipeline testing."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
W, H, FPS, DUR, SR = 1920, 1080, 30, 75, 48000
rng = np.random.default_rng(7)

LINES = [  # (start, end, speaker, text)
    (0.5, 3.4, "A", "Okay so here's the thing nobody tells you."),
    (3.6, 7.2, "A", "I quit my job with zero savings."),
    (7.4, 11.6, "A", "Everyone said it was the worst idea ever."),
    (12.5, 15.8, "B", "Wait, zero? Like actually nothing?"),
    (16.0, 19.9, "B", "How did you even pay rent that month?"),
    (20.1, 23.8, "B", "I would have panicked honestly."),
    (26.5, 30.2, "A", "So I was sleeping on my brother's couch."),
    (30.4, 34.6, "A", "And then his cat started stealing my socks."),
    (34.8, 39.6, "A", "Every single night, one sock, gone!"),
    (41.6, 45.2, "B", "That is the funniest thing I've heard."),
    (45.4, 49.8, "B", "Did you ever find the socks?"),
    (50.0, 54.6, "B", "Please tell me you found them."),
    (55.2, 59.4, "A", "Turns out he had a secret stash."),
    (59.6, 64.0, "A", "Forty two socks under the radiator."),
    (64.2, 69.0, "A", "And that's honestly how my business started."),
    (69.2, 74.0, "A", "I sell lost socks back to people now."),
]

# ---- audio: voiced syllables per word, laugh burst at 40.0-41.4
audio = np.zeros(int(DUR * SR), np.float32)
sos = [butter(2, [f * 0.8, f * 1.25], btype="band", fs=SR, output="sos") for f in (700, 1200, 2500)]
for st, en, spk, text in LINES:
    words = text.split()
    dur = (en - st) / len(words)
    f0 = 120 if spk == "A" else 210
    for i, _ in enumerate(words):
        a = int((st + i * dur) * SR)
        n = int(dur * 0.85 * SR)
        t = np.arange(n) / SR
        pitch = f0 * (1 + 0.08 * np.sin(2 * np.pi * 3 * t) + rng.uniform(-0.05, 0.05))
        saw = (np.cumsum(pitch) / SR) % 1 - 0.5
        v = sum(sosfilt(s, saw) * g for s, g in zip(sos, (1, 0.6, 0.3)))
        env = np.sin(np.pi * np.clip(t / (n / SR), 0, 1)) ** 0.6
        audio[a:a + n] += (v * env * 0.6).astype(np.float32)
ls, le = int(40.0 * SR), int(41.4 * SR)
lt = np.arange(le - ls) / SR
laugh = sosfilt(butter(2, [400, 3000], btype="band", fs=SR, output="sos"), rng.standard_normal(le - ls))
audio[ls:le] += (laugh * (0.5 + 0.5 * np.sin(2 * np.pi * 6 * lt)) * 0.25).astype(np.float32)
audio += rng.standard_normal(len(audio)).astype(np.float32) * 0.002
audio = audio / np.abs(audio).max() * 0.7
wavfile.write(out / "audio.wav", SR, audio)

# ---- SRT
def st_(s):
    ms = int(s * 1000); return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"
with open(out / "test_podcast.srt", "w") as f:
    for i, (a, b, spk, text) in enumerate(LINES, 1):
        f.write(f"{i}\n{st_(a)} --> {st_(b)}\n{'Alex' if spk=='A' else 'Sam'}: {text}\n\n")

# ---- video
def speaking(t):
    for a, b, spk, _ in LINES:
        if a <= t <= b:
            return spk
    return None

p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                      "-i", "-", "-i", str(out / "audio.wav"), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                      "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out / "test_podcast.mp4")],
                     stdin=subprocess.PIPE)
bg = np.zeros((H, W, 3), np.uint8)
bg[:] = (40, 32, 28)
cv2.rectangle(bg, (0, 760), (W, H), (60, 50, 45), -1)
for i in range(int(DUR * FPS)):
    t = i / FPS
    img = bg.copy()
    spk = speaking(t)
    for name, cx, col in (("A", 520, (90, 140, 220)), ("B", 1400, (120, 200, 120))):
        talking = spk == name
        bob = int(8 * np.sin(t * 5 + cx)) if talking else int(2 * np.sin(t))
        sway = int(25 * np.sin(t * 1.7)) if talking else 0
        x, y = cx + sway, 430 + bob
        cv2.rectangle(img, (x - 170, y + 160), (x + 170, 900), tuple(int(c * 0.6) for c in col), -1)  # body
        cv2.ellipse(img, (x, y), (120, 150), 0, 0, 360, (150, 180, 215), -1)  # face
        cv2.circle(img, (x - 45, y - 30), 12, (30, 30, 30), -1)
        cv2.circle(img, (x + 45, y - 30), 12, (30, 30, 30), -1)
        mo = int(8 + 22 * abs(np.sin(t * 14))) if talking else 4
        cv2.ellipse(img, (x, y + 70), (40, mo), 0, 0, 360, (40, 40, 120), -1)
        cv2.putText(img, "ALEX" if name == "A" else "SAM", (x - 60, 860), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
    cv2.putText(img, f"{t:05.2f}s", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (200, 200, 200), 2)
    p.stdin.write(img.tobytes())
p.stdin.close(); p.wait()
print(out / "test_podcast.mp4")
