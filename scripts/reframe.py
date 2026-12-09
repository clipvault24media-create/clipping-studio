"""9:16 reframing: subject tracking, speaker-aware cuts, split-screen, gaming layout, zooms.

Subject detection, best available first:
  1. OpenCV YuNet face detector  (drop face_detection_yunet_2023mar.onnx into assets/models/)
     - active speaker chosen by lower-face motion when several faces are visible
  2. Motion + spectral-residual saliency (no model needed)
The raw track is smoothed with a dead zone and a pan-speed limit; large sustained jumps (speaker switch)
become hard cuts instead of whip-pans.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from common import get_logger, rel

log = get_logger("reframe")


# ---------------------------------------------------------------- frame IO
def frame_reader(path: Path, w: int, h: int, fps: float | None = None, scale_w: int | None = None):
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if scale_w:
        h = int(round(h * scale_w / w / 2) * 2)
        w = scale_w
        vf.append(f"scale={w}:{h}")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)] + (["-vf", ",".join(vf)] if vf else []) + \
          ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


# ---------------------------------------------------------------- detection
class Detector:
    def __init__(self, settings: dict, w: int, h: int):
        self.face = None
        mp = rel(settings["reframe"]["face_model"])
        if mp.exists():
            try:
                self.face = cv2.FaceDetectorYN.create(str(mp), "", (w, h), 0.7, 0.3, 50)
                log.info("Reframe: YuNet face detector loaded")
            except Exception as e:
                log.warning("Face model failed to load (%s); using motion/saliency", e)
        if self.face is None:
            log.info("Reframe: no face model - using motion + saliency tracking")
        self.sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        self.prev = None
        self.w, self.h = w, h

    def faces(self, img):
        if self.face is None:
            return []
        _, f = self.face.detect(img)
        return [] if f is None else [r[:4].astype(float) for r in f]

    def target(self, img) -> tuple[float | None, np.ndarray | None]:
        """Return (face_cx, None) when a face is found, else (None, column_energy_profile)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        motion = None
        if self.prev is not None:
            motion = cv2.GaussianBlur(cv2.absdiff(gray, self.prev), (9, 9), 0).astype(np.float32)
        self.prev = gray
        faces = self.faces(img)
        if faces:
            best, best_s = None, -1
            for (x, y, fw, fh) in faces:
                s = fw * fh
                if motion is not None:  # lower-face motion = probably talking
                    y0, y1 = int(y + fh * 0.55), int(min(self.h, y + fh * 1.05))
                    x0, x1 = int(max(0, x)), int(min(self.w, x + fw))
                    if y1 > y0 and x1 > x0:
                        s *= 1 + 40 * float(motion[y0:y1, x0:x1].mean()) / 255
                if s > best_s:
                    best, best_s = (x, y, fw, fh), s
            x, y, fw, fh = best
            return (x + fw / 2) / self.w, None
        ok, sal = self.sal.computeSaliency(img)
        sal = (sal if ok else np.zeros_like(gray, np.float32)).astype(np.float32)
        col_s = sal.sum(axis=0)
        col_s = col_s / (col_s.max() + 1e-6)
        if motion is not None and motion.max() > 4:
            col_m = (motion * (motion > 6)).sum(axis=0)
            col_m = col_m / (col_m.max() + 1e-6)
        else:
            col_m = np.zeros_like(col_s)
        return None, 0.3 * col_s + 0.7 * col_m


def track(video: Path, info: dict, settings: dict, n_frames: int, fps_out: float, crop_w_norm: float) -> np.ndarray:
    """Per-output-frame crop centre x (normalised). Includes smoothing and speaker-switch cuts."""
    cfg = settings["reframe"]
    afps = cfg["analysis_fps"]
    aw = 640
    ah = int(round(info["height"] * aw / info["width"] / 2) * 2)
    det = Detector(settings, aw, ah)
    raw, conf = [], []
    win = max(3, int(round(crop_w_norm * aw)))
    acc = None
    for img in frame_reader(video, info["width"], info["height"], fps=afps, scale_w=aw):
        fx, prof = det.target(img)
        if fx is not None:
            raw.append(fx)
            conf.append(1.0)
            continue
        # temporal accumulation (~1 s) so the person who keeps moving/talking wins
        acc = prof if acc is None else 0.65 * acc + 0.35 * prof
        if acc.sum() < 1e-3:
            raw.append(raw[-1] if raw else 0.5)
            conf.append(0.0)
            continue
        # choose the crop window containing the most energy (not the centroid, which lands between people)
        cs = np.concatenate([[0], np.cumsum(acc)])
        sums = cs[win:] - cs[:-win]
        best = int(np.argmax(sums))
        # sub-window centroid for precise placement
        seg = acc[best:best + win]
        cx = (best + float((seg * np.arange(win)).sum() / (seg.sum() + 1e-6))) / aw
        raw.append(cx)
        conf.append(0.5)
    if not raw:
        return np.full(n_frames, 0.5)
    raw = np.array(raw)
    conf = np.array(conf)
    # median filter kills one-sample glitches
    k = 5 if len(raw) >= 5 else 1
    pad = np.pad(raw, k // 2, mode="edge")
    raw = np.array([np.median(pad[i:i + k]) for i in range(len(raw))])
    half = crop_w_norm / 2
    raw = np.clip(raw, half, 1 - half)
    # segment into holds: dead zone + hard cuts on sustained jumps
    dz, jump, hold_min = cfg["dead_zone"], max(0.2, crop_w_norm * 0.6), int(1.2 * afps)
    out = np.empty_like(raw)
    cur = raw[0]
    i = 0
    cuts = []
    while i < len(raw):
        if abs(raw[i] - cur) > jump and np.all(np.abs(raw[i:i + hold_min] - raw[i]) < jump / 2) and i + hold_min <= len(raw):
            cur = float(np.median(raw[i:i + hold_min]))
            cuts.append(i)
        elif abs(raw[i] - cur) > dz:
            cur = cur + (raw[i] - cur) * 0.5
        out[i] = cur
        i += 1
    # upsample to output frames, smooth within cut-free spans, limit pan speed
    t_a = (np.arange(len(out)) + 0.5) / afps
    t_o = np.arange(n_frames) / fps_out
    x = np.interp(t_o, t_a, out)
    cut_frames = sorted({int(c / afps * fps_out) for c in cuts})
    bounds = [0] + cut_frames + [n_frames]
    sig = max(1, int(cfg["smoothing_seconds"] * fps_out / 2))
    kern = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2)
    kern /= kern.sum()
    vmax = cfg["max_pan_speed"] / fps_out
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        seg = np.pad(x[a:b], len(kern) // 2, mode="edge")
        seg = np.convolve(seg, kern, mode="valid")[: b - a]
        for j in range(1, len(seg)):
            seg[j] = seg[j - 1] + np.clip(seg[j] - seg[j - 1], -vmax, vmax)
        x[a:b] = seg
    log.info("Reframe track: %d samples, %d speaker cuts, %s", len(raw), len(cuts), "faces" if conf.mean() > 0.9 else "motion/saliency")
    return np.clip(x, half, 1 - half)


# ---------------------------------------------------------------- zoom curve
def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def zoom_curve(events: list[dict], n: int, fps: float, max_zoom: float) -> np.ndarray:
    """events use OUTPUT-timeline seconds: {t, type: punch|reaction|slow|out, dur, scale}."""
    z = np.ones(n)
    t = np.arange(n) / fps
    for e in events:
        s = min(float(e.get("scale", 1.15)), max_zoom)
        t0, d = float(e["t"]), float(e.get("dur", 1.5))
        typ = e.get("type", "punch")
        if typ in ("punch", "reaction"):
            ramp_in = 0.10 if typ == "reaction" else 0.14
            ramp_out = 0.3
            up = ease((t - t0) / ramp_in)
            down = 1 - ease((t - (t0 + d)) / ramp_out)
            curve = 1 + (s - 1) * np.minimum(up, down) * (t >= t0)
        elif typ == "slow":
            curve = 1 + (s - 1) * ease((t - t0) / d) * (t >= t0)
            curve = np.where(t > t0 + d, 1 + (s - 1) * (1 - ease((t - t0 - d) / 0.6)), curve)
        elif typ == "out":
            curve = np.where(t < t0, 1.0, s - (s - 1) * ease((t - t0) / d))
            curve = np.where(t < t0 - 0.12, 1.0, np.where(t < t0, 1 + (s - 1) * ease((t - t0 + 0.12) / 0.12), curve))
        else:
            continue
        z = np.maximum(z, curve)
    return z


# ---------------------------------------------------------------- compositor
class Compositor:
    def __init__(self, info: dict, settings: dict, rf: dict, n_frames: int, fps: float, video: Path):
        self.W, self.H = settings["export"]["width"], settings["export"]["height"]
        self.sw, self.sh = info["width"], info["height"]
        self.mode = rf.get("mode", settings["reframe"]["default_mode"])
        self.rf = rf
        src_aspect = self.sw / self.sh
        out_aspect = self.W / self.H
        if self.mode == "auto" and src_aspect <= out_aspect * 1.05:
            self.mode = "fit"  # already vertical-ish
        self.crop_h = self.sh
        self.crop_w = min(self.sw, self.sh * out_aspect)
        cwn = self.crop_w / self.sw
        if self.mode == "auto":
            self.cx = track(video, info, settings, n_frames, fps, cwn)
        elif self.mode in ("center", "fixed"):
            self.cx = np.full(n_frames, float(rf.get("x", 0.5)))
        else:
            self.cx = np.full(n_frames, 0.5)
        self.cy = float(rf.get("y", 0.42))  # zoom anchor: faces sit in the upper half
        self.caption_y = None  # None = settings default; set per layout below
        if self.mode == "split":
            self.caption_y = 0.5  # on the seam, clear of both faces
        elif self.mode == "gaming":
            game = rf.get("gameplay", [0, 0, 1, 1])
            gh = min(self.H, int(round(self.W * (game[3] * self.sh) / (game[2] * self.sw))))
            fh = int(self.H * float(rf.get("facecam_height", 0.33))) if rf.get("facecam") else int(self.H * 0.2)
            self.game_y = fh
            self.caption_y = min(0.74, (fh + gh) / self.H + 0.06)
        self.cx = np.clip(self.cx, cwn / 2, 1 - cwn / 2)

    def _warp(self, img, cx, cy, cw, ch, W, H):
        """Crop a (cw x ch) window centred at pixel (cx, cy), scaled to W x H, sub-pixel accurate."""
        cx = np.clip(cx, cw / 2, img.shape[1] - cw / 2)
        cy = np.clip(cy, ch / 2, img.shape[0] - ch / 2)
        sx, sy = W / cw, H / ch
        M = np.float32([[sx, 0, W / 2 - cx * sx], [0, sy, H / 2 - cy * sy]])
        interp = cv2.INTER_AREA if sx < 1 else cv2.INTER_CUBIC
        return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REPLICATE)

    def _blur_bg(self, img):
        bg = self._warp(img, self.sw / 2, self.sh / 2, min(self.sw, self.sh * self.W / self.H),
                        self.sh if self.sw / self.sh >= self.W / self.H else self.sw * self.H / self.W, self.W // 8, self.H // 8)
        bg = cv2.GaussianBlur(bg, (0, 0), 6)
        return (cv2.resize(bg, (self.W, self.H), interpolation=cv2.INTER_LINEAR) * 0.55).astype(np.uint8)

    def _fit_rect(self, img, rect, W, H, zoom=1.0):
        """Fit a normalised source rect [x,y,w,h] into W x H (cropping to fill)."""
        x, y, w, h = rect
        rx, ry, rw, rh = x * self.sw, y * self.sh, w * self.sw, h * self.sh
        aspect = W / H
        if rw / rh > aspect:
            cw, ch = rh * aspect, rh
        else:
            cw, ch = rw, rw / aspect
        return self._warp(img, rx + rw / 2, ry + rh / 2, cw / zoom, ch / zoom, W, H)

    def frame(self, img, i: int, zoom: float):
        W, H = self.W, self.H
        if self.mode in ("auto", "center", "fixed"):
            cw, ch = self.crop_w / zoom, self.crop_h / zoom
            return self._warp(img, self.cx[min(i, len(self.cx) - 1)] * self.sw, self.cy * self.sh
                              if zoom > 1 else self.sh / 2, cw, ch, W, H)
        if self.mode == "split":
            regions = self.rf.get("regions") or [[0, 0, 0.5, 1], [0.5, 0, 0.5, 1]]
            top = self._fit_rect(img, regions[0], W, H // 2, zoom)
            bot = self._fit_rect(img, regions[1], W, H - H // 2, zoom)
            out = np.vstack([top, bot])
            cv2.line(out, (0, H // 2), (W, H // 2), (0, 0, 0), 4)
            return out
        if self.mode in ("gaming", "fit"):
            out = self._blur_bg(img)
            game = self.rf.get("gameplay", [0, 0, 1, 1])
            gw = W
            gh = int(round(gw * (game[3] * self.sh) / (game[2] * self.sw)))
            gh = min(gh, H)
            if self.mode == "fit" and self.sw / self.sh <= W / H:
                gh = H
                gw = int(round(gh * self.sw / self.sh))
            g = self._fit_rect(img, game, gw, gh, zoom)
            fc = self.rf.get("facecam")
            if self.mode == "gaming":
                if fc:
                    fh = int(H * float(self.rf.get("facecam_height", 0.33)))
                    out[:fh] = self._fit_rect(img, fc, W, fh, 1.0)
                gy = self.game_y  # gameplay stacked under facecam, captions below it
            else:
                gy = (H - gh) // 2
            gx = (W - gw) // 2
            gy = int(np.clip(gy, 0, H - gh))
            out[gy:gy + gh, gx:gx + gw] = g
            return out
        raise ValueError(f"Unknown reframe mode {self.mode}")
