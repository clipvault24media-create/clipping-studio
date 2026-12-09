"""Shared helpers: paths, settings, logging, ffprobe, subprocess wrappers."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "settings.json"


def load_settings() -> dict:
    with open(CONFIG, encoding="utf-8") as f:
        return json.load(f)


def rel(p: str | Path) -> Path:
    """Resolve a settings path relative to the studio root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def get_logger(name: str, logfile: Path | None = None) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    log.addHandler(h)
    logfile = logfile or (ROOT / "logs" / "studio.log")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


def run(cmd: list[str], log: logging.Logger | None = None, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    if log:
        log.debug("RUN %s", " ".join(map(str, cmd)))
    r = subprocess.run([str(c) for c in cmd], capture_output=capture, text=True)
    if check and r.returncode != 0:
        tail = (r.stderr or "")[-3000:]
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(map(str, cmd[:6]))} ...\n{tail}")
    return r


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


def probe(path: str | Path) -> dict:
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    data = json.loads(r.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    info = {"path": str(path), "duration": float(data["format"].get("duration", 0) or 0),
            "has_video": v is not None, "has_audio": a is not None}
    if v:
        num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").split("/")
        fps = float(num) / float(den) if float(den) else 0.0
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        w, h = int(v["width"]), int(v["height"])
        if abs(rot) in (90, 270):
            w, h = h, w
        info.update(width=w, height=h, fps=fps, vcodec=v.get("codec_name"), pix_fmt=v.get("pix_fmt"),
                    rotation=rot)
    if a:
        info.update(acodec=a.get("codec_name"), sample_rate=int(a.get("sample_rate", 0)),
                    channels=int(a.get("channels", 0)))
    return info


def read_json(p: str | Path, default=None):
    p = Path(p)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(p: str | Path, data) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(p)


def ts(sec: float) -> str:
    """Seconds -> H:MM:SS.mmm for human-readable reports."""
    sec = max(0.0, float(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:06.3f}"


def srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def unique_path(p: Path) -> Path:
    """Never overwrite: append _v2, _v3 ... if p exists."""
    if not p.exists():
        return p
    i = 2
    while True:
        cand = p.with_name(f"{p.stem}_v{i}{p.suffix}")
        if not cand.exists():
            return cand
        i += 1
