"""Automated quality control for rendered clips + contact sheets for visual review.

Checks: playable/decodable, H.264 + AAC MP4, 1080x1920 9:16, fps, duration vs plan, black frames,
frozen video, loudness / true peak, long silences, opening hook timing, ending on a complete word.
Visual checks (framing, faces, caption placement) are done by looking at qc/NN_contact.jpg.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from common import get_logger, load_settings, probe, read_json, run, write_json

log = get_logger("qc")


def _ff(args: list[str]) -> str:
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostats"] + args, capture_output=True, text=True).stderr


def contact_sheet(f: Path, out: Path, dur: float, n: int = 8) -> Path:
    times = [dur * (i + 0.5) / n for i in range(n)]
    tiles = []
    for i, t in enumerate(times):
        p = out.parent / f"{out.stem}_{i}.jpg"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", f, "-frames:v", "1", "-vf", "scale=270:480", p])
        tiles.append(p)
    inputs = []
    for p in tiles:
        inputs += ["-i", p]
    run(["ffmpeg", "-y", "-v", "error"] + inputs + ["-filter_complex",
         "".join(f"[{i}:v]" for i in range(n)) + f"xstack=inputs={n}:layout=" +
         "|".join(f"{(i % 4) * 270}_{(i // 4) * 480}" for i in range(n)), out])
    for p in tiles:
        p.unlink()
    return out


def check(f: Path, render_info: dict | None, settings: dict) -> dict:
    ex = settings["export"]
    issues, warns = [], []
    try:
        info = probe(f)
    except Exception as e:
        return {"file": str(f), "status": "FAIL", "issues": [f"unreadable: {e}"]}
    if info.get("vcodec") != "h264":
        issues.append(f"video codec {info.get('vcodec')}")
    if info.get("acodec") != "aac":
        issues.append(f"audio codec {info.get('acodec')}")
    if (info.get("width"), info.get("height")) != (ex["width"], ex["height"]):
        issues.append(f"resolution {info.get('width')}x{info.get('height')}")
    if info.get("pix_fmt") != "yuv420p":
        issues.append(f"pix_fmt {info.get('pix_fmt')}")
    dur = info["duration"]
    if render_info and abs(dur - render_info["duration"]) > 0.2:
        issues.append(f"duration {dur:.2f}s vs planned {render_info['duration']}s")
    if dur < 5:
        issues.append("clip shorter than 5s")
    if dur > 90.5:
        warns.append(f"long clip ({dur:.0f}s)")
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True, text=True)
    if dec.returncode != 0 or dec.stderr.strip():
        issues.append("decode errors: " + dec.stderr.strip()[:300])
    log_ = _ff(["-i", str(f), "-vf", "blackdetect=d=0.12:pix_th=0.08,freezedetect=n=0.002:d=2.5", "-af",
                "ebur128=peak=true,silencedetect=n=-45dB:d=1.2", "-f", "null", "-"])
    blacks = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", log_)
    if blacks:
        issues.append(f"black frames at {', '.join(b[0] for b in blacks)}s")
    freezes = re.findall(r"freeze_start: ([\d.]+)", log_)
    if freezes:
        warns.append(f"static video >2.5s at {', '.join(freezes)}s (ok for still shots; check)")
    silences = re.findall(r"silence_start: ([\d.]+)", log_)
    if silences:
        warns.append(f"silence >1.2s at {', '.join(silences)}s")
    m = re.search(r"Summary:.*?I:\s+(-?[\d.]+) LUFS.*?Peak:\s+(-?[\d.inf]+) dBFS", log_, re.S)
    lufs = float(m.group(1)) if m else None
    peak = float(m.group(2)) if m and m.group(2) not in ("-inf", "inf") else None
    if lufs is not None and abs(lufs - ex["loudness_target_lufs"]) > 3:
        warns.append(f"loudness {lufs} LUFS (target {ex['loudness_target_lufs']})")
    if peak is not None and peak > 0:
        issues.append(f"true peak {peak} dBFS (clipping)")
    hook_t = end_gap = None
    if render_info:
        work = f.parent.parent / "work"
        ass = work / f"{int(render_info['id']):02d}_captions.ass"
        if ass.exists():
            times = re.findall(r"Dialogue: 0,(\d+):(\d+):([\d.]+),(\d+):(\d+):([\d.]+),Cap", ass.read_text())
            if times:
                def sec(h, m_, s):
                    return int(h) * 3600 + int(m_) * 60 + float(s)
                hook_t = sec(*times[0][:3])
                end_gap = dur - sec(*times[-1][3:])
                if hook_t > 3:
                    warns.append(f"first spoken word at {hook_t:.1f}s (hook should land in 1-3s)")
                if end_gap > 2.5:
                    warns.append(f"{end_gap:.1f}s after last caption - check the ending")
    sheet = contact_sheet(f, f.parent.parent / "qc" / f"{f.stem}_contact.jpg", dur)
    status = "FAIL" if issues else ("WARN" if warns else "PASS")
    return {"file": str(f), "status": status, "duration": round(dur, 2), "fps": round(info.get("fps", 0), 3),
            "resolution": f"{info.get('width')}x{info.get('height')}", "lufs": lufs, "true_peak": peak,
            "first_word_s": hook_t, "tail_after_last_word_s": end_gap, "issues": issues, "warnings": warns,
            "contact_sheet": str(sheet)}


def qc_project(project: Path) -> list[dict]:
    settings = load_settings()
    (project / "qc").mkdir(exist_ok=True)
    results = read_json(project / "render_results.json", [])
    out = []
    for r in results:
        if "file" not in r:
            out.append({"id": r["id"], "status": "FAIL", "issues": [r.get("error", "not rendered")]})
            continue
        res = check(Path(r["file"]), r, settings)
        res["id"] = r["id"]
        out.append(res)
        log.info("QC clip %s: %s %s %s", r["id"], res["status"], res["issues"], res["warnings"])
    write_json(project / "qc" / "qc_report.json", out)
    return out
