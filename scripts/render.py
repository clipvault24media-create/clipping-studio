"""Render clips from a project's clips.json into finished 9:16 MP4s.

Per clip:
  1. keep-ranges in source time: snapped to word boundaries (never cuts a word), manual cuts removed,
     dead-air gaps shortened (gaps with audible reactions/laughter are kept)
  2. frame-accurate cut + concat with micro-fades at every joint  -> work/NN_cut.mkv
  3. reframe (tracking / split / gaming / fit) + eased zooms, frame by frame
  4. burned ASS captions + optional hook title
  5. audio: two-pass loudness normalisation, SFX, optional ducked music, limiter
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

import captions
import reframe
import sfx
from common import ROOT, get_logger, load_settings, probe, read_json, rel, run, ts, unique_path, write_json

log = get_logger("render")

STYLE_GAP = {"funny": 0.9, "serious": 1.0, "emotional": 1.0, "storytelling": 0.6, "educational": 0.5,
             "high_energy": 0.35}


# ---------------------------------------------------------------- timeline
def all_words(tr: dict) -> list[dict]:
    return [w for s in tr["segments"] for w in s["words"]]


def snap_range(a: float, b: float, words: list[dict], pad_s: float, pad_e: float) -> tuple[float, float]:
    """Expand [a,b] so no word is cut; add breathing room without swallowing neighbouring words."""
    for w in words:
        if w["start"] < a < w["end"]:
            a = w["start"]
        if w["start"] < b < w["end"]:
            b = w["end"]
    prev_end = max([w["end"] for w in words if w["end"] <= a + 1e-3] or [a - pad_s])
    next_start = min([w["start"] for w in words if w["start"] >= b - 1e-3] or [b + pad_e])
    first = next((w for w in words if w["start"] >= a - 1e-3), None)
    last = next((w for w in reversed(words) if w["end"] <= b + 1e-3), None)
    if first:
        a = max(first["start"] - pad_s, (prev_end + first["start"]) / 2, 0)
    if last:
        b = min(last["end"] + pad_e, (last["end"] + next_start) / 2 if next_start > last["end"] else last["end"] + pad_e)
    return round(a, 3), round(b, 3)


def keep_ranges(clip: dict, words: list[dict], signals: dict | None, settings: dict) -> list[list[float]]:
    ed = settings["editing"]
    a, b = snap_range(clip["start"], clip["end"], words, ed["word_pad_start"], ed["word_pad_end"])
    ranges = [[a, b]]
    for ca, cb in clip.get("cuts", []):  # editor-specified removals, snapped outward to word edges
        for w in words:
            if w["start"] < ca < w["end"]:
                ca = w["start"]
            if w["start"] < cb < w["end"]:
                cb = w["end"]
        new = []
        for ra, rb in ranges:
            if cb <= ra or ca >= rb:
                new.append([ra, rb])
            else:
                if ca > ra:
                    new.append([ra, ca])
                if cb < rb:
                    new.append([cb, rb])
        ranges = new
    if clip.get("auto_trim_silence", True):
        max_gap = clip.get("max_gap_keep", STYLE_GAP.get(clip.get("style"), ed["max_gap_keep"]))
        keep_to = ed["gap_trim_to"]
        energy = np.array(signals["energy_db"]) if signals else None
        speech_db = None
        if energy is not None and len(energy):
            speech_db = float(np.percentile(energy, 60))
        inside = [w for w in words if w["start"] >= a - 1e-3 and w["end"] <= b + 1e-3]
        for w1, w2 in zip(inside, inside[1:]):
            gap = w2["start"] - w1["end"]
            if gap <= max_gap:
                continue
            if speech_db is not None:  # audible reaction in the gap? keep it
                i, j = int(w1["end"] / signals["bin_seconds"]), int(w2["start"] / signals["bin_seconds"])
                if j > i and float(np.mean(energy[i:j])) > speech_db - 8:
                    continue
            ca, cb = w1["end"] + keep_to / 2, w2["start"] - keep_to / 2
            new = []
            for ra, rb in ranges:
                if cb <= ra or ca >= rb:
                    new.append([ra, rb])
                else:
                    if ca > ra:
                        new.append([ra, ca])
                    if cb < rb:
                        new.append([cb, rb])
            ranges = new
    return [[round(x, 3), round(y, 3)] for x, y in ranges if y - x > 0.08]


class Timeline:
    def __init__(self, ranges):
        self.ranges = ranges
        self.offsets, t = [], 0.0
        for a, b in ranges:
            self.offsets.append(t)
            t += b - a
        self.duration = t

    def map(self, s: float) -> float | None:
        for (a, b), o in zip(self.ranges, self.offsets):
            if a - 1e-3 <= s <= b + 1e-3:
                return o + min(max(s, a), b) - a
        return None

    def map_nearest(self, s: float) -> float:
        m = self.map(s)
        if m is not None:
            return m
        for (a, b), o in zip(self.ranges, self.offsets):
            if s < a:
                return o
        return self.duration

    def words(self, words: list[dict]) -> list[dict]:
        out = []
        for w in words:
            ms, me = self.map(w["start"]), self.map(w["end"])
            if ms is not None and me is not None and me > ms:
                out.append({**w, "start": round(ms, 3), "end": round(me, 3)})
        return out

    def joints(self) -> list[float]:
        return self.offsets[1:]


# ---------------------------------------------------------------- stages
def cut_source(src: Path, ranges, out: Path, fps: float, fade: float) -> Path:
    seek = max(0.0, ranges[0][0] - 3.0)
    parts, labels = [], []
    for i, (a, b) in enumerate(ranges):
        a0, b0 = a - seek, b - seek
        d = b - a
        parts.append(f"[0:v]trim=start={a0:.3f}:end={b0:.3f},setpts=PTS-STARTPTS,fps={fps}[v{i}]")
        parts.append(f"[0:a]atrim=start={a0:.3f}:end={b0:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d={fade}:curve=tri,afade=t=out:st={max(0, d - fade):.3f}:d={fade}:curve=tri[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    fc = ";".join(parts) + f";{''.join(labels)}concat=n={len(ranges)}:v=1:a=1[v][a]"
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{seek:.3f}", "-i", src, "-filter_complex", fc,
         "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10",
         "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", out])
    return out


def measure_loudness(path: Path) -> dict | None:
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-vn", "-af",
                        "loudnorm=I=-14:TP=-1:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    txt = r.stderr
    try:
        j = json.loads(txt[txt.rindex("{"):txt.rindex("}") + 1])
        return j if j.get("input_i") not in (None, "-inf") else None
    except ValueError:
        return None


def render_clip(project: Path, clip: dict, settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    ex = settings["export"]
    meta = json.loads((project / "project.json").read_text())
    src = Path(meta["source"])
    info = probe(src)
    tr = read_json(project / "transcription" / "transcript.json")
    if not tr:
        raise SystemExit("No transcript - run transcribe first (captions and word-safe cuts need it).")
    signals = read_json(project / "analysis" / "signals.json")
    words = all_words(tr)
    nn = f"{int(clip['id']):02d}"
    work = project / "work"
    work.mkdir(exist_ok=True)

    fps = ex["fps"]
    if info.get("fps") and info["fps"] < ex["preserve_source_fps_if_below"] - 0.5:
        fps = round(info["fps"], 3)
    ranges = keep_ranges(clip, words, signals, settings)
    tl = Timeline(ranges)
    log.info("Clip %s '%s': source %s-%s -> %d ranges, %.1fs", nn, clip.get("slug"), ts(ranges[0][0]),
             ts(ranges[-1][1]), len(ranges), tl.duration)

    cut = cut_source(src, ranges, work / f"{nn}_cut.mkv", fps, settings["editing"]["joint_fade"])
    cinfo = probe(cut)
    n_frames = int(round(cinfo["duration"] * fps))
    dur = n_frames / fps

    # layout first (it decides where captions can sit)
    comp = reframe.Compositor(cinfo, settings, clip.get("reframe", {}), n_frames, fps, cut)
    cap_settings = settings
    cy = clip.get("caption_y", comp.caption_y)
    if cy is not None:
        cap_settings = {**settings, "captions": {**settings["captions"], "position_y": float(cy)}}

    # captions
    cw = tl.words(words)
    hook_text = clip.get("hook_text")
    ass = captions.build_ass(cw, work / f"{nn}_captions.ass", cap_settings, clip.get("highlight_words"),
                             hook_text, clip.get("hook_dur", 2.6), dur) if clip.get("captions", True) else None

    # zooms (plan in source time -> output time), optional auto punch-ins on highlight words
    zev = [{**z, "t": tl.map_nearest(z["t"])} for z in clip.get("zooms", [])]
    if clip.get("auto_zoom"):
        hl = {captions._norm(h) for h in clip.get("highlight_words", []) if len(h.split()) == 1}
        last = -99
        for w in cw:
            if captions._norm(w["w"]) in hl and w["start"] - last > 6:
                zev.append({"t": max(0, w["start"] - 0.05), "type": "punch", "dur": 1.1, "scale": 1.12})
                last = w["start"]
    zcurve = reframe.zoom_curve(zev, n_frames, fps, settings["reframe"]["max_zoom"])

    # audio graph
    lib = sfx.ensure_library()
    inputs = ["-i", str(cut)]
    filt = []
    ln = measure_loudness(cut)
    if ln:
        filt.append(f"[1:a]loudnorm=I={ex['loudness_target_lufs']}:TP={ex['true_peak_db']}:LRA=11:"
                    f"measured_I={ln['input_i']}:measured_TP={ln['input_tp']}:measured_LRA={ln['input_lra']}:"
                    f"measured_thresh={ln['input_thresh']}:offset={ln['target_offset']}:linear=true,"
                    f"aresample=48000[dlg]")
    else:
        filt.append("[1:a]aresample=48000[dlg]")
    mix = ["[dlg]"]
    k = 2
    sfx_used = []
    for e in clip.get("sfx", []):
        p = lib.get(e["name"]) or (rel(e["name"]) if rel(e["name"]).exists() else None)
        if not p:
            log.warning("SFX '%s' not found - skipped", e["name"])
            continue
        t_out = tl.map_nearest(e["t"]) + float(e.get("offset", 0))
        if t_out >= dur:
            continue
        inputs += ["-i", str(p)]
        db = e.get("db", settings["sound"]["sfx_volume_db"])
        ms = int(max(0, t_out) * 1000)
        filt.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo,volume={db}dB,adelay={ms}|{ms}[s{k}]")
        mix.append(f"[s{k}]")
        sfx_used.append({"name": e["name"], "t_out": round(t_out, 2)})
        k += 1
    music = clip.get("music")
    if music and rel(music["file"]).exists():
        inputs += ["-stream_loop", "-1", "-i", str(rel(music["file"]))]
        mdb = music.get("db", settings["sound"]["music_volume_db"])
        filt.append("[dlg]asplit=2[dlgm][sc]")
        mix[0] = "[dlgm]"
        filt.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo,volume={mdb}dB,"
                    f"atrim=0:{dur:.3f},afade=t=in:d=0.8,afade=t=out:st={max(0, dur - 1.5):.3f}:d=1.5[mraw]")
        filt.append(f"[mraw][sc]sidechaincompress=threshold={settings['sound']['duck_threshold']}:"
                    f"ratio={settings['sound']['duck_ratio']}:attack=20:release=350[mus]")
        mix.append("[mus]")
        k += 1
    elif music:
        log.warning("Music file %s not found - rendering without music", music.get("file"))
    filt.append(f"{''.join(mix)}amix=inputs={len(mix)}:normalize=0:duration=first,"
                f"alimiter=limit=0.89:level=false,atrim=0:{dur:.3f}[aout]")
    vf = "[0:v]"
    if ass:
        fonts = rel("assets/fonts")
        vf += f"ass='{ass}':fontsdir='{fonts}',"
    vf += f"format={ex['pix_fmt']}[vout]"
    filt.insert(0, vf)

    out_dir = project / "exports"
    out_dir.mkdir(exist_ok=True)
    out = unique_path(out_dir / f"{nn}_{clip.get('slug', 'clip')}.mp4")
    enc = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
           f"{ex['width']}x{ex['height']}", "-r", str(fps), "-i", "-"] + inputs + \
          ["-filter_complex", ";".join(filt), "-map", "[vout]", "-map", "[aout]",
           "-c:v", ex["video_codec"], "-preset", ex["preset"], "-crf", str(ex["crf"]), "-profile:v", ex["profile"],
           "-r", str(fps), "-c:a", ex["audio_codec"], "-b:a", ex["audio_bitrate"], "-ar", str(ex["audio_rate"]),
           "-movflags", "+faststart", "-t", f"{dur:.3f}", str(out)]
    (work / f"{nn}_encode_cmd.txt").write_text(" ".join(enc))

    log.info("Rendering %d frames (%s layout) -> %s", n_frames, comp.mode, out.name)
    p = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    i = 0
    try:
        for img in reframe.frame_reader(cut, cinfo["width"], cinfo["height"]):
            if i >= n_frames:
                break
            p.stdin.write(comp.frame(img, i, float(zcurve[i])).tobytes())
            i += 1
        last = img if i else None
        while i < n_frames and last is not None:  # pad (rare rounding) with last frame
            p.stdin.write(comp.frame(last, i, float(zcurve[i])).tobytes())
            i += 1
    finally:
        p.stdin.close()
        err = p.stderr.read().decode(errors="replace")
        p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"Encode failed for clip {nn}:\n{err[-2500:]}")
    result = {"id": clip["id"], "slug": clip.get("slug"), "file": str(out), "source_ranges": ranges,
              "source_start": ranges[0][0], "source_end": ranges[-1][1], "duration": round(dur, 2),
              "removed_seconds": round((ranges[-1][1] - ranges[0][0]) - tl.duration, 2),
              "layout": comp.mode, "fps": fps, "zooms": [{**z, "t": round(z["t"], 2)} for z in zev],
              "sfx": sfx_used, "music": bool(music and rel(music["file"]).exists()),
              "captions_words": len(cw), "words_estimated": tr.get("words_estimated", False)}
    write_json(work / f"{nn}_render.json", result)
    log.info("Done %s (%.1fs)", out, dur)
    return result


def render_project(project: Path, only: list[int] | None = None) -> list[dict]:
    settings = load_settings()
    plan = read_json(project / "clips.json")
    if not plan or not plan.get("clips"):
        raise SystemExit(f"No clips in {project / 'clips.json'}")
    results = []
    for clip in plan["clips"]:
        if only and int(clip["id"]) not in only:
            continue
        try:
            results.append(render_clip(project, clip, settings))
        except Exception as e:  # keep going; report at the end
            log.error("Clip %s failed: %s", clip.get("id"), e)
            results.append({"id": clip["id"], "slug": clip.get("slug"), "error": str(e)})
    # merge with earlier results so `--only` re-renders don't drop other clips
    merged = {r["id"]: r for r in read_json(project / "render_results.json", [])}
    merged.update({r["id"]: r for r in results})
    write_json(project / "render_results.json", [merged[k] for k in sorted(merged)])
    return results
