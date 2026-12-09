#!/usr/bin/env python3
"""Clipping Studio CLI.

  python3 scripts/studio.py check
  python3 scripts/studio.py new  <video file | URL> [--name NAME] [--copy]
  python3 scripts/studio.py transcribe <project> [--import subs.srt] [--backend faster_whisper]
  python3 scripts/studio.py analyze <project> [--top 25] [--no-scenes]
  python3 scripts/studio.py plan <project> --from-candidates 3,7,1     (writes clips.json skeleton)
  python3 scripts/studio.py render <project> [--only 1,2]
  python3 scripts/studio.py qc <project>
  python3 scripts/studio.py package <project>
  python3 scripts/studio.py finish <project>                           (render + qc + package)

<project> may be a project folder name under projects/ or a path.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, get_logger, have, load_settings, probe, read_json, run, write_json  # noqa: E402

log = get_logger("studio")

SLUGS = ["best_overall", "funniest_moment", "interesting_story", "unexpected_moment", "discussion_worthy", "wildcard"]
CATS = ["Best overall moment", "Funniest moment", "Most interesting story", "Most unexpected moment",
        "Most discussion-worthy moment", "Wildcard"]


def project_path(p: str) -> Path:
    path = Path(p)
    if path.exists():
        return path.resolve()
    cand = ROOT / "projects" / p
    if cand.exists():
        return cand
    raise SystemExit(f"Project not found: {p}")


def cmd_check(_):
    s = load_settings()
    import transcribe
    rows = [("ffmpeg", have("ffmpeg")), ("ffprobe", have("ffprobe")), ("yt-dlp (URL download)", have("yt-dlp") or bool(importlib.util.find_spec("yt_dlp")))]
    for m in ["cv2", "numpy", "scipy"]:
        rows.append((m, bool(importlib.util.find_spec(m))))
    be = transcribe.available_backends(s)
    rows.append(("speech-to-text backends", ", ".join(be) or "NONE (install faster-whisper, or import SRT/VTT)"))
    face = (ROOT / s["reframe"]["face_model"]).exists()
    rows.append(("face model (YuNet)", "yes" if face else "no - motion/saliency tracking will be used"))
    filt = run(["ffmpeg", "-hide_banner", "-filters"]).stdout
    for f in ["ass", "loudnorm", "sidechaincompress", "blackdetect", "freezedetect"]:
        rows.append((f"ffmpeg filter {f}", f" {f} " in filt))
    import sfx
    rows.append(("sound effects", ", ".join(sfx.ensure_library())))
    music = [p.name for p in (ROOT / "assets" / "music").glob("*") if p.is_file() and not p.name.startswith(".")]
    rows.append(("licensed music in assets/music", ", ".join(music) or "none (music is optional)"))
    for k, v in rows:
        print(f"{k:34s} {v}")


def cmd_new(a):
    src = a.source
    if re.match(r"https?://", src):
        dl = ROOT / "source"
        if have("yt-dlp"):
            log.info("Downloading %s (only use content you have rights/permission to use)", src)
            r = run(["yt-dlp", "-f", "bv*[height<=2160]+ba/b", "--merge-output-format", "mp4", "-o",
                     str(dl / "%(title).80s [%(id)s].%(ext)s"), "--print", "after_move:filepath", src])
            src = r.stdout.strip().splitlines()[-1]
        else:
            raise SystemExit("Cannot download URLs here (yt-dlp not installed). Please provide the video file.")
    srcp = Path(src).expanduser().resolve()
    if not srcp.exists():
        raise SystemExit(f"Source not found: {srcp}")
    info = probe(srcp)
    name = a.name or re.sub(r"[^\w-]+", "_", srcp.stem).strip("_")[:50]
    name = f"{dt.date.today():%Y%m%d}_{name}"
    proj = ROOT / "projects" / name
    i = 2
    while proj.exists():
        proj = ROOT / "projects" / f"{name}_{i}"
        i += 1
    for d in ["transcription", "analysis", "work", "exports", "qc"]:
        (proj / d).mkdir(parents=True)
    if a.copy and ROOT / "source" not in srcp.parents:
        dst = ROOT / "source" / srcp.name
        if not dst.exists():
            shutil.copy2(srcp, dst)
        srcp = dst
    meta = {"name": proj.name, "source": str(srcp), "created": dt.datetime.now().isoformat(timespec="seconds"),
            **{k: info.get(k) for k in ["duration", "width", "height", "fps", "has_video", "has_audio"]}}
    write_json(proj / "project.json", meta)
    log.info("Project %s: %.1f min, %sx%s @ %.2f fps", proj, info["duration"] / 60, info.get("width"),
             info.get("height"), info.get("fps") or 0)
    print(proj)


def cmd_transcribe(a):
    import transcribe
    transcribe.transcribe(project_path(a.project), Path(a.import_file) if a.import_file else None, a.backend)


def cmd_analyze(a):
    import analyze
    analyze.analyze(project_path(a.project), a.top, not a.no_scenes)


def cmd_plan(a):
    proj = project_path(a.project)
    cands = {c["cid"]: c for c in read_json(proj / "analysis" / "candidates.json", [])}
    ids = [int(x) for x in a.from_candidates.split(",")]
    clips = []
    for n, cid in enumerate(ids, 1):
        c = cands[cid]
        clips.append({"id": n, "slug": SLUGS[n - 1] if n <= 6 else f"clip_{n}", "category": CATS[n - 1] if n <= 6 else "Extra",
                      "topic": "", "start": c["start"], "end": c["end"], "style": "storytelling",
                      "reframe": {"mode": "auto"}, "zooms": [], "sfx": [], "music": None, "highlight_words": [],
                      "hook_text": None, "cuts": [], "scores": c["scores"], "hook": c["hook"], "context": "",
                      "payoff": c["payoff"], "reason": "",
                      "posting": {"youtube_title": "", "tiktok_caption": "", "instagram_caption": "",
                                  "hashtags": [], "cover_text": "", "edit_summary": ""}})
    out = proj / "clips.json"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists - use --force to replace it")
    write_json(out, {"project": proj.name, "selection_notes": "", "strongest_reason": "", "limitations": [], "clips": clips})
    print(out)


def cmd_render(a):
    import render
    only = [int(x) for x in a.only.split(",")] if a.only else None
    for r in render.render_project(project_path(a.project), only):
        print(r.get("file") or f"clip {r['id']} FAILED: {r.get('error')}")


def cmd_qc(a):
    import qc
    for r in qc.qc_project(project_path(a.project)):
        print(f"clip {r['id']}: {r['status']}  {'; '.join(r.get('issues', []) + r.get('warnings', []))}")


def cmd_package(a):
    import package
    print(package.package_project(project_path(a.project)))


def cmd_finish(a):
    cmd_render(a)
    cmd_qc(a)
    cmd_package(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check").set_defaults(fn=cmd_check)
    p = sp.add_parser("new"); p.add_argument("source"); p.add_argument("--name"); p.add_argument("--copy", action="store_true"); p.set_defaults(fn=cmd_new)
    p = sp.add_parser("transcribe"); p.add_argument("project"); p.add_argument("--import", dest="import_file"); p.add_argument("--backend"); p.set_defaults(fn=cmd_transcribe)
    p = sp.add_parser("analyze"); p.add_argument("project"); p.add_argument("--top", type=int, default=25); p.add_argument("--no-scenes", action="store_true"); p.set_defaults(fn=cmd_analyze)
    p = sp.add_parser("plan"); p.add_argument("project"); p.add_argument("--from-candidates", required=True); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_plan)
    for name, fn in [("render", cmd_render), ("finish", cmd_finish)]:
        p = sp.add_parser(name); p.add_argument("project"); p.add_argument("--only"); p.set_defaults(fn=fn)
    p = sp.add_parser("qc"); p.add_argument("project"); p.set_defaults(fn=cmd_qc)
    p = sp.add_parser("package"); p.add_argument("project"); p.set_defaults(fn=cmd_package)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
