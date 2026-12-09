"""Ready-to-post package + final report.

Copies each QC-passed export into exports/<platform>/ (never overwriting), and writes:
  metadata/<project>_posting_package.md / .json
  projects/<project>/REPORT.md
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from common import ROOT, get_logger, load_settings, read_json, ts, unique_path, write_json

log = get_logger("package")


def package_project(project: Path, include_warn: bool = True) -> Path:
    settings = load_settings()
    meta = json.loads((project / "project.json").read_text())
    plan = read_json(project / "clips.json", {"clips": []})
    renders = {r["id"]: r for r in read_json(project / "render_results.json", [])}
    qcs = {q["id"]: q for q in read_json(project / "qc" / "qc_report.json", [])}
    name = meta["name"]
    rows, pkg = [], []
    for clip in plan["clips"]:
        r, q = renders.get(clip["id"], {}), qcs.get(clip["id"], {})
        ok = "file" in r and q.get("status") in (("PASS", "WARN") if include_warn else ("PASS",))
        dests = []
        if ok:
            for plat in settings["platforms"]:
                d = unique_path(ROOT / "exports" / plat / f"{name}_{Path(r['file']).name}")
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(r["file"], d)
                dests.append(str(d))
        post = clip.get("posting", {})
        entry = {"id": clip["id"], "slug": clip.get("slug"), "category": clip.get("category"), "topic": clip.get("topic"),
                 "source_start": r.get("source_start", clip["start"]), "source_end": r.get("source_end", clip["end"]),
                 "duration": r.get("duration"), "why": clip.get("reason"), "scores": clip.get("scores"),
                 "qc": q.get("status", "NOT RUN"), "qc_issues": q.get("issues", []) + q.get("warnings", []),
                 "files": dests, "project_file": r.get("file"), **post}
        pkg.append(entry)
    write_json(ROOT / "metadata" / f"{name}_posting_package.json", pkg)

    md = [f"# Posting package - {name}\n"]
    for e in pkg:
        md.append(f"## {e['id']:02d}. {e.get('category') or ''} - {e.get('topic') or e['slug']}\n")
        md.append(f"- **Source:** {ts(e['source_start'])} - {ts(e['source_end'])}   **Final duration:** {e['duration']}s   **QC:** {e['qc']}")
        if e["qc_issues"]:
            md.append(f"- **QC notes:** {'; '.join(e['qc_issues'])}")
        md.append(f"- **Why selected:** {e.get('why') or ''}")
        if e.get("scores"):
            md.append("- **Editorial scores (estimates):** " + ", ".join(f"{k} {v}" for k, v in e["scores"].items()))
        md.append(f"- **YouTube Shorts title:** {e.get('youtube_title', '')}")
        md.append(f"- **TikTok caption:** {e.get('tiktok_caption', '')}")
        md.append(f"- **Instagram Reels caption:** {e.get('instagram_caption', '')}")
        md.append(f"- **Hashtags:** {' '.join(e.get('hashtags', []))}")
        md.append(f"- **Cover text:** {e.get('cover_text', '')}")
        md.append(f"- **Edit summary:** {e.get('edit_summary', '')}")
        md.append("- **Files:**\n" + "\n".join(f"  - `{f}`" for f in e["files"]) if e["files"] else "- **Files:** not exported (see QC)")
        md.append("")
    pkg_md = ROOT / "metadata" / f"{name}_posting_package.md"
    pkg_md.write_text("\n".join(md), encoding="utf-8")

    done = [e for e in pkg if e["files"]]
    best = max(done, key=lambda e: (e.get("scores") or {}).get("overall", 0), default=None)
    rep = [f"# Final report - {name}\n",
           f"- **Source:** `{meta['source']}` ({ts(meta['duration'])})",
           f"- **Analysed:** {meta.get('analysed', 'full source: transcript, audio energy, silences, scene cuts')}",
           f"- **Clips selected / completed:** {len(plan['clips'])} / {len(done)}"]
    if plan.get("selection_notes"):
        rep.append(f"- **Selection notes:** {plan['selection_notes']}")
    rep.append("\n| # | Title | Source | Duration | QC |\n|---|---|---|---|---|")
    for e in pkg:
        rep.append(f"| {e['id']} | {e.get('youtube_title', e['slug'])} | {ts(e['source_start'])}-{ts(e['source_end'])} | "
                   f"{e['duration']}s | {e['qc']} |")
    if best:
        rep.append(f"\n**Strongest clip:** #{best['id']} - {best.get('youtube_title', best['slug'])}. "
                   f"{plan.get('strongest_reason', best.get('why') or '')}")
    rep.append(f"\n**Posting package:** `{pkg_md}`\n\n**Exports:**")
    rep += [f"- `{f}`" for e in pkg for f in e["files"]]
    lim = plan.get("limitations", [])
    tr = read_json(project / "transcription" / "transcript.json", {})
    if tr.get("words_estimated"):
        lim = lim + ["Word timings were estimated from subtitle blocks; caption sync is approximate."]
    if lim:
        rep.append("\n**Limitations:**\n" + "\n".join(f"- {l}" for l in lim))
    report = project / "REPORT.md"
    report.write_text("\n".join(rep) + "\n", encoding="utf-8")
    log.info("Package: %s\nReport: %s", pkg_md, report)
    return report
