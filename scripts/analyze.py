"""Source analysis: audio energy, silences, scene changes, and a transcript-driven clip-candidate shortlist.

This is a PRE-SCREEN. Scores are heuristic editorial estimates to help an editor scan a long source quickly;
final selection is made by reading the full transcript (see WORKFLOW.md) and written to clips.json.

Outputs in <project>/analysis/:
  signals.json      - energy curve (0.5 s bins), silences, scene cuts
  candidates.json   - scored, de-duplicated candidate windows
  candidates.md     - readable shortlist with full text of each window
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from common import get_logger, load_settings, read_json, ts, write_json

log = get_logger("analyze")
BIN = 0.5  # seconds per energy bin

LEX = {
    "hook": r"\b(craziest|insane|nobody|never|always|secret|truth|honestly|wait|listen|here'?s the thing|"
            r"the worst|the best|biggest|million|billion|died|fired|quit|arrested|banned|first time|i swear)\b",
    "funny": r"(\[(laugh|laughter|laughs|chuckles)[^\]]*\]|\bha(ha)+\b|\blol\b|\blmao\b|\bjoke\b|\bfunny\b|\bhilarious\b)",
    "curious": r"(\?|\bwhy\b|\bhow\b|\bwhat happened\b|\bturns out\b|\bguess what\b|\bfigured out\b|\bsecret\b|\bmystery\b)",
    "emotion": r"\b(love|hate|scared|afraid|cried|crying|tears|proud|angry|furious|heartbroken|miss|lost|"
               r"grief|amazing|terrified|devastated|happy|sad|hurt|sorry)\b",
    "opinion": r"\b(i think|i believe|honestly|overrated|underrated|wrong|right|should|shouldn'?t|disagree|"
               r"agree|controversial|unpopular|hot take|the problem is|people don'?t)\b",
    "story": r"\b(so i was|one time|this one time|back when|years ago|i remember|so we|and then|suddenly|"
             r"next thing|story)\b",
    "teach": r"\b(the reason|the key|step|tip|trick|mistake|how to|here'?s how|you need to|the way to|"
             r"rule|lesson|learn)\b",
}


# ---------------------------------------------------------------- signals
def audio_energy(src: Path) -> np.ndarray:
    """RMS energy in dB per BIN seconds, streamed (works on multi-hour files)."""
    sr = 8000
    hop = int(sr * BIN)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], stdout=subprocess.PIPE)
    out, buf = [], np.zeros(0, dtype=np.float32)
    while True:
        chunk = p.stdout.read(hop * 4 * 240)
        if not chunk:
            break
        buf = np.concatenate([buf, np.frombuffer(chunk, dtype=np.float32)])
        n = len(buf) // hop
        if n:
            frames = buf[: n * hop].reshape(n, hop)
            out.append(20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-6))
            buf = buf[n * hop:]
    p.wait()
    return np.concatenate(out) if out else np.zeros(0)


def scene_cuts(src: Path, threshold: float = 0.32) -> list[float]:
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(src), "-an", "-vf",
                        f"fps=4,scale=192:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True)
    return [round(float(m), 2) for m in re.findall(r"pts_time:([\d.]+)", r.stderr)]


def silences(db: np.ndarray, floor: float | None = None, min_len: float = 0.7) -> list[list[float]]:
    if not len(db):
        return []
    floor = floor if floor is not None else max(np.percentile(db, 10) + 6, -55)
    quiet = db < floor
    res, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * BIN >= min_len:
                res.append([round(start * BIN, 2), round(i * BIN, 2)])
            start = None
    return res


# ---------------------------------------------------------------- transcript -> sentences
def sentences(tr: dict) -> list[dict]:
    sents, cur = [], []
    for seg in tr["segments"]:
        for w in seg["words"]:
            cur.append({**w, "speaker": seg.get("speaker")})
            if re.search(r"[.?!…]['\")\]]?$", w["w"]):
                sents.append(cur)
                cur = []
        if cur and seg is tr["segments"][-1]:
            sents.append(cur)
    if cur and (not sents or sents[-1] is not cur):
        sents.append(cur)
    out = []
    for s in sents:
        if not s:
            continue
        out.append({"start": s[0]["start"], "end": s[-1]["end"], "text": " ".join(w["w"] for w in s),
                    "speakers": sorted({w["speaker"] for w in s if w.get("speaker")}),
                    "low_conf": sum(1 for w in s if w.get("low_conf")), "n": len(s)})
    return out


def _count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, flags=re.I))


def _energy_slice(db: np.ndarray, a: float, b: float) -> np.ndarray:
    if not len(db):
        return np.zeros(1)
    i, j = int(a / BIN), max(int(a / BIN) + 1, int(b / BIN))
    return db[i:j] if i < len(db) else np.zeros(1)


def window_features(win: list[dict], db: np.ndarray, med_db: float) -> dict:
    text = " ".join(s["text"] for s in win)
    start, end = win[0]["start"], win[-1]["end"]
    dur = end - start
    first, last = win[0]["text"], win[-1]["text"]
    words = sum(s["n"] for s in win)
    e = _energy_slice(db, start, end)
    e_first = _energy_slice(db, start, min(end, start + 3))
    e_last = _energy_slice(db, max(start, end - 4), end + 1.5)
    gaps = [win[i + 1]["start"] - win[i]["end"] for i in range(len(win) - 1)]
    dead = sum(g for g in gaps if g > 0.6)
    f = {
        "hook_lex": _count(LEX["hook"], first) + 0.5 * ("?" in first) + 0.5 * (len(first.split()) <= 12),
        "hook_energy": float(np.mean(e_first) - med_db),
        "funny": _count(LEX["funny"], text),
        "curious": _count(LEX["curious"], text),
        "emotion": _count(LEX["emotion"], text),
        "opinion": _count(LEX["opinion"], text),
        "story": _count(LEX["story"], text),
        "teach": _count(LEX["teach"], text),
        "exclaim": text.count("!"),
        "payoff_punct": 1.0 if re.search(r"[.?!]$", last) else 0.0,
        "payoff_energy": float(np.max(e_last) - med_db) if len(e_last) else 0.0,
        "energy_var": float(np.std(e)),
        "density": words / max(dur, 1),
        "dead_ratio": dead / max(dur, 1),
        "speakers": len({sp for s in win for sp in s["speakers"]}),
        "low_conf": sum(s["low_conf"] for s in win),
    }
    return f


def score(f: dict, dur: float) -> dict:
    def clip10(x):
        return float(np.clip(round(x, 1), 1, 10))
    hook = clip10(3 + 1.6 * f["hook_lex"] + 0.25 * max(0, f["hook_energy"]))
    ent = clip10(2.5 + 2.0 * f["funny"] + 0.6 * f["exclaim"] + 0.25 * f["energy_var"] + 0.5 * (f["speakers"] > 1))
    cur = clip10(2.5 + 0.9 * f["curious"] + 0.8 * f["story"])
    emo = clip10(2.5 + 1.2 * f["emotion"] + 0.2 * f["energy_var"])
    ret = clip10(4 + 1.2 * min(f["density"], 3.5) - 8 * f["dead_ratio"] + 1.5 * f["payoff_punct"]
                 + 0.15 * max(0, f["payoff_energy"]) - (1.5 if dur > 70 else 0))
    share = clip10(2.5 + 1.0 * f["opinion"] + 0.6 * f["teach"] + 0.7 * f["funny"])
    s = {"hook": hook, "entertainment": ent, "curiosity": cur, "emotion": emo, "retention": ret, "shareability": share}
    s["overall"] = round(0.25 * hook + 0.15 * ent + 0.15 * cur + 0.1 * emo + 0.2 * ret + 0.15 * share, 2)
    return s


def category_guess(f: dict) -> str:
    opts = {"funny": f["funny"] * 2 + f["exclaim"] * 0.3, "story": f["story"] * 1.5,
            "educational": f["teach"] * 1.4, "discussion": f["opinion"] * 1.3,
            "emotional": f["emotion"] * 1.2, "curiosity": f["curious"] * 0.8}
    k = max(opts, key=opts.get)
    return k if opts[k] > 0 else "general"


def candidates(sents: list[dict], db: np.ndarray, min_d=15.0, max_d=75.0) -> list[dict]:
    med = float(np.median(db)) if len(db) else -30.0
    cands = []
    for i in range(len(sents)):
        for j in range(i, min(len(sents), i + 40)):
            d = sents[j]["end"] - sents[i]["start"]
            if d > max_d:
                break
            if d < min_d:
                continue
            win = sents[i:j + 1]
            f = window_features(win, db, med)
            sc = score(f, d)
            cands.append({"start": round(win[0]["start"], 2), "end": round(win[-1]["end"], 2),
                          "duration": round(d, 1), "scores": sc, "category": category_guess(f),
                          "hook": win[0]["text"], "payoff": win[-1]["text"],
                          "text": " ".join(s["text"] for s in win), "features": f})
    cands.sort(key=lambda c: c["scores"]["overall"], reverse=True)
    kept = []
    for c in cands:  # non-maximum suppression on overlap
        if all(min(c["end"], k["end"]) - max(c["start"], k["start"]) < 0.3 * min(c["duration"], k["duration"]) for k in kept):
            kept.append(c)
    return kept


def analyze(project: Path, top: int = 25, scenes: bool = True) -> dict:
    meta = json.loads((project / "project.json").read_text())
    src = Path(meta["source"])
    outdir = project / "analysis"
    log.info("Measuring audio energy ...")
    db = audio_energy(src)
    sig = {"bin_seconds": BIN, "energy_db": [round(float(x), 1) for x in db], "silences": silences(db)}
    if scenes and meta.get("has_video", True):
        log.info("Detecting scene changes ...")
        sig["scene_cuts"] = scene_cuts(src)
    write_json(outdir / "signals.json", sig)
    tr = read_json(project / "transcription" / "transcript.json")
    if not tr:
        log.warning("No transcript yet - signals only. Run transcribe first for candidates.")
        return {"signals": sig, "candidates": []}
    sents = sentences(tr)
    cands = candidates(sents, db)[:top]
    for n, c in enumerate(cands, 1):
        c["cid"] = n
    write_json(outdir / "candidates.json", cands)
    with open(outdir / "candidates.md", "w", encoding="utf-8") as f:
        f.write(f"# Candidate shortlist (heuristic pre-screen) - {meta['name']}\n\n"
                "Scores are editorial estimates from transcript + audio cues, not virality predictions.\n\n")
        for c in cands:
            s = c["scores"]
            f.write(f"## C{c['cid']} [{ts(c['start'])} - {ts(c['end'])}] {c['duration']}s - {c['category']} "
                    f"- overall {s['overall']}\n")
            f.write(f"hook {s['hook']} | ent {s['entertainment']} | curiosity {s['curiosity']} | emotion {s['emotion']} "
                    f"| retention {s['retention']} | share {s['shareability']}\n\n> {c['text']}\n\n")
    log.info("Wrote %d candidates -> %s", len(cands), outdir / "candidates.md")
    return {"signals": sig, "candidates": cands}
