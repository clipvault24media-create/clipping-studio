"""Transcription with pluggable backends, plus import of existing subtitle files.

Output (in <project>/transcription/):
  transcript.json  - canonical: segments with word timings, speakers, confidence flags
  transcript.txt   - readable, timestamped, speaker-labelled, low-confidence words marked (?)
  transcript.srt   - sentence-level subtitles

Backends tried in config order: faster_whisper, whisperx, openai_whisper, whisper_cpp.
If none is installed, pass --import path/to/file.srt|.vtt|.json instead.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path

from common import get_logger, have, load_settings, rel, run, srt_time, ts, write_json

log = get_logger("transcribe")


# ---------------------------------------------------------------- availability
def available_backends(settings: dict) -> list[str]:
    found = []
    for b in settings["transcription"]["backend_order"]:
        if b == "faster_whisper" and importlib.util.find_spec("faster_whisper"):
            found.append(b)
        elif b == "whisperx" and importlib.util.find_spec("whisperx"):
            found.append(b)
        elif b == "openai_whisper" and importlib.util.find_spec("whisper"):
            found.append(b)
        elif b == "whisper_cpp":
            binary = settings["transcription"]["whisper_cpp_binary"]
            if have(binary) and rel(settings["transcription"]["whisper_cpp_model"]).exists():
                found.append(b)
    return found


def extract_audio(src: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if not out_wav.exists():
        run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", out_wav])
    return out_wav


def _device():
    try:
        import torch  # noqa
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------- backends
def _faster_whisper(wav: Path, cfg: dict) -> dict:
    from faster_whisper import WhisperModel
    dev = _device()
    model_name = cfg["model"] if dev == "cuda" else cfg.get("fallback_model_cpu", cfg["model"])
    model = WhisperModel(model_name, device=dev, compute_type="float16" if dev == "cuda" else "int8")
    segs, info = model.transcribe(str(wav), language=cfg.get("language"), word_timestamps=True,
                                  vad_filter=True, beam_size=5)
    out = []
    for s in segs:
        words = [{"w": w.word.strip(), "start": w.start, "end": w.end, "prob": w.probability}
                 for w in (s.words or []) if w.word.strip()]
        out.append({"start": s.start, "end": s.end, "text": s.text.strip(), "words": words,
                    "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob})
        log.info("  %s %s", ts(s.start), s.text.strip()[:80])
    return {"backend": f"faster_whisper:{model_name}", "language": info.language, "segments": out}


def _whisperx(wav: Path, cfg: dict) -> dict:
    import whisperx
    dev = _device()
    model = whisperx.load_model(cfg["model"], dev, compute_type="float16" if dev == "cuda" else "int8",
                                language=cfg.get("language"))
    audio = whisperx.load_audio(str(wav))
    res = model.transcribe(audio, batch_size=8)
    lang = res["language"]
    am, meta = whisperx.load_align_model(language_code=lang, device=dev)
    res = whisperx.align(res["segments"], am, meta, audio, dev, return_char_alignments=False)
    token = os.environ.get("HF_TOKEN")
    if token:  # speaker diarization (requires pyannote access token)
        try:
            dia = whisperx.DiarizationPipeline(use_auth_token=token, device=dev)
            res = whisperx.assign_word_speakers(dia(audio), res)
        except Exception as e:  # diarization is optional
            log.warning("Diarization skipped: %s", e)
    out = []
    for s in res["segments"]:
        words = [{"w": w["word"].strip(), "start": w.get("start"), "end": w.get("end"),
                  "prob": w.get("score", 1.0), "speaker": w.get("speaker")} for w in s.get("words", [])]
        out.append({"start": s["start"], "end": s["end"], "text": s["text"].strip(), "words": words,
                    "speaker": s.get("speaker")})
    return {"backend": f"whisperx:{cfg['model']}", "language": lang, "segments": out}


def _openai_whisper(wav: Path, cfg: dict) -> dict:
    import whisper
    dev = _device()
    model = whisper.load_model(cfg["model"] if dev == "cuda" else cfg.get("fallback_model_cpu", "medium"), device=dev)
    res = model.transcribe(str(wav), language=cfg.get("language"), word_timestamps=True)
    out = []
    for s in res["segments"]:
        words = [{"w": w["word"].strip(), "start": w["start"], "end": w["end"], "prob": w.get("probability", 1.0)}
                 for w in s.get("words", [])]
        out.append({"start": s["start"], "end": s["end"], "text": s["text"].strip(), "words": words,
                    "avg_logprob": s.get("avg_logprob"), "no_speech_prob": s.get("no_speech_prob")})
    return {"backend": "openai_whisper", "language": res.get("language"), "segments": out}


def _whisper_cpp(wav: Path, cfg: dict) -> dict:
    binary = cfg["whisper_cpp_binary"]
    model = rel(cfg["whisper_cpp_model"])
    prefix = wav.with_suffix("")
    args = [binary, "-m", model, "-f", wav, "-ojf", "-of", prefix]
    if cfg.get("language"):
        args += ["-l", cfg["language"]]
    run(args, capture=True)
    data = json.loads(Path(str(prefix) + ".json").read_text(encoding="utf-8"))
    out = []
    for item in data.get("transcription", []):
        words, cur = [], None
        for t in item.get("tokens", []):
            txt = t.get("text", "")
            if txt.startswith("[_") or not txt.strip():
                continue
            st, en = t["offsets"]["from"] / 1000, t["offsets"]["to"] / 1000
            if txt.startswith(" ") or cur is None:   # new word
                cur = {"w": txt.strip(), "start": st, "end": en, "prob": t.get("p", 1.0)}
                words.append(cur)
            else:                                    # sub-word token continues the word
                cur["w"] += txt
                cur["end"] = en
                cur["prob"] = min(cur["prob"], t.get("p", 1.0))
        out.append({"start": item["offsets"]["from"] / 1000, "end": item["offsets"]["to"] / 1000,
                    "text": item["text"].strip(), "words": words})
    return {"backend": "whisper_cpp", "language": data.get("result", {}).get("language"), "segments": out}


BACKENDS = {"faster_whisper": _faster_whisper, "whisperx": _whisperx,
            "openai_whisper": _openai_whisper, "whisper_cpp": _whisper_cpp}


# ---------------------------------------------------------------- import
_TIME = r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})|(\d{1,2}):(\d{2})[,.](\d{1,3})"


def _parse_time(t: str) -> float:
    t = t.strip().replace(",", ".")
    parts = t.split(":")
    sec = float(parts[-1])
    if len(parts) >= 2:
        sec += int(parts[-2]) * 60
    if len(parts) == 3:
        sec += int(parts[0]) * 3600
    return sec


def import_subtitles(path: Path) -> dict:
    """SRT / VTT / whisper-style JSON -> canonical transcript (word timings estimated if absent)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        segs = data.get("segments", data if isinstance(data, list) else [])
        out = [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip(),
                "words": [{"w": (w.get("word") or w.get("w")).strip(), "start": w["start"], "end": w["end"],
                           "prob": w.get("probability", w.get("prob", 1.0))} for w in s.get("words", [])],
                "speaker": s.get("speaker")} for s in segs]
        return {"backend": f"import:{path.name}", "language": data.get("language") if isinstance(data, dict) else None,
                "segments": out}
    blocks = re.split(r"\n\s*\n", text.replace("\r", ""))
    out = []
    for b in blocks:
        lines = [l for l in b.strip().split("\n") if l.strip()]
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        a, b2 = lines[idx].split("-->")
        start, end = _parse_time(a), _parse_time(b2.strip().split(" ")[0])
        body = " ".join(lines[idx + 1:])
        body = re.sub(r"<[^>]+>", "", body).strip()
        speaker = None
        m = re.match(r"^\s*(?:\[([^\]]+)\]|([A-Z][\w .'-]{0,24}):)\s+(.*)$", body)
        if m and (m.group(1) or m.group(2)) and not (m.group(1) or "").lower().startswith(("laugh", "music", "applause")):
            speaker = (m.group(1) or m.group(2)).strip()
            body = m.group(3)
        if body:
            out.append({"start": start, "end": end, "text": body, "words": [], "speaker": speaker})
    return {"backend": f"import:{path.name}", "language": None, "segments": out}


def estimate_words(seg: dict) -> list[dict]:
    """Distribute segment time over its words by character length (used only when no word timings exist)."""
    tokens = seg["text"].split()
    if not tokens:
        return []
    dur = max(0.05, seg["end"] - seg["start"])
    weights = [len(re.sub(r"\W", "", t)) + 2 for t in tokens]
    total = sum(weights)
    t, words = seg["start"], []
    for tok, wgt in zip(tokens, weights):
        d = dur * wgt / total
        words.append({"w": tok, "start": round(t, 3), "end": round(t + d * 0.92, 3), "prob": None, "estimated": True})
        t += d
    return words


# ---------------------------------------------------------------- normalise + write
def finalize(raw: dict, source: Path, settings: dict) -> dict:
    thr = settings["transcription"]["low_confidence_threshold"]
    segs, estimated = [], False
    for i, s in enumerate(raw["segments"]):
        words = [w for w in s.get("words", []) if w.get("start") is not None and w.get("end") is not None]
        if not words:
            words = estimate_words(s)
            estimated = estimated or bool(words)
        for w in words:
            w["low_conf"] = w.get("prob") is not None and w["prob"] < thr
        speaker = s.get("speaker") or next((w.get("speaker") for w in words if w.get("speaker")), None)
        uncertain = (s.get("no_speech_prob") or 0) > 0.6 or (s.get("avg_logprob") or 0) < -1.0
        segs.append({"id": i, "start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3),
                     "speaker": speaker, "text": s["text"], "words": words, "uncertain": bool(uncertain)})
    return {"source": str(source), "backend": raw["backend"], "language": raw.get("language"),
            "words_estimated": estimated, "segments": segs}


def write_outputs(tr: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / "transcript.json", tr)
    with open(outdir / "transcript.txt", "w", encoding="utf-8") as f:
        f.write(f"# Source: {tr['source']}\n# Backend: {tr['backend']}  Language: {tr['language']}\n")
        if tr["words_estimated"]:
            f.write("# NOTE: word timings estimated from subtitle blocks (no word-level alignment).\n")
        f.write("# (?) = low-confidence word, [UNCERTAIN] = segment the model was unsure of\n\n")
        for s in tr["segments"]:
            words = " ".join(w["w"] + ("(?)" if w.get("low_conf") else "") for w in s["words"]) or s["text"]
            spk = f"{s['speaker']}: " if s["speaker"] else ""
            flag = " [UNCERTAIN]" if s["uncertain"] else ""
            f.write(f"[{ts(s['start'])} - {ts(s['end'])}] {spk}{words}{flag}\n")
    with open(outdir / "transcript.srt", "w", encoding="utf-8") as f:
        for i, s in enumerate(tr["segments"], 1):
            spk = f"{s['speaker']}: " if s["speaker"] else ""
            f.write(f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{spk}{s['text']}\n\n")


def transcribe(project: Path, import_file: Path | None = None, backend: str | None = None) -> dict:
    settings = load_settings()
    meta = json.loads((project / "project.json").read_text())
    src = Path(meta["source"])
    outdir = project / "transcription"
    if import_file:
        raw = import_subtitles(Path(import_file))
        log.info("Imported %d segments from %s", len(raw["segments"]), import_file)
    else:
        backends = [backend] if backend else available_backends(settings)
        if not backends:
            raise SystemExit(
                "No speech-to-text backend is installed. Install one of:\n"
                "  pip install faster-whisper        (recommended)\n"
                "  pip install whisperx              (word alignment + speaker diarization)\n"
                "  pip install openai-whisper\n"
                "  or whisper.cpp with a ggml model in assets/models/\n"
                "Or import an existing transcript: studio.py transcribe <project> --import file.srt")
        wav = extract_audio(src, project / "work" / "audio16k.wav")
        last = None
        for b in backends:
            try:
                log.info("Transcribing with %s ...", b)
                raw = BACKENDS[b](wav, settings["transcription"])
                break
            except Exception as e:  # recoverable: try next backend
                log.warning("Backend %s failed: %s", b, e)
                last = e
        else:
            raise RuntimeError(f"All transcription backends failed: {last}")
    tr = finalize(raw, src, settings)
    write_outputs(tr, outdir)
    log.info("Transcript: %d segments, %d words -> %s", len(tr["segments"]),
             sum(len(s["words"]) for s in tr["segments"]), outdir)
    return tr
