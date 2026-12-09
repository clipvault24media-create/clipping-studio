"""Animated, mobile-readable ASS captions from word timings (output timeline).

- 1-3 word chunks, broken on punctuation, pauses and length
- chunk pops in (scale 85% -> 100%), active word gets a subtle scale bump
- only the editor's chosen keywords are coloured (yellow / green), never every word
- positioned below faces and above the platform UI band
- text is exactly the transcript's words (only case/punctuation styling changes)
"""
from __future__ import annotations

import re
from pathlib import Path


def _ass_color(hex_rgb: str, alpha: int = 0) -> str:
    h = hex_rgb.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _t(sec: float) -> str:
    cs = int(round(max(0.0, sec) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def _esc(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def display_word(w: str, upper: bool) -> str:
    # keep apostrophes / internal punctuation; drop trailing commas & periods for clean look, keep ? and !
    w = re.sub(r"[,.;:]+$", "", w)
    return w.upper() if upper else w


def chunk_words(words: list[dict], cfg: dict) -> list[list[dict]]:
    chunks, cur = [], []
    for i, w in enumerate(words):
        if cur:
            gap = w["start"] - cur[-1]["end"]
            chars = sum(len(x["w"]) + 1 for x in cur) + len(w["w"])
            if (len(cur) >= cfg["max_words_per_chunk"] or gap > 0.35 or chars > cfg["max_chars_per_line"] * 1.6
                    or w["end"] - cur[0]["start"] > cfg["max_chunk_seconds"]
                    or re.search(r"[.?!,;:]$", cur[-1]["w"])):
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def build_ass(words: list[dict], out: Path, settings: dict, highlights: list[str] | None = None,
              hook_text: str | None = None, hook_dur: float = 2.6, total_dur: float | None = None) -> Path:
    cfg = settings["captions"]
    W, H = settings["export"]["width"], settings["export"]["height"]
    hl = [_norm(h) for h in (highlights or [])]
    hl_phr = [h.lower().split() for h in (highlights or []) if len(h.split()) > 1]
    colors = cfg["highlight_colors"]
    upper = cfg.get("uppercase", True)
    fs = cfg["font_size"]
    x, y = W // 2, int(H * cfg["position_y"])
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{cfg['font']},{fs},{_ass_color(cfg['primary'])},{_ass_color(cfg['primary'])},{_ass_color(cfg['outline_color'])},{_ass_color('#000000', 0x60)},-1,0,0,0,100,100,1,0,1,{cfg['outline']},{cfg['shadow']},5,60,60,0,1
Style: Hook,Anton,{int(fs * 1.15)},{_ass_color('#000000')},{_ass_color('#000000')},{_ass_color('#FFFFFF')},{_ass_color('#000000', 0x80)},0,0,0,0,100,100,1,0,3,18,0,8,70,70,{int(H * 0.13)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    # mark highlighted words (single words and multi-word phrases)
    flags = [None] * len(words)
    low = [_norm(w["w"]) for w in words]
    for i, n in enumerate(low):
        if n and n in hl:
            flags[i] = colors[hl.index(n) % len(colors)]
    for k, ph in enumerate(hl_phr):
        ph = [_norm(p) for p in ph]
        for i in range(len(low) - len(ph) + 1):
            if low[i:i + len(ph)] == ph:
                for j in range(len(ph)):
                    flags[i + j] = colors[k % len(colors)]
    idx = {id(w): i for i, w in enumerate(words)}
    chunks = chunk_words(words, cfg)
    for c_i, ch in enumerate(chunks):
        start = ch[0]["start"]
        nxt = chunks[c_i + 1][0]["start"] if c_i + 1 < len(chunks) else ch[-1]["end"] + 0.4
        end = min(nxt, ch[-1]["end"] + 0.35)
        if total_dur:
            end = min(end, total_dur)
        # line break into max 2 balanced lines
        disp = [display_word(w["w"], upper) for w in ch]
        brk = None
        if sum(len(d) + 1 for d in disp) > cfg["max_chars_per_line"] and len(disp) > 1:
            best = 1e9
            for b in range(1, len(disp)):
                l1 = sum(len(d) + 1 for d in disp[:b])
                l2 = sum(len(d) + 1 for d in disp[b:])
                if abs(l1 - l2) < best:
                    best, brk = abs(l1 - l2), b
        # one event per active word -> subtle scale on the spoken word
        for a_i, w in enumerate(ch):
            ev_s = w["start"] if a_i else start
            ev_e = ch[a_i + 1]["start"] if a_i + 1 < len(ch) else end
            if ev_e <= ev_s:
                continue
            parts = []
            for j, (ww, d) in enumerate(zip(ch, disp)):
                col = flags[idx[id(ww)]]
                tag = ""
                if col:
                    tag += f"\\c{_ass_color(col)}"
                if j == a_i:
                    tag += "\\fscx108\\fscy108"
                txt = "{" + tag + "}" + _esc(d) + "{\\r}" if tag else _esc(d)
                parts.append(("\\N" if brk and j == brk else (" " if j else "")) + txt)
            pop = ""
            if a_i == 0 and cfg.get("pop_in", True):
                pop = "\\fscx85\\fscy85\\t(0,90,\\fscx100\\fscy100)"
            lines.append(f"Dialogue: 0,{_t(ev_s)},{_t(ev_e)},Cap,,0,0,0,,{{\\an5\\pos({x},{y}){pop}}}" + "".join(parts))
    if hook_text:
        lines.append(f"Dialogue: 1,{_t(0)},{_t(hook_dur)},Hook,,0,0,0,,{{\\fad(120,200)}}{_esc(hook_text.upper())}")
    out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return out
