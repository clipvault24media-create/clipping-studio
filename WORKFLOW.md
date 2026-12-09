# Clipping Studio — workflow

All commands run from the `Clipping-Studio/` folder. `<project>` is the folder name printed by `new`.

## One-time setup
```bash
pip install faster-whisper            # speech-to-text (or: whisperx for speaker labels, openai-whisper)
python3 scripts/studio.py check       # confirms what's available
```
Optional:
- **Face tracking:** download `face_detection_yunet_2023mar.onnx` from the OpenCV model zoo
  (github.com/opencv/opencv_zoo → models/face_detection_yunet) into `assets/models/`.
  Without it, framing uses motion + saliency tracking. That tracking still follows whoever is talking and cuts between speakers.
- **Speaker labels:** WhisperX + an `HF_TOKEN` environment variable (pyannote diarization).
- **Music:** put licensed/royalty-free tracks in `assets/music/`. Nothing is added unless a clip asks for it.
- **SFX:** 8 original synthesized effects are generated automatically in `assets/sound_effects/`;
  add your own licensed files there and reference them by file name (without extension).

## Per source video
```bash
python3 scripts/studio.py new /path/to/video.mp4          # creates projects/<date>_<name>/ (source untouched)
python3 scripts/studio.py transcribe <project>            # or: --import existing.srt / .vtt / whisper .json
python3 scripts/studio.py analyze <project>               # energy, silences, scene cuts, candidate shortlist
```
**Editorial step (Claude or you):** read `transcription/transcript.txt` in full, plus
`analysis/candidates.md` (a heuristic pre-screen, not the decision). Pick up to six clips that make sense on their own,
and write `clips.json` by hand or start from candidates: `studio.py plan <project> --from-candidates 4,1,9`.

```bash
python3 scripts/studio.py finish <project>     # render -> QC -> package
python3 scripts/studio.py render <project> --only 3   # re-render one clip after edits
```
Then look at `qc/*_contact.jpg` (framing, faces, caption placement). Fix the plan and re-render where needed.

## Outputs
- `projects/<p>/exports/NN_slug.mp4`: rendered clips (re-renders get `_v2`, never overwritten)
- `exports/{youtube_shorts,tiktok,instagram_reels}/<p>_NN_slug.mp4`: platform copies (QC PASS/WARN only)
- `metadata/<p>_posting_package.md|json`: titles, captions, hashtags, cover text, edit summary
- `projects/<p>/REPORT.md`: final report; `qc/qc_report.json`: per-clip checks
- `logs/studio.log`: run log

## clips.json reference (times are SOURCE seconds)
```jsonc
{
  "selection_notes": "why these clips / why fewer than six",
  "strongest_reason": "...", "limitations": [],
  "clips": [{
    "id": 1, "slug": "best_overall", "category": "Best overall moment", "topic": "...",
    "start": 812.4, "end": 851.0,                 // snapped outward so no word is cut
    "cuts": [[830.2, 834.9]],                     // optional extra removals (snapped to word edges)
    "auto_trim_silence": true,                    // shortens dead air; keeps gaps with audible laughter/reactions
    "style": "storytelling",                      // funny | storytelling | educational | high_energy | serious
    "reframe": {"mode": "auto"},                  // auto | center | fixed{x} | split{regions} | gaming{gameplay,facecam} | fit
    "caption_y": null,                            // override caption height (0-1); layouts set sensible defaults
    "hook_text": "optional title card, first 2.6s",
    "highlight_words": ["million", "never again"],// only these get yellow/green
    "zooms": [{"t": 815.0, "type": "punch", "dur": 1.4, "scale": 1.15}],  // punch | reaction | slow | out
    "auto_zoom": false,                           // punch-in on highlight words, max one per 6s
    "sfx": [{"t": 812.4, "name": "whoosh", "db": -18}],
    "music": {"file": "assets/music/track.mp3", "db": -24},  // ducked under speech; or null
    "scores": {"hook": 8, "entertainment": 7, "curiosity": 8, "emotion": 5, "retention": 7, "shareability": 7, "overall": 7.3},
    "hook": "...", "context": "...", "payoff": "...", "reason": "...",
    "posting": {"youtube_title": "", "tiktok_caption": "", "instagram_caption": "",
                "hashtags": [], "cover_text": "", "edit_summary": ""}
  }]
}
```
Regions are normalised `[x, y, w, h]` of the source frame. A full worked example is in `config/clips.example.json`.

## Self-test
`python3 scripts/tools/make_test_source.py /tmp/selftest` creates a synthetic two-person video plus SRT. Use it to check
the whole pipeline on a new machine.
