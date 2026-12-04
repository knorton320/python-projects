#!/usr/bin/env python3
"""
session_transcribe.py - turn a Craig (Discord) multi-track recording into one
speaker-labelled, timestamped transcript.

Craig gives every person in the voice channel their own audio track, all
starting at the same moment. So instead of guessing who is talking
(diarization), we transcribe each track on its own with whisper.cpp and then
merge the lines by timestamp. Every line is already attributed.

Usage:
    python3 session_transcribe.py RECORDING [--date YYYY-MM-DD] [--title TEXT]
    python3 session_transcribe.py RECORDING --list      # show tracks + speaker mapping only

RECORDING is the Craig .zip (multi-track FLAC is best) or an unzipped folder.
Settings live in config.json next to this script (see config.example.json).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIO_EXTS = {".flac", ".ogg", ".opus", ".m4a", ".aac", ".wav", ".mp3"}
CACHE_ROOT = Path.home() / ".cache" / "session-transcribe"


# ---------------------------------------------------------------- config ----
def load_config(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Config not found: {path}\nCopy config.example.json to config.json and fill in your speakers.")
    cfg = json.loads(path.read_text())
    for key in ("output_dir", "model", "vad_model"):
        if cfg.get(key):
            cfg[key] = str(Path(cfg[key]).expanduser())
    cfg.setdefault("speakers", {})
    cfg.setdefault("vocabulary", [])
    cfg.setdefault("merge_gap_seconds", 2.0)
    cfg.setdefault("max_paragraph_seconds", 45)
    cfg.setdefault("language", "en")
    cfg.setdefault("drop_phrases", [])
    cfg.setdefault("corrections", {})
    return cfg


def find_tool(candidates: list[str]) -> str | None:
    for c in candidates:
        p = shutil.which(c)
        if p:
            return p
        if Path(c).expanduser().exists():
            return str(Path(c).expanduser())
    return None


# ---------------------------------------------------------------- tracks ----
@dataclass
class Track:
    path: Path
    username: str
    speaker: str        # label used in the transcript, e.g. "Percy"
    player: str         # real-world name, e.g. "Kyle H."
    known: bool


def username_from_filename(p: Path) -> str:
    # Craig names tracks like "1-username.flac"; strip the track number.
    m = re.match(r"^\d+-(.+)$", p.stem)
    return (m.group(1) if m else p.stem).strip()


def match_speaker(username: str, speakers: dict) -> tuple[str, str, bool]:
    u = username.lower()
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    # exact match first, then "config key is contained in the file name"
    for key, info in speakers.items():
        if key.lower() == u or norm(key) == norm(u):
            return info.get("name", key), info.get("player", ""), True
    for key, info in speakers.items():
        if norm(key) and norm(key) in norm(u):
            return info.get("name", key), info.get("player", ""), True
    return username, "", False


def collect_tracks(src: Path, speakers: dict) -> list[Track]:
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("."))
    tracks = []
    for f in files:
        user = username_from_filename(f)
        name, player, known = match_speaker(user, speakers)
        tracks.append(Track(f, user, name, player, known))
    return tracks


def recording_start(src: Path) -> dt.datetime | None:
    info = next(iter(src.rglob("info.txt")), None)
    if not info:
        return None
    m = re.search(r"Start time:\s*(\S+)", info.read_text(errors="ignore"))
    if not m:
        return None
    try:
        return dt.datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).astimezone()
    except ValueError:
        return None


# ------------------------------------------------------------ transcribe ----
def to_wav(ffmpeg: str, src: Path, dst: Path) -> None:
    subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", str(dst)], check=True)


def build_prompt(vocab: list[str]) -> str:
    prompt = "A Call of Cthulhu tabletop roleplaying session set in the 1920s. Names: "
    for word in vocab:
        if len(prompt) + len(word) > 700:
            break
        prompt += word + ", "
    return prompt.rstrip(", ") + "."


def whisper_supports(whisper: str, flag: str) -> bool:
    out = subprocess.run([whisper, "-h"], capture_output=True, text=True)
    return flag in (out.stdout + out.stderr)


def transcribe_track(whisper: str, cfg: dict, wav: Path, out_base: Path, prompt: str, carry: bool) -> list[dict]:
    json_path = out_base.with_suffix(".json")
    if json_path.exists() and json_path.stat().st_size > 0:
        print(f"    (cached) {json_path.name}")
    else:
        cmd = [whisper, "-m", cfg["model"], "-f", str(wav), "-l", cfg["language"],
               "-oj", "-of", str(out_base), "-np", "--prompt", prompt]
        if carry:
            cmd.append("--carry-initial-prompt")
        if cfg.get("vad_model"):
            cmd += ["--vad", "-vm", cfg["vad_model"]]
        if cfg.get("threads"):
            cmd += ["-t", str(cfg["threads"])]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    data = json.loads(json_path.read_text(errors="ignore"))
    return data.get("transcription", [])


# ----------------------------------------------------------------- clean ----
def build_corrector(corrections: dict):
    """Whole-word, case-insensitive replacements for names Whisper keeps mishearing."""
    rules = [(re.compile(r"(?<![\w'])" + re.escape(wrong) + r"(?![\w'])", re.IGNORECASE), right)
             for wrong, right in corrections.items() if not wrong.startswith("_")]
    def fix(text: str) -> str:
        for rx, right in rules:
            text = rx.sub(right, text)
        return text
    return fix


DEFAULT_DROP = {
    "thank you", "thanks for watching", "thank you for watching", "you", "bye",
    "please subscribe", "subtitles by the amaraorg community", "", "uh", "um", "hmm",
}


def keep_segment(text: str, drop: set[str]) -> bool:
    t = text.strip()
    if not re.search(r"[A-Za-z]", t):
        return False
    if re.fullmatch(r"[\[\(\*].*[\]\)\*]", t):          # [BLANK_AUDIO], (music), *laughs*
        return False
    key = re.sub(r"[^a-z ]", "", t.lower()).strip()
    return key not in drop


def merge(tracks_segments: list[tuple[Track, list[dict]]], cfg: dict) -> list[dict]:
    drop = DEFAULT_DROP | {re.sub(r"[^a-z ]", "", p.lower()).strip() for p in cfg["drop_phrases"]}
    fix = build_corrector(cfg.get("corrections", {}))
    rows = []
    for track, segs in tracks_segments:
        last = None
        for s in segs:
            text = s.get("text", "").strip()
            if not keep_segment(text, drop) or text == last:   # drop hallucinated repeats
                continue
            last = text
            rows.append({"start": s["offsets"]["from"], "end": s["offsets"]["to"],
                         "speaker": track.speaker, "text": fix(text)})
    rows.sort(key=lambda r: (r["start"], r["speaker"]))

    gap = cfg["merge_gap_seconds"] * 1000
    max_len = cfg["max_paragraph_seconds"] * 1000
    paras = []
    for r in rows:
        p = paras[-1] if paras else None
        if p and p["speaker"] == r["speaker"] and r["start"] - p["end"] <= gap and r["end"] - p["start"] <= max_len:
            p["text"] += " " + r["text"]
            p["end"] = r["end"]
        else:
            paras.append(dict(r))
    return paras


# ---------------------------------------------------------------- output ----
def hms(ms: float) -> str:
    s = int(ms // 1000)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def write_transcript(out_path: Path, paras: list[dict], tracks: list[Track], meta: dict) -> None:
    stats: dict[str, dict] = {}
    for p in paras:
        st = stats.setdefault(p["speaker"], {"ms": 0, "words": 0})
        st["ms"] += p["end"] - p["start"]
        st["words"] += len(p["text"].split())
    total = sum(v["ms"] for v in stats.values()) or 1

    lines = [f"# Session transcript: {meta['date']}" + (f" ({meta['title']})" if meta.get("title") else ""), ""]
    lines.append(f"Recording: `{meta['recording']}` · Length {hms(meta['length_ms'])} · "
                 f"Model `{Path(meta['model']).name}` · Transcribed {meta['when']}")
    who = ", ".join(f"{t.speaker} ({t.player})" if t.player else t.speaker for t in tracks)
    lines += [f"Speakers: {who}", "",
              "Each line: `[time into the recording] **Speaker:** words`. Machine transcription: names and rare words may be misheard.",
              "", "## Talk time", "", "| Speaker | Talk time | Share | Words |", "|---|---|---|---|"]
    for name, v in sorted(stats.items(), key=lambda kv: -kv[1]["ms"]):
        lines.append(f"| {name} | {hms(v['ms'])} | {100 * v['ms'] / total:.0f}% | {v['words']:,} |")
    lines += ["", "## Transcript", ""]
    lines += [f"[{hms(p['start'])}] **{p['speaker']}:** {p['text']}" for p in paras]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ main ----
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="Craig .zip or unzipped folder")
    ap.add_argument("--date", help="session date YYYY-MM-DD (default: from Craig's info.txt, else today)")
    ap.add_argument("--title", help="optional session title for the header")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--list", action="store_true", help="show tracks and speaker mapping, then stop")
    ap.add_argument("--out", type=Path, help="write the transcript here instead of output_dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rec = args.recording.expanduser().resolve()
    if not rec.exists():
        sys.exit(f"Recording not found: {rec}")

    with tempfile.TemporaryDirectory(prefix="craig-") as tmp:
        src = rec
        if rec.suffix.lower() == ".zip":
            with zipfile.ZipFile(rec) as z:
                z.extractall(tmp)
            src = Path(tmp)

        tracks = collect_tracks(src, cfg["speakers"])
        if not tracks:
            sys.exit("No audio tracks found. Download the multi-track recording from Craig (FLAC is best).")
        print(f"Found {len(tracks)} track(s):")
        for t in tracks:
            flag = "" if t.known else "   <- not in config.json speakers; using the Discord name"
            print(f"  {t.path.name:40s} -> {t.speaker}{flag}")
        if args.list:
            return

        ffmpeg = find_tool(["ffmpeg", "/opt/homebrew/bin/ffmpeg"])
        whisper = find_tool([cfg.get("whisper_cli") or "whisper-cli", "whisper-cli", "whisper-cpp",
                             "/opt/homebrew/bin/whisper-cli"])
        if not ffmpeg or not whisper:
            sys.exit("Missing ffmpeg or whisper-cli. Run ./setup.sh first.")
        for key in ("model", "vad_model"):
            if cfg.get(key) and not Path(cfg[key]).exists():
                sys.exit(f"{key} not found at {cfg[key]}. Run ./setup.sh first.")

        start = recording_start(src)
        date = args.date or (start.date().isoformat() if start else dt.date.today().isoformat())
        cache = CACHE_ROOT / re.sub(r"[^A-Za-z0-9._-]", "_", rec.stem)
        cache.mkdir(parents=True, exist_ok=True)
        prompt = build_prompt(cfg["vocabulary"])
        carry = whisper_supports(whisper, "--carry-initial-prompt")

        results, length_ms = [], 0
        for i, t in enumerate(tracks, 1):
            out_base = cache / f"track{i}-{t.username}"
            meta_path = out_base.with_suffix(".len")
            wav = Path(tmp) / f"track{i}.wav"
            cached = out_base.with_suffix(".json").exists() and meta_path.exists()
            if cached:
                print(f"[{i}/{len(tracks)}] {t.speaker}: using cached transcription", flush=True)
                length_ms = max(length_ms, float(meta_path.read_text()))
            else:
                print(f"[{i}/{len(tracks)}] {t.speaker}: converting and transcribing ...", flush=True)
                to_wav(ffmpeg, t.path, wav)
                track_ms = (wav.stat().st_size - 44) / 32               # 16 kHz mono 16-bit = 32 bytes/ms
                length_ms = max(length_ms, track_ms)
            segs = transcribe_track(whisper, cfg, wav, out_base, prompt, carry)
            if not cached:
                meta_path.write_text(str(track_ms))
                wav.unlink(missing_ok=True)
            results.append((t, segs))

    paras = merge(results, cfg)
    out_dir = Path(cfg["output_dir"])
    out = args.out or out_dir / f"{date}-session-transcript.md"
    n = 2
    while args.out is None and out.exists():
        out = out_dir / f"{date}-session-transcript-{n}.md"
        n += 1
    write_transcript(out, paras, [t for t, _ in results], {
        "date": date, "title": args.title, "recording": rec.name, "length_ms": length_ms,
        "model": cfg["model"], "when": dt.datetime.now().strftime("%Y-%m-%d %H:%M")})
    print(f"\nDone: {len(paras)} lines -> {out}")
    print(f"Per-track results are cached in {cache} (delete it to force a re-transcribe).")


if __name__ == "__main__":
    main()
