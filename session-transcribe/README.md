# session-transcribe

Turns a **Craig** multi-track Discord recording into one speaker-labelled, timestamped transcript,
running entirely on your Mac with [whisper.cpp](https://github.com/ggml-org/whisper.cpp).

```
[01:12:07] **Keeper:** The door gives way. Behind it, a cellar that smells of damp plaster and gold leaf.
[01:12:15] **Percy:** I go in first. Revolver drawn.
[01:12:19] **Harry:** I'm right behind him with the lantern.
```

## How it works (the short version)

1. **Craig records each person on their own track**, and every track starts at the same moment.
2. The script converts each track to the 16 kHz mono WAV that Whisper expects (`ffmpeg`).
3. **whisper.cpp transcribes each track separately**, using:
   - **voice-activity detection (Silero VAD)**: it skips the long silences on each track (most of a player's track is other people talking), but keeps timestamps relative to the start of the recording;
   - **a vocabulary prompt** (`vocabulary` in config.json): proper nouns like *Gavigan* and *Nyarlathotep*, so it spells them right.
4. Because each track *is* one person, every line is already attributed. No guessing who said what.
5. Known mishearings are fixed from the `corrections` list (whole words only, so *Dasher* → *Dahshur* won't touch *Dashboard*).
6. All lines are merged by timestamp. Consecutive lines from the same speaker are joined into one paragraph. Common Whisper phantom output ("Thank you.", `[BLANK_AUDIO]`, repeated lines) is filtered out.
7. The result is one Markdown file with a talk-time table (spotlight balance) and the transcript.

## One-time setup

```bash
cd session-transcribe
./setup.sh          # brew installs whisper-cpp + ffmpeg, downloads ~550 MB of models to ~/whisper-models
```

Then edit `config.json` (setup copies it from `config.example.json`):
- **speakers**: map each Discord username to a character name and player name. Easiest: run `--list` on your first recording (below) and copy the names it prints.
- **vocabulary**: add new NPCs and places as the campaign moves.
- **output_dir**: defaults to `~/Documents/CoC MoN/_search-text/sessions`, where `/coc-lookup` and `/session-wrap` can find transcripts.

`config.json` is git-ignored (it holds Discord usernames).

## Each session

1. In Discord: `/join` Craig at the start, `/stop` at the end.
2. From Craig's download page, get the **multi-track** download in **FLAC** (one file per speaker, zipped). Craig keeps recordings for 7 days, so download promptly.
3. Run:
   ```bash
   python3 session_transcribe.py ~/Downloads/craig-XXXX.zip --list     # check the speaker mapping
   python3 session_transcribe.py ~/Downloads/craig-XXXX.zip --title "London: Wembley"
   ```
4. In a Claude chat in the Masks project (with this Mac connected), run **/session-wrap** to turn the transcript into a session digest.

Options: `--date YYYY-MM-DD` (default: Craig's recorded start time, else today), `--out PATH`, `--config PATH`.

## Good to know

- **Speed:** on an M2, expect roughly 10–25 minutes for a 3–4 hour session. Tracks are mostly silence, and VAD skips it.
- **Re-runs are cheap:** each track's raw Whisper output is cached in `~/.cache/session-transcribe/<recording>/`. If a run dies partway, re-running skips finished tracks. Delete that folder to force a fresh transcription, e.g. after adding vocabulary.
- **Unknown speakers** (a guest, a new Discord name) still get transcribed, labelled with their Discord name. The script flags them in the track list.
- **Misheard names:** two fixes. Quickest: add `"wrong": "Right"` to `corrections` in config.json and re-run. Corrections are applied after Whisper, so cached tracks don't need re-transcribing. To help Whisper hear it right in the first place, also add the word to `vocabulary`, delete the cache folder, and re-run.
- **Privacy:** audio and transcripts stay on your Mac. Only what you choose to summarize goes anywhere else.
