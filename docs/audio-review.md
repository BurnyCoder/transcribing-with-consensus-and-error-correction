# Transcribe, listen and review

Use this workflow when speakers overlap, the remote voice is quiet, or people switch languages.
It preserves separate model readings, builds a timestamped draft, checks corrections and lets
you replay specific words. Speaker letters are estimates. They do not establish anyone's identity.

## 1. Check the recording and model access

Follow the [installation instructions](../README.md#install). Run the commands from the repository root.
The examples use a fictional `recording.m4a`. Substitute your path, including quotes around spaces.
Start with a new output directory for each distinct recording with the same base name.

```sh
ffprobe -v error -show_entries stream=codec_name,sample_rate,channels:format=duration,size -of default=nw=1 "recording.m4a"
uv run scripts/check_models.py
```

The [model list](https://developers.openai.com/api/reference/resources/models/methods/list) checks
visibility on this account. For upgrades, check the [file transcription guide](https://developers.openai.com/api/docs/guides/speech-to-text),
[audio input support](https://developers.openai.com/api/docs/guides/audio-understanding) and
[retirement dates](https://developers.openai.com/api/docs/deprecations). A newer name alone
doesn't establish better accuracy, timestamp support or speaker labeling.

**Privacy and cost.** Transcription and editing send audio or text to OpenAI using the configured
account. Audio-enabled Responses requests use `store=False`. See the [API data controls](https://developers.openai.com/api/docs/guides/your-data)
and [pricing](https://developers.openai.com/api/docs/pricing). Model prompts, outputs, clips,
metadata, logs and HTML can contain private information. Keep them in the ignored `output/` and
`logs/` folders. The code records hashes of audio payloads in place of base64 in logs. Keep `.env`
private. Check `git status` before committing if you use custom paths or export next to the source.

## 2. Choose one starting point

### Known languages

For example, use the following for Czech and Slovak speakers who also use English. Change the
language codes, vocabulary and speaker context to match what you can actually hear.

```sh
uv run transcribe.py "recording.m4a" --audio-review --languages cs,sk,en --whisper-languages sk --prompt "Spelling hints if spoken: Acme, FooBar" --context "Two voices. The quieter voice speaks mainly Slovak. Both speakers sometimes use English."
```

With the default model list, this example makes eight requests before retries or optional checks.
Six readings feed the merge. Two further calls reconcile and proofread them.

| Pass | Evidence |
|---|---|
| 1–3 | Unprompted `gpt-transcribe`, `whisper-1` and `gpt-4o-transcribe-diarize` supply text, timing and speaker cues. |
| 4 | A second `gpt-transcribe` pass gets the full language list and vocabulary hint. A prompt alone also adds this pass. |
| 5 | One extra `whisper-1` pass uses `sk` and the spelling hint. Each additional code in `--whisper-languages` adds another pass. |
| 6 | `gpt-6.3-astra` listens to the full MP3 with language hints, without seeing the other transcripts. It estimates times and anonymous speaker turns. |
| 7–8 | The same audio-capable model receives the MP3, raw readings and `--context` when merging and again when correcting. The correction must preserve the turn sequence. |

Omit both language flags and the prompt for four automatic readings. Use `--context` for
observations such as a recurring speaker-label change, a quiet first sentence or a doubtful gap.
Avoid supplying a guessed transcript as context. Variants from the same model can share errors.

### Unknown languages or an existing transcript

To inspect an automatic first pass before selecting hints, run the standard recognizers alone.
With empty language and prompt settings in `.env`, this produces three unprompted readings.

```sh
uv run transcribe.py "recording.m4a" --no-merge --no-correct --out output/baseline
uv run transcribe.py "recording.m4a" --audio-review --from-raw output/baseline/recording/raw.json --languages cs,sk,en --whisper-languages sk
```

The second command imports the baseline instead of requesting the automatic passes again.
It adds missing requested hint passes and the direct audio reading. Matching run IDs are reused,
even if the original spelling prompt differed. To retry the same language with a new prompt,
start from the unhinted baseline. Use a fresh `--out` when importing or changing settings.
For older `raw.json` files without a neighboring `audio-review.json`, verify the recording yourself.

### If legacy models aren't available

```sh
uv run transcribe.py "recording.m4a" --audio-review --models gpt-transcribe --out output/current
```

Leave `TRANSCRIBE_WHISPER_LANGUAGES` empty for this command. The direct audio reading supplies
estimated speaker labels and timing. Spot-check them against the recording. Use the same
`--out output/current` with `review.py`.

## 3. Resume and inspect

Audio review saves each successful reading to `raw.json` and the merged draft to `consensus.txt`
before proofreading. Rerun the same command after an interruption. The program checks the source
and MP3 hashes, settings and any imported file hash before reusing completed stages. Treat the
generated files as immutable checkpoints. Use a separate edit file for your changes.

- To stop after all readings, add `--no-merge --no-correct`. To stop after merging, add only
  `--no-correct`. Remove these flags to continue in the same folder.
- `audio-reading.txt` records the direct speaker reading. `raw-review.json` lists speaker counts,
  first and last starts, long intervals and repeated phrases for timed outputs. Plain-text models
  have no timing information.
- For a different merge context, pass the previous `raw.json` via `--from-raw` and a new `--out`.
  Supply the same language settings to reuse the existing variants.
- If an API request fails, inspect the latest local log. An interrupted request may already have
  incurred a charge. An invalid correction never replaces the validated consensus.

## 4. Replay difficult lines

Open `output/recording/review.html` locally. Keep `recording.mp3` next to it. Click a time to
play the line and use **Only flagged lines** to see uncertain words `[?]` and unclear speech `[~]`.
Review the opening, last audible reply, overlaps and changes in voice labels as well.

```sh
uv run review.py "recording.m4a" --flags --changes --clip 0 10
```

This command runs locally. It rebuilds the player and `review.json` from `corrected.txt`, falling
back to `consensus.txt`. It extracts WAVs from the original recording into `clips/`. Line numbers
are one-based. The report lists any line changed by proofreading or the supplied manual review.
Timing checks flag intervals of at least 18 seconds between starts or recording boundaries, and
character sequences of length 2–240 repeated at least four times in succession. These are listening
prompts. Long turns, silence and real disfluencies can all trigger them.

Each selected line gets two seconds of padding on either side, ending at the next distinct
timestamp plus padding, capped at 60 seconds. Repeat `--clip START END` for precise ranges in
seconds, including fractions. To slow a clip down locally, substitute a path from `clips/` in
`ffplay -nodisp -autoexit -af "highpass=f=140,atempo=0.85" "clip.wav"`.

For an **optional paid second listen**, explicitly add `--ask` to the clip selection.

```sh
uv run review.py "recording.m4a" --flags --clip 0 10 --ask --languages cs,sk,en
```

Only the selected clips, their time labels, instructions and optional language hints go to
the model. Withholding the existing transcript reduces the chance of copying a disputed reading.
The model gets at most eight excerpts per request. Compare `spot-checks.txt` with what you hear.
Re-running `--ask` repeats the selected requests and replaces this file. No suggestion is applied
automatically. If the evidence is weak, keep the uncertainty marker.

## 5. Save edits and verify playback

Copy `corrected.txt` to `output/recording/reviewed.txt` and edit that copy. Keep each timestamp,
speaker label and line in place. If a speaker assignment itself needs fixing, revisit the merge
with better context. The first command below records the manual changes in `review.diff`,
refreshes the player and exports `recording.txt` next to the source. It refuses to overwrite an
existing export. Omit `--reviewed …` to export the automatic result, or omit `--export` to
preview further edits. Pass the edited file each time you want it displayed.

```sh
uv run review.py "recording.m4a" --reviewed output/recording/reviewed.txt --export
uv run scripts/check_player.py output/recording/review.html "recording.txt"
```

The optional [Playwright check](https://playwright.dev/python/docs/emulation) uses installed
Chrome, with `--channel msedge` or `--executable "path/to/browser"` as alternatives. The first
`uv` run can download the declared test dependency. The browser runs muted and offline. It compares
every line with the text, toggles the filter, checks viewport width and tests the first and last
play buttons at desktop and phone sizes. Add `--screenshots` for private visual checks.

## Longer recordings

The standard workflow splits large uploads by size. Full audio review also checks the
[20-minute limit](https://developers.openai.com/api/docs/guides/audio-understanding#formats-and-limits)
before making paid calls. The converted MP3 must fit too, including encoder padding.
For long recordings either use standard transcription and `review.py` on selected clips, or
split the source into shorter files before running audio review on each.

```sh
ffmpeg -n -i "recording.m4a" -vn -ac 1 -ar 16000 -c:a pcm_s16le -f segment -segment_time 900 -segment_list "parts.csv" -reset_timestamps 1 "part%03d.wav"
```

Run this in a private, empty folder. The [FFmpeg segment list](https://ffmpeg.org/ffmpeg-formats.html#segment_002c-stream_005fsegment_002c-ssegment)
records actual boundaries. Times and voice letters are local to each part. Check overlaps and
speaker identities by listening before adding offsets or joining transcripts. The script does
not automatically align speakers across files.
