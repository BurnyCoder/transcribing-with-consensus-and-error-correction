# transcribe-consensus

Combine several OpenAI speech-to-text readings into a timestamped transcript, then proofread
likely mishearings. **Audio review** adds a separate listen for speaker turns, checks the merge
and correction against the recording, and builds an offline player with clickable timestamps.

After [installation](#install), run this for a short recording. Replace the sample language codes
or omit both language options for automatic detection.

```sh
uv run transcribe.py "recording.m4a" --audio-review --languages cs,sk,en --whisper-languages sk
uv run review.py "recording.m4a" --flags --changes
```

Open `output/recording/review.html` to listen or `output/recording/corrected.txt` to read.
`[?]` marks a doubtful word and `[~]` marks unclear speech. The first command makes paid API
requests. The second runs locally and extracts review clips. See the [complete guide](docs/audio-review.md)
for checkpoints, model availability, optional clip checks, manual edits and safe text export.

| Workflow | Choose it when | Audio handling |
|---|---|---|
| Standard · `uv run transcribe.py "recording.m4a"` | You want the original workflow or have a long recording | Speech models receive the recording. Editing uses the raw text and timing. |
| `--audio-review` | You want to check overlaps, mixed languages or quiet speech | [GPT-6.3 Astra](https://developers.openai.com/api/docs/guides/audio-understanding) also receives the MP3 for a speaker reading, merge and correction. Limit of 20 minutes per recording. |
| `uv run review.py "recording.m4a"` | You have a timestamped result already | Validates and rebuilds the player locally. Only `--ask` submits selected clips to the API. |

## Why

A single speech-to-text model makes idiosyncratic mistakes, especially on noisy, multi-speaker or
multi-language recordings. Running several models (and the same model with different language
hints) provides alternatives that can share errors. The editor uses context to resolve disagreements
and marks uncertainty. A repeated mistake can survive both passes. Check important wording and names
against the audio.

## Standard workflow

| Phase | Module | What happens |
|---|---|---|
| 1. Audio | `audio.py` | ffmpeg extracts mono 16 kHz 64 kbps mp3. If it exceeds OpenAI's 25 MB upload limit it is split into time segments and each segment's real duration becomes the timestamp offset for later phases. |
| 2. Speech-to-text | `stt.py` | Every requested model is run, and parameters are sent only when the model supports them. [`gpt-transcribe`](https://developers.openai.com/api/docs/models/gpt-transcribe), OpenAI's recommended file-transcription model, returns text only. It takes every language hint at once as a `languages` list, so it runs once. `whisper-1` returns segment timestamps (`verbose_json`) and runs once per language hint. `gpt-4o-transcribe-diarize` returns speaker-labelled segments (`diarized_json`) and runs once, because it accepts no language. With no hints, every model runs once with auto-detect. |
| 3. Consensus | `merge.py` | All transcripts are sent in one request to a chat model (default `gpt-6-astra`) through the Responses API with fixed, content-agnostic editing rules. The model outputs `[m:ss] SPEAKER: text` lines, marking uncertain words with `[?]` and unintelligible passages with `[~]`. |
| 4. Correction | `correct.py` | A second request (default `gpt-6-astra`) receives the consensus plus every raw transcript as alternative readings ([N-best-style input](https://arxiv.org/abs/2309.15701)). It fixes words that make no sense in context where a similar-sounding alternative does (misheard words, word boundaries, names, wrong-language recognition in code-switched speech). It must keep lines, timestamps, speakers, fillers and dialect unchanged and mark unsure fixes with `[?]`. Every change is written to `corrections.diff`. |

The [standard launcher](src/transcribe_consensus/__init__.py) writes these results after the requested
stages finish. The [audio review workflow](src/transcribe_consensus/audio_review.py) checkpoints each
recognizer and the merge before the next request.

## Architecture

```mermaid
flowchart LR
    IN[video / audio file] --> A[audio.py<br/>ffmpeg extract + split]
    A --> C1[chunk 1 + offset 0s]
    A --> C2[chunk N + offset]
    C1 & C2 --> S[stt.py<br/>per model x language hints]
    S --> G[gpt-transcribe<br/>text]
    S --> W[whisper-1<br/>timestamps]
    S --> D[gpt-4o-transcribe-diarize<br/>speakers]
    W & G & D --> R[raw.json + one .txt per run]
    A -. audio review .-> V[GPT-6.3 Astra voice reading]
    V --> R
    R --> M[merge.py<br/>chat model, Responses API]
    A -. audio review .-> M
    M --> CON[consensus.txt]
    CON --> X[correct.py<br/>chat model + raw readings]
    R --> X
    A -. audio review .-> X
    X --> OUT[corrected.txt + corrections.diff]
    OUT --> P[review.py<br/>player, reports and clips]
    IN --> P
    L[log.py] -.->|full prompts and outputs| LOG[logs/transcribe_TIMESTAMP.log]
```

## Install

Install [uv](https://docs.astral.sh/uv/) and put [FFmpeg and ffprobe](https://ffmpeg.org/download.html)
on `PATH`. The project uses Python 3.12 or newer. Transcription and optional API clip checks require
an OpenAI API key. Reviewing saved transcripts locally requires no key.

```bash
git clone https://github.com/BurnyCoder/transcribing-with-consensus-and-error-correction.git
cd transcribing-with-consensus-and-error-correction
uv sync --locked
```

For a new checkout, copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Keep recordings, private
prompts, transcripts, screenshots and logs out of Git. The default `output/` and `logs/` are ignored.

## Use

```bash
# defaults: gpt-transcribe + whisper-1 + gpt-4o-transcribe-diarize, language auto-detect,
# gpt-6-astra merge, gpt-6-astra correction
uv run transcribe.py recording.mp4

# hint languages (whisper-1 runs once per language, gpt-transcribe once with all of them),
# give the speech-to-text models spelling hints and the merge/correction models context
uv run transcribe.py recording.mp4 --languages cs,sk \
    --prompt "Names and jargon that appear: Acme, FooBar" \
    --context "Two engineers discussing a deployment"

# choose models, skip the merge and the correction, change output directory
uv run transcribe.py recording.mp4 --models gpt-transcribe,whisper-1 --no-merge --no-correct --out output/raw

# re-run only merge + correction with other chat models, reusing the saved raw transcripts
uv run transcribe.py recording.mp4 --from-raw output/recording/raw.json --merge-model gpt-6.1-sol --correct-model gpt-6.1-sol
```

See [`.env.example`](.env.example) for supported defaults and `--help` on either script for CLI options.
`--audio-review` and `--ask` are explicit command-line choices.
The installed commands are `transcribe-consensus` and `transcribe-review`.

## What you get

Running on `recording.mp4` produces:

```
output/recording/
  recording.mp3                    # extracted audio (and recording.partNNN.mp3 if split)
  gpt-transcribe.txt               # one file per model run, e.g. gpt-transcribe[cs,sk].txt, whisper-1[cs].txt with hints
  whisper-1.txt
  gpt-4o-transcribe-diarize.txt
  raw.json                         # all runs with segments, timestamps, speakers; input for --from-raw
  consensus.txt                    # the merged transcript
  corrected.txt                    # the proofread transcript (printed to the terminal as well)
  corrections.diff                 # unified diff from consensus to correction
logs/transcribe_YYYYMMDD_HHMMSS.log  # timestamped log with every request, full prompt and full output
```

Data flow at run time: the log first reports the number of audio chunks, then for each model run
the request parameters, per-chunk character and segment counts and the complete transcript, then the
complete merge instructions, input and output, and finally the complete correction instructions,
input and output.

## Tests

```bash
uv run pytest
```

Tests use synthetic FFmpeg audio, fake clients and a local mock transport for the SDK.
They cover interruption and recovery, extra language passes, invalid timestamps, speaker changes,
HTML escaping, clip selection and export protection. See the [optional browser check](docs/audio-review.md#5-save-edits-and-verify-playback).

## Limits and notes

- Each speech run makes one call per chunk. The optional audio workflow adds full-recording
  requests and can cost more. See the [example request breakdown](docs/audio-review.md#known-languages).
- `gpt-4o-transcribe-diarize` ignores `--prompt` and `--languages` because the API does not accept them for that model.
- Among the file transcription models here, `whisper-1` and the diarization model supply timing.
  Only the diarization model supplies native speaker labels. The audio review model estimates both
  directly from the recording. Check them against the audio.
- The [deprecation schedule](https://developers.openai.com/api/docs/deprecations) lists February 26, 2027
  for Whisper and the GPT-4o speech recognition models. If they are unavailable, explicitly select
  [the workflow without those models](docs/audio-review.md#if-legacy-models-arent-available).
- The correction step can still change a correct word. Review `corrections.diff`, and treat fixes marked `[?]` as guesses.

## Sources

- OpenAI speech-to-text guide: https://developers.openai.com/api/docs/guides/speech-to-text
- `gpt-transcribe` model page: https://developers.openai.com/api/docs/models/gpt-transcribe
- `gpt-6-astra` model page: https://developers.openai.com/api/docs/models/gpt-6-astra
- Transcription model deprecations: https://developers.openai.com/api/docs/deprecations#2026-08-26-transcription-models
- Audio transcription API reference: https://platform.openai.com/docs/api-reference/audio/createTranscription
- LLM ASR error correction from N-best hypotheses: Chen et al., HyPoradise (NeurIPS 2023), https://arxiv.org/abs/2309.15701; Ma et al., Can Generative LLMs Perform ASR Error Correction?, https://arxiv.org/abs/2307.04172
- Responses API reference: https://platform.openai.com/docs/api-reference/responses/create
- ffmpeg segment muxer: https://ffmpeg.org/ffmpeg-formats.html#segment_002c-stream_005fsegment_002c-ssegment
- openai-python SDK: https://github.com/openai/openai-python

See `AGENTS.md` for a contributor-oriented map of the code and `docs/` for design notes.
