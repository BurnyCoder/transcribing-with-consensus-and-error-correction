# AGENTS.md

Guidance for people and coding agents working on this repo. Usage and methodology live in
`README.md`; do not duplicate them here.

## Layout

```
transcribe.py                      launcher: `uv run transcribe.py <file>`
review.py                          offline review and export, optional paid clip checks
src/transcribe_consensus/
  __init__.py                      CLI parsing and standard phase orchestration
  artifacts.py                     atomic output writes, hashes, diffs and raw.json reload
  audio_review.py                  resumable audio-enabled workflow and extra language passes
  turns.py                         turn parsing, time checks and comparison of speaker sequences
  player.py, player.html           escaped HTML and local audio playback
  review.py                        metadata, selected clips, accepted edits and safe export
  audio.py                         phase 1: ffmpeg extraction, size check, segment splitting, offsets
  stt.py                           phase 2: model capability table, language-hint runs, API calls, Transcript/Segment types
  merge.py                         phase 3: consensus instructions, prompt builder, shared logged Responses API call
  correct.py                       phase 4: proofreading instructions for likely mistranscriptions
  log.py                           shared timestamped logger (terminal + logs/<timestamp>.log)
tests/                             offline tests with synthetic audio and fake API responses
scripts/check_player.py            optional muted Playwright test against a saved transcript
scripts/check_models.py            account model lookup without a recording
docs/audio-review.md               reproducing audio review, interrupted runs and clip checks
docs/design.md                     design decisions and trade-offs
.env.example                       every TRANSCRIBE_* setting with a comment
```

## Conventions

- Keep phases pure functions that take a client/paths and return data; only `main()` touches argv, `.env` and stdout.
- Adding a model means one `ModelSpec` row in `stt.py`. Set `language`/`prompt` to `False` if the API rejects those parameters for it, `languages=True` if it takes a language list, and put required extra kwargs in `extra`.
- The merge and correction instructions must stay content-agnostic. Domain hints belong in `--prompt` (speech-to-text) and `--context` (merge and correction), never in code.
- Log full text prompts, usage when returned, and text outputs through the `transcribe` logger. Identify inline media by label and SHA-256. Keep base64 and credentials out of logs.
- Keep `--audio-review` and `--ask` explicit. Tests must never send real audio or rely on API credentials.
- Use synthetic fixtures only. Do not commit transcript excerpts, private vocabulary, filenames, logs or player screenshots.
- `output/`, `logs/`, `.env` and media files are git-ignored. Never commit a key.

## Working on it

```bash
uv sync
uv run pytest                      # must stay green and offline
uv run transcribe.py sample.mp4    # end-to-end check needs OPENAI_API_KEY in .env
```

Use a feature branch and a pull request per change.
