# Design notes

## Why several models instead of one

An informal check on a bilingual screen recording motivated the original workflow.
`gpt-4o-transcribe` omitted some speech, `whisper-1` retained some of those lines and the
diarization model provided speaker cues. These observations lack a reference transcript
and an error-rate comparison. The readers can make the same mistakes, especially when
two readings use the same recognizer with different hints.

## Why gpt-transcribe plus two deprecated models

OpenAI's [speech-to-text guide](https://developers.openai.com/api/docs/guides/speech-to-text)
recommends `gpt-transcribe` for recorded speech. The [deprecations page](https://developers.openai.com/api/docs/deprecations)
schedules Whisper and GPT-4o file transcription models for shutdown on 2027-02-26. `gpt-transcribe` returns
text only. `whisper-1` is still the only documented source of segment timestamps, and
`gpt-4o-transcribe-diarize` the only documented source of speaker labels. The default set therefore
pairs the newest text model with the two models that carry structure. `gpt-4o-transcribe` was
dropped from the defaults because its deprecation entry names `gpt-transcribe` as its replacement.

## How language hints become runs

For recordings that switch languages, separate Whisper runs can yield alternative spellings.
An incorrect language hint can also distort speech in another language.
`gpt-transcribe` instead takes a `languages` list and must not also receive `language`, so it gets
every hint in one run. Models that accept no language (the diarize model) run once.
`stt.language_runs` encodes this rule for standard mode. In audio review, `audio_review._readings`
keeps unprompted baselines and schedules extra hinted passes only for the selected languages.

## Why a separate correction phase

The merge chooses between readings, but it keeps errors that all models share and those it cannot
resolve, such as a similar-sounding wrong word that makes no sense in context. A second pass that
reads the whole consensus for meaning can catch those. The pass gets the raw transcripts as
alternative readings because work on LLM ASR error correction uses N-best hypotheses as input
rather than a single transcript (HyPoradise, https://arxiv.org/abs/2309.15701; Ma et al.,
https://arxiv.org/abs/2307.04172). Two rules limit the risk of rewriting correct speech: lines,
timestamps and speakers must stay unchanged, and spoken style (fillers, dialect, code-switching)
must not be polished. Because the line structure is fixed, a line-level `difflib` diff of consensus
to corrected text is a complete audit trail of the changes.

## Why listen again

The [OpenAI diarization example](https://developers.openai.com/cookbook/examples/audio/diarization/audio_understanding_diarization)
illustrates drafting turns and replaying difficult spans. Audio review gives the model the
recording without earlier drafts for its first listen. Subsequent requests include the full
audio and alternative readings. Separate clip checks omit previous guesses. This provides a way
to investigate mishearings even if every text draft omitted the same quiet utterance.
Errors across these calls may be correlated. The editor and proofreader use the same model.

The parser checks chronological order, time bounds and the sequence of speaker labels and
timestamps across correction and review. Two people can start speaking within the same second.
These checks cannot establish whether the voices were assigned correctly, whether the words
are right or whether a sentence was omitted. The [review guide](audio-review.md) describes the
listening checks, cost and scope of the different workflows.

## Why the Responses API for the merge

The [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)
supports text and [inline audio](https://developers.openai.com/api/docs/guides/audio-understanding).
The merge and correction use one request each, with all transcripts inline. Standard mode
uses the original text-only editing settings. Audio review selects the audio-capable model.

## Why ffmpeg segmenting rather than server-side chunking

Only the diarize model exposes `chunking_strategy`, and the 25 MB upload limit applies regardless.
Stream-copy segmenting is fast, and measuring each part's real duration with ffprobe keeps
timestamps aligned when they are stitched back together.

## Trade-offs

- Sequential API calls keep the code simple; parallelising per model would cut wall time.
- In standard mode the editor needs timing from `whisper-1` or the diarization model.
  The audio review workflow also has estimated times from a direct listen.
- The merge and correction are single LLM calls. For very long recordings a windowed merge would be needed.
- The correction step has no ground-truth evaluation in this repo. Its value on a given recording
  can only be judged by reviewing `corrections.diff` against the audio.
