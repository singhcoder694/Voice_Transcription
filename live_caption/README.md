# Live Caption (Whisper-only)

Real-time microphone transcription with the DHH-style subtitle band
from `dhh-assistive-subtitles-ui`. The pipeline is now **Whisper-only**
with an energy-based VAD that segments the mic stream into phrases:

- An RMS gate watches the microphone in real time.
- When you start speaking, the band shows a red "Listening..." pulse
  and audio is buffered into a phrase.
- The moment you pause briefly, the buffered phrase is handed to a
  background Whisper worker. The band switches to a yellow
  "Transcribing..." spinner.
- When Whisper finishes, the new line appears in the band. If you've
  already started another phrase, the indicator flips straight back to
  "Listening...".

The status indicator means you always know what the system is doing -
no more wondering whether the silence is the model thinking or just
the mic being broken.

## Quickstart

From the repository root:

```bash
source .venv/bin/activate
pip install -r live_caption/requirements.txt
streamlit run live_caption/app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), allow
the browser microphone permission, and press **START** on the mic
widget.

The first start downloads the `faster-whisper` model selected in the
sidebar (`tiny.en` by default, ~75 MB) into `~/.cache/huggingface/`.
Subsequent runs reuse the cached copy.

## Status indicator

The pill in the top-right corner of the caption band reports the
pipeline state every ~150 ms:

| Badge | Meaning |
|-------|---------|
| `Ready` (gray) | No speech detected, no jobs in flight. |
| `Listening Xs` (red pulse) | The energy gate is open. Audio is being buffered into the current phrase; the X.Xs shows how long the phrase has been recorded. |
| `Transcribing` (yellow spinner) | One or more phrases are queued in the Whisper worker. If there is more than one phrase in flight, the badge shows `Transcribing (x2)` etc. |

The placeholder line inside the band echoes the same state with
animated bars (Listening) or bouncing dots (Transcribing) so it stays
visible at projector distance.

## Speech-detection knobs

The sidebar exposes the VAD thresholds under **Speech detection
(advanced)**:

- **Speech-on RMS threshold** - raise it if quiet background noise
  keeps triggering "Listening", lower it if soft speech gets ignored.
- **Silence RMS threshold** - the floor below which the gate considers
  the audio silent. Hysteresis between the two thresholds prevents the
  gate chattering on borderline frames.
- **Silence to end phrase (seconds)** - how long the audio has to stay
  below the silence threshold before the current phrase is finalised
  and sent to Whisper.

## Comparison toggle (hidden by default)

The sidebar's **Comparison** expander has a **Show Whisper benchmark**
checkbox. It's off by default. When enabled, the same microphone audio
also feeds a second Whisper pipeline that uses fixed-size windows
(default 5 s) instead of VAD-based segmentation. Use it to check
whether the live VAD is chopping your phrases at unhelpful spots.

## What's next

The natural next step is the math-conversion layer: pipe each
finalised caption through `normalize_spoken_math` so phrases like
"x sub i" come out as `x_i`. The hook lives in
`live_caption/src/audio_capture.py` inside
`WhisperLivePipeline._apply_transcription` - it's a single function
call away.
