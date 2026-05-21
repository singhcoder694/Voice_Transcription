# Voice Transcription — Live Caption

Real-time speech-to-text captioning powered by [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper).
A Streamlit web UI streams audio from your browser's microphone, an
energy-based VAD slices it into phrases the moment you pause, and
Whisper transcribes each phrase in the background. The caption band
shows the result with a typewriter reveal so it feels live.

Everything runs **locally on CPU**. No API keys, no cloud calls, no
data leaves your machine. Pre-downloaded Whisper models live in
`models/` so the app starts instantly.

---

## 1. What you need

| Requirement | Notes |
| --- | --- |
| **OS** | Linux, macOS, or Windows (via WSL2 for the cleanest path) |
| **Python 3.11 or 3.12** | The project is developed against 3.12. Check with `python3 --version`. |
| **`ffmpeg`** | Used by `av` / `streamlit-webrtc` to decode browser audio. Linux: `sudo apt install ffmpeg`. macOS: `brew install ffmpeg`. |
| **A working microphone** | Built-in laptop mic is fine. |
| **~3 GB free disk** | For the Python virtual env (~1 GB), the `base.en` Whisper model (~150 MB), and HuggingFace's metadata. |
| **~4 GB RAM** | Comfortable headroom for `base.en`. Bigger models (`medium.en`) want ~6 GB. |
| **Browser** | Chrome / Edge / Brave / Firefox. Safari works but is finicky with WebRTC. |

---

## 2. Get the code

```bash
git clone <repo-url> Voice_Transcription
cd Voice_Transcription
```

---

## 3. One-time setup

### 3a. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
# or .venv\Scripts\activate         # Windows PowerShell
```

### 3b. Install dependencies

```bash
pip install --upgrade pip
pip install -r live_caption/requirements.txt
```

This installs Streamlit, `streamlit-webrtc`, `faster-whisper`, `numpy`,
and `av`. First install takes a few minutes — `faster-whisper` pulls in
`ctranslate2` (the inference engine) which is a chunky native wheel.

### 3c. Pre-download the Whisper model

Don't skip this. Without it, the *first phrase you speak* in the app
will trigger a ~150 MB download and the UI will appear frozen for a
minute or two. Pre-downloading once now means every subsequent run
starts instantly.

```bash
python scripts/download_whisper_models.py base.en
```

`base.en` is the recommended default — best accuracy-to-speed ratio for
CPU. If you have more RAM and don't mind ~3× slower transcription, also
grab `medium.en`:

```bash
python scripts/download_whisper_models.py base.en medium.en
```

Models land in `models/<name>/`. Want to put them somewhere else (e.g.
a shared cache)? Set `LIVE_CAPTION_MODELS_DIR=/path/to/dir` in your env.

---

## 4. Run the app

```bash
streamlit run live_caption/app.py
```

Streamlit prints:

```
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

Open that URL in Chrome/Edge:

1. Click **START** on the Microphone widget.
2. Allow the browser's mic permission prompt.
3. Speak normally. Pause briefly between sentences — that's the signal
   the app uses to flush each phrase to Whisper.
4. The caption band fills in with a typewriter effect.

In the sidebar you can:

- **Style** — font size, colors, position, max lines on screen.
- **Whisper engine** — pick a different model size (must be
  pre-downloaded). A green message confirms a local model; an info
  message warns you'll trigger a network download on first use.
- **Speech detection** — VAD thresholds. Defaults work for most rooms;
  only touch these if quiet background noise keeps opening the gate or
  soft speech gets ignored.

---

## 5. Sharing the app on a public URL (optional)

If you want to send a colleague / committee a link to test the running
app without installing it themselves:

### 5a. Install Cloudflare's tunnel CLI (one-time)

```bash
# Ubuntu/Debian
sudo apt install -y cloudflared
# or
curl -L -o /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i /tmp/cloudflared.deb
```

### 5b. Run Streamlit with proxy-friendly flags (terminal 1)

```bash
streamlit run live_caption/app.py \
    --server.address 0.0.0.0 \
    --server.port 8501 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --server.enableWebsocketCompression false \
    --browser.gatherUsageStats false
```

The CORS / XSRF flags are required for cross-origin WebSocket through
the tunnel; the websocket-compression flag avoids `permessage-deflate`
issues with the proxy.

### 5c. Open the tunnel (terminal 2)

```bash
cloudflared tunnel --url http://localhost:8501
```

Look for the banner that says
`Your quick Tunnel has been created! Visit it at:` and use the
`https://*.trycloudflare.com` URL it prints. Send that to your
colleague.

> Notes:
> - The URL is unguessable but **public** — anyone with the link can
>   reach the app. Only DM it; never post it.
> - Your laptop must stay awake and online while the tunnel is up.
> - The URL changes each restart. For a stable URL, register a free
>   Cloudflare account and create a named tunnel.
> - Required for WebRTC: the browser allows microphone access only on
>   `https://` or `localhost` origins. The tunnel gives you HTTPS
>   automatically.

---

## 6. Project layout

```
Voice_Transcription/
├── live_caption/                 # Main Streamlit app
│   ├── app.py                    # UI + Streamlit entrypoint
│   ├── src/
│   │   ├── audio_capture.py      # WebRTC frame intake + VAD + worker pool
│   │   ├── stt_engine.py         # faster-whisper wrapper
│   │   ├── subtitle_renderer.py  # caption band HTML/CSS
│   │   ├── config.py             # all tunable constants
│   │   └── whisper_benchmark.py  # optional fixed-window reference pipeline
│   └── requirements.txt
├── scripts/
│   ├── download_whisper_models.py    # pre-download Whisper into models/
│   └── transcribe_final_symbols.py   # offline file transcription helper
├── models/                       # pre-downloaded Whisper weights (gitignored)
├── outputs/                      # transcripts written by offline scripts
└── README.md
```

---

## 7. Common knobs

All defaults live in `live_caption/src/config.py`. The ones you might
actually want to touch:

| Constant | Default | Description |
| --- | --- | --- |
| `DEFAULT_STT_MODEL` | `"base.en"` | Model picked at startup. Override per-run in the sidebar. |
| `STT_COMPUTE_TYPE` | `"int8_float32"` | Inference precision. `int8` is faster, `float32` more accurate. Override via `LIVE_CAPTION_COMPUTE_TYPE=int8`. |
| `STT_FINAL_BEAM_SIZE` | `8` | Beam search width for the canonical transcription. Lower for speed. |
| `VAD_SILENCE_DURATION_SECONDS` | `0.9` | How long a pause has to be before a phrase is flushed to Whisper. Lower for snappier captions, higher for cleaner sentence boundaries. |
| `VAD_MAX_PHRASE_SECONDS` | `18.0` | Force-flush a phrase that runs this long without a pause. |
| `CAPTION_REFRESH_SECONDS` | `0.25` | UI repaint cadence. Through localhost you can drop to `0.1`; through a tunnel/proxy keep ≥ `0.2`. |
| `CAPTION_TYPING_CHARS_PER_SECOND` | `32` | Typewriter reveal speed. |

---

## 8. Troubleshooting

### "Microphone stream is stopped. Press START and allow mic access."

The browser blocked or hasn't been granted mic permission. Click the
🚫 mic icon in the address bar and allow the site.

### Captions never appear, but mic frames are counting up in Diagnostics

Most likely the audio is too quiet — Whisper's VAD treats the
signal as noise. Check the "Mic level" progress bar at the bottom of
Diagnostics: peak should hit at least ~0.1 when you speak. If it
doesn't, raise OS input volume or move closer to the mic.

### Accuracy is bad

In order of impact:

1. Pick a bigger model in the sidebar (`small.en` → `medium.en`).
   Remember to pre-download it first with the script.
2. Check that browser noise suppression / AGC isn't fighting Whisper.
   This is already disabled in code (`media_stream_constraints` in
   `app.py`).
3. Speak at a normal indoor voice with the mic ~30 cm away. Whisper
   handles accents well but struggles with whispering.

### `Bad delta path index ...` errors in the browser console when running through a tunnel

Increase `CAPTION_REFRESH_SECONDS` in `live_caption/src/config.py`
(e.g. from `0.25` to `0.4`). Tunnel adds round-trip latency and the
delta reconciler needs more breathing room.

### "Fragment with id ... does not exist anymore" warnings in the terminal

Harmless — happens when an auto-refresh tick lands during a full-app
rerun. They're filtered from logs in `app.py` via
`_install_log_filters`, but a few may still leak through Streamlit's
direct stdout writes.

### First start hangs for a long time

You skipped step 3c. The app is downloading the Whisper model on
first use. Either let it finish (watch the terminal for a progress
bar) or `Ctrl+C` and run `python scripts/download_whisper_models.py
base.en` first.

---

## 9. Stopping everything

```bash
# Streamlit
Ctrl+C in the streamlit terminal

# Tunnel
Ctrl+C in the cloudflared terminal
```

The Python venv can be deactivated with `deactivate`. The `models/`
directory is safe to keep between sessions — that's the whole point of
pre-downloading.
