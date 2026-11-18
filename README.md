# Optimized Arabic Dialect Detector (`gemini-3.8-flash` + `FFmpeg` + `VAD` + `yt-dlp` + `Streamlit`)

A high-performance, incremental Arabic dialect detection system in Python powered by **Gemini 3.8 Flash** (`gemini-3.8-flash`), **`yt-dlp`**, **`FFmpeg`**, and **Voice Activity Detection (VAD)**.

---

## Performance Investigation & Optimizations

| Bottleneck Identified | Optimization Implemented |
| :--- | :--- |
| **1. `gemini-3.8-flash` Default Medium Thinking Latency** | Configured `generation_config={"thinking_level": "low"}` + concise acoustic system instruction + configurable per-request `timeout` and bounded exponential backoff retries. |
| **2. Processing Entire Video / Silent Segments** | Added **Quick Detection Mode (Default)** with vectorized NumPy **Voice Activity Detection (VAD)** (`compute_vad_frame_mask`) that finds speech-rich 12s windows across early/middle/late parts of the video, displays the first result immediately, and **stops early** when consistent linguistic evidence is found. |
| **3. Redundant FFmpeg Spawns & Temp Files** | Replaced multi-file disk splitting with a **single-pass FFmpeg normalization** (`normalize_audio_to_pcm16_ffmpeg` -> `16kHz` mono PCM in memory), unlinking the raw download immediately and slicing WAV chunks in RAM. |
| **4. Sequential Full-Video Processing** | Added **Full Analysis Mode** with controlled parallel Gemini requests (`ThreadPoolExecutor` + `RateLimiter`) and `as_completed` streaming, plus automatic 0ms VAD skipping of silent chunks. |
| **5. High-Bitrate Full-Track Downloads** | Configured `yt-dlp` to select compact audio-only streams (`abr<=96`, `m4a`/`webm`), with `concurrent_fragment_downloads=4` and automatic download range capping in Quick Detection Mode. |

---

## Modes of Operation

### ⚡ 1. Quick Detection Mode (Default)
- Uses **Voice Activity Detection (VAD)** to measure active speech energy and zero-crossing rates across 30ms frames.
- Selects up to 3 short (`12s`) speech-rich samples from distinct temporal zones (`early`, `middle`, `late`).
- Displays the first dialect verdict **immediately** after Sample #1 completes.
- **Early Stopping**: Stops automatically after Sample #1 if confidence $\ge 85\%$ with $\ge 2$ diagnostic phonetic/lexical markers, or after 2 samples agree on the same dialect with average confidence $\ge 75\%$.

### 📊 2. Full Analysis Mode
- Slices the complete selected duration into timestamped chunks (`20–60s`).
- Executes **controlled parallel Gemini requests** (`max_concurrency=3` default) with rate limiting.
- Streams partial results to the Streamlit UI and CLI as each request finishes.
- Aggregates predictions weighted by **valid Arabic speech duration** (`speech_duration_sec * confidence`) and flags **Mixed Dialects** and speaker changes.

---

## Running the Streamlit Web UI

```powershell
python -m streamlit run streamlit_app.py
```
*(Or `python detect_dialect.py --web`)*

### Streamlit UI Features
- **Quick Detection** & **Full Analysis** mode selector.
- **3 Separate Progress Bars**:
  1. `Audio Retrieval (yt-dlp)` with elapsed `ms`
  2. `FFmpeg Normalization & VAD` with elapsed `ms`
  3. `Gemini 3.8 Flash Analysis` with `Completed Segments (k/N)` and elapsed seconds
- **🛑 Cancel Analysis** button that halts pending requests and cleans up temporary files.
- **Explicit Status Badges**: `Detected`, `Mixed Dialects`, `No Arabic Speech`, `Insufficient Evidence`, and `Unknown`.
- **⏱️ Performance Telemetry & Bottleneck Diagnosis**: Expander showing exact timings for `yt-dlp`, `FFmpeg`, `VAD`, `Time to 1st Result`, `Gemini API`, and `UI updates`.

---

## CLI Usage

```powershell
# Verify gemini-3.8-flash availability and round-trip API latency:
python detect_dialect.py --verify-model

# Quick Detection Mode (Default — VAD + Early Stop):
python detect_dialect.py "https://www.youtube.com/watch?v=VIDEO_ID"

# Full Analysis Mode with 3 parallel workers:
python detect_dialect.py "https://www.youtube.com/watch?v=VIDEO_ID" --detection-mode full --chunk-size 40 --concurrency 3

# Run automated test suite:
python -m pytest -v
```
