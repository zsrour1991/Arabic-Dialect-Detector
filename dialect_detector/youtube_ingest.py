"""
YouTube URL normalization, adaptive processing mode selection (Static vs. Agentic),
timestamp clipping, and optional yt-dlp audio extraction fallback.
"""

import base64
import mimetypes
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse


YOUTUBE_ID_REGEX = re.compile(r"^[a-zA-Z0-9_-]{11}$")


@dataclass
class YouTubeMediaSpec:
    original_url: str
    canonical_url: str
    video_id: str
    processing_mode: str  # "static" or "agentic"
    start_offset: Optional[int] = None
    end_offset: Optional[int] = None
    duration_seconds: Optional[int] = None
    ingestion_method: str = "native_youtube_uri"  # "native_youtube_uri" or "audio_fallback"


def extract_youtube_id_and_start(url: str) -> Tuple[str, Optional[int]]:
    """
    Extracts the 11-character YouTube video ID and optional URL start timestamp (?t= / &start=)
    from standard watch URLs, youtu.be short links, Shorts, Live, or Embed URLs.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("YouTube URL cannot be empty.")

    if YOUTUBE_ID_REGEX.match(raw):
        return raw, None

    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    query = parse_qs(parsed.query)

    video_id: Optional[str] = None

    if host in ("youtu.be", "www.youtu.be"):
        candidate = parsed.path.lstrip("/").split("/")[0]
        if YOUTUBE_ID_REGEX.match(candidate):
            video_id = candidate
    elif host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
        path_parts = [p for p in parsed.path.split("/") if p]
        if parsed.path == "/watch" or "v" in query:
            v_param = query.get("v", [None])[0]
            if v_param and YOUTUBE_ID_REGEX.match(v_param):
                video_id = v_param
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "embed", "live", "v"):
            candidate = path_parts[1]
            if YOUTUBE_ID_REGEX.match(candidate):
                video_id = candidate

    if not video_id:
        raise ValueError(
            f"Invalid YouTube URL: '{url}'. Expected a link like https://www.youtube.com/watch?v=VIDEO_ID or https://youtu.be/VIDEO_ID."
        )

    # Check if URL carries a ?t= or ?start= parameter
    url_start: Optional[int] = None
    t_val = query.get("t", query.get("start", [None]))[0]
    if t_val:
        try:
            url_start = parse_timestamp_to_seconds(t_val)
        except ValueError:
            url_start = None

    return video_id, url_start


def parse_timestamp_to_seconds(value: Optional[str | int]) -> Optional[int]:
    """
    Converts a timestamp string ('90', '01:30', '01:02:15', '1m30s') or int into integer seconds.
    """
    if value is None:
        return None
    if isinstance(value, int):
        if value < 0:
            raise ValueError("Timestamp cannot be negative.")
        return value

    text = str(value).strip().lower()
    if not text:
        return None

    # Handle 1h2m3s / 90s format
    hms_match = re.match(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$", text)
    if hms_match and any(hms_match.groups()):
        h = int(hms_match.group(1) or 0)
        m = int(hms_match.group(2) or 0)
        s = int(hms_match.group(3) or 0)
        return h * 3600 + m * 60 + s

    # Handle MM:SS or HH:MM:SS
    if ":" in text:
        parts = text.split(":")
        if len(parts) == 2:
            m, s = int(parts[0]), int(parts[1])
            return m * 60 + s
        elif len(parts) == 3:
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
            return h * 3600 + m * 60 + s
        raise ValueError(f"Invalid timestamp format: '{value}'. Use MM:SS or HH:MM:SS.")

    raise ValueError(f"Invalid timestamp format: '{value}'. Use seconds (e.g. 90) or MM:SS (e.g. 01:30).")


def format_seconds_to_mmss(seconds: Optional[int]) -> Optional[str]:
    """Formats seconds into MM:SS or HH:MM:SS."""
    if seconds is None:
        return None
    if seconds >= 3600:
        h = seconds // 3600
        rem = seconds % 3600
        return f"{h:02d}:{rem // 60:02d}:{rem % 60:02d}"
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def probe_youtube_duration_seconds(canonical_url: str) -> Optional[int]:
    """
    Optionally probes video duration (in seconds) using yt-dlp without downloading media.
    Returns None if probing fails or times out so native Gemini ingestion proceeds smoothly.
    """
    try:
        import yt_dlp  # type: ignore

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": True,
            "socket_timeout": 6,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
            if isinstance(info, dict) and info.get("duration"):
                return int(info["duration"])
    except Exception:
        return None
    return None


def resolve_youtube_media_spec(
    url: str,
    processing_mode: str = "auto",
    start_time: Optional[str | int] = None,
    end_time: Optional[str | int] = None,
    probe_duration: bool = False,
) -> YouTubeMediaSpec:
    """
    Normalizes the YouTube URL and selects the optimal Gemini 3.8 Flash video processing mode:
    - If start_time or end_time clipping is specified: uses 'static' mode with start_offset/end_offset
      (per Gemini API docs, clipping intervals require static mode).
    - If processing_mode == 'agentic': uses 'agentic' mode (dynamic timeline exploration).
    - If processing_mode == 'static': uses 'static' mode (1 FPS full pass).
    - If processing_mode == 'auto': uses 'agentic' if duration is known to be >= 300s (5 minutes),
      otherwise defaults to 'static'.
    """
    video_id, url_start = extract_youtube_id_and_start(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    start_sec = parse_timestamp_to_seconds(start_time)
    if start_sec is None and url_start is not None:
        start_sec = url_start
    end_sec = parse_timestamp_to_seconds(end_time)

    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise ValueError(
            f"end_time ({end_sec}s) must be greater than start_time ({start_sec}s)."
        )

    duration_sec: Optional[int] = None
    mode = (processing_mode or "auto").strip().lower()
    if mode not in ("auto", "static", "agentic"):
        raise ValueError(f"Unsupported processing_mode '{processing_mode}'. Choose 'auto', 'static', or 'agentic'.")

    # Clipping intervals in Gemini API are supported in static mode
    if start_sec is not None or end_sec is not None:
        resolved_mode = "static"
    elif mode in ("static", "agentic"):
        resolved_mode = mode
    else:
        if probe_duration:
            duration_sec = probe_youtube_duration_seconds(canonical_url)
        if duration_sec is not None and duration_sec >= 300:
            resolved_mode = "agentic"
        else:
            resolved_mode = "static"

    return YouTubeMediaSpec(
        original_url=url,
        canonical_url=canonical_url,
        video_id=video_id,
        processing_mode=resolved_mode,
        start_offset=start_sec,
        end_offset=end_sec,
        duration_seconds=duration_sec,
        ingestion_method="native_youtube_uri",
    )


def build_gemini_video_input_part(spec: YouTubeMediaSpec) -> Dict[str, Any]:
    """
    Constructs the exact `{"type": "video", ...}` input dictionary for the Gemini Interactions API.
    """
    video_part: Dict[str, Any] = {
        "type": "video",
        "uri": spec.canonical_url,
    }

    if spec.start_offset is not None or spec.end_offset is not None:
        processing_cfg: Dict[str, Any] = {"type": "static"}
        if spec.start_offset is not None:
            processing_cfg["start_offset"] = spec.start_offset
        if spec.end_offset is not None:
            processing_cfg["end_offset"] = spec.end_offset
        video_part["processing"] = processing_cfg
    elif spec.processing_mode == "agentic":
        video_part["processing"] = "agentic"

    return video_part


def build_audio_fallback_input_part(
    client: Any,
    spec: YouTubeMediaSpec,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Downloads the audio stream via yt-dlp as a fallback (e.g., for unlisted videos or audio-only enforcement)
    and returns `(audio_input_part_dict, uploaded_file_name_to_cleanup)`.
    Uses inline base64 audio if < 15 MB, or the Gemini Files API (`client.files.upload`) if larger.
    """
    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required for audio fallback ingestion. Install it with: pip install yt-dlp"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="arabic_dialect_audio_") as tmpdir:
        out_tmpl = os.path.join(tmpdir, "%(id)s.%(ext)s")
        ydl_opts: Dict[str, Any] = {
            "format": "bestaudio[abr<=96][ext=m4a]/bestaudio[ext=m4a]/bestaudio[ext=mp3]/bestaudio/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "js_runtimes": {"node": {}, "deno": {}},
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(spec.canonical_url, download=True)
            downloaded_path = ydl.prepare_filename(info)

        if not os.path.exists(downloaded_path):
            files = list(Path(tmpdir).glob("*"))
            if not files:
                raise RuntimeError("yt-dlp finished but no audio file was produced.")
            downloaded_path = str(files[0])

        ext = Path(downloaded_path).suffix.lower()
        mime_map = {
            ".m4a": "audio/mp4",
            ".mp3": "audio/mp3",
            ".wav": "audio/wav",
            ".ogg": "audio/ogg",
            ".webm": "audio/webm",
            ".aac": "audio/aac",
        }
        mime_type = mime_map.get(ext) or mimetypes.guess_type(downloaded_path)[0] or "audio/mp4"
        file_size = os.path.getsize(downloaded_path)

        # Inline audio if under 15 MB; otherwise upload via Gemini Files API
        if file_size <= 15 * 1024 * 1024:
            with open(downloaded_path, "rb") as f:
                audio_bytes = f.read()
            return (
                {
                    "type": "audio",
                    "data": base64.b64encode(audio_bytes).decode("utf-8"),
                    "mime_type": mime_type,
                },
                None,
            )
        else:
            uploaded = client.files.upload(file=downloaded_path)
            return (
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": uploaded.mime_type or mime_type,
                },
                uploaded.name,
            )
