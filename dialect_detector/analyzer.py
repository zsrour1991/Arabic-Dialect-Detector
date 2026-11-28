"""
Instrumented, Quota-Aware Arabic Dialect Analyzer using the Gemini Interactions API
(`https://generativelanguage.googleapis.com/v1beta/interactions`).

Key Features:
1. Detects Gemini quota errors (`HTTP 429`) before retrying and extracts the exact
   retry wait time (`Please retry in XhYmZs` or `Retry-After` header), aborting
   immediately without burning retries when daily/rate quota is exhausted.
2. Zero-quota Preflight API Availability Check (`GET /v1beta/models/{model}`) that
   verifies API key validity and model access without consuming generation quota.
3. Persistent per-segment disk + memory cache (`.cache/segment_analysis_cache.json`)
   so previously analyzed video segments require 0 Gemini API requests.
4. Optimized Quick Detection Mode (defaulting to 1 high-speech-density VAD segment
   when confident) to minimize API calls on Free Tier keys.
5. Strictly separates `API Quota Exceeded` and `API Error` from genuine acoustic
   classifications (`Detected`, `Mixed Dialects`, `No Arabic Speech`, `Insufficient Evidence`, `Unknown`).
6. Tracks exact `gemini_requests_sent`, `gemini_requests_succeeded`, `gemini_requests_failed`,
   `cache_hits_count`, `api_latency_ms`, and `parse_latency_ms`.
7. Never silently substitutes another model.
"""

import base64
import concurrent.futures
import csv
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from .audio_pipeline import (
    AudioChunk,
    AudioDownloadError,
    AudioPipelineError,
    DownloadedAudioInfo,
    FFmpegProcessingError,
    PreprocessingMetrics,
    TemporaryAudioWorkspace,
    UnsupportedVideoError,
    normalize_audio_to_pcm16_ffmpeg,
    retrieve_youtube_audio_only,
    select_quick_speech_chunks,
    slice_full_audio_chunks_with_vad,
)
from .schemas import (
    AudioQualityAndEdgeCases,
    CandidateDialect,
    ChunkDialectAnalysis,
    DialectAnalysisReport,
    FastChunkDialectSchema,
    LexicalMarker,
    PhoneticMarker,
    SpeakerSegment,
    TranscriptExcerpt,
)
from .taxonomy import build_taxonomy_prompt_guide
from .youtube_ingest import (
    YouTubeMediaSpec,
    format_seconds_to_mmss,
    parse_timestamp_to_seconds,
    resolve_youtube_media_spec,
)

# Load .env first; fallback to .env.example if needed
load_dotenv(".env")
if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    load_dotenv(".env.example")

logger = logging.getLogger("arabic_dialect_detector")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Default model ID (never silently substituted)
MODEL_ID = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview").strip() or "gemini-3-flash-preview"

# Supported explicit user-selectable models (ordered newest-first / recommended, never substituted automatically)
SUPPORTED_MODELS = [
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
]

# Ordered newest-first priority list when the user explicitly clicks "Find Latest Working Model"
LATEST_MODEL_PROBE_ORDER = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


def find_latest_working_model(
    api_key: Optional[str] = None,
    timeout_sec: float = 5.0,
) -> Dict[str, Any]:
    """
    Probes supported Gemini models from newest to oldest and returns the latest
    model that responds with HTTP 200 on the user's API key.
    Only called when explicitly requested by the user.
    """
    resolved_key = (
        api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()
    if not resolved_key or resolved_key == "your_gemini_api_key_here":
        return {"found": False, "model": None, "error": "Missing GEMINI_API_KEY.", "results": []}

    results: List[Dict[str, Any]] = []
    with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=3.0)) as client:
        for m in LATEST_MODEL_PROBE_ORDER:
            t0 = time.perf_counter()
            try:
                resp = client.post(
                    INTERACTIONS_ENDPOINT,
                    headers={"x-goog-api-key": resolved_key, "Content-Type": "application/json"},
                    json={
                        "model": m,
                        "input": [{"type": "text", "text": "OK"}],
                        "generation_config": {"thinking_level": "low"},
                        "store": False,
                    },
                )
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                results.append({"model": m, "status": resp.status_code, "latency_ms": ms})
                if resp.status_code == 200:
                    return {
                        "found": True,
                        "model": m,
                        "latency_ms": ms,
                        "results": results,
                    }
            except Exception as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                results.append({"model": m, "status": type(exc).__name__, "latency_ms": ms})

    return {
        "found": False,
        "model": None,
        "error": "No Gemini model returned HTTP 200 within timeout.",
        "results": results,
    }

INTERACTIONS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODELS_BASE_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"

_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
_DISK_CACHE_FILE = _CACHE_DIR / "segment_analysis_cache.json"

_RESULT_CACHE_LOCK = threading.Lock()
_RESULT_CACHE: Dict[str, Dict[str, Any]] = {}
_SEGMENT_CACHE: Dict[str, Dict[str, Any]] = {}
_PREFLIGHT_CACHE: Dict[str, Dict[str, Any]] = {}

_RETRY_IN_REGEX = re.compile(r"retry in\s+([0-9hms\.]+(?:\s*[0-9hms\.]+)*)", re.IGNORECASE)


def _load_disk_segment_cache() -> None:
    if not _DISK_CACHE_FILE.exists():
        return
    try:
        raw = json.loads(_DISK_CACHE_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            _SEGMENT_CACHE.update(raw)
    except Exception:
        pass


def _save_disk_segment_cache() -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _DISK_CACHE_FILE.write_text(
            json.dumps(_SEGMENT_CACHE, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


_load_disk_segment_cache()


def format_retry_seconds(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    if sec >= 3600:
        h = sec // 3600
        rem = sec % 3600
        m = rem // 60
        s = rem % 60
        return f"{h}h{m:02d}m{s:02d}s"
    if sec >= 60:
        m = sec // 60
        s = sec % 60
        return f"{m}m{s:02d}s"
    return f"{sec}s"


def extract_quota_retry_info(
    status_code: int,
    error_message: str,
    headers: Optional[Any] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Inspects an HTTP error response to detect quota exhaustion (`HTTP 429`) and extract
    the human-readable retry wait time (`retry_after_str`) provided by the API.
    Returns `(is_quota_exhausted, retry_after_display)`.
    """
    if status_code != 429:
        return False, None

    retry_display: Optional[str] = None
    match = _RETRY_IN_REGEX.search(error_message or "")
    if match:
        retry_display = match.group(1).strip()

    if not retry_display and headers is not None:
        ra_val = headers.get("retry-after") or headers.get("Retry-After")
        if ra_val:
            try:
                retry_display = format_retry_seconds(float(ra_val))
            except ValueError:
                retry_display = str(ra_val).strip()

    msg_lower = (error_message or "").lower()
    is_quota = (
        status_code == 429
        and (
            "per day" in msg_lower
            or "daily" in msg_lower
            or "free tier" in msg_lower
            or "quota" in msg_lower
            or "rate limit exceeded" in msg_lower
            or "too_many_requests" in msg_lower
            or retry_display is not None
        )
    )
    return is_quota, retry_display


class GeminiAPIError(Exception):
    """Raised when Gemini API calls fail, time out, or hit quota limits."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        is_quota_exhausted: bool = False,
        retry_after: Optional[str] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.is_quota_exhausted = is_quota_exhausted
        self.retry_after = retry_after


class RateLimiter:
    """Thread-safe rate limiter enforcing a minimum interval between parallel Gemini API calls."""

    def __init__(self, min_interval_sec: float = 0.35):
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._last_call_ts = 0.0

    def wait(self, cancel_event: Optional[threading.Event] = None) -> None:
        if self.min_interval_sec <= 0:
            return
        with self._lock:
            now = time.perf_counter()
            elapsed = now - self._last_call_ts
            if elapsed < self.min_interval_sec:
                sleep_dur = self.min_interval_sec - elapsed
                if cancel_event and cancel_event.wait(timeout=sleep_dur):
                    return
                elif not cancel_event:
                    time.sleep(sleep_dur)
            self._last_call_ts = time.perf_counter()


@dataclass
class PerformanceTelemetry:
    """Tracks exact stage durations, request counts, cache hits, and API latency."""

    detection_mode: str = "quick"
    model_id: str = MODEL_ID
    preflight_ms: float = 0.0
    model_verification_ms: float = 0.0
    yt_dlp_retrieval_ms: float = 0.0
    ffmpeg_normalization_ms: float = 0.0
    vad_and_chunking_ms: float = 0.0
    time_to_first_result_ms: float = 0.0
    gemini_api_network_ms: float = 0.0
    json_parse_ms: float = 0.0
    ui_update_ms: float = 0.0
    total_elapsed_ms: float = 0.0
    total_audio_duration_sec: float = 0.0
    total_speech_duration_sec: float = 0.0
    overall_speech_ratio: float = 0.0
    chunks_planned: int = 0
    chunks_analyzed: int = 0
    silent_chunks_skipped: int = 0
    gemini_requests_sent: int = 0
    gemini_requests_succeeded: int = 0
    gemini_requests_failed: int = 0
    cache_hits_count: int = 0
    early_stopped: bool = False
    early_stop_reason: str = ""
    cache_hit: bool = False
    quota_exceeded: bool = False
    quota_retry_after: Optional[str] = None
    per_chunk_timings: List[Dict[str, Any]] = field(default_factory=list)
    request_logs: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def gemini_total_ms(self) -> float:
        return round(self.gemini_api_network_ms + self.json_parse_ms, 1)

    @property
    def avg_api_latency_ms(self) -> float:
        if self.gemini_requests_sent <= 0:
            return 0.0
        return round(self.gemini_api_network_ms / self.gemini_requests_sent, 1)

    def compute_bottleneck_diagnosis(self) -> str:
        if self.cache_hit and self.gemini_requests_sent == 0:
            return f"Cache Hit ({self.cache_hits_count} segment(s) loaded from cache, 0 Gemini API requests sent)."
        stages = {
            "yt-dlp Audio Retrieval": self.yt_dlp_retrieval_ms,
            "FFmpeg Audio Normalization": self.ffmpeg_normalization_ms,
            "VAD & Chunk Creation": self.vad_and_chunking_ms,
            "Gemini API Network Latency": self.gemini_api_network_ms,
            "JSON Response Parsing": self.json_parse_ms,
            "UI Rendering Updates": self.ui_update_ms,
        }
        total = max(1.0, sum(stages.values()))
        top_stage, top_ms = max(stages.items(), key=lambda kv: kv[1])
        pct = int(round((top_ms / total) * 100))
        return (
            f"Primary bottleneck: {top_stage} ({top_ms:.0f} ms, {pct}% of active stage time). "
            f"Gemini requests sent: {self.gemini_requests_sent} "
            f"(succeeded: {self.gemini_requests_succeeded}, failed: {self.gemini_requests_failed}, cache hits: {self.cache_hits_count})."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detection_mode": self.detection_mode,
            "model_id": self.model_id,
            "preflight_ms": round(self.preflight_ms, 1),
            "model_verification_ms": round(self.model_verification_ms, 1),
            "yt_dlp_retrieval_ms": round(self.yt_dlp_retrieval_ms, 1),
            "ffmpeg_normalization_ms": round(self.ffmpeg_normalization_ms, 1),
            "vad_and_chunking_ms": round(self.vad_and_chunking_ms, 1),
            "time_to_first_result_ms": round(self.time_to_first_result_ms, 1),
            "gemini_api_network_ms": round(self.gemini_api_network_ms, 1),
            "avg_api_latency_ms": self.avg_api_latency_ms,
            "json_parse_ms": round(self.json_parse_ms, 1),
            "gemini_total_ms": self.gemini_total_ms,
            "ui_update_ms": round(self.ui_update_ms, 1),
            "total_elapsed_ms": round(self.total_elapsed_ms, 1),
            "total_audio_duration_sec": self.total_audio_duration_sec,
            "total_speech_duration_sec": self.total_speech_duration_sec,
            "overall_speech_ratio": self.overall_speech_ratio,
            "chunks_planned": self.chunks_planned,
            "chunks_analyzed": self.chunks_analyzed,
            "silent_chunks_skipped": self.silent_chunks_skipped,
            "gemini_requests_sent": self.gemini_requests_sent,
            "gemini_requests_succeeded": self.gemini_requests_succeeded,
            "gemini_requests_failed": self.gemini_requests_failed,
            "cache_hits_count": self.cache_hits_count,
            "early_stopped": self.early_stopped,
            "early_stop_reason": self.early_stop_reason,
            "cache_hit": self.cache_hit,
            "quota_exceeded": self.quota_exceeded,
            "quota_retry_after": self.quota_retry_after,
            "bottleneck_diagnosis": self.compute_bottleneck_diagnosis(),
            "per_chunk_timings": self.per_chunk_timings,
            "request_logs": self.request_logs,
        }


def build_system_instruction(concise: bool = False) -> str:
    if concise:
        return """You are an expert Arabic Dialectologist and Acoustic Phonetician.
Listen strictly to the spoken voice in the audio clip (phonetics ق/ج/ك/ث/ذ/ظ, Imāla إمالة, intonation, morphology عم/بـ/راح/قاعد, pronouns ـك/ـچ/ـش/ـتس, and regional lexicon) and classify the Arabic dialect.
Rules:
1. Ignore visual cues or titles; judge 100% by spoken audio.
2. Classify Tier 1 Regional Group first: `Gulf (Khaliji)` (`خليجي`), `Levantine (Shami)` (`شامي`), `Modern Standard Arabic (MSA)` (`اللغة العربية الفصحى`), `Egyptian (Masri)` (`مصري`), `Maghrebi` (`مغاربي`), `Mesopotamian (Iraqi)` (`عراقي`), `Sudanese` (`سوداني`), `Yemeni` (`يمني`), or `No Arabic Speech`.
3. Classify Tier 2 Country Dialect (`Lebanese`, `Saudi`, `Bahraini`, `Modern Standard Arabic (MSA)`, `Syrian`, `Jordanian`, `Palestinian`, `Kuwaiti`, `Emirati`, `Qatari`, `Omani`, `Egyptian`, `Iraqi`, `Moroccan`, `Unknown`) and Sub-Dialect (e.g., `Najdi`, `Hijazi`, `Sharqawi`, `Bahrani`, `Bahraini Sunni Khaliji`, `Beiruti / Mount Lebanon`, `Media Broadcast MSA`).
4. Key separators:
   - Saudi: ق->[g]; Najdi uses [ts]/[dz], 'وش', 'الحين', 'يبي', 'مرة'; Hijazi uses 'دحين', 'إيش', 'أبغى'; Sharqawi shares coastal ج->[y] & ك->[tʃ].
   - Bahraini: Sunni Khaliji uses ج->[y] ('ريال', 'ياي'), ك->[tʃ], 'شحوال', 'هالحزة', 'يبيله', 'وايد' + distinctive Bahraini melodic rise-fall cadence; Bahrani uses ث->ف ('فلافة'), feminine suffix -sh (ـش), 'عفر', 'حق ويش'.
   - Lebanese: ق->[ʔ], soft ج [ʒ], strong medial & final Imāla (/ā/->[ē], feminine -eh), 'هيدا/هيدي/هول', 'هلق', 'كرمال', 'شو بدك', 'كتير', 'مبلا'.
   - MSA: uvular ق [q], interdentals ث/ذ/ظ, case endings, 'الآن', 'ماذا', 'سوف', 'الذي/التي'.
5. If the audio is non-Arabic, music-only, or unintelligible, set `is_arabic_speech_present=False` (or `is_arabic=False`)."""

    taxonomy_guide = build_taxonomy_prompt_guide()
    return f"""You are a world-class Arabic Sociolinguist, Dialectologist, and Acoustic Phonetician.
Your task is to listen to spoken audio from a YouTube recording and identify the exact Arabic dialect(s) being spoken.

### CRITICAL OPERATING RULES (MUST FOLLOW):
1. **STRICTLY SPOKEN ACOUSTIC & LINGUISTIC EVIDENCE ONLY (IGNORE VISUAL BIAS)**:
   - Base your classification **100% on the spoken voice and linguistic signals** in the audio stream.
2. **TWO-TIER HIERARCHICAL CLASSIFICATION**:
   - Always classify **Tier 1 (Regional Group)** first, then **Tier 2 (Country-Level Dialect & Sub-Dialect)**.
3. **MULTI-SPEAKER & MSA CODE-SWITCHING BREAKDOWN**:
   - Track distinct speakers heard in the audio, estimate `msa_mixing_percent`, and rate speaker reliability (`High`, `Medium`, `Low`).
4. **CALIBRATED PROBABILITIES & CLOSE-DIALECT DISAMBIGUATION**:
   - Provide `top_candidates` (2 to 3 candidates whose probabilities sum to ~100%).
   - If the audio contains non-Arabic speech, heavy background music, silence, or singing only, set `is_arabic_speech_present=False`.

{taxonomy_guide}
"""


@dataclass
class ChunkAnalysisRecord:
    chunk_index: int
    start_sec: float
    end_sec: float
    start_timestamp: str
    end_timestamp: str
    duration_sec: float
    speech_duration_sec: float = 0.0
    speech_ratio: float = 1.0
    sample_zone: str = "timeline"
    analysis: Optional[ChunkDialectAnalysis] = None
    interaction_id: Optional[str] = None
    elapsed_seconds: float = 0.0
    api_latency_ms: float = 0.0
    parse_latency_ms: float = 0.0
    http_status_code: Optional[int] = None
    retries_used: int = 0
    requests_sent: int = 0
    from_cache: bool = False
    skipped_by_vad: bool = False
    is_quota_exceeded: bool = False
    quota_retry_after: Optional[str] = None
    audio_bytes: Optional[bytes] = None
    mime_type: str = "audio/wav"
    error: Optional[str] = None
    request_log: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.start_timestamp}–{self.end_timestamp}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "duration_sec": self.duration_sec,
            "speech_duration_sec": self.speech_duration_sec,
            "speech_ratio": self.speech_ratio,
            "sample_zone": self.sample_zone,
            "interaction_id": self.interaction_id,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "api_latency_ms": round(self.api_latency_ms, 1),
            "parse_latency_ms": round(self.parse_latency_ms, 1),
            "http_status_code": self.http_status_code,
            "retries_used": self.retries_used,
            "requests_sent": self.requests_sent,
            "from_cache": self.from_cache,
            "skipped_by_vad": self.skipped_by_vad,
            "is_quota_exceeded": self.is_quota_exceeded,
            "quota_retry_after": self.quota_retry_after,
            "error": self.error,
            "request_log": self.request_log,
            "analysis": self.analysis.model_dump() if self.analysis else None,
        }


@dataclass
class IncrementalPipelineEvent:
    stage: str
    message: str
    progress_ratio: float = 0.0
    retrieval_progress: float = 0.0
    preprocess_progress: float = 0.0
    analysis_progress: float = 0.0
    chunks_completed: int = 0
    total_chunks: int = 0
    video_info: Optional[Dict[str, Any]] = None
    current_chunk: Optional[ChunkAnalysisRecord] = None
    aggregate_summary: Optional[Dict[str, Any]] = None
    final_report: Optional[DialectAnalysisReport] = None
    telemetry: Optional[PerformanceTelemetry] = None
    temp_files_cleaned: bool = False
    error: Optional[str] = None
    is_quota_exceeded: bool = False
    quota_retry_after: Optional[str] = None


@dataclass
class AnalysisResult:
    report: DialectAnalysisReport
    interaction_id: str
    media_spec: YouTubeMediaSpec
    model: str = MODEL_ID
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    used_agentic_steps: bool = False
    elapsed_seconds: float = 0.0
    chunk_records: List[ChunkAnalysisRecord] = field(default_factory=list)
    telemetry: Optional[PerformanceTelemetry] = None
    temp_files_cleaned: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "interaction_id": self.interaction_id,
            "model": self.model,
            "youtube_url": self.media_spec.canonical_url,
            "video_id": self.media_spec.video_id,
            "processing_mode": self.media_spec.processing_mode,
            "ingestion_method": self.media_spec.ingestion_method,
            "start_offset": self.media_spec.start_offset,
            "end_offset": self.media_spec.end_offset,
            "used_agentic_steps": self.used_agentic_steps,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "temp_files_cleaned": self.temp_files_cleaned,
            "telemetry": self.telemetry.to_dict() if self.telemetry else None,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
            },
            "analysis": self.report.model_dump(),
            "chunks": [c.to_dict() for c in self.chunk_records],
        }


def _extract_text_from_interaction_dict(data: Dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()
    steps = data.get("steps") or []
    texts: List[str] = []
    for step in steps:
        if isinstance(step, dict) and step.get("type") == "model_output":
            for part in step.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                    texts.append(str(part["text"]))
    return "".join(texts).strip()


def _parse_chunk_json_output(raw_text: str, default_ts: str = "00:00") -> ChunkDialectAnalysis:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Gemini returned an empty output string.")

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Extract JSON object bounds if surrounded by any leading/trailing text
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace : last_brace + 1]

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON from Gemini: {exc.msg} — preview: {cleaned[:200]}") from exc

    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object from Gemini, got {type(obj).__name__}.")

    if "is_arabic" in obj or "dialect" in obj:
        fast_parsed = FastChunkDialectSchema.model_validate(obj)
        return fast_parsed.to_chunk_analysis(default_ts=default_ts)

    return ChunkDialectAnalysis.model_validate(obj)


def check_early_stop_criteria(
    completed_records: List[ChunkAnalysisRecord],
    min_single_confidence: int = 72,
    min_pair_confidence: int = 70,
) -> Tuple[bool, str]:
    """
    Optimized Quick Detection Early Stopping to minimize API calls:
    1. Stops immediately after the first segment if Arabic speech is detected with
       confidence >= 72% (and not flagged as highly ambiguous).
    2. Stops if 2 segments agree on the same dialect with avg confidence >= 70%,
       or if 2 segments both contain no Arabic speech.
    """
    speech_recs = [
        r
        for r in completed_records
        if r.analysis is not None and r.error is None and r.analysis.is_arabic_speech_present
    ]
    if not speech_recs:
        non_arabic_recs = [
            r
            for r in completed_records
            if r.analysis is not None and r.error is None and not r.analysis.is_arabic_speech_present
        ]
        if len(non_arabic_recs) >= 2:
            return True, "Two representative speech segments contained no Arabic speech."
        return False, ""

    first = speech_recs[0]
    a1 = first.analysis
    assert a1 is not None
    evidence_count = len(a1.phonetic_markers) + len(a1.lexical_markers)
    if (
        len(speech_recs) == 1
        and a1.confidence_percent >= min_single_confidence
        and not a1.is_dialect_ambiguous
        and (evidence_count >= 1 or a1.confidence_percent >= 80)
        and first.speech_duration_sec >= 2.0
    ):
        return (
            True,
            f"Sufficient linguistic evidence on initial speech sample ({a1.dominant_country_dialect} — {a1.confidence_percent}% confidence, 1 API request used).",
        )

    by_dialect: Dict[str, List[ChunkAnalysisRecord]] = defaultdict(list)
    for r in speech_recs:
        assert r.analysis is not None
        d_name = r.analysis.dominant_country_dialect.strip()
        if d_name and d_name.lower() not in ("none", "unknown", "undetermined", "no arabic speech"):
            by_dialect[d_name].append(r)

    for d_name, matching in by_dialect.items():
        if len(matching) >= 2:
            avg_conf = sum(m.analysis.confidence_percent for m in matching if m.analysis) / len(matching)
            if avg_conf >= min_pair_confidence:
                return (
                    True,
                    f"{len(matching)} segments consistently identified {d_name} (avg confidence {avg_conf:.0f}%).",
                )

    return False, ""


def compute_incremental_aggregate(
    records: List[ChunkAnalysisRecord],
    total_chunks: int,
) -> Dict[str, Any]:
    """
    Aggregates dialect predictions weighted by valid Arabic speech duration.
    Strictly separates API failures (`API Quota Exceeded`, `API Error`) from genuine
    classifications (`Detected`, `Mixed Dialects`, `No Arabic Speech`, `Insufficient Evidence`, `Unknown`).
    """
    ordered_records = sorted(records, key=lambda r: r.chunk_index)
    valid_records = [r for r in ordered_records if r.analysis is not None and r.error is None]
    error_records = [r for r in ordered_records if r.error is not None]
    quota_records = [r for r in error_records if r.is_quota_exceeded]
    speech_records = [
        r
        for r in valid_records
        if r.analysis
        and r.analysis.is_arabic_speech_present
        and r.analysis.dominant_country_dialect.strip().lower()
        not in ("none", "no arabic speech", "")
    ]

    timeline_segments: List[Dict[str, Any]] = []
    for rec in ordered_records:
        a = rec.analysis
        if rec.error or a is None:
            err_type_label = "API Quota Exceeded" if rec.is_quota_exceeded else "API Error"
            err_type_ar = "تجاوز الحصة اليومية (429)" if rec.is_quota_exceeded else "خطأ في الاتصال"
            timeline_segments.append(
                {
                    "chunk_index": rec.chunk_index + 1,
                    "timestamp_range": rec.label,
                    "start_sec": rec.start_sec,
                    "end_sec": rec.end_sec,
                    "speech_duration_sec": rec.speech_duration_sec,
                    "regional_group": err_type_label,
                    "country_dialect": err_type_label,
                    "country_dialect_ar": err_type_ar,
                    "sub_dialect": rec.error or "Failed",
                    "confidence_percent": 0,
                    "speakers": "N/A",
                    "sample_transcript_ar": "",
                    "sample_translation_en": "",
                }
            )
            continue

        spk_str = ", ".join(
            f"{s.speaker_label} ({s.detected_country_dialect})" for s in a.speakers_detected
        ) or ("No Speaker" if not a.is_arabic_speech_present else "Primary Speaker")

        timeline_segments.append(
            {
                "chunk_index": rec.chunk_index + 1,
                "timestamp_range": rec.label,
                "start_sec": rec.start_sec,
                "end_sec": rec.end_sec,
                "speech_duration_sec": rec.speech_duration_sec,
                "regional_group": a.dominant_regional_group if a.is_arabic_speech_present else "No Arabic Speech",
                "country_dialect": a.dominant_country_dialect if a.is_arabic_speech_present else "No Arabic Speech",
                "country_dialect_ar": a.dominant_country_dialect_ar if a.is_arabic_speech_present else "لا يوجد كلام عربي",
                "sub_dialect": a.dominant_sub_dialect if a.is_arabic_speech_present else a.audio_quality_note,
                "confidence_percent": a.confidence_percent if a.is_arabic_speech_present else 0,
                "speakers": spk_str,
                "sample_transcript_ar": a.verbatim_arabic_transcript,
                "sample_translation_en": a.english_translation,
            }
        )

    total_valid_speech_sec = sum(
        max(1.0, r.speech_duration_sec if r.speech_duration_sec > 0 else r.duration_sec * 0.5)
        for r in speech_records
    )

    quota_retry_after = next((r.quota_retry_after for r in quota_records if r.quota_retry_after), None)

    if not speech_records:
        if quota_records and not valid_records:
            verdict_status = "API Quota Exceeded"
            verdict_ar = "تجاوز حصة الطلبات (Quota Exceeded)"
            sub_note = (
                f"Retry after {quota_retry_after}"
                if quota_retry_after
                else (quota_records[0].error or "Daily quota exceeded")
            )
        elif error_records and not valid_records:
            verdict_status = "API Error"
            verdict_ar = "فشل الاتصال بالنموذج"
            sub_note = error_records[0].error or "Gemini API request failed."
        elif valid_records:
            verdict_status = "No Arabic Speech"
            verdict_ar = "لا يوجد كلام عربي"
            sub_note = "Non-Arabic / Music / Silence"
        else:
            verdict_status = "Unknown"
            verdict_ar = "غير معروف"
            sub_note = "Insufficient Evidence"

        return {
            "verdict_status": verdict_status,
            "is_failed": verdict_status in ("API Quota Exceeded", "API Error"),
            "is_incomplete": len(error_records) > 0,
            "quota_exceeded": len(quota_records) > 0,
            "quota_retry_after": quota_retry_after,
            "chunks_completed": len(ordered_records),
            "chunks_succeeded": len(valid_records),
            "chunks_failed": len(error_records),
            "total_chunks": total_chunks,
            "arabic_speech_chunks": 0,
            "valid_arabic_speech_sec": 0.0,
            "dominant_regional_group": verdict_status,
            "dominant_regional_group_ar": verdict_ar,
            "dominant_country_dialect": verdict_status,
            "dominant_country_dialect_ar": verdict_ar,
            "dominant_sub_dialect": sub_note,
            "dominant_sub_dialect_ar": verdict_ar,
            "overall_confidence_percent": 0,
            "is_dialect_ambiguous": False,
            "is_mixed_dialects": False,
            "mixed_dialects_summary": "",
            "dialect_distribution": [],
            "speakers_summary": [],
            "timeline_segments": timeline_segments,
            "errors": [r.error for r in error_records if r.error],
        }

    dialect_weights: Dict[str, float] = defaultdict(float)
    dialect_meta: Dict[str, Dict[str, Any]] = {}
    sub_dialect_weights: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    sub_dialect_ar_map: Dict[str, str] = {}

    for rec in speech_records:
        a = rec.analysis
        assert a is not None
        sp_dur = max(2.0, float(rec.speech_duration_sec if rec.speech_duration_sec > 0 else rec.duration_sec * 0.7))
        conf_w = max(15.0, float(a.confidence_percent)) / 100.0
        chunk_weight = sp_dur * conf_w

        key = a.dominant_country_dialect.strip()
        dialect_weights[key] += chunk_weight

        if key not in dialect_meta:
            dialect_meta[key] = {
                "regional_group": a.dominant_regional_group,
                "regional_group_ar": a.dominant_regional_group_ar,
                "country_dialect": a.dominant_country_dialect,
                "country_dialect_ar": a.dominant_country_dialect_ar,
                "reasons": [],
            }
        if a.chunk_reasoning_en and len(dialect_meta[key]["reasons"]) < 3:
            dialect_meta[key]["reasons"].append(f"[{rec.label}] {a.chunk_reasoning_en}")

        sub_key = a.dominant_sub_dialect.strip()
        sub_dialect_weights[key][sub_key] += chunk_weight
        sub_dialect_ar_map[sub_key] = a.dominant_sub_dialect_ar

        for cand in a.top_candidates:
            c_key = cand.country_dialect.strip()
            if not c_key or c_key.lower() in ("none", "no arabic speech"):
                continue
            c_prob = max(0, min(100, cand.probability_percent)) / 100.0
            dialect_weights[c_key] += sp_dur * c_prob * 0.4
            if c_key not in dialect_meta:
                dialect_meta[c_key] = {
                    "regional_group": cand.regional_group,
                    "regional_group_ar": cand.regional_group_ar,
                    "country_dialect": cand.country_dialect,
                    "country_dialect_ar": cand.country_dialect_ar,
                    "reasons": [f"[{rec.label}] {cand.distinguishing_reasons}"],
                }
            if cand.sub_dialect:
                sub_dialect_weights[c_key][cand.sub_dialect.strip()] += sp_dur * c_prob * 0.4

    sorted_dialects = sorted(dialect_weights.items(), key=lambda kv: kv[1], reverse=True)
    sum_dialect_weights = sum(w for _, w in sorted_dialects) or 1.0

    top_dialect_key = sorted_dialects[0][0]
    top_meta = dialect_meta[top_dialect_key]

    sub_map = sub_dialect_weights.get(top_dialect_key, {})
    best_sub = (
        max(sub_map.items(), key=lambda kv: kv[1])[0]
        if sub_map
        else speech_records[0].analysis.dominant_sub_dialect  # type: ignore
    )
    best_sub_ar = sub_dialect_ar_map.get(best_sub, best_sub)

    matching_confs = [
        r.analysis.confidence_percent
        for r in speech_records
        if r.analysis and r.analysis.dominant_country_dialect.strip() == top_dialect_key
    ]
    if matching_confs:
        avg_conf = sum(matching_confs) / len(matching_confs)
        share_ratio = sorted_dialects[0][1] / sum_dialect_weights
        overall_conf = int(round(min(98.0, avg_conf * (0.72 + 0.28 * share_ratio))))
    else:
        overall_conf = int(
            round(
                sum(r.analysis.confidence_percent for r in speech_records if r.analysis)
                / len(speech_records)
            )
        )

    distribution: List[Dict[str, Any]] = []
    for d_key, w in sorted_dialects[:5]:
        share_pct = int(round((w / sum_dialect_weights) * 100))
        if share_pct <= 0 and len(distribution) >= 2:
            continue
        meta = dialect_meta[d_key]
        subs = sub_dialect_weights.get(d_key, {})
        best_d_sub = max(subs.items(), key=lambda kv: kv[1])[0] if subs else "General"
        distribution.append(
            {
                "regional_group": meta["regional_group"],
                "regional_group_ar": meta["regional_group_ar"],
                "country_dialect": meta["country_dialect"],
                "country_dialect_ar": meta["country_dialect_ar"],
                "sub_dialect": best_d_sub,
                "probability_percent": max(1, min(100, share_pct)),
                "confidence_level": "High" if share_pct >= 65 else ("Medium" if share_pct >= 30 else "Low"),
                "distinguishing_reasons": " ".join(meta["reasons"][:2]) or "Detected across spoken audio segments.",
            }
        )

    total_pct = sum(d["probability_percent"] for d in distribution)
    if distribution and total_pct > 0 and total_pct != 100:
        diff = 100 - total_pct
        distribution[0]["probability_percent"] = max(
            1, min(100, distribution[0]["probability_percent"] + diff)
        )

    speaker_buckets: Dict[str, Dict[str, Any]] = {}
    for rec in speech_records:
        a = rec.analysis
        assert a is not None
        for spk in a.speakers_detected:
            lbl = spk.speaker_label.strip() or "Speaker 1"
            if lbl not in speaker_buckets:
                speaker_buckets[lbl] = {
                    "speaker_label": lbl,
                    "time_ranges": [],
                    "regional_group": spk.detected_regional_group,
                    "country_dialect": spk.detected_country_dialect,
                    "country_dialect_ar": getattr(spk, "detected_country_dialect_ar", "") or spk.detected_country_dialect,
                    "sub_dialect": spk.sub_dialect,
                    "msa_percents": [],
                    "reliabilities": [],
                    "notes": [],
                }
            if rec.label not in speaker_buckets[lbl]["time_ranges"]:
                speaker_buckets[lbl]["time_ranges"].append(rec.label)
            speaker_buckets[lbl]["msa_percents"].append(spk.msa_mixing_percent)
            speaker_buckets[lbl]["reliabilities"].append(spk.speaker_reliability)
            if spk.notes and len(speaker_buckets[lbl]["notes"]) < 3:
                speaker_buckets[lbl]["notes"].append(spk.notes)

    speakers_summary: List[Dict[str, Any]] = []
    for lbl, b in speaker_buckets.items():
        avg_msa = int(round(sum(b["msa_percents"]) / len(b["msa_percents"]))) if b["msa_percents"] else 0
        rel_counts = {r: b["reliabilities"].count(r) for r in set(b["reliabilities"])}
        top_rel = max(rel_counts.items(), key=lambda kv: kv[1])[0] if rel_counts else "Medium"
        speakers_summary.append(
            {
                "speaker_label": lbl,
                "time_ranges": b["time_ranges"],
                "dominant_regional_group": b["regional_group"],
                "dominant_country_dialect": b["country_dialect"],
                "dominant_country_dialect_ar": b["country_dialect_ar"],
                "sub_dialect": b["sub_dialect"],
                "msa_code_switching_percent": avg_msa,
                "reliability": top_rel,
                "code_switching_pattern": " | ".join(b["notes"]) or f"Average MSA mixing: {avg_msa}%",
            }
        )

    distinct_chunk_dialects = {
        r.analysis.dominant_country_dialect.strip() for r in speech_records if r.analysis
    }
    distinct_speaker_dialects = {
        s["dominant_country_dialect"].strip()
        for s in speakers_summary
        if s.get("dominant_country_dialect")
        and s["dominant_country_dialect"].strip().lower() not in ("none", "unknown", "no arabic speech")
    }
    is_mixed = (
        (len(distinct_chunk_dialects) >= 2 and len(distribution) >= 2 and distribution[1]["probability_percent"] >= 28)
        or (len(distinct_speaker_dialects) >= 2)
    )
    mixed_summary = ""
    if is_mixed:
        if len(speakers_summary) >= 2 and len(distinct_speaker_dialects) >= 2:
            spk_parts = [
                f"{s['speaker_label']}: {s['dominant_country_dialect']} ({s['sub_dialect']})"
                for s in speakers_summary[:4]
            ]
            mixed_summary = "Multi-Speaker Dialects: " + " | ".join(spk_parts)
        else:
            parts = [
                f"{d['country_dialect']} ({d['sub_dialect']}): {d['probability_percent']}%"
                for d in distribution[:3]
                if d["probability_percent"] >= 15
            ]
            mixed_summary = "Mixed / Multi-Dialect Video: " + " | ".join(parts)

    if overall_conf < 45 or (total_valid_speech_sec < 1.0 and overall_conf < 70):
        verdict_status = "Insufficient Evidence"
    elif top_dialect_key.lower() in ("unknown", "undetermined"):
        verdict_status = "Unknown"
    elif is_mixed:
        verdict_status = "Mixed Dialects"
    else:
        verdict_status = "Detected"

    is_ambig = any(r.analysis.is_dialect_ambiguous for r in speech_records if r.analysis) or (
        len(distribution) >= 2 and distribution[0]["probability_percent"] < 55
    )

    return {
        "verdict_status": verdict_status,
        "is_failed": False,
        "is_incomplete": len(error_records) > 0,
        "quota_exceeded": len(quota_records) > 0,
        "quota_retry_after": quota_retry_after,
        "chunks_completed": len(ordered_records),
        "chunks_succeeded": len(valid_records),
        "chunks_failed": len(error_records),
        "total_chunks": total_chunks,
        "arabic_speech_chunks": len(speech_records),
        "valid_arabic_speech_sec": round(total_valid_speech_sec, 1),
        "dominant_regional_group": (
            "Insufficient Evidence"
            if verdict_status == "Insufficient Evidence"
            else top_meta["regional_group"]
        ),
        "dominant_regional_group_ar": (
            "أدلة صوتية غير كافية"
            if verdict_status == "Insufficient Evidence"
            else top_meta["regional_group_ar"]
        ),
        "dominant_country_dialect": (
            "Insufficient Evidence"
            if verdict_status == "Insufficient Evidence"
            else top_meta["country_dialect"]
        ),
        "dominant_country_dialect_ar": (
            "أدلة غير كافية"
            if verdict_status == "Insufficient Evidence"
            else top_meta["country_dialect_ar"]
        ),
        "dominant_sub_dialect": (
            f"{best_sub} (Low Confidence)"
            if verdict_status == "Insufficient Evidence"
            else (mixed_summary if is_mixed else best_sub)
        ),
        "dominant_sub_dialect_ar": best_sub_ar,
        "overall_confidence_percent": overall_conf,
        "is_dialect_ambiguous": is_ambig,
        "is_mixed_dialects": is_mixed,
        "mixed_dialects_summary": mixed_summary,
        "dialect_distribution": distribution,
        "speakers_summary": speakers_summary,
        "timeline_segments": timeline_segments,
        "errors": [r.error for r in error_records if r.error],
    }


def build_final_report_from_chunks(
    records: List[ChunkAnalysisRecord],
    total_chunks: int,
) -> DialectAnalysisReport:
    ordered = sorted(records, key=lambda r: r.chunk_index)
    agg = compute_incremental_aggregate(ordered, total_chunks)
    speech_records = [
        r for r in ordered if r.analysis is not None and r.analysis.is_arabic_speech_present
    ]

    phonetic_all: List[PhoneticMarker] = []
    lexical_all: List[LexicalMarker] = []
    transcripts_all: List[TranscriptExcerpt] = []

    for rec in speech_records:
        a = rec.analysis
        assert a is not None
        for pm in a.phonetic_markers:
            ts = pm.timestamp if ":" in pm.timestamp else rec.start_timestamp
            phonetic_all.append(
                PhoneticMarker(
                    timestamp=f"{rec.label} ({ts})" if ts != rec.start_timestamp else rec.start_timestamp,
                    feature_name=pm.feature_name,
                    arabic_word_heard=pm.arabic_word_heard,
                    phonetic_realization=pm.phonetic_realization,
                    diagnostic_value=pm.diagnostic_value,
                )
            )
        for lm in a.lexical_markers:
            ts = lm.timestamp if ":" in lm.timestamp else rec.start_timestamp
            lexical_all.append(
                LexicalMarker(
                    timestamp=f"{rec.label} ({ts})" if ts != rec.start_timestamp else rec.start_timestamp,
                    word_or_phrase_ar=lm.word_or_phrase_ar,
                    transliteration=lm.transliteration,
                    meaning_en=lm.meaning_en,
                    associated_dialect=lm.associated_dialect,
                    why_diagnostic=lm.why_diagnostic,
                )
            )
        if a.verbatim_arabic_transcript.strip():
            spk_lbl = a.speakers_detected[0].speaker_label if a.speakers_detected else "Speaker 1"
            transcripts_all.append(
                TranscriptExcerpt(
                    timestamp_start=rec.start_timestamp,
                    timestamp_end=rec.end_timestamp,
                    speaker_label=spk_lbl,
                    arabic_transcription=a.verbatim_arabic_transcript,
                    english_translation=a.english_translation,
                    detected_dialect=f"{a.dominant_country_dialect} ({a.dominant_sub_dialect})",
                    linguistic_notes=a.chunk_reasoning_en,
                )
            )

    en_reasons = [
        f"[{r.label}] {r.analysis.chunk_reasoning_en}"
        for r in speech_records
        if r.analysis and r.analysis.chunk_reasoning_en
    ]
    ar_reasons = [
        f"[{r.label}] {r.analysis.chunk_reasoning_ar}"
        for r in speech_records
        if r.analysis and r.analysis.chunk_reasoning_ar
    ]

    if not speech_records:
        exec_en = "No intelligible spoken Arabic was detected across the analyzed audio segments (audio contained non-Arabic speech, background music, or silence)."
        exec_ar = "لم يتم رصد أي كلام عربي واضح في المقاطع الصوتية التي تم تحليلها (المحتوى عبارة عن لغة غير عربية أو موسيقى أو صمت)."
    else:
        mixed_note = f" [{agg['mixed_dialects_summary']}]" if agg.get("is_mixed_dialects") else ""
        spk_list = agg.get("speakers_summary", [])
        spk_note_en = ""
        spk_note_ar = ""
        if len(spk_list) >= 2:
            spk_note_en = (
                " Speakers detected: "
                + "; ".join(
                    f"{s['speaker_label']} = {s['dominant_country_dialect']} ({s['sub_dialect']})"
                    for s in spk_list[:4]
                )
                + "."
            )
            spk_note_ar = (
                " المتحدثون المرصودون: "
                + " | ".join(
                    f"{s['speaker_label']}: {s.get('dominant_country_dialect_ar') or s['dominant_country_dialect']}"
                    for s in spk_list[:4]
                )
                + "."
            )
        exec_en = (
            f"Across {len(speech_records)} spoken-Arabic segment(s) ({agg.get('valid_arabic_speech_sec', 0)}s of active speech), "
            f"the primary dialect is {agg['dominant_country_dialect']} — {agg['dominant_sub_dialect']} "
            f"({agg['dominant_regional_group']}) with {agg['overall_confidence_percent']}% confidence.{mixed_note}{spk_note_en} "
            + " ".join(en_reasons[:4])
        )
        exec_ar = (
            f"بناءً على تحليل {len(speech_records)} مقاطع صوتية ({agg.get('valid_arabic_speech_sec', 0)} ثانية من الكلام الفعلي)، "
            f"اللهجة الغالبة هي {agg['dominant_country_dialect_ar']} "
            f"({agg['dominant_sub_dialect_ar']} - {agg['dominant_regional_group_ar']}) بنسبة ثقة {agg['overall_confidence_percent']}%.{spk_note_ar} "
            + " ".join(ar_reasons[:4])
        )

    has_music_noise = any(
        "music" in (r.analysis.audio_quality_note or "").lower()
        or "noise" in (r.analysis.audio_quality_note or "").lower()
        for r in ordered
        if r.analysis
    )

    candidates = [CandidateDialect(**c) for c in agg["dialect_distribution"]]
    if not candidates:
        candidates = [
            CandidateDialect(
                regional_group="No Arabic Speech",
                regional_group_ar="لا يوجد كلام عربي",
                country_dialect="No Arabic Speech",
                country_dialect_ar="لا يوجد كلام عربي",
                sub_dialect="Non-Arabic / Music / Silence",
                probability_percent=100,
                confidence_level="Low",
                distinguishing_reasons="No intelligible spoken Arabic was detected in the processed audio segments.",
            )
        ]

    speakers = [SpeakerSegment(**s) for s in agg["speakers_summary"]]

    return DialectAnalysisReport(
        dominant_regional_group=agg["dominant_regional_group"],
        dominant_regional_group_ar=agg["dominant_regional_group_ar"],
        dominant_country_dialect=agg["dominant_country_dialect"],
        dominant_country_dialect_ar=agg["dominant_country_dialect_ar"],
        dominant_sub_dialect=agg["dominant_sub_dialect"],
        dominant_sub_dialect_ar=agg["dominant_sub_dialect_ar"],
        overall_confidence_percent=agg["overall_confidence_percent"],
        executive_summary_en=exec_en,
        executive_summary_ar=exec_ar,
        top_candidates=candidates,
        speakers_and_code_switching=speakers,
        phonetic_markers=phonetic_all[:15],
        lexical_markers=lexical_all[:15],
        sample_transcriptions=transcripts_all,
        edge_cases=AudioQualityAndEdgeCases(
            is_arabic_speech_present=len(speech_records) > 0,
            spoken_language_detected="Arabic" if speech_records else "Non-Arabic / Music / Silence",
            has_heavy_music_or_noise=has_music_noise,
            is_dialect_ambiguous=agg["is_dialect_ambiguous"],
            ambiguity_and_overlap_analysis=(
                (agg["mixed_dialects_summary"] + " ") if agg.get("is_mixed_dialects") else ""
            )
            + (en_reasons[0] if en_reasons else "No Arabic speech detected."),
        ),
    )


def _make_cache_key(
    video_id: str,
    detection_mode: str,
    start_sec: Optional[int],
    end_sec: Optional[int],
    chunk_duration_sec: int,
    max_chunks: Optional[int],
    model: str,
) -> str:
    raw = f"{video_id}|{detection_mode}|{start_sec}|{end_sec}|{chunk_duration_sec}|{max_chunks}|{model}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _make_segment_cache_key(audio_bytes: bytes, model: str) -> str:
    h = hashlib.sha256(audio_bytes).hexdigest()[:24]
    return f"{model}:{h}"


def clear_analysis_cache() -> None:
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE.clear()
        _SEGMENT_CACHE.clear()
        _PREFLIGHT_CACHE.clear()
        try:
            if _DISK_CACHE_FILE.exists():
                _DISK_CACHE_FILE.unlink()
        except Exception:
            pass


class ArabicDialectAnalyzer:
    """
    Instrumented Arabic Dialect Analyzer using `gemini-3.8-flash` (default) via the
    `v1beta/interactions` API with zero-quota preflight checks, quota-aware fast failure,
    persistent segment caching, and strict model selection.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = MODEL_ID,
        api_timeout_sec: float = 20.0,
        max_retries: int = 2,
    ):
        if model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Model substitution is forbidden. Unsupported model '{model}'. Allowed models: {SUPPORTED_MODELS}."
            )
        raw_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.api_key = raw_key.strip().strip('"').strip("'")
        self.model = model
        self.api_timeout_sec = float(api_timeout_sec)
        self.max_retries = int(max_retries)
        self.system_instruction = build_system_instruction(concise=False)
        self.concise_system_instruction = build_system_instruction(concise=True)
        self.client: Optional[Any] = None

    def preflight_check_api(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Zero-Quota Preflight API & Model Availability Check:
        Calls `GET /v1beta/models/{self.model}` to verify that the API key is valid
        and `self.model` is accessible in the account catalog WITHOUT consuming any
        generation requests from the 20/day Free Tier quota.
        Caches the preflight result in memory per `(api_key_hash, model)` so repeated
        runs do not make redundant verification requests.
        """
        if self.client is not None:
            return {"valid": True, "model": self.model, "latency_ms": 0.1, "cached": False}

        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise GeminiAPIError(
                "Missing Gemini API Key. Set GEMINI_API_KEY in .env or enter it in the Streamlit sidebar.",
                status_code=401,
            )

        key_hash = hashlib.sha256(f"{self.api_key}:{self.model}".encode("utf-8")).hexdigest()[:16]
        if not force_refresh:
            with _RESULT_CACHE_LOCK:
                cached = _PREFLIGHT_CACHE.get(key_hash)
            if cached is not None:
                return {**cached, "cached": True}

        url = f"{MODELS_BASE_ENDPOINT}/{self.model}"
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=httpx.Timeout(8.0, connect=5.0)) as http_client:
                resp = http_client.get(url, headers={"x-goog-api-key": self.api_key})
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            raise GeminiAPIError(
                f"Preflight network error checking model '{self.model}' ({ms:.0f} ms): {exc}",
                status_code=503,
            ) from exc

        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code == 200:
            meta = resp.json()
            res = {
                "valid": True,
                "model": self.model,
                "display_name": meta.get("displayName", self.model),
                "status_code": 200,
                "latency_ms": ms,
                "cached": False,
            }
            with _RESULT_CACHE_LOCK:
                _PREFLIGHT_CACHE[key_hash] = res
            return res

        raw_err = resp.text[:400]
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and "error" in err_json:
                raw_err = str(err_json["error"].get("message") or raw_err)
        except Exception:
            pass

        raise GeminiAPIError(
            f"Preflight check failed for model '{self.model}' (HTTP {resp.status_code}): {raw_err}",
            status_code=resp.status_code,
        )

    def _send_generate_content_fallback_same_model(
        self,
        payload: Dict[str, Any],
        audio_bytes_len: int = 0,
        b64_bytes_len: int = 0,
        timeout_sec: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], float, int, Dict[str, Any]]:
        """
        Sends the exact same audio & prompt to `POST /v1beta/models/{self.model}:generateContent`
        for the SAME configured model (`self.model`, never switching models!) when the
        `/v1beta/interactions` gateway returns a transient HTTP 503 spike.
        """
        eff_timeout = timeout_sec if timeout_sec is not None else self.api_timeout_sec
        start_iso = datetime.now().isoformat(timespec="milliseconds")
        t0 = time.perf_counter()
        gc_url = f"{MODELS_BASE_ENDPOINT}/{self.model}:generateContent"

        parts: List[Dict[str, Any]] = []
        for item in payload.get("input") or []:
            if isinstance(item, dict):
                if item.get("type") == "audio":
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": item.get("mime_type", "audio/wav"),
                                "data": item.get("data", ""),
                            }
                        }
                    )
                elif item.get("type") == "text":
                    parts.append({"text": item.get("text", "")})

        gc_body: Dict[str, Any] = {"contents": [{"parts": parts}]}
        sys_inst = payload.get("system_instruction")
        if sys_inst:
            gc_body["systemInstruction"] = {"parts": [{"text": str(sys_inst)}]}

        logger.info(
            "GEMINI REQUEST START (generateContent gateway) | model='%s' | audio_bytes=%d | start=%s",
            self.model,
            audio_bytes_len,
            start_iso,
        )
        with httpx.Client(timeout=httpx.Timeout(eff_timeout, connect=min(6.0, eff_timeout))) as http_client:
            resp = http_client.post(
                gc_url,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=gc_body,
            )

        api_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        end_iso = datetime.now().isoformat(timespec="milliseconds")
        status_code = resp.status_code

        if status_code == 200:
            data = resp.json()
            cands = data.get("candidates") or []
            out_texts: List[str] = []
            for c in cands:
                content = c.get("content") or {}
                for p in content.get("parts") or []:
                    if isinstance(p, dict) and p.get("text"):
                        out_texts.append(str(p["text"]))
            out_text = "".join(out_texts).strip()
            log_entry = {
                "model": self.model,
                "gateway": "generateContent",
                "audio_bytes": audio_bytes_len,
                "start_time": start_iso,
                "end_time": end_iso,
                "status_code": 200,
                "api_latency_ms": api_ms,
                "error": None,
            }
            logger.info(
                "GEMINI REQUEST END (generateContent gateway) | model='%s' | status=HTTP 200 | latency=%.1f ms",
                self.model,
                api_ms,
            )
            return {"id": "gc_200", "status": "completed", "output_text": out_text}, api_ms, 200, log_entry

        raw_err = resp.text[:500]
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and "error" in err_json:
                raw_err = str(err_json["error"].get("message") or raw_err)
        except Exception:
            pass
        is_quota, retry_after_str = extract_quota_retry_info(status_code, raw_err, resp.headers)
        raise GeminiAPIError(
            f"HTTP {status_code} ({self.model}): {raw_err}",
            status_code=status_code,
            is_quota_exhausted=is_quota,
            retry_after=retry_after_str,
        )

    def _send_interactions_request(
        self,
        payload: Dict[str, Any],
        audio_bytes_len: int = 0,
        b64_bytes_len: int = 0,
        timeout_sec: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], float, int, Dict[str, Any]]:
        eff_timeout = timeout_sec if timeout_sec is not None else self.api_timeout_sec
        start_iso = datetime.now().isoformat(timespec="milliseconds")
        t0 = time.perf_counter()

        logger.info(
            "GEMINI REQUEST START | model='%s' | audio_bytes=%d | b64_bytes=%d | start=%s | timeout=%.1fs",
            self.model,
            audio_bytes_len,
            b64_bytes_len,
            start_iso,
            eff_timeout,
        )

        # Support unit test mocks that inject `analyzer.client = mock_client`
        if self.client is not None:
            try:
                interaction = self.client.interactions.create(
                    model=payload.get("model", self.model),
                    system_instruction=payload.get("system_instruction"),
                    input=payload.get("input"),
                    response_format=payload.get("response_format"),
                    generation_config=payload.get("generation_config"),
                    timeout=eff_timeout,
                )
                api_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                end_iso = datetime.now().isoformat(timespec="milliseconds")
                out_text = getattr(interaction, "output_text", "") or ""
                log_entry = {
                    "model": self.model,
                    "audio_bytes": audio_bytes_len,
                    "start_time": start_iso,
                    "end_time": end_iso,
                    "status_code": 200,
                    "api_latency_ms": api_ms,
                    "error": None,
                }
                return (
                    {
                        "id": getattr(interaction, "id", "mock_id"),
                        "status": getattr(interaction, "status", "completed"),
                        "output_text": out_text,
                    },
                    api_ms,
                    200,
                    log_entry,
                )
            except Exception as exc:
                api_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                msg = str(exc)
                status = 429 if "429" in msg or "quota" in msg.lower() else 500
                is_q, r_after = extract_quota_retry_info(status, msg)
                raise GeminiAPIError(
                    msg,
                    status_code=status,
                    is_quota_exhausted=is_q,
                    retry_after=r_after,
                ) from exc

        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise GeminiAPIError(
                "Missing Gemini API Key. Set GEMINI_API_KEY in .env or enter it in the Streamlit sidebar.",
                status_code=401,
            )

        try:
            with httpx.Client(
                timeout=httpx.Timeout(eff_timeout, connect=min(6.0, eff_timeout))
            ) as http_client:
                resp = http_client.post(
                    INTERACTIONS_ENDPOINT,
                    headers={
                        "x-goog-api-key": self.api_key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            api_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            end_iso = datetime.now().isoformat(timespec="milliseconds")
            msg = f"Request timed out after {api_ms:.0f} ms (timeout={eff_timeout:.0f}s)."
            logger.error(
                "GEMINI REQUEST TIMEOUT | model='%s' | latency=%.1f ms | end=%s | %s",
                self.model,
                api_ms,
                end_iso,
                msg,
            )
            raise GeminiAPIError(msg, status_code=408) from exc
        except Exception as exc:
            api_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            end_iso = datetime.now().isoformat(timespec="milliseconds")
            msg = f"Network error calling Gemini API ({type(exc).__name__}): {exc}"
            logger.error(
                "GEMINI REQUEST NETWORK ERROR | model='%s' | latency=%.1f ms | end=%s | %s",
                self.model,
                api_ms,
                end_iso,
                msg,
            )
            raise GeminiAPIError(msg, status_code=503) from exc

        api_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        end_iso = datetime.now().isoformat(timespec="milliseconds")
        status_code = resp.status_code

        if status_code == 200:
            data = resp.json()
            out_text = _extract_text_from_interaction_dict(data)
            data["output_text"] = out_text
            log_entry = {
                "model": self.model,
                "audio_bytes": audio_bytes_len,
                "start_time": start_iso,
                "end_time": end_iso,
                "status_code": 200,
                "api_latency_ms": api_ms,
                "error": None,
            }
            logger.info(
                "GEMINI REQUEST END   | model='%s' | status=HTTP 200 | latency=%.1f ms | output_chars=%d | end=%s",
                self.model,
                api_ms,
                len(out_text),
                end_iso,
            )
            return data, api_ms, 200, log_entry

        raw_err = resp.text[:500]
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and "error" in err_json:
                err_obj = err_json["error"]
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    raw_err = str(err_obj["message"])
        except Exception:
            pass

        is_quota, retry_after_str = extract_quota_retry_info(
            status_code=status_code,
            error_message=raw_err,
            headers=resp.headers,
        )
        logger.warning(
            "GEMINI REQUEST HTTP %d | model='%s' | latency=%.1f ms | quota_exhausted=%s | retry_after=%s | message=%s",
            status_code,
            self.model,
            api_ms,
            is_quota,
            retry_after_str,
            raw_err,
        )

        if is_quota:
            retry_suffix = f" Retry available in {retry_after_str}." if retry_after_str else ""
            formatted_msg = (
                f"API Quota Exceeded for model '{self.model}' (HTTP 429): {raw_err}{retry_suffix}"
            )
        else:
            formatted_msg = f"HTTP {status_code} ({self.model}): {raw_err}"

        raise GeminiAPIError(
            formatted_msg,
            status_code=status_code,
            is_quota_exhausted=is_quota,
            retry_after=retry_after_str,
        )

    def verify_gemini_model(self, check_quota: bool = False) -> Dict[str, Any]:
        """
        Verifies model availability.
        - By default (`check_quota=False`), runs the zero-quota metadata preflight check
          (`GET /v1beta/models/{self.model}`) so it does not consume daily request quota!
        - When `check_quota=True` (or when `self.client` mock is injected), sends a minimal
          test interaction to verify live generation quota.
        """
        if not check_quota and self.client is None:
            return self.preflight_check_api(force_refresh=True)

        payload = {
            "model": self.model,
            "input": [{"type": "text", "text": "Reply with OK."}],
            "generation_config": {"thinking_level": "low"},
            "store": False,
        }
        data, api_ms, status_code, _ = self._send_interactions_request(
            payload=payload,
            audio_bytes_len=0,
            b64_bytes_len=0,
            timeout_sec=min(12.0, self.api_timeout_sec),
        )
        return {
            "valid": True,
            "model": self.model,
            "status_code": status_code,
            "latency_ms": api_ms,
            "status": data.get("status", "completed"),
            "response": (data.get("output_text") or "").strip(),
        }

    def analyze_single_audio_chunk(
        self,
        chunk: AudioChunk,
        total_chunks: int,
        prior_speaker_hint: str = "",
        max_retries: Optional[int] = None,
        rate_limiter: Optional[RateLimiter] = None,
        cancel_event: Optional[threading.Event] = None,
        use_fast_schema: bool = True,
        use_segment_cache: bool = True,
        multi_speaker_mode: bool = False,
    ) -> ChunkAnalysisRecord:
        if cancel_event and cancel_event.is_set():
            return ChunkAnalysisRecord(
                chunk_index=chunk.chunk_index,
                start_sec=chunk.start_sec,
                end_sec=chunk.end_sec,
                start_timestamp=chunk.start_timestamp,
                end_timestamp=chunk.end_timestamp,
                duration_sec=chunk.duration_sec,
                speech_duration_sec=chunk.speech_duration_sec,
                speech_ratio=chunk.speech_ratio,
                sample_zone=chunk.sample_zone,
                error="Cancelled by user.",
            )

        if chunk.speech_duration_sec < 0.4 and chunk.speech_ratio < 0.04:
            silent_analysis = ChunkDialectAnalysis(
                is_arabic_speech_present=False,
                audio_quality_note=f"Silence / low acoustic energy detected by VAD (speech ratio {chunk.speech_ratio * 100:.1f}%, {chunk.rms_db:.1f} dBFS)",
                dominant_regional_group="No Arabic Speech",
                dominant_regional_group_ar="لا يوجد كلام عربي",
                dominant_country_dialect="No Arabic Speech",
                dominant_country_dialect_ar="لا يوجد كلام عربي",
                dominant_sub_dialect="Silence / Non-Speech",
                dominant_sub_dialect_ar="صمت",
                confidence_percent=0,
                is_dialect_ambiguous=False,
                top_candidates=[],
                speakers_detected=[],
                phonetic_markers=[],
                lexical_markers=[],
                verbatim_arabic_transcript="",
                english_translation="",
                chunk_reasoning_en="Skipped Gemini API call because Voice Activity Detection (VAD) found no active human speech in this segment.",
                chunk_reasoning_ar="تم تخطي هذا المقطع لعدم وجود كلام بشري مسموع (صمت).",
            )
            return ChunkAnalysisRecord(
                chunk_index=chunk.chunk_index,
                start_sec=chunk.start_sec,
                end_sec=chunk.end_sec,
                start_timestamp=chunk.start_timestamp,
                end_timestamp=chunk.end_timestamp,
                duration_sec=chunk.duration_sec,
                speech_duration_sec=chunk.speech_duration_sec,
                speech_ratio=chunk.speech_ratio,
                sample_zone=chunk.sample_zone,
                analysis=silent_analysis,
                interaction_id="vad_silence_skip",
                elapsed_seconds=0.0,
                skipped_by_vad=True,
                audio_bytes=chunk.audio_bytes,
                mime_type=chunk.mime_type,
            )

        audio_bytes = (
            chunk.audio_bytes if chunk.audio_bytes is not None else chunk.file_path.read_bytes()
        )
        seg_cache_key = _make_segment_cache_key(audio_bytes, self.model)

        # Check persistent segment cache before sending an API request
        if use_segment_cache and self.client is None:
            with _RESULT_CACHE_LOCK:
                cached_seg = _SEGMENT_CACHE.get(seg_cache_key)
            if cached_seg is not None:
                try:
                    cached_analysis = ChunkDialectAnalysis.model_validate(cached_seg)
                    logger.info(
                        "SEGMENT #%d [%s] CACHE HIT | model='%s' (0 API requests used)",
                        chunk.chunk_index + 1,
                        chunk.label,
                        self.model,
                    )
                    return ChunkAnalysisRecord(
                        chunk_index=chunk.chunk_index,
                        start_sec=chunk.start_sec,
                        end_sec=chunk.end_sec,
                        start_timestamp=chunk.start_timestamp,
                        end_timestamp=chunk.end_timestamp,
                        duration_sec=chunk.duration_sec,
                        speech_duration_sec=chunk.speech_duration_sec,
                        speech_ratio=chunk.speech_ratio,
                        sample_zone=chunk.sample_zone,
                        analysis=cached_analysis,
                        interaction_id="segment_cache_hit",
                        elapsed_seconds=0.0,
                        api_latency_ms=0.0,
                        parse_latency_ms=0.0,
                        http_status_code=200,
                        retries_used=0,
                        requests_sent=0,
                        from_cache=True,
                        audio_bytes=audio_bytes,
                        mime_type=chunk.mime_type,
                    )
                except Exception:
                    pass

        if rate_limiter:
            rate_limiter.wait(cancel_event=cancel_event)

        t0 = time.perf_counter()
        b64_audio = base64.b64encode(audio_bytes).decode("utf-8")

        prompt = (
            f"Analyze this spoken Arabic audio segment #{chunk.chunk_index + 1} of {total_chunks} "
            f"[{chunk.start_timestamp}–{chunk.end_timestamp}] ({chunk.duration_sec:.1f}s total, {chunk.speech_duration_sec:.1f}s active speech).\n"
            "MULTI-SPEAKER DIARIZATION RULES:\n"
            "1. Listen carefully for ALL distinct voices/speakers in this audio. NEVER merge two speakers with different dialects.\n"
            "2. Use strictly GENDER-NEUTRAL speaker labels (`Speaker 1`, `Speaker 2`, or `Speaker 1 (Host)`, `Speaker 2 (Guest)`). NEVER guess or write 'Male' or 'Female'.\n"
            "3. Classify EACH speaker's dialect INDEPENDENTLY from their own voice's phonology and vocabulary. Do NOT assume Speaker 2 is in the same regional group as Speaker 1 (for example, do NOT misclassify a soft-spoken Gulf/Emirati/Saudi/Kuwaiti host using 'أقول [g]', 'مو', 'هلا', 'كيف حالك', 'وايد' as Syrian/Levantine just because the guest is Lebanese!).\n"
            "4. Write raw UTF-8 Arabic characters directly (never \\uXXXX escapes).\n"
            "Return ONLY a valid raw JSON object (no markdown fences, no extra text) with these exact keys:\n"
            "{\n"
            '  "is_arabic": true,\n'
            '  "audio_note": "Clear speech",\n'
            '  "regional_group": "<Gulf (Khaliji) | Levantine (Shami) | Modern Standard Arabic (MSA) | Egyptian (Masri) | Maghrebi | Mesopotamian (Iraqi) | No Arabic Speech>",\n'
            '  "regional_group_ar": "<خليجي | شامي | اللغة العربية الفصحى | مصري | مغاربي | عراقي | لا يوجد كلام عربي>",\n'
            '  "dialect": "<Country Dialect in English>",\n'
            '  "dialect_ar": "<اللهجة بالعربية>",\n'
            '  "sub_dialect": "<Specific sub-dialect in English>",\n'
            '  "sub_dialect_ar": "<اللهجة الفرعية بالعربية>",\n'
            '  "confidence": 90,\n'
            '  "runner_up_dialect": "<Second candidate or second speaker dialect or None>",\n'
            '  "runner_up_dialect_ar": "<المرشح الثاني أو لهجة المتحدث الثاني>",\n'
            '  "runner_up_sub_dialect": "<Sub-dialect or General>",\n'
            '  "runner_up_prob": 10,\n'
            '  "speaker_label": "Speaker 1",\n'
            '  "speakers": ["<Speaker 1 (Host)> | <Regional Group> | <Country Dialect> | <اللهجة بالعربية> | <Sub-Dialect> | <Confidence 0-100> | <MSA%> | <Short verbatim Arabic quote by this speaker> | <Key phonological/lexical cues heard in THIS voice>"],\n'
            '  "msa_mixing_percent": 15,\n'
            '  "phonetic_cues": ["MM:SS | phonetic feature | Arabic word | realization | diagnostic reason"],\n'
            '  "lexical_cues": ["MM:SS | Arabic word | transliteration | English meaning | diagnostic reason"],\n'
            '  "arabic_quote": "<Short verbatim Arabic quote heard in the audio>",\n'
            '  "english_translation": "<English translation of the quote>",\n'
            '  "reasoning_en": "<1 concise sentence explaining the dialect verdict, naming each speaker dialect if multi-speaker>",\n'
            '  "reasoning_ar": "<جملة واحدة مختصرة تشرح سبب تحديد اللهجة مع ذكر لهجة كل متحدث إن وجد أكثر من متحدث>"\n'
            "}"
        )
        if prior_speaker_hint:
            prompt += f"\nPrior speaker context: {prior_speaker_hint}"
        if multi_speaker_mode:
            prompt += (
                "\nINTERVIEW DIARIZATION ALERT: This audio is likely a 2-speaker interview or dialogue! "
                "Pay extreme attention to voice timbre/pitch shifts — even if the Host asks a short 2–4 second question "
                "and the Guest answers in a different dialect. "
                "List EVERY distinct speaker separately in `speakers` using gender-neutral labels (`Speaker 1 (Host)`, `Speaker 2 (Guest)`), "
                "and classify each speaker strictly by their own pronunciation (e.g., [g] vs [ʔ] for ق, 'مو' vs 'مش', 'هلا' vs 'هلق')."
            )

        # Note: Omitting the heavy 21-field `response_format.schema` FSM grammar prevents
        # Google's multimodal constrained-decoding worker pool from rejecting audio requests
        # with HTTP 503 during peak demand; output is strictly validated in Python via Pydantic.
        payload: Dict[str, Any] = {
            "model": self.model,
            "system_instruction": self.concise_system_instruction,
            "input": [
                {
                    "type": "audio",
                    "data": b64_audio,
                    "mime_type": chunk.mime_type,
                },
                {"type": "text", "text": prompt},
            ],
            "generation_config": {"thinking_level": "medium" if multi_speaker_mode else "low"},
            "store": False,
        }

        retries_allowed = self.max_retries if max_retries is None else int(max_retries)
        last_err: Optional[Exception] = None
        last_status_code: Optional[int] = None
        is_quota_err = False
        quota_retry_str: Optional[str] = None
        retries_used = 0
        requests_sent = 0
        total_api_ms = 0.0
        request_log: List[Dict[str, Any]] = []

        for attempt in range(retries_allowed + 1):
            if cancel_event and cancel_event.is_set():
                break
            try:
                requests_sent += 1
                # On retry after a transient 503 from /v1beta/interactions, try the :generateContent
                # gateway for the exact same configured model (`self.model`) to bypass gateway congestion
                if attempt % 2 == 1 and last_status_code == 503 and self.client is None:
                    data, api_ms, status_code, log_entry = self._send_generate_content_fallback_same_model(
                        payload=payload,
                        audio_bytes_len=len(audio_bytes),
                        b64_bytes_len=len(b64_audio),
                        timeout_sec=self.api_timeout_sec,
                    )
                else:
                    data, api_ms, status_code, log_entry = self._send_interactions_request(
                        payload=payload,
                        audio_bytes_len=len(audio_bytes),
                        b64_bytes_len=len(b64_audio),
                        timeout_sec=self.api_timeout_sec,
                    )
                total_api_ms += api_ms
                last_status_code = status_code
                request_log.append(log_entry)

                parse_t0 = time.perf_counter()
                raw_text = data.get("output_text") or ""
                parsed = _parse_chunk_json_output(raw_text, default_ts=chunk.start_timestamp)
                parse_ms = round((time.perf_counter() - parse_t0) * 1000.0, 2)

                # Persist successful analysis in segment cache
                if use_segment_cache and self.client is None:
                    with _RESULT_CACHE_LOCK:
                        _SEGMENT_CACHE[seg_cache_key] = parsed.model_dump()
                        _save_disk_segment_cache()

                elapsed = time.perf_counter() - t0
                logger.info(
                    "SEGMENT #%d [%s] SUCCESS | model='%s' | api_ms=%.1f | parse_ms=%.2f | dialect='%s' (%d%%)",
                    chunk.chunk_index + 1,
                    chunk.label,
                    self.model,
                    total_api_ms,
                    parse_ms,
                    parsed.dominant_country_dialect if parsed.is_arabic_speech_present else "No Arabic Speech",
                    parsed.confidence_percent,
                )
                return ChunkAnalysisRecord(
                    chunk_index=chunk.chunk_index,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    start_timestamp=chunk.start_timestamp,
                    end_timestamp=chunk.end_timestamp,
                    duration_sec=chunk.duration_sec,
                    speech_duration_sec=chunk.speech_duration_sec,
                    speech_ratio=chunk.speech_ratio,
                    sample_zone=chunk.sample_zone,
                    analysis=parsed,
                    interaction_id=str(data.get("id") or "chunk_ok"),
                    elapsed_seconds=elapsed,
                    api_latency_ms=total_api_ms,
                    parse_latency_ms=parse_ms,
                    http_status_code=200,
                    retries_used=retries_used,
                    requests_sent=requests_sent,
                    audio_bytes=audio_bytes,
                    mime_type=chunk.mime_type,
                    request_log=request_log,
                )
            except GeminiAPIError as g_err:
                last_err = g_err
                last_status_code = g_err.status_code
                is_quota_err = g_err.is_quota_exhausted
                quota_retry_str = g_err.retry_after
                request_log.append(
                    {
                        "model": self.model,
                        "attempt": attempt + 1,
                        "status_code": g_err.status_code,
                        "is_quota_exhausted": g_err.is_quota_exhausted,
                        "retry_after": g_err.retry_after,
                        "error": str(g_err),
                    }
                )
                # Detect quota errors BEFORE retrying: never retry when quota is exhausted or on 4xx client errors
                if g_err.is_quota_exhausted or g_err.status_code in (400, 401, 403, 404, 429):
                    break
                if attempt < retries_allowed:
                    retries_used = attempt + 1
                    backoff = min(3.0, 1.0 * (2**attempt))
                    logger.info(
                        "Transient error on segment #%d [%s] (HTTP %s). Retrying attempt %d/%d in %.1fs...",
                        chunk.chunk_index + 1,
                        chunk.label,
                        g_err.status_code,
                        retries_used,
                        retries_allowed,
                        backoff,
                    )
                    if cancel_event and cancel_event.wait(timeout=backoff):
                        break
                    elif not cancel_event:
                        time.sleep(backoff)
            except (ValueError, ValidationError) as parse_err:
                last_err = parse_err
                request_log.append(
                    {
                        "model": self.model,
                        "attempt": attempt + 1,
                        "status_code": 200,
                        "error": f"JSON Validation Error: {parse_err}",
                    }
                )
                if attempt < retries_allowed:
                    retries_used = attempt + 1
                    time.sleep(0.5)

        elapsed = time.perf_counter() - t0
        clear_err = str(last_err) if last_err else "Cancelled by user."
        logger.error("SEGMENT #%d [%s] FAILED: %s", chunk.chunk_index + 1, chunk.label, clear_err)
        return ChunkAnalysisRecord(
            chunk_index=chunk.chunk_index,
            start_sec=chunk.start_sec,
            end_sec=chunk.end_sec,
            start_timestamp=chunk.start_timestamp,
            end_timestamp=chunk.end_timestamp,
            duration_sec=chunk.duration_sec,
            speech_duration_sec=chunk.speech_duration_sec,
            speech_ratio=chunk.speech_ratio,
            sample_zone=chunk.sample_zone,
            analysis=None,
            interaction_id=None,
            elapsed_seconds=elapsed,
            api_latency_ms=total_api_ms,
            parse_latency_ms=0.0,
            http_status_code=last_status_code,
            retries_used=retries_used,
            requests_sent=requests_sent,
            is_quota_exceeded=is_quota_err,
            quota_retry_after=quota_retry_str,
            audio_bytes=audio_bytes,
            mime_type=chunk.mime_type,
            error=clear_err,
            request_log=request_log,
        )

    def analyze_youtube_chunks_stream(
        self,
        url: str,
        detection_mode: str = "quick",
        chunk_duration_sec: int = 40,
        quick_sample_duration_sec: int = 10,
        max_quick_samples: int = 1,
        start_time: Optional[str | int] = None,
        end_time: Optional[str | int] = None,
        max_chunks: Optional[int] = None,
        max_concurrency: int = 3,
        min_request_interval_sec: float = 0.35,
        use_cache: bool = True,
        run_preflight: bool = True,
        cancel_event: Optional[threading.Event] = None,
        multi_speaker_mode: bool = False,
    ) -> Iterator[IncrementalPipelineEvent]:
        pipeline_t0 = time.perf_counter()
        mode = (detection_mode or "quick").strip().lower()
        if mode not in ("quick", "full"):
            mode = "quick"

        telemetry = PerformanceTelemetry(detection_mode=mode, model_id=self.model)

        start_sec = parse_timestamp_to_seconds(start_time)
        end_sec = parse_timestamp_to_seconds(end_time)
        if start_sec is not None and end_sec is not None and end_sec <= start_sec:
            yield IncrementalPipelineEvent(
                stage="error",
                message=f"Invalid timestamp range: end_time ({end_sec}s) must be greater than start_time ({start_sec}s).",
                telemetry=telemetry,
                error=f"end_time ({end_sec}s) must be greater than start_time ({start_sec}s).",
            )
            return

        try:
            vid_id, url_start = extract_youtube_id_and_start_safe(url)
            eff_start = start_sec if start_sec is not None else url_start
        except Exception:
            vid_id, eff_start = "", start_sec

        cache_key = _make_cache_key(
            video_id=vid_id or url,
            detection_mode=mode,
            start_sec=eff_start,
            end_sec=end_sec,
            chunk_duration_sec=quick_sample_duration_sec if mode == "quick" else chunk_duration_sec,
            max_chunks=max_quick_samples if mode == "quick" else max_chunks,
            model=self.model,
        )

        # 1. Check full-run memory cache first (0 API calls, 0 audio downloads)
        if use_cache and vid_id:
            with _RESULT_CACHE_LOCK:
                cached_entry = _RESULT_CACHE.get(cache_key)
            if cached_entry is not None:
                telemetry.cache_hit = True
                telemetry.cache_hits_count = len(cached_entry["chunk_records"])
                telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
                telemetry.time_to_first_result_ms = telemetry.total_elapsed_ms
                for rec in cached_entry["chunk_records"]:
                    yield IncrementalPipelineEvent(
                        stage="chunk_completed",
                        message=f"[Cached] Segment #{rec.chunk_index + 1} [{rec.label}]",
                        progress_ratio=0.95,
                        retrieval_progress=1.0,
                        preprocess_progress=1.0,
                        analysis_progress=1.0,
                        chunks_completed=len(cached_entry["chunk_records"]),
                        total_chunks=len(cached_entry["chunk_records"]),
                        video_info=cached_entry["video_info"],
                        current_chunk=rec,
                        aggregate_summary=cached_entry["aggregate_summary"],
                        telemetry=telemetry,
                    )
                yield IncrementalPipelineEvent(
                    stage="completed",
                    message="Loaded completed dialect analysis from cache (0 Gemini API requests used).",
                    progress_ratio=1.0,
                    retrieval_progress=1.0,
                    preprocess_progress=1.0,
                    analysis_progress=1.0,
                    chunks_completed=len(cached_entry["chunk_records"]),
                    total_chunks=len(cached_entry["chunk_records"]),
                    video_info=cached_entry["video_info"],
                    aggregate_summary=cached_entry["aggregate_summary"],
                    final_report=cached_entry["final_report"],
                    telemetry=telemetry,
                    temp_files_cleaned=True,
                )
                return

        # 2. Zero-quota preflight check (cached per API key + model so it doesn't repeat or consume generation quota)
        if run_preflight and self.client is None:
            try:
                pf = self.preflight_check_api(force_refresh=False)
                telemetry.preflight_ms = pf.get("latency_ms", 0.0) if not pf.get("cached") else 0.0
            except GeminiAPIError as pf_err:
                telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
                yield IncrementalPipelineEvent(
                    stage="error",
                    message=str(pf_err),
                    telemetry=telemetry,
                    error=str(pf_err),
                )
                return

        workspace = TemporaryAudioWorkspace()
        completed_records: List[ChunkAnalysisRecord] = []
        video_meta: Dict[str, Any] = {}
        first_result_recorded = False

        try:
            temp_dir = workspace.__enter__()
            yield IncrementalPipelineEvent(
                stage="retrieving_audio",
                message="Stage 1/3: Resolving direct YouTube audio stream URL via yt-dlp (no full-file download)...",
                progress_ratio=0.05,
                retrieval_progress=0.25,
                preprocess_progress=0.0,
                analysis_progress=0.0,
                telemetry=telemetry,
            )

            quick_cap = (
                180
                if (mode == "quick" and multi_speaker_mode and end_sec is None)
                else (90 if (mode == "quick" and end_sec is None) else None)
            )
            audio_info: DownloadedAudioInfo = retrieve_youtube_audio_only(
                url=url,
                workspace_dir=temp_dir,
                start_sec=start_sec,
                end_sec=end_sec,
                max_Quick_download_sec=quick_cap,
            )
            telemetry.yt_dlp_retrieval_ms = audio_info.retrieval_ms

            video_meta = {
                "video_id": audio_info.video_id,
                "canonical_url": audio_info.canonical_url,
                "title": audio_info.title,
                "uploader": audio_info.uploader,
                "duration_seconds": audio_info.duration_seconds,
                "audio_ext": audio_info.audio_ext,
                "retrieval_ms": audio_info.retrieval_ms,
                "is_streamed": getattr(audio_info, "is_streamed", True),
            }

            if cancel_event and cancel_event.is_set():
                workspace.cleanup()
                yield IncrementalPipelineEvent(
                    stage="cancelled",
                    message="Analysis cancelled by user after audio stream resolution.",
                    video_info=video_meta,
                    telemetry=telemetry,
                    temp_files_cleaned=workspace.cleaned_up,
                )
                return

            yield IncrementalPipelineEvent(
                stage="preprocessing",
                message="Stage 2/3: Streaming target audio slice directly into memory via FFmpeg & running VAD...",
                progress_ratio=0.18,
                retrieval_progress=1.0,
                preprocess_progress=0.4,
                analysis_progress=0.0,
                video_info=video_meta,
                telemetry=telemetry,
            )

            pcm_samples, ffmpeg_ms = normalize_audio_to_pcm16_ffmpeg(
                raw_audio_path=audio_info.raw_audio_path,
                workspace_dir=temp_dir,
                start_sec=start_sec,
                end_sec=end_sec,
                max_duration_sec=quick_cap,
            )
            telemetry.ffmpeg_normalization_ms = ffmpeg_ms

            try:
                audio_info.raw_audio_path.unlink(missing_ok=True)
            except Exception:
                pass

            base_offset = float(start_sec or 0)
            if mode == "quick":
                chunks, prep_metrics = select_quick_speech_chunks(
                    samples=pcm_samples,
                    workspace_dir=temp_dir,
                    base_offset_sec=base_offset,
                    sample_duration_sec=quick_sample_duration_sec,
                    max_samples=max_quick_samples,
                    write_files=False,
                )
            else:
                chunks, prep_metrics = slice_full_audio_chunks_with_vad(
                    samples=pcm_samples,
                    workspace_dir=temp_dir,
                    chunk_duration_sec=chunk_duration_sec,
                    base_offset_sec=base_offset,
                    max_chunks=max_chunks,
                    write_files=False,
                )

            telemetry.vad_and_chunking_ms = prep_metrics.vad_and_chunking_ms
            telemetry.total_audio_duration_sec = prep_metrics.total_audio_duration_sec
            telemetry.total_speech_duration_sec = prep_metrics.total_speech_duration_sec
            telemetry.overall_speech_ratio = prep_metrics.overall_speech_ratio
            telemetry.chunks_planned = len(chunks)

            total_chunks = len(chunks)
            yield IncrementalPipelineEvent(
                stage="chunks_ready",
                message=(
                    f"Prepared {total_chunks} speech-targeted segment(s) "
                    f"(Active speech: {telemetry.total_speech_duration_sec:.1f}s / {telemetry.total_audio_duration_sec:.1f}s, "
                    f"VAD ratio: {telemetry.overall_speech_ratio * 100:.0f}%)."
                ),
                progress_ratio=0.25,
                retrieval_progress=1.0,
                preprocess_progress=1.0,
                analysis_progress=0.0,
                total_chunks=total_chunks,
                video_info=video_meta,
                telemetry=telemetry,
            )

            # Fast exit if VAD found zero human speech across the entire audio clip
            if telemetry.total_speech_duration_sec < 0.6 and telemetry.overall_speech_ratio < 0.04:
                for ch in chunks:
                    rec = self.analyze_single_audio_chunk(ch, total_chunks, use_segment_cache=use_cache)
                    completed_records.append(rec)
                telemetry.silent_chunks_skipped = len(chunks)
                telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
                telemetry.time_to_first_result_ms = telemetry.total_elapsed_ms
                final_agg = compute_incremental_aggregate(completed_records, total_chunks)
                final_report = build_final_report_from_chunks(completed_records, total_chunks)
                workspace.cleanup()
                yield IncrementalPipelineEvent(
                    stage="completed",
                    message="Voice Activity Detection (VAD) found no active speech in the audio stream (0 Gemini API requests used).",
                    progress_ratio=1.0,
                    retrieval_progress=1.0,
                    preprocess_progress=1.0,
                    analysis_progress=1.0,
                    chunks_completed=len(completed_records),
                    total_chunks=total_chunks,
                    video_info=video_meta,
                    aggregate_summary=final_agg,
                    final_report=final_report,
                    telemetry=telemetry,
                    temp_files_cleaned=workspace.cleaned_up,
                )
                return

            # ------------------------------------------------------------------
            # MODE A: QUICK DETECTION MODE
            # ------------------------------------------------------------------
            if mode == "quick":
                prior_speaker_hint = ""
                for idx, chunk in enumerate(chunks):
                    if cancel_event and cancel_event.is_set():
                        workspace.cleanup()
                        yield IncrementalPipelineEvent(
                            stage="cancelled",
                            message="Analysis cancelled by user.",
                            chunks_completed=len(completed_records),
                            total_chunks=total_chunks,
                            video_info=video_meta,
                            aggregate_summary=compute_incremental_aggregate(completed_records, total_chunks),
                            telemetry=telemetry,
                            temp_files_cleaned=workspace.cleaned_up,
                        )
                        return

                    a_prog_start = idx / max(1, total_chunks)
                    yield IncrementalPipelineEvent(
                        stage="chunk_started",
                        message=(
                            f"Stage 3/3: Analyzing Sample {idx + 1}/{total_chunks} [{chunk.label}] "
                            f"({chunk.size_bytes // 1024} KB WAV, {chunk.speech_ratio * 100:.0f}% speech) with {self.model}..."
                        ),
                        progress_ratio=round(0.25 + 0.70 * a_prog_start, 3),
                        retrieval_progress=1.0,
                        preprocess_progress=1.0,
                        analysis_progress=round(a_prog_start, 3),
                        chunks_completed=idx,
                        total_chunks=total_chunks,
                        video_info=video_meta,
                        telemetry=telemetry,
                    )

                    rec = self.analyze_single_audio_chunk(
                        chunk=chunk,
                        total_chunks=total_chunks,
                        prior_speaker_hint=prior_speaker_hint,
                        cancel_event=cancel_event,
                        use_segment_cache=use_cache,
                        multi_speaker_mode=multi_speaker_mode,
                    )
                    completed_records.append(rec)
                    telemetry.chunks_analyzed += 1
                    telemetry.gemini_requests_sent += rec.requests_sent
                    if rec.from_cache:
                        telemetry.cache_hits_count += 1
                    elif rec.skipped_by_vad:
                        telemetry.silent_chunks_skipped += 1
                    elif rec.error:
                        telemetry.gemini_requests_failed += 1
                    else:
                        telemetry.gemini_requests_succeeded += 1

                    telemetry.gemini_api_network_ms += rec.api_latency_ms
                    telemetry.json_parse_ms += rec.parse_latency_ms
                    telemetry.request_logs.extend(rec.request_log)
                    telemetry.per_chunk_timings.append(
                        {
                            "chunk_index": rec.chunk_index + 1,
                            "label": rec.label,
                            "zone": rec.sample_zone,
                            "api_latency_ms": rec.api_latency_ms,
                            "parse_ms": rec.parse_latency_ms,
                            "status_code": rec.http_status_code,
                            "requests_sent": rec.requests_sent,
                            "cached": rec.from_cache,
                            "speech_sec": rec.speech_duration_sec,
                            "status": (
                                "quota_exceeded"
                                if rec.is_quota_exceeded
                                else (
                                    "error"
                                    if rec.error
                                    else ("cached" if rec.from_cache else ("vad_skip" if rec.skipped_by_vad else "ok"))
                                )
                            ),
                        }
                    )

                    if not first_result_recorded:
                        first_result_recorded = True
                        telemetry.time_to_first_result_ms = round(
                            (time.perf_counter() - pipeline_t0) * 1000.0, 1
                        )

                    if rec.analysis and rec.analysis.speakers_detected:
                        prior_speaker_hint = ", ".join(
                            f"{s.speaker_label}: {s.detected_country_dialect} ({s.sub_dialect})"
                            for s in rec.analysis.speakers_detected
                        )

                    live_agg = compute_incremental_aggregate(completed_records, total_chunks)
                    a_prog_done = (idx + 1) / max(1, total_chunks)

                    if rec.error:
                        if rec.is_quota_exceeded:
                            telemetry.quota_exceeded = True
                            telemetry.quota_retry_after = rec.quota_retry_after
                        yield IncrementalPipelineEvent(
                            stage="chunk_error",
                            message=rec.error,
                            progress_ratio=round(0.25 + 0.70 * a_prog_done, 3),
                            retrieval_progress=1.0,
                            preprocess_progress=1.0,
                            analysis_progress=round(a_prog_done, 3),
                            chunks_completed=len(completed_records),
                            total_chunks=total_chunks,
                            video_info=video_meta,
                            current_chunk=rec,
                            aggregate_summary=live_agg,
                            telemetry=telemetry,
                            error=rec.error,
                            is_quota_exceeded=rec.is_quota_exceeded,
                            quota_retry_after=rec.quota_retry_after,
                        )
                        # Stop immediately if quota is exhausted or permanent client error
                        if rec.is_quota_exceeded or rec.http_status_code in (400, 401, 403, 404, 429):
                            workspace.cleanup()
                            telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
                            yield IncrementalPipelineEvent(
                                stage="error",
                                message=rec.error,
                                progress_ratio=1.0,
                                retrieval_progress=1.0,
                                preprocess_progress=1.0,
                                analysis_progress=1.0,
                                chunks_completed=len(completed_records),
                                total_chunks=total_chunks,
                                video_info=video_meta,
                                aggregate_summary=live_agg,
                                telemetry=telemetry,
                                temp_files_cleaned=workspace.cleaned_up,
                                error=rec.error,
                                is_quota_exceeded=rec.is_quota_exceeded,
                                quota_retry_after=rec.quota_retry_after,
                            )
                            return
                    else:
                        a = rec.analysis
                        assert a is not None
                        verdict_str = (
                            f"{a.dominant_country_dialect} ({a.dominant_sub_dialect}) — {a.confidence_percent}%"
                            if a.is_arabic_speech_present
                            else f"No Arabic Speech ({a.audio_quality_note})"
                        )
                        src_tag = "Cached (0 ms)" if rec.from_cache else f"API: {rec.api_latency_ms:.0f} ms"
                        yield IncrementalPipelineEvent(
                            stage="chunk_completed",
                            message=f"Sample {idx + 1}/{total_chunks} [{chunk.label}] -> {verdict_str} ({src_tag})",
                            progress_ratio=round(0.25 + 0.70 * a_prog_done, 3),
                            retrieval_progress=1.0,
                            preprocess_progress=1.0,
                            analysis_progress=round(a_prog_done, 3),
                            chunks_completed=len(completed_records),
                            total_chunks=total_chunks,
                            video_info=video_meta,
                            current_chunk=rec,
                            aggregate_summary=live_agg,
                            telemetry=telemetry,
                        )

                    if idx + 1 < total_chunks:
                        # In Interview / Multi-Speaker mode, keep sampling if fewer than 2 speakers have been heard yet
                        allow_early_stop = (not multi_speaker_mode) or (
                            len(live_agg.get("speakers_summary", [])) >= 2
                        )
                        should_stop, stop_reason = (
                            check_early_stop_criteria(completed_records)
                            if allow_early_stop
                            else (False, "")
                        )
                        if should_stop:
                            telemetry.early_stopped = True
                            telemetry.early_stop_reason = stop_reason
                            yield IncrementalPipelineEvent(
                                stage="early_stopped",
                                message=f"Early stop: {stop_reason}",
                                progress_ratio=0.98,
                                retrieval_progress=1.0,
                                preprocess_progress=1.0,
                                analysis_progress=1.0,
                                chunks_completed=len(completed_records),
                                total_chunks=len(completed_records),
                                video_info=video_meta,
                                aggregate_summary=compute_incremental_aggregate(
                                    completed_records, len(completed_records)
                                ),
                                telemetry=telemetry,
                            )
                            break

            # ------------------------------------------------------------------
            # MODE B: FULL ANALYSIS MODE (Controlled Parallel Requests + Quota Abort)
            # ------------------------------------------------------------------
            else:
                workers = max(1, min(5, int(max_concurrency)))
                rate_limiter = RateLimiter(min_interval_sec=min_request_interval_sec)
                quota_abort_event = threading.Event()

                def _run_chunk_worker(ch: AudioChunk) -> ChunkAnalysisRecord:
                    if quota_abort_event.is_set() or (cancel_event and cancel_event.is_set()):
                        return ChunkAnalysisRecord(
                            chunk_index=ch.chunk_index,
                            start_sec=ch.start_sec,
                            end_sec=ch.end_sec,
                            start_timestamp=ch.start_timestamp,
                            end_timestamp=ch.end_timestamp,
                            duration_sec=ch.duration_sec,
                            speech_duration_sec=ch.speech_duration_sec,
                            speech_ratio=ch.speech_ratio,
                            sample_zone=ch.sample_zone,
                            error="Skipped because API quota was exceeded on an earlier segment.",
                            is_quota_exceeded=quota_abort_event.is_set(),
                        )
                    res_rec = self.analyze_single_audio_chunk(
                        ch,
                        total_chunks,
                        "",
                        self.max_retries,
                        rate_limiter,
                        cancel_event,
                        use_segment_cache=use_cache,
                    )
                    if res_rec.is_quota_exceeded:
                        quota_abort_event.set()
                    return res_rec

                yield IncrementalPipelineEvent(
                    stage="chunk_started",
                    message=(
                        f"Stage 3/3: Analyzing {total_chunks} audio chunk(s) with {self.model} "
                        f"(parallel workers: {workers}, rate limit: {min_request_interval_sec}s)..."
                    ),
                    progress_ratio=0.28,
                    retrieval_progress=1.0,
                    preprocess_progress=1.0,
                    analysis_progress=0.05,
                    chunks_completed=0,
                    total_chunks=total_chunks,
                    video_info=video_meta,
                    telemetry=telemetry,
                )

                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    future_to_chunk = {pool.submit(_run_chunk_worker, ch): ch for ch in chunks}

                    for fut in concurrent.futures.as_completed(future_to_chunk):
                        if cancel_event and cancel_event.is_set():
                            for pending in future_to_chunk:
                                pending.cancel()
                            workspace.cleanup()
                            yield IncrementalPipelineEvent(
                                stage="cancelled",
                                message="Full Analysis cancelled by user.",
                                chunks_completed=len(completed_records),
                                total_chunks=total_chunks,
                                video_info=video_meta,
                                aggregate_summary=compute_incremental_aggregate(
                                    completed_records, total_chunks
                                ),
                                telemetry=telemetry,
                                temp_files_cleaned=workspace.cleaned_up,
                            )
                            return

                        rec = fut.result()
                        completed_records.append(rec)
                        telemetry.chunks_analyzed += 1
                        telemetry.gemini_requests_sent += rec.requests_sent
                        if rec.from_cache:
                            telemetry.cache_hits_count += 1
                        elif rec.skipped_by_vad:
                            telemetry.silent_chunks_skipped += 1
                        elif rec.error:
                            telemetry.gemini_requests_failed += 1
                        else:
                            telemetry.gemini_requests_succeeded += 1

                        if rec.is_quota_exceeded:
                            telemetry.quota_exceeded = True
                            if rec.quota_retry_after:
                                telemetry.quota_retry_after = rec.quota_retry_after

                        telemetry.gemini_api_network_ms += rec.api_latency_ms
                        telemetry.json_parse_ms += rec.parse_latency_ms
                        telemetry.request_logs.extend(rec.request_log)
                        telemetry.per_chunk_timings.append(
                            {
                                "chunk_index": rec.chunk_index + 1,
                                "label": rec.label,
                                "zone": rec.sample_zone,
                                "api_latency_ms": rec.api_latency_ms,
                                "parse_ms": rec.parse_latency_ms,
                                "status_code": rec.http_status_code,
                                "requests_sent": rec.requests_sent,
                                "cached": rec.from_cache,
                                "speech_sec": rec.speech_duration_sec,
                                "status": (
                                    "quota_exceeded"
                                    if rec.is_quota_exceeded
                                    else (
                                        "error"
                                        if rec.error
                                        else ("cached" if rec.from_cache else ("vad_skip" if rec.skipped_by_vad else "ok"))
                                    )
                                ),
                            }
                        )

                        if not first_result_recorded:
                            first_result_recorded = True
                            telemetry.time_to_first_result_ms = round(
                                (time.perf_counter() - pipeline_t0) * 1000.0, 1
                            )

                        done_count = len(completed_records)
                        a_prog_done = done_count / max(1, total_chunks)
                        live_agg = compute_incremental_aggregate(completed_records, total_chunks)

                        if rec.error:
                            yield IncrementalPipelineEvent(
                                stage="chunk_error",
                                message=rec.error,
                                progress_ratio=round(0.25 + 0.72 * a_prog_done, 3),
                                retrieval_progress=1.0,
                                preprocess_progress=1.0,
                                analysis_progress=round(a_prog_done, 3),
                                chunks_completed=done_count,
                                total_chunks=total_chunks,
                                video_info=video_meta,
                                current_chunk=rec,
                                aggregate_summary=live_agg,
                                telemetry=telemetry,
                                error=rec.error,
                                is_quota_exceeded=rec.is_quota_exceeded,
                                quota_retry_after=rec.quota_retry_after,
                            )
                        else:
                            a = rec.analysis
                            assert a is not None
                            verdict_str = (
                                f"{a.dominant_country_dialect} ({a.dominant_sub_dialect}) — {a.confidence_percent}%"
                                if a.is_arabic_speech_present
                                else f"No Arabic Speech ({a.audio_quality_note})"
                            )
                            src_tag = "Cached (0 ms)" if rec.from_cache else f"API: {rec.api_latency_ms:.0f} ms"
                            yield IncrementalPipelineEvent(
                                stage="chunk_completed",
                                message=f"Chunk #{rec.chunk_index + 1} [{rec.label}] -> {verdict_str} ({src_tag})",
                                progress_ratio=round(0.25 + 0.72 * a_prog_done, 3),
                                retrieval_progress=1.0,
                                preprocess_progress=1.0,
                                analysis_progress=round(a_prog_done, 3),
                                chunks_completed=done_count,
                                total_chunks=total_chunks,
                                video_info=video_meta,
                                current_chunk=rec,
                                aggregate_summary=live_agg,
                                telemetry=telemetry,
                            )

        except (UnsupportedVideoError, AudioDownloadError, FFmpegProcessingError, AudioPipelineError) as pipe_err:
            workspace.cleanup()
            telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
            yield IncrementalPipelineEvent(
                stage="error",
                message=str(pipe_err),
                video_info=video_meta or None,
                telemetry=telemetry,
                temp_files_cleaned=workspace.cleaned_up,
                error=str(pipe_err),
            )
            return
        except Exception as exc:
            workspace.cleanup()
            telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
            yield IncrementalPipelineEvent(
                stage="error",
                message=f"Unexpected pipeline error: {exc}",
                video_info=video_meta or None,
                telemetry=telemetry,
                temp_files_cleaned=workspace.cleaned_up,
                error=str(exc),
            )
            return
        finally:
            workspace.cleanup()

        ordered_records = sorted(completed_records, key=lambda r: r.chunk_index)
        telemetry.total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 1)
        if telemetry.time_to_first_result_ms <= 0:
            telemetry.time_to_first_result_ms = telemetry.total_elapsed_ms

        if ordered_records and all(r.error is not None for r in ordered_records):
            first_err = ordered_records[0].error or "All Gemini API requests failed."
            yield IncrementalPipelineEvent(
                stage="error",
                message=first_err,
                progress_ratio=1.0,
                retrieval_progress=1.0,
                preprocess_progress=1.0,
                analysis_progress=1.0,
                chunks_completed=len(ordered_records),
                total_chunks=len(ordered_records),
                video_info=video_meta,
                aggregate_summary=compute_incremental_aggregate(ordered_records, len(ordered_records)),
                telemetry=telemetry,
                temp_files_cleaned=workspace.cleaned_up,
                error=first_err,
                is_quota_exceeded=telemetry.quota_exceeded,
                quota_retry_after=telemetry.quota_retry_after,
            )
            return

        final_agg = compute_incremental_aggregate(ordered_records, len(ordered_records))
        final_report = build_final_report_from_chunks(ordered_records, len(ordered_records))

        if use_cache and vid_id and all(r.error is None for r in ordered_records):
            with _RESULT_CACHE_LOCK:
                _RESULT_CACHE[cache_key] = {
                    "video_info": video_meta,
                    "chunk_records": ordered_records,
                    "aggregate_summary": final_agg,
                    "final_report": final_report,
                }

        yield IncrementalPipelineEvent(
            stage="completed",
            message=(
                f"Completed {mode.capitalize()} Analysis in {telemetry.total_elapsed_ms / 1000.0:.1f}s "
                f"({telemetry.gemini_requests_sent} Gemini API request(s), {telemetry.cache_hits_count} cached). Temporary files cleaned."
            ),
            progress_ratio=1.0,
            retrieval_progress=1.0,
            preprocess_progress=1.0,
            analysis_progress=1.0,
            chunks_completed=len(ordered_records),
            total_chunks=len(ordered_records),
            video_info=video_meta,
            aggregate_summary=final_agg,
            final_report=final_report,
            telemetry=telemetry,
            temp_files_cleaned=workspace.cleaned_up,
        )

    def analyze_youtube(
        self,
        url: str,
        processing_mode: str = "auto",
        start_time: Optional[str | int] = None,
        end_time: Optional[str | int] = None,
        ingest_strategy: str = "chunked",
        probe_duration: bool = False,
        chunk_duration_sec: int = 40,
        max_chunks: Optional[int] = None,
        detection_mode: str = "quick",
        max_concurrency: int = 3,
    ) -> AnalysisResult:
        spec = resolve_youtube_media_spec(
            url=url,
            processing_mode=processing_mode,
            start_time=start_time,
            end_time=end_time,
            probe_duration=probe_duration,
        )
        eff_mode = "quick" if ingest_strategy == "quick" else detection_mode
        return self._run_with_chunked_ffmpeg_pipeline(
            spec=spec,
            detection_mode=eff_mode,
            chunk_duration_sec=chunk_duration_sec,
            start_time=start_time,
            end_time=end_time,
            max_chunks=max_chunks,
            max_concurrency=max_concurrency,
        )

    def _run_with_chunked_ffmpeg_pipeline(
        self,
        spec: YouTubeMediaSpec,
        detection_mode: str = "quick",
        chunk_duration_sec: int = 40,
        start_time: Optional[str | int] = None,
        end_time: Optional[str | int] = None,
        max_chunks: Optional[int] = None,
        max_concurrency: int = 3,
    ) -> AnalysisResult:
        t0 = time.perf_counter()
        spec.ingestion_method = f"ffmpeg_{detection_mode}_audio"
        spec.processing_mode = f"{detection_mode}_{chunk_duration_sec}s"

        chunk_records: List[ChunkAnalysisRecord] = []
        final_report: Optional[DialectAnalysisReport] = None
        last_interaction_id = ""
        cleaned = False
        final_telemetry: Optional[PerformanceTelemetry] = None

        for event in self.analyze_youtube_chunks_stream(
            url=spec.canonical_url,
            detection_mode=detection_mode,
            chunk_duration_sec=chunk_duration_sec,
            start_time=start_time,
            end_time=end_time,
            max_chunks=max_chunks,
            max_concurrency=max_concurrency,
        ):
            if event.stage == "error":
                raise RuntimeError(event.error or event.message)
            if event.stage in ("chunk_completed", "chunk_error") and event.current_chunk:
                chunk_records.append(event.current_chunk)
                if event.current_chunk.interaction_id:
                    last_interaction_id = event.current_chunk.interaction_id
            if event.stage == "completed":
                final_report = event.final_report
                cleaned = event.temp_files_cleaned
                final_telemetry = event.telemetry

        if final_report is None:
            raise RuntimeError("Chunked analysis pipeline exited without producing a final report.")

        elapsed = time.perf_counter() - t0
        return AnalysisResult(
            report=final_report,
            interaction_id=last_interaction_id or "chunked_pipeline",
            media_spec=spec,
            model=self.model,
            elapsed_seconds=elapsed,
            chunk_records=sorted(chunk_records, key=lambda r: r.chunk_index),
            telemetry=final_telemetry,
            temp_files_cleaned=cleaned,
        )

    def ask_followup(
        self,
        previous_interaction_id: str,
        question: str,
    ) -> Dict[str, str]:
        if not previous_interaction_id:
            raise ValueError("previous_interaction_id is required for stateful follow-up.")
        if not question or not question.strip():
            raise ValueError("Follow-up question cannot be empty.")

        payload = {
            "model": self.model,
            "previous_interaction_id": previous_interaction_id,
            "system_instruction": (
                self.system_instruction
                + "\nAnswer the user's follow-up question clearly in both English and Arabic where helpful."
            ),
            "input": [{"type": "text", "text": question.strip()}],
            "generation_config": {"thinking_level": "low"},
        }
        data, _, _, _ = self._send_interactions_request(payload=payload)
        return {
            "interaction_id": str(data.get("id") or previous_interaction_id),
            "answer": str(data.get("output_text") or ""),
        }

    def analyze_batch(
        self,
        urls: List[str],
        processing_mode: str = "auto",
        ingest_strategy: str = "quick",
        chunk_duration_sec: int = 40,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for raw_url in urls:
            clean_url = raw_url.strip()
            if not clean_url or clean_url.startswith("#"):
                continue
            try:
                res = self.analyze_youtube(
                    url=clean_url,
                    processing_mode=processing_mode,
                    ingest_strategy=ingest_strategy,
                    chunk_duration_sec=chunk_duration_sec,
                )
                results.append({"status": "ok", "url": clean_url, "result": res.to_dict()})
            except Exception as exc:
                results.append({"status": "error", "url": clean_url, "error": str(exc)})
        return results


def extract_youtube_id_and_start_safe(url: str) -> Tuple[str, Optional[int]]:
    from .youtube_ingest import extract_youtube_id_and_start

    return extract_youtube_id_and_start(url)


def export_batch_to_csv(batch_results: List[Dict[str, Any]], csv_path: str | Path) -> None:
    fieldnames = [
        "url",
        "status",
        "dominant_regional_group",
        "dominant_regional_group_ar",
        "dominant_country_dialect",
        "dominant_country_dialect_ar",
        "dominant_sub_dialect",
        "overall_confidence_percent",
        "top_candidates_summary",
        "is_dialect_ambiguous",
        "executive_summary_en",
        "executive_summary_ar",
        "error",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in batch_results:
            if item.get("status") != "ok":
                writer.writerow(
                    {
                        "url": item.get("url", ""),
                        "status": "error",
                        "error": item.get("error", ""),
                    }
                )
                continue
            data = item["result"]["analysis"]
            cands = "; ".join(
                f"{c['country_dialect']} ({c['sub_dialect']}): {c['probability_percent']}%"
                for c in data.get("top_candidates", [])
            )
            writer.writerow(
                {
                    "url": item.get("url", ""),
                    "status": "ok",
                    "dominant_regional_group": data.get("dominant_regional_group", ""),
                    "dominant_regional_group_ar": data.get("dominant_regional_group_ar", ""),
                    "dominant_country_dialect": data.get("dominant_country_dialect", ""),
                    "dominant_country_dialect_ar": data.get("dominant_country_dialect_ar", ""),
                    "dominant_sub_dialect": data.get("dominant_sub_dialect", ""),
                    "overall_confidence_percent": data.get("overall_confidence_percent", ""),
                    "top_candidates_summary": cands,
                    "is_dialect_ambiguous": data.get("edge_cases", {}).get("is_dialect_ambiguous", False),
                    "executive_summary_en": data.get("executive_summary_en", ""),
                    "executive_summary_ar": data.get("executive_summary_ar", ""),
                    "error": "",
                }
            )
