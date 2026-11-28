"""
Comprehensive Test Suite for the Optimized Arabic Dialect Detector:
1. Short Lebanese, Saudi, Bahraini, and MSA speech samples
2. Non-Arabic speech & Insufficient Evidence handling
3. Mixed dialects & speaker changes across chunks
4. Background music & VAD silence skipping
5. Longer videos: Quick Detection Mode (multi-zone VAD sampling + early stopping)
   and Full Analysis Mode (controlled parallel requests + rate limiting)
6. Model verification (`gemini-3.8-flash`, no silent substitution)
7. Result caching, cooperative cancellation (`cancel_event`), and temp file cleanup
"""

import json
import math
import struct
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from dialect_detector.analyzer import (
    MODEL_ID,
    ArabicDialectAnalyzer,
    clear_analysis_cache,
)
from dialect_detector.audio_pipeline import (
    DownloadedAudioInfo,
    TemporaryAudioWorkspace,
    UnsupportedVideoError,
    compute_vad_frame_mask,
    convert_and_split_audio_ffmpeg,
    normalize_audio_to_pcm16_ffmpeg,
    resolve_ffmpeg_binary,
    retrieve_youtube_audio_only,
    select_quick_speech_chunks,
    slice_full_audio_chunks_with_vad,
)
from dialect_detector.taxonomy import DIALECT_PROFILES, REGIONAL_GROUPS
from dialect_detector.youtube_ingest import (
    build_gemini_video_input_part,
    extract_youtube_id_and_start,
    parse_timestamp_to_seconds,
    resolve_youtube_media_spec,
)
from web_app import get_taxonomy


def _create_synthetic_speech_wav(
    path: Path,
    duration_sec: int = 30,
    sample_rate: int = 16000,
    silent: bool = False,
) -> None:
    """
    Creates a synthetic WAV file with speech-like amplitude modulation and zero-crossings
    (or pure silence when `silent=True`) to test FFmpeg normalization and VAD.
    """
    t = np.linspace(0, duration_sec, duration_sec * sample_rate, endpoint=False)
    if silent:
        sig = np.zeros_like(t, dtype=np.int16)
    else:
        # Modulated 450Hz + 1200Hz formant-like signal with syllable-like envelope
        carrier = 0.6 * np.sin(2.0 * np.pi * 450.0 * t) + 0.4 * np.sin(2.0 * np.pi * 1200.0 * t)
        envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t))
        sig = (carrier * envelope * 14000.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(sig.tobytes())


def make_dialect_chunk_json(
    dialect: str,
    sub_dialect: str,
    regional_group: str,
    regional_group_ar: str,
    dialect_ar: str,
    confidence: int = 90,
    is_arabic: bool = True,
    audio_note: str = "Clear studio speech",
    speaker: str = "Speaker 1",
    ambiguous: bool = False,
) -> str:
    payload = {
        "is_arabic_speech_present": is_arabic,
        "audio_quality_note": audio_note,
        "dominant_regional_group": regional_group if is_arabic else "No Arabic Speech",
        "dominant_regional_group_ar": regional_group_ar if is_arabic else "لا يوجد كلام عربي",
        "dominant_country_dialect": dialect if is_arabic else "No Arabic Speech",
        "dominant_country_dialect_ar": dialect_ar if is_arabic else "لا يوجد كلام عربي",
        "dominant_sub_dialect": sub_dialect if is_arabic else audio_note,
        "dominant_sub_dialect_ar": sub_dialect,
        "confidence_percent": confidence if is_arabic else 0,
        "is_dialect_ambiguous": ambiguous,
        "top_candidates": (
            [
                {
                    "regional_group": regional_group,
                    "regional_group_ar": regional_group_ar,
                    "country_dialect": dialect,
                    "country_dialect_ar": dialect_ar,
                    "sub_dialect": sub_dialect,
                    "probability_percent": confidence,
                    "confidence_level": "High" if confidence >= 75 else "Medium",
                    "distinguishing_reasons": f"Clear {dialect} ({sub_dialect}) phonetic and lexical markers.",
                }
            ]
            if is_arabic
            else []
        ),
        "speakers_detected": (
            [
                {
                    "speaker_label": speaker,
                    "detected_regional_group": regional_group,
                    "detected_country_dialect": dialect,
                    "sub_dialect": sub_dialect,
                    "msa_mixing_percent": 100 if dialect == "Modern Standard Arabic (MSA)" else 10,
                    "speaker_reliability": "High",
                    "notes": f"Spoken in {dialect} ({sub_dialect}).",
                }
            ]
            if is_arabic
            else []
        ),
        "phonetic_markers": (
            [
                {
                    "timestamp": "00:03",
                    "feature_name": f"{dialect} signature consonant realization",
                    "arabic_word_heard": "كلمة",
                    "phonetic_realization": "Diagnostic realization",
                    "diagnostic_value": f"Separates {dialect} from neighboring varieties.",
                }
            ]
            if is_arabic
            else []
        ),
        "lexical_markers": (
            [
                {
                    "timestamp": "00:06",
                    "word_or_phrase_ar": "مفردة",
                    "transliteration": "mufrada",
                    "meaning_en": "lexical item",
                    "associated_dialect": dialect,
                    "why_diagnostic": f"Characteristic {dialect} vocabulary.",
                }
            ]
            if is_arabic
            else []
        ),
        "verbatim_arabic_transcript": f"نص تجريبي باللهجة {dialect_ar}." if is_arabic else "",
        "english_translation": f"Sample speech in {dialect}." if is_arabic else "",
        "chunk_reasoning_en": f"Detected {dialect} ({sub_dialect})." if is_arabic else audio_note,
        "chunk_reasoning_ar": f"تم رصد اللهجة {dialect_ar}." if is_arabic else "لا يوجد كلام عربي.",
    }
    return json.dumps(payload, ensure_ascii=False)


@pytest.mark.parametrize(
    "dialect,sub_dialect,reg_group,reg_ar,dial_ar",
    [
        ("Lebanese", "Beiruti / Mount Lebanon", "Levantine (Shami)", "شامي", "لبناني"),
        ("Saudi", "Najdi (Riyadh/Central)", "Gulf (Khaliji)", "خليجي", "سعودي"),
        ("Bahraini", "Bahraini Sunni Khaliji", "Gulf (Khaliji)", "خليجي", "بحريني"),
        ("Modern Standard Arabic (MSA)", "Media Broadcast MSA", "Modern Standard Arabic (MSA / Fusha)", "اللغة العربية الفصحى", "فصحى"),
    ],
)
def test_short_dialect_samples_quick_mode(
    monkeypatch, dialect, sub_dialect, reg_group, reg_ar, dial_ar
):
    """Tests Quick Detection Mode on short Lebanese, Saudi, Bahraini, and MSA speech samples."""
    clear_analysis_cache()

    def fake_retrieve(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "short_sample.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=12)
        return DownloadedAudioInfo(
            video_id="9hE5-98ZeCg",
            canonical_url="https://www.youtube.com/watch?v=9hE5-98ZeCg",
            title=f"Short {dialect} Clip",
            uploader="Dialect Channel",
            duration_seconds=12.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
            retrieval_ms=42.0,
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve)

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        id=f"v1_{dialect}",
        status="completed",
        output_text=make_dialect_chunk_json(
            dialect=dialect,
            sub_dialect=sub_dialect,
            regional_group=reg_group,
            regional_group_ar=reg_ar,
            dialect_ar=dial_ar,
            confidence=91,
        ),
    )

    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client

    events = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=9hE5-98ZeCg",
            detection_mode="quick",
            use_cache=False,
        )
    )

    final_ev = events[-1]
    assert final_ev.stage == "completed"
    assert final_ev.temp_files_cleaned is True
    assert final_ev.final_report is not None
    assert final_ev.final_report.dominant_country_dialect == dialect
    assert final_ev.final_report.dominant_sub_dialect == sub_dialect
    assert final_ev.final_report.overall_confidence_percent >= 85
    assert final_ev.telemetry is not None
    assert final_ev.telemetry.yt_dlp_retrieval_ms == 42.0
    assert final_ev.telemetry.ffmpeg_normalization_ms >= 0.0
    assert final_ev.telemetry.time_to_first_result_ms > 0.0


def test_long_video_quick_mode_early_stopping(monkeypatch):
    """
    Tests Quick Detection Mode on a longer video (120s):
    - Samples 3 representative 12s windows from early, middle, and late zones.
    - Stops early immediately after Sample #1 when confidence >= 85% and markers >= 2,
      avoiding unnecessary API calls for Samples #2 and #3!
    """
    clear_analysis_cache()

    def fake_retrieve_long(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "long_video.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=90)
        return DownloadedAudioInfo(
            video_id="dQw4w9WgXcQ",
            canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="Long Saudi Podcast",
            uploader="Riyadh Podcast",
            duration_seconds=90.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
            retrieval_ms=65.0,
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve_long)

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        id="v1_saudi_1",
        status="completed",
        output_text=make_dialect_chunk_json(
            dialect="Saudi",
            sub_dialect="Najdi",
            regional_group="Gulf (Khaliji)",
            regional_group_ar="خليجي",
            dialect_ar="سعودي",
            confidence=92,
        ),
    )

    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client

    events = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            detection_mode="quick",
            quick_sample_duration_sec=12,
            max_quick_samples=3,
            use_cache=False,
        )
    )

    stages = [e.stage for e in events]
    assert "early_stopped" in stages
    assert stages[-1] == "completed"
    # Only 1 Gemini API request should have been made because early stop triggered after Sample #1!
    assert mock_client.interactions.create.call_count == 1
    assert events[-1].telemetry.early_stopped is True


def test_full_analysis_mode_parallel_and_mixed_dialects(monkeypatch):
    """
    Tests Full Analysis Mode with controlled parallel Gemini requests (`max_concurrency=2`)
    on a multi-speaker video mixing Lebanese and Bahraini speakers.
    """
    clear_analysis_cache()

    def fake_retrieve_mixed(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "mixed_interview.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=40)
        return DownloadedAudioInfo(
            video_id="abc123XYZ_-",
            canonical_url="https://www.youtube.com/watch?v=abc123XYZ_-",
            title="Beirut-Manama Dialogue",
            uploader="Pan-Arab TV",
            duration_seconds=40.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
            retrieval_ms=50.0,
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve_mixed)

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        SimpleNamespace(
            id="v1_mix_1",
            status="completed",
            output_text=make_dialect_chunk_json(
                dialect="Lebanese",
                sub_dialect="Beiruti",
                regional_group="Levantine (Shami)",
                regional_group_ar="شامي",
                dialect_ar="لبناني",
                confidence=88,
                speaker="Speaker 1 (Lebanese Host)",
            ),
        ),
        SimpleNamespace(
            id="v1_mix_2",
            status="completed",
            output_text=make_dialect_chunk_json(
                dialect="Bahraini",
                sub_dialect="Bahrani",
                regional_group="Gulf (Khaliji)",
                regional_group_ar="خليجي",
                dialect_ar="بحريني",
                confidence=86,
                speaker="Speaker 2 (Bahraini Guest)",
            ),
        ),
    ]

    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client

    events = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=abc123XYZ_-",
            detection_mode="full",
            chunk_duration_sec=20,
            max_concurrency=2,
            min_request_interval_sec=0.05,
            use_cache=False,
        )
    )

    final_ev = events[-1]
    assert final_ev.stage == "completed"
    agg = final_ev.aggregate_summary
    assert agg is not None
    assert agg["is_mixed_dialects"] is True
    assert agg["verdict_status"] == "Mixed Dialects"
    assert len(agg["speakers_summary"]) == 2


def test_non_arabic_and_background_music_and_vad_silence(monkeypatch):
    """
    Tests:
    1. Pure silence audio -> skipped automatically by VAD without calling Gemini (`No Arabic Speech`).
    2. Non-Arabic speech / heavy background music -> returns `No Arabic Speech`.
    """
    clear_analysis_cache()

    # 1. Pure silence test
    def fake_retrieve_silent(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "silent.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=15, silent=True)
        return DownloadedAudioInfo(
            video_id="11111111111",
            canonical_url="https://www.youtube.com/watch?v=11111111111",
            title="Silent Clip",
            uploader="Test",
            duration_seconds=15.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve_silent)
    mock_client = MagicMock()
    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client

    events_silent = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=11111111111",
            detection_mode="quick",
            use_cache=False,
        )
    )
    assert events_silent[-1].aggregate_summary["verdict_status"] == "No Arabic Speech"
    # Zero Gemini API calls should be made on pure silence!
    assert mock_client.interactions.create.call_count == 0

    # 2. Non-Arabic / Music-only clip where VAD sees sound energy but Gemini identifies no Arabic speech
    def fake_retrieve_music(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "music.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=12, silent=False)
        return DownloadedAudioInfo(
            video_id="22222222222",
            canonical_url="https://www.youtube.com/watch?v=22222222222",
            title="English Song",
            uploader="Music Channel",
            duration_seconds=12.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve_music)
    mock_client.interactions.create.return_value = SimpleNamespace(
        id="v1_music",
        status="completed",
        output_text=make_dialect_chunk_json(
            dialect="None",
            sub_dialect="Music / Non-Arabic",
            regional_group="No Arabic Speech",
            regional_group_ar="لا يوجد كلام عربي",
            dialect_ar="لا يوجد كلام عربي",
            confidence=0,
            is_arabic=False,
            audio_note="Background music and English vocals only",
        ),
    )

    events_music = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=22222222222",
            detection_mode="quick",
            use_cache=False,
        )
    )
    assert events_music[-1].aggregate_summary["verdict_status"] == "No Arabic Speech"
    assert events_music[-1].final_report.edge_cases.is_arabic_speech_present is False


def test_model_verification_and_no_silent_substitution():
    """Verifies that `gemini-3-flash-preview` is the default and unsupported models are rejected."""
    assert MODEL_ID == "gemini-3-flash-preview"
    with pytest.raises(ValueError, match="Model substitution is forbidden"):
        ArabicDialectAnalyzer(api_key="test-key", model="gemini-2.5-flash")

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        id="v1_verify", status="completed", output_text="OK"
    )
    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client
    info = analyzer.verify_gemini_model()
    assert info["valid"] is True
    assert info["model"] == "gemini-3-flash-preview"
    assert info["latency_ms"] >= 0.0


def test_cancellation_and_result_caching(monkeypatch):
    """Tests result caching (0ms second hit) and cooperative cancellation via `cancel_event`."""
    clear_analysis_cache()

    def fake_retrieve(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "cache_test.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=10)
        return DownloadedAudioInfo(
            video_id="33333333333",
            canonical_url="https://www.youtube.com/watch?v=33333333333",
            title="Cache Test",
            uploader="Test",
            duration_seconds=10.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve)
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        id="v1_cache",
        status="completed",
        output_text=make_dialect_chunk_json(
            dialect="Bahraini",
            sub_dialect="Bahrani",
            regional_group="Gulf (Khaliji)",
            regional_group_ar="خليجي",
            dialect_ar="بحريني",
            confidence=89,
        ),
    )

    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client

    # First run populates cache
    ev1 = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=33333333333",
            detection_mode="quick",
            use_cache=True,
        )
    )
    assert ev1[-1].telemetry.cache_hit is False
    assert mock_client.interactions.create.call_count == 1

    # Second run hits cache without calling yt-dlp, FFmpeg, or Gemini
    ev2 = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=33333333333",
            detection_mode="quick",
            use_cache=True,
        )
    )
    assert ev2[-1].telemetry.cache_hit is True
    assert mock_client.interactions.create.call_count == 1

    # Test Cancel Event
    cancel_ev = threading.Event()
    cancel_ev.set()
    ev_cancel = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=33333333333",
            detection_mode="quick",
            use_cache=False,
            cancel_event=cancel_ev,
        )
    )
    assert ev_cancel[-1].stage == "cancelled"
    assert ev_cancel[-1].temp_files_cleaned is True


def test_quota_exceeded_fast_fail_and_status_separation(monkeypatch):
    """
    Verifies Requirement 1, 2, 6, 7, 8, 9:
    - Detects HTTP 429 quota error BEFORE retrying (0 retries, 1 request sent).
    - Extracts the exact retry time ('9h50m54s').
    - Sets verdict_status to 'API Quota Exceeded' (never 'No Arabic Speech' or 'Unknown').
    - Final event is stage='error' (never stage='completed' with success icon).
    - Never silently switches to another model.
    """
    clear_analysis_cache()

    def fake_retrieve(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "quota_test.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=25)
        return DownloadedAudioInfo(
            video_id="44444444444",
            canonical_url="https://www.youtube.com/watch?v=44444444444",
            title="Quota Test Clip",
            uploader="Test",
            duration_seconds=25.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve)

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = RuntimeError(
        "HTTP 429: Rate limit exceeded for model gemini-3.8-flash (limit: 20 requests per day on Free Tier). Please retry in 9h50m54s or upgrade your tier."
    )

    analyzer = ArabicDialectAnalyzer(api_key="test-key", model="gemini-3.8-flash", max_retries=3)
    analyzer.client = mock_client

    events = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=44444444444",
            detection_mode="quick",
            max_quick_samples=2,
            use_cache=False,
        )
    )

    # Must NOT retry when quota is exhausted -> exactly 1 API request sent!
    assert mock_client.interactions.create.call_count == 1
    final_ev = events[-1]
    assert final_ev.stage == "error"
    assert final_ev.is_quota_exceeded is True
    assert final_ev.quota_retry_after == "9h50m54s"
    assert final_ev.final_report is None

    agg = final_ev.aggregate_summary
    assert agg is not None
    assert agg["verdict_status"] == "API Quota Exceeded"
    assert agg["is_failed"] is True
    assert agg["quota_retry_after"] == "9h50m54s"
    assert final_ev.telemetry.gemini_requests_sent == 1
    assert final_ev.telemetry.gemini_requests_failed == 1
    assert final_ev.telemetry.model_id == "gemini-3.8-flash"


def test_two_speakers_different_dialects_same_segment(monkeypatch):
    """
    Verifies multi-speaker diarization & per-speaker dialect detection within a single
    interview segment (e.g., Speaker 1 speaking Syrian and Speaker 2 speaking Iraqi).
    """
    clear_analysis_cache()

    def fake_retrieve(url, workspace_dir, **kwargs):
        raw_path = workspace_dir / "interview_syrian_iraqi.wav"
        _create_synthetic_speech_wav(raw_path, duration_sec=15)
        return DownloadedAudioInfo(
            video_id="55555555555",
            canonical_url="https://www.youtube.com/watch?v=55555555555",
            title="Syrian & Iraqi Interview",
            uploader="Interview Channel",
            duration_seconds=15.0,
            raw_audio_path=raw_path,
            audio_ext=".wav",
            retrieval_ms=35.0,
        )

    monkeypatch.setattr("dialect_detector.analyzer.retrieve_youtube_audio_only", fake_retrieve)

    fast_interview_json = json.dumps(
        {
            "is_arabic": True,
            "audio_note": "Clear two-speaker interview",
            "regional_group": "Levantine (Shami)",
            "regional_group_ar": "شامي",
            "dialect": "Syrian",
            "dialect_ar": "سوري",
            "sub_dialect": "Damascene",
            "sub_dialect_ar": "دمشقي",
            "confidence": 92,
            "runner_up_dialect": "Iraqi",
            "runner_up_dialect_ar": "عراقي",
            "runner_up_sub_dialect": "Baghdadi",
            "runner_up_prob": 45,
            "speaker_label": "Speaker 1 (Host)",
            "speakers": [
                "Speaker 1 (Host) | Levantine (Shami) | Syrian | سوري | Damascene | 93 | 10 | شو أخبارك اليوم؟ | Uses Levantine شو and Damascene glottal qaf",
                "Speaker 2 (Guest) | Mesopotamian (Iraqi) | Iraqi | عراقي | Baghdadi | 95 | 5 | شلونك عيني شكو ماكو؟ | Uses Iraqi شلونك and شكو ماكو",
            ],
            "msa_mixing_percent": 8,
            "phonetic_cues": [
                "00:02 | Glottal stop for ق | قدام | [ʔ] | Classic Damascene Syrian realization",
                "00:08 | Velar [g] for ق | گلت | [g] | Characteristic Baghdadi Iraqi realization",
            ],
            "lexical_cues": [
                "00:03 | شو | shū | what | Syrian Levantine marker",
                "00:09 | شكو ماكو | shaku maku | what's up | Iconic Iraqi marker",
            ],
            "arabic_quote": "شو أخبارك اليوم؟ — شلونك عيني شكو ماكو؟",
            "english_translation": "How are you today? — How are you my friend, what's new?",
            "reasoning_en": "Speaker 1 speaks Damascene Syrian while Speaker 2 responds in Baghdadi Iraqi.",
            "reasoning_ar": "المتحدث الأول يتحدث باللهجة السورية الدمشقية بينما المتحدث الثاني يجيب باللهجة العراقية البغدادية.",
        },
        ensure_ascii=False,
    )

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        id="v1_interview", status="completed", output_text=fast_interview_json
    )

    analyzer = ArabicDialectAnalyzer(api_key="test-key")
    analyzer.client = mock_client

    events = list(
        analyzer.analyze_youtube_chunks_stream(
            url="https://www.youtube.com/watch?v=55555555555",
            detection_mode="quick",
            use_cache=False,
        )
    )

    final_ev = events[-1]
    assert final_ev.stage == "completed"
    agg = final_ev.aggregate_summary
    assert agg is not None
    assert agg["verdict_status"] == "Mixed Dialects"
    assert agg["is_mixed_dialects"] is True
    assert len(agg["speakers_summary"]) == 2
    assert agg["speakers_summary"][0]["speaker_label"] == "Speaker 1 (Host)"
    assert agg["speakers_summary"][0]["dominant_country_dialect"] == "Syrian"
    assert agg["speakers_summary"][0]["dominant_country_dialect_ar"] == "سوري"
    assert agg["speakers_summary"][1]["speaker_label"] == "Speaker 2 (Guest)"
    assert agg["speakers_summary"][1]["dominant_country_dialect"] == "Iraqi"
    assert agg["speakers_summary"][1]["dominant_country_dialect_ar"] == "عراقي"

    rep = final_ev.final_report
    assert rep is not None
    assert len(rep.speakers_and_code_switching) == 2
    assert "Syrian" in rep.executive_summary_en and "Iraqi" in rep.executive_summary_en
    assert "سوري" in rep.executive_summary_ar and "عراقي" in rep.executive_summary_ar


