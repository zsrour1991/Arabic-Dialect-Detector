"""
Professional Bilingual Streamlit UI for the Arabic Dialect Detector.

Features:
- High-legibility Arabic & English typography using Google Fonts ('Cairo', 'IBM Plex Sans Arabic', 'Plus Jakarta Sans').
- Full-width, non-truncating custom HTML Hero Verdict Cards (replaces cramped `st.metric` truncation).
- Side-by-side Bilingual Executive Summary (English + large RTL Arabic).
- Custom probability distribution bars, structured phonetic/lexical evidence cards,
  timestamped dialect timeline, and one-click JSON report export.
- Quota-aware error surfacing, zero-quota preflight check, and automatic submodule hot-reload.
"""

import html
import importlib
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

import streamlit as st

import dialect_detector.schemas as _dd_schemas
import dialect_detector.audio_pipeline as _dd_audio
import dialect_detector.analyzer as _dd_analyzer

# Hot-reload backend modules on Streamlit rerun
importlib.reload(_dd_schemas)
importlib.reload(_dd_audio)
importlib.reload(_dd_analyzer)

from dialect_detector.analyzer import (
    MODEL_ID,
    SUPPORTED_MODELS,
    ArabicDialectAnalyzer,
    ChunkAnalysisRecord,
    clear_analysis_cache,
    find_latest_working_model,
)
from dialect_detector.audio_pipeline import resolve_ffmpeg_binary
from dialect_detector.taxonomy import DIALECT_PROFILES

st.set_page_config(
    page_title="Arabic Dialect Detector • كاشف اللهجات العربية",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional Typography & Dashboard CSS (Cairo + IBM Plex Sans Arabic + Plus Jakarta Sans)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@500;600;700;800&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans Arabic', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1360px !important;
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #172554 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.4rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.25);
    }
    .hero-title-en {
        color: #f8fafc;
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-title-ar {
        font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif !important;
        color: #38bdf8;
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0.15rem 0 0.4rem 0;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.98rem;
        margin: 0;
        font-weight: 400;
    }
    .hero-model-badge {
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #7dd3fc;
        padding: 0.55rem 1.1rem;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 700;
        white-space: nowrap;
    }

    /* Non-Truncating Verdict Cards Grid */
    .verdict-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
        gap: 1rem;
        margin: 0.9rem 0 1.35rem 0;
    }
    .v-card {
        background: #111827;
        border: 1px solid #283548;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.16);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .v-card-accent {
        border-color: #0284c7;
        background: linear-gradient(160deg, #0f172a 0%, #172554 100%);
    }
    .v-card-label {
        color: #94a3b8;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.45rem;
    }
    .v-card-val-en {
        color: #f8fafc;
        font-size: 1.28rem;
        font-weight: 800;
        line-height: 1.35;
        word-wrap: break-word;
    }
    .v-card-val-ar {
        font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif !important;
        color: #fbbf24;
        font-size: 1.32rem;
        font-weight: 700;
        direction: rtl;
        text-align: right;
        margin-top: 0.35rem;
        line-height: 1.45;
    }
    .v-card-sub {
        color: #38bdf8;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 0.4rem;
    }

    /* Candidate Probability Bars */
    .prob-container {
        background: #111827;
        border: 1px solid #283548;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1.25rem;
    }
    .prob-row {
        margin-bottom: 0.9rem;
    }
    .prob-row:last-child {
        margin-bottom: 0;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.35rem;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .prob-title {
        color: #f1f5f9;
        font-size: 1.04rem;
        font-weight: 700;
    }
    .prob-title-ar {
        font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif !important;
        color: #fbbf24;
        font-size: 1.12rem;
        font-weight: 700;
        margin: 0 0.35rem;
    }
    .prob-pct {
        color: #38bdf8;
        font-size: 1.05rem;
        font-weight: 800;
    }
    .prob-track {
        width: 100%;
        height: 10px;
        background: #1e293b;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        background: linear-gradient(90deg, #0ea5e9, #8b5cf6);
        border-radius: 999px;
    }
    .prob-reason {
        color: #cbd5e1;
        font-size: 0.92rem;
        margin-top: 0.3rem;
        line-height: 1.5;
    }

    /* High-Legibility Bilingual Summary & Arabic Quote Cards */
    .summary-card-en {
        background: #111827;
        border: 1px solid #283548;
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        color: #f1f5f9;
        font-size: 1.04rem;
        line-height: 1.75;
        height: 100%;
    }
    .summary-card-ar {
        font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif !important;
        direction: rtl;
        text-align: right;
        background: #111827;
        border: 1px solid #283548;
        border-right: 4px solid #fbbf24;
        border-radius: 12px;
        padding: 1.15rem 1.4rem;
        color: #f8fafc;
        font-size: 1.22rem;
        font-weight: 500;
        line-height: 1.95;
        height: 100%;
    }
    .ar-quote-box {
        font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif !important;
        direction: rtl;
        text-align: right;
        background: rgba(251, 191, 36, 0.09);
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-right: 5px solid #f59e0b;
        padding: 0.95rem 1.25rem;
        border-radius: 10px;
        color: #fef3c7;
        font-size: 1.26rem;
        font-weight: 600;
        line-height: 1.9;
        margin: 0.55rem 0;
    }
    .en-trans-box {
        background: rgba(56, 189, 248, 0.08);
        border-left: 3px solid #38bdf8;
        padding: 0.7rem 1rem;
        border-radius: 8px;
        color: #e2e8f0;
        font-size: 1.0rem;
        line-height: 1.6;
        margin-top: 0.35rem;
    }
    .marker-item {
        background: #161f33;
        border: 1px solid #293856;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.98rem;
        line-height: 1.6;
        color: #e2e8f0;
    }
    .marker-ar-word {
        font-family: 'Cairo', 'IBM Plex Sans Arabic', sans-serif !important;
        color: #fbbf24;
        font-size: 1.18rem;
        font-weight: 700;
        padding: 0 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults = {
        "chunk_records": [],
        "aggregate_summary": None,
        "final_report": None,
        "video_info": None,
        "telemetry": None,
        "temp_files_cleaned": False,
        "last_interaction_id": None,
        "cancel_event": threading.Event(),
        "is_running": False,
        "model_verification": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def render_live_verdict_banner(
    container: Any,
    agg: Dict[str, Any],
    telemetry_dict: Optional[Dict[str, Any]] = None,
    is_final: bool = False,
    early_stop_reason: str = "",
) -> None:
    """
    Renders non-truncating, high-contrast Hero Verdict Cards & Candidate Probability Bars.
    Never displays a success icon when analysis fails or is incomplete.
    """
    with container.container():
        verdict_status = agg.get("verdict_status", "Detected")
        is_failed = agg.get("is_failed", False) or verdict_status in ("API Quota Exceeded", "API Error")
        is_incomplete = agg.get("is_incomplete", False)
        quota_retry = agg.get("quota_retry_after") or (
            telemetry_dict.get("quota_retry_after") if telemetry_dict else None
        )

        if verdict_status == "API Quota Exceeded":
            st.markdown("### 🚫 Analysis Failed — API Quota Exceeded")
            retry_note = f" Please retry in **{quota_retry}**." if quota_retry else ""
            st.error(
                f"🚫 **API Quota Exceeded:** The configured model's request quota has been exhausted.{retry_note} "
                f"*(No automatic model substitution was performed. You can select another supported model in the sidebar if needed.)*"
            )
        elif is_failed:
            st.markdown("### ❌ Analysis Failed — API Error")
            errors = agg.get("errors") or []
            err_msg = errors[0] if errors else agg.get("dominant_sub_dialect", "Gemini API request failed.")
            if "503" in err_msg or "high demand" in err_msg.lower():
                st.error(
                    f"⚠️ **Google Server High Demand (HTTP 503):** {err_msg}\n\n"
                    f"💡 **How to run immediately:** In the **left sidebar**, select **`gemini-3-flash-preview`**, **`gemini-3.5-flash-lite`**, or **`gemini-3.1-flash-lite`**, and click **🚀 Start Analysis** again."
                )
            else:
                st.error(f"❌ **Gemini API Error:** {err_msg}")
        elif is_incomplete:
            st.markdown(
                f"### ⚠️ Incomplete Analysis Verdict ({agg.get('chunks_succeeded', 0)}/{agg.get('total_chunks', 0)} segments succeeded)"
            )
            if quota_retry:
                st.warning(
                    f"⚠️ **Partial Results Only:** Later segments stopped because **API Quota Exceeded** (retry in **{quota_retry}**)."
                )
            else:
                st.warning("⚠️ **Partial Results Only:** One or more audio segments encountered an API error.")
        elif is_final:
            st.markdown("### ✅ Final Consolidated Dialect Verdict • النتيجة النهائية لتحليل اللهجة")
        else:
            st.markdown(
                f"### ⚡ Live Incremental Result ({agg.get('chunks_completed', 0)}/{agg.get('total_chunks', 0)} segments processed)"
            )

        if not is_failed:
            if verdict_status == "No Arabic Speech":
                st.warning(
                    "🔇 **No Arabic Speech Detected (لا يوجد كلام عربي):** The analyzed audio segments contain non-Arabic speech, background music, or silence."
                )
            elif verdict_status == "Insufficient Evidence":
                st.warning(
                    "⚠️ **Insufficient Evidence (أدلة صوتية غير كافية):** Spoken Arabic duration or acoustic clarity is too low for a high-certainty dialect verdict."
                )
            elif verdict_status == "Unknown":
                st.warning(
                    "❓ **Unknown Dialect (لهجة غير محددة):** Could not reliably match the spoken audio to a known Arabic dialect profile."
                )
            elif verdict_status == "Mixed Dialects":
                st.info(f"🔀 **{agg.get('mixed_dialects_summary', 'Mixed Dialects Detected')}**")

        if early_stop_reason and not is_failed:
            st.success(f"⚡ **Quick Detection Early Stop:** {early_stop_reason}")

        req_sent = telemetry_dict.get("gemini_requests_sent", 0) if telemetry_dict else 0
        req_ok = telemetry_dict.get("gemini_requests_succeeded", 0) if telemetry_dict else 0
        cache_hits = telemetry_dict.get("cache_hits_count", 0) if telemetry_dict else 0
        api_ms = telemetry_dict.get("gemini_api_network_ms", 0.0) if telemetry_dict else 0.0

        reg_en = _esc(agg.get("dominant_regional_group", "N/A"))
        reg_ar = _esc(agg.get("dominant_regional_group_ar", ""))
        dial_en = _esc(agg.get("dominant_country_dialect", "N/A"))
        dial_ar = _esc(agg.get("dominant_country_dialect_ar", ""))
        sub_en = _esc(agg.get("dominant_sub_dialect", "N/A"))
        sub_ar = _esc(agg.get("dominant_sub_dialect_ar", ""))
        conf_str = f"{agg.get('overall_confidence_percent', 0)}%" if not is_failed else "Failed"
        speech_str = f"{agg.get('valid_arabic_speech_sec', 0.0)}s active Arabic speech"
        req_str = f"{req_sent} sent ({req_ok} OK, {cache_hits} cached)"
        lat_str = f"{api_ms:.0f} ms total API latency"

        st.markdown(
            f"""
            <div class="verdict-grid">
                <div class="v-card">
                    <div class="v-card-label">Tier 1 • Regional Group</div>
                    <div class="v-card-val-en">{reg_en}</div>
                    <div class="v-card-val-ar">{reg_ar}</div>
                </div>
                <div class="v-card v-card-accent">
                    <div class="v-card-label">Tier 2 • Dominant Dialect</div>
                    <div class="v-card-val-en">{dial_en}</div>
                    <div class="v-card-val-ar">{dial_ar}</div>
                </div>
                <div class="v-card">
                    <div class="v-card-label">Sub-Dialect / Register</div>
                    <div class="v-card-val-en">{sub_en}</div>
                    <div class="v-card-val-ar">{sub_ar}</div>
                </div>
                <div class="v-card">
                    <div class="v-card-label">Confidence &amp; API Telemetry</div>
                    <div class="v-card-val-en" style="color:#22c55e;">{conf_str}</div>
                    <div class="v-card-sub">{_esc(speech_str)}</div>
                    <div style="color:#94a3b8; font-size:0.84rem; margin-top:0.25rem;">{_esc(req_str)} • {_esc(lat_str)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Prominent Speaker 1 / Speaker 2 quick strip right inside the Hero Verdict Banner when 2+ speakers are detected
        spk_summary = agg.get("speakers_summary", [])
        if len(spk_summary) >= 2 and not is_failed:
            strip_cards = []
            for idx_sp, sp in enumerate(spk_summary[:4]):
                accent = "#38bdf8" if idx_sp % 2 == 0 else "#a78bfa"
                sp_lbl = _esc(sp.get("speaker_label", f"Speaker {idx_sp + 1}"))
                sp_d = _esc(sp.get("dominant_country_dialect", ""))
                sp_d_ar = _esc(sp.get("dominant_country_dialect_ar") or sp_d)
                sp_sub = _esc(sp.get("sub_dialect", ""))
                sp_reg = _esc(sp.get("dominant_regional_group", ""))
                strip_cards.append(
                    f'<div class="v-card" style="border-left: 4px solid {accent}; padding: 0.85rem 1rem;">'
                    f'<div class="v-card-label" style="color:{accent};">🎙️ {sp_lbl}</div>'
                    f'<div class="v-card-val-en" style="font-size:1.3rem;">{sp_d} <span style="font-size:0.9rem; color:#94a3b8; font-weight:500;">({sp_sub})</span></div>'
                    f'<div class="v-card-val-ar" style="font-size:1.25rem;">{sp_d_ar}</div>'
                    f'<div class="v-card-sub" style="margin-top:0.2rem;">{sp_reg}</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="verdict-grid" style="grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); margin-top:0.5rem;">'
                f"{''.join(strip_cards)}"
                f'</div>',
                unsafe_allow_html=True,
            )

        dist = agg.get("dialect_distribution", [])
        if dist and not is_failed:
            rows_html = []
            for d in dist[:4]:
                pct = max(0, min(100, int(d.get("probability_percent", 0))))
                c_en = _esc(d.get("country_dialect", ""))
                c_ar = _esc(d.get("country_dialect_ar", ""))
                s_en = _esc(d.get("sub_dialect", ""))
                c_lvl = _esc(d.get("confidence_level", ""))
                r_en = _esc(d.get("distinguishing_reasons", ""))
                rows_html.append(
                    f'<div class="prob-row">'
                    f'<div class="prob-header">'
                    f'<div>'
                    f'<span class="prob-title">{c_en}</span>'
                    f'<span class="prob-title-ar">({c_ar})</span>'
                    f'<span style="color:#94a3b8; font-size:0.92rem;">• {s_en}</span>'
                    f'</div>'
                    f'<div class="prob-pct">{pct}% <span style="font-size:0.84rem; color:#94a3b8; font-weight:600;">({c_lvl} Confidence)</span></div>'
                    f'</div>'
                    f'<div class="prob-track"><div class="prob-fill" style="width:{pct}%;"></div></div>'
                    f'<div class="prob-reason">{r_en}</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="prob-container">'
                f'<div style="color:#94a3b8; font-size:0.84rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.85rem;">'
                f'Candidate Dialect Probability Distribution • احتمالات اللهجات المرشحة'
                f'</div>'
                f"{''.join(rows_html)}"
                f'</div>',
                unsafe_allow_html=True,
            )


def render_live_timeline_and_speakers(
    timeline_placeholder: Any,
    speakers_placeholder: Any,
    agg: Dict[str, Any],
) -> None:
    with timeline_placeholder.container():
        st.markdown("#### 🕒 Timestamped Dialect Timeline • الجدول الزمني للهجات")
        timeline = agg.get("timeline_segments", [])
        if timeline:
            table_rows = [
                {
                    "Segment #": seg["chunk_index"],
                    "Timestamp": seg["timestamp_range"],
                    "Active Speech": f"{seg.get('speech_duration_sec', 0.0):.1f}s",
                    "Regional Group": seg["regional_group"],
                    "Dialect / Status": f"{seg['country_dialect']} ({seg.get('country_dialect_ar', '')})",
                    "Sub-Dialect / Detail": seg["sub_dialect"],
                    "Confidence": f"{seg['confidence_percent']}%",
                    "Speaker(s)": seg["speakers"],
                    "Arabic Excerpt": seg["sample_transcript_ar"],
                    "English Translation": seg["sample_translation_en"],
                }
                for seg in timeline
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

    with speakers_placeholder.container():
        speakers = agg.get("speakers_summary", [])
        if speakers:
            st.markdown("#### 🗣️ Detected Speakers & Individual Dialects • لهجة كل متحدث")
            spk_cards_html = []
            for idx_sp, s in enumerate(speakers):
                accent = "#38bdf8" if idx_sp % 2 == 0 else "#a78bfa"
                s_lbl = _esc(s["speaker_label"])
                s_dial = _esc(s["dominant_country_dialect"])
                s_dial_ar = _esc(s.get("dominant_country_dialect_ar") or s["dominant_country_dialect"])
                s_reg = _esc(s["dominant_regional_group"])
                s_sub = _esc(s["sub_dialect"])
                s_times = _esc(", ".join(s["time_ranges"]))
                s_msa = int(s.get("msa_code_switching_percent", 0))
                s_notes = _esc(s.get("code_switching_pattern", ""))
                spk_cards_html.append(
                    f'<div class="v-card" style="border-top: 3px solid {accent};">'
                    f'<div class="v-label" style="color:{accent};">🎙️ {s_lbl} • [{s_times}]</div>'
                    f'<div class="v-val-en">{s_dial} <span style="font-size:0.95rem; color:#94a3b8; font-weight:600;">({s_sub})</span></div>'
                    f'<div class="v-val-ar">{s_dial_ar}</div>'
                    f'<div class="v-sub" style="margin-top:0.45rem;"><strong>Region:</strong> {s_reg} &nbsp;|&nbsp; <strong>MSA Mixing:</strong> {s_msa}%</div>'
                    f'<div class="v-sub" style="margin-top:0.35rem; color:#cbd5e1;">{s_notes}</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="verdict-grid" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));">'
                f"{''.join(spk_cards_html)}"
                f'</div>',
                unsafe_allow_html=True,
            )
            spk_rows = [
                {
                    "Speaker": s["speaker_label"],
                    "Time Segments": ", ".join(s["time_ranges"]),
                    "Regional Group": s["dominant_regional_group"],
                    "Country Dialect": f"{s['dominant_country_dialect']} ({s.get('dominant_country_dialect_ar') or s['dominant_country_dialect']})",
                    "Sub-Dialect": s["sub_dialect"],
                    "MSA Mixing %": f"{s['msa_code_switching_percent']}%",
                    "Attribution Reliability": s.get("reliability", "Medium"),
                    "Notes": s["code_switching_pattern"],
                }
                for s in speakers
            ]
            st.dataframe(spk_rows, use_container_width=True, hide_index=True)


def render_single_chunk_card(rec: ChunkAnalysisRecord) -> None:
    if rec.error or rec.analysis is None:
        err_title = (
            f"🚫 Segment #{rec.chunk_index + 1} [{rec.label}] — API Quota Exceeded (Retry in {rec.quota_retry_after})"
            if rec.is_quota_exceeded and rec.quota_retry_after
            else (
                f"🚫 Segment #{rec.chunk_index + 1} [{rec.label}] — API Quota Exceeded (HTTP 429)"
                if rec.is_quota_exceeded
                else f"❌ Segment #{rec.chunk_index + 1} [{rec.label}] — HTTP {rec.http_status_code or 'Error'} ({rec.api_latency_ms:.0f} ms)"
            )
        )
        with st.expander(err_title, expanded=True):
            st.error(rec.error or "Unknown segment processing error")
            if rec.audio_bytes:
                st.caption("🔊 Extracted Audio Segment (`audio/wav`):")
                st.audio(rec.audio_bytes, format=rec.mime_type)
        return

    a = rec.analysis
    badge = (
        f"🎯 {a.dominant_country_dialect} ({a.dominant_country_dialect_ar}) • "
        f"{a.dominant_sub_dialect} — {a.confidence_percent}%"
        if a.is_arabic_speech_present
        else f"🔇 No Arabic Speech ({a.audio_quality_note})"
    )
    if rec.from_cache:
        latency_tag = "Cached Segment (0 API calls)"
    elif rec.skipped_by_vad:
        latency_tag = "VAD Silence Skip (0 API calls)"
    else:
        latency_tag = f"API: {rec.api_latency_ms:.0f} ms"

    with st.expander(
        f"Segment #{rec.chunk_index + 1} [{rec.label}] ({rec.speech_duration_sec:.1f}s speech / {rec.duration_sec:.0f}s total) — {badge} [{latency_tag}]",
        expanded=True,
    ):
        top_col1, top_col2 = st.columns([1.15, 2.0])
        with top_col1:
            if rec.audio_bytes:
                st.caption("🔊 Normalized 16kHz Mono Audio Segment:")
                st.audio(rec.audio_bytes, format=rec.mime_type)
            st.markdown(
                f"""
                <div class="v-card" style="margin-top:0.4rem;">
                    <div style="margin-bottom:0.4rem;"><strong style="color:#38bdf8;">Regional Group:</strong> {_esc(a.dominant_regional_group)} <span class="marker-ar-word">({_esc(a.dominant_regional_group_ar)})</span></div>
                    <div style="margin-bottom:0.4rem;"><strong style="color:#38bdf8;">Country Dialect:</strong> {_esc(a.dominant_country_dialect)} <span class="marker-ar-word">({_esc(a.dominant_country_dialect_ar)})</span></div>
                    <div style="margin-bottom:0.4rem;"><strong style="color:#38bdf8;">Sub-Dialect:</strong> {_esc(a.dominant_sub_dialect)} <span class="marker-ar-word">({_esc(a.dominant_sub_dialect_ar)})</span></div>
                    <div style="margin-bottom:0.4rem;"><strong style="color:#38bdf8;">Active Speech:</strong> {rec.speech_ratio * 100:.0f}% ({rec.speech_duration_sec:.1f}s)</div>
                    <div><strong style="color:#38bdf8;">Audio Quality:</strong> {_esc(a.audio_quality_note)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_col2:
            st.markdown(
                f'<div class="summary-card-en" style="height:auto; margin-bottom:0.6rem;"><strong>Linguistic Analysis (EN):</strong><br/>{_esc(a.chunk_reasoning_en)}</div>',
                unsafe_allow_html=True,
            )
            if a.chunk_reasoning_ar:
                st.markdown(
                    f'<div class="summary-card-ar" style="height:auto; margin-bottom:0.6rem;"><strong>التحليل اللغوي والصوتي:</strong><br/>{_esc(a.chunk_reasoning_ar)}</div>',
                    unsafe_allow_html=True,
                )
            if a.verbatim_arabic_transcript:
                st.markdown(
                    f'<div class="ar-quote-box">«{_esc(a.verbatim_arabic_transcript)}»</div>',
                    unsafe_allow_html=True,
                )
                if a.english_translation:
                    st.markdown(
                        f'<div class="en-trans-box"><strong>Translation:</strong> {_esc(a.english_translation)}</div>',
                        unsafe_allow_html=True,
                    )
            if len(a.speakers_detected) >= 2:
                seg_spk_items = []
                for sp in a.speakers_detected:
                    sp_ar = f" ({_esc(sp.detected_country_dialect_ar)})" if getattr(sp, "detected_country_dialect_ar", "") else ""
                    seg_spk_items.append(
                        f'<div class="marker-item">'
                        f'<strong style="color:#38bdf8;">🎙️ {_esc(sp.speaker_label)}:</strong> '
                        f'<strong>{_esc(sp.detected_country_dialect)}</strong>'
                        f'<span class="marker-ar-word">{sp_ar}</span> '
                        f'<span style="color:#94a3b8;">— {_esc(sp.sub_dialect)} ({_esc(sp.detected_regional_group)})</span><br/>'
                        f'<span style="color:#cbd5e1; font-size:0.92rem;">{_esc(sp.notes)}</span>'
                        f'</div>'
                    )
                st.markdown(
                    f'<div style="margin-top:0.65rem;">'
                    f'<div style="color:#94a3b8; font-size:0.84rem; font-weight:700; text-transform:uppercase; margin-bottom:0.4rem;">🗣️ Speakers in This Segment • المتحدثون في هذا المقطع</div>'
                    f"{''.join(seg_spk_items)}"
                    f'</div>',
                    unsafe_allow_html=True,
                )

        if a.phonetic_markers or a.lexical_markers:
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                if a.phonetic_markers:
                    st.markdown("##### 🔤 Phonetic & Acoustic Markers")
                    for pm in a.phonetic_markers:
                        st.markdown(
                            f"""
                            <div class="marker-item">
                                <span style="color:#38bdf8; font-weight:700;">[{_esc(pm.timestamp)}] {_esc(pm.feature_name)}</span><br/>
                                Word heard: <span class="marker-ar-word">{_esc(pm.arabic_word_heard)}</span>
                                → <strong>{_esc(pm.phonetic_realization)}</strong><br/>
                                <span style="color:#94a3b8; font-size:0.9rem;">{_esc(pm.diagnostic_value)}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            with m_col2:
                if a.lexical_markers:
                    st.markdown("##### 💬 Lexical & Dialectal Vocabulary")
                    for lm in a.lexical_markers:
                        st.markdown(
                            f"""
                            <div class="marker-item">
                                <span style="color:#38bdf8; font-weight:700;">[{_esc(lm.timestamp)}]</span>
                                <span class="marker-ar-word">{_esc(lm.word_or_phrase_ar)}</span>
                                <span style="color:#cbd5e1;">(<em>{_esc(lm.transliteration)}</em> = "{_esc(lm.meaning_en)}")</span><br/>
                                Dialect: <strong>{_esc(lm.associated_dialect)}</strong> —
                                <span style="color:#94a3b8; font-size:0.9rem;">{_esc(lm.why_diagnostic)}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


def render_telemetry_panel(container: Any, tel_dict: Dict[str, Any]) -> None:
    with container.container():
        with st.expander("⏱️ Performance Telemetry, Request Counts & API Latency", expanded=False):
            st.info(f"**Diagnosis:** {tel_dict.get('bottleneck_diagnosis', '')}")
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("yt-dlp Retrieval", f"{tel_dict.get('yt_dlp_retrieval_ms', 0):.0f} ms")
            m2.metric("FFmpeg + VAD", f"{tel_dict.get('ffmpeg_normalization_ms', 0) + tel_dict.get('vad_and_chunking_ms', 0):.0f} ms")
            m3.metric(
                "Gemini Requests",
                f"{tel_dict.get('gemini_requests_sent', 0)} sent",
                f"{tel_dict.get('gemini_requests_succeeded', 0)} OK / {tel_dict.get('gemini_requests_failed', 0)} failed",
            )
            m4.metric(
                "Gemini API Latency",
                f"{tel_dict.get('gemini_api_network_ms', 0):.0f} ms",
                f"avg {tel_dict.get('avg_api_latency_ms', 0):.0f} ms/req",
            )
            m5.metric("Cache Hits", f"{tel_dict.get('cache_hits_count', 0)} seg(s)")
            m6.metric("Total Elapsed", f"{tel_dict.get('total_elapsed_ms', 0):.0f} ms")

            req_logs = tel_dict.get("request_logs", [])
            if req_logs:
                st.markdown("**Gemini API Request Log:**")
                st.dataframe(req_logs, use_container_width=True, hide_index=True)


# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Model & Audio Settings")

    try:
        ffmpeg_path = resolve_ffmpeg_binary()
        st.success(f"FFmpeg Ready: `{os.path.basename(ffmpeg_path)}`")
    except Exception as ff_err:
        st.error(f"FFmpeg Error: {ff_err}")

    if "selected_model_box" not in st.session_state:
        st.session_state.selected_model_box = MODEL_ID if MODEL_ID in SUPPORTED_MODELS else SUPPORTED_MODELS[0]

    selected_model = st.selectbox(
        "Configurable Gemini Model (Never Auto-Switched)",
        options=SUPPORTED_MODELS,
        key="selected_model_box",
        help="Default is gemini-3-flash-preview (best for multi-speaker Arabic diarization). Click 'Find Latest Working Model' below to probe and select the newest live model for your API key.",
    )

    api_key_input = st.text_input(
        "Gemini API Key (Optional if set in .env)",
        type="password",
        placeholder="Loaded from .env automatically",
    )

    if st.button("✨ Find Latest Working Model", use_container_width=True):
        with st.spinner("Probing newest Gemini models..."):
            probe_res = find_latest_working_model(api_key=api_key_input.strip() or None)
        if probe_res.get("found") and probe_res.get("model") in SUPPORTED_MODELS:
            st.session_state.selected_model_box = probe_res["model"]
            st.success(f"✅ Selected latest working model: `{probe_res['model']}` ({probe_res['latency_ms']} ms)")
            st.rerun()
        else:
            st.error(f"❌ Could not find a responding model: {probe_res.get('error', 'All models busy')}")

    if st.button(f"🔍 Preflight Check `{selected_model}` (Zero Quota)", use_container_width=True):
        try:
            verifier = ArabicDialectAnalyzer(
                api_key=api_key_input.strip() or None,
                model=selected_model,
                api_timeout_sec=10.0,
                max_retries=0,
            )
            st.session_state.model_verification = verifier.preflight_check_api(force_refresh=True)
        except Exception as v_err:
            st.session_state.model_verification = {
                "valid": False,
                "model": selected_model,
                "error": str(v_err),
            }

    if st.session_state.model_verification:
        mv = st.session_state.model_verification
        if mv.get("valid"):
            st.success(
                f"✅ `{mv['model']}` catalog access verified in **{mv['latency_ms']} ms** (0 quota used)"
            )
        else:
            st.error(f"❌ `{mv.get('model', selected_model)}` preflight failed: {mv.get('error')}")

    st.divider()

    detection_mode_label = st.radio(
        "Analysis Mode",
        options=[
            "⚡ Quick Detection (1 Speech Sample + Early Stop)",
            "🗣️ Interview / Multi-Speaker (Speaker 1 & Speaker 2)",
            "📊 Full Analysis (Complete Timeline + Parallel)",
        ],
        index=0,
    )
    is_interview_mode = detection_mode_label.startswith("🗣️")
    selected_mode = "full" if detection_mode_label.startswith("📊") else "quick"

    if is_interview_mode:
        st.caption("🎙️ Captures longer multi-zone windows across the conversation so both Speaker 1 and Speaker 2 are identified separately.")
        quick_sample_sec = st.slider(
            "Interview Sample Duration (seconds)",
            min_value=12,
            max_value=30,
            value=20,
            step=2,
        )
        max_quick_samples = st.slider(
            "Conversation Zones to Sample (2+ catches both speakers)",
            min_value=2,
            max_value=4,
            value=2,
            step=1,
        )
        chunk_duration_sec = 40
        max_concurrency = 1
        max_chunks_input = 0
    elif selected_mode == "quick":
        quick_sample_sec = st.slider(
            "Quick Sample Duration (seconds)",
            min_value=6,
            max_value=20,
            value=10,
            step=2,
        )
        max_quick_samples = st.slider(
            "Max Quick Samples (1 = Minimize API Quota Usage)",
            min_value=1,
            max_value=4,
            value=1,
            step=1,
        )
        chunk_duration_sec = 40
        max_concurrency = 1
        max_chunks_input = 0
    else:
        chunk_duration_sec = st.slider(
            "Full Timeline Chunk Duration (seconds)",
            min_value=20,
            max_value=60,
            value=40,
            step=5,
        )
        max_concurrency = st.slider(
            "Parallel Gemini Requests",
            min_value=1,
            max_value=5,
            value=2,
            step=1,
        )
        max_chunks_input = st.number_input(
            "Max Chunks to Process (0 = All)",
            min_value=0,
            max_value=100,
            value=0,
            step=1,
        )
        quick_sample_sec = 10
        max_quick_samples = 1

    col_s, col_e = st.columns(2)
    with col_s:
        start_time_input = st.text_input("Start Time (MM:SS)", placeholder="00:00")
    with col_e:
        end_time_input = st.text_input("End Time (MM:SS)", placeholder="Optional")

    col_t, col_r = st.columns(2)
    with col_t:
        api_timeout_sec = st.number_input("API Timeout (s)", min_value=5, max_value=90, value=20, step=5)
    with col_r:
        max_retries = st.number_input("Max Retries (503 Only)", min_value=0, max_value=5, value=3, step=1)

    use_cache_flag = st.checkbox("Cache Successful Segment Analyses (Saves Quota)", value=True)
    if st.button("🗑️ Clear Segment & Result Cache", use_container_width=True):
        clear_analysis_cache()
        st.toast("Segment and result cache cleared.")

# Hero Header Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <h1 class="hero-title-en">🎙️ Arabic Dialect Intelligence</h1>
            <div class="hero-title-ar">نظام كشف وتحليل اللهجات العربية بالذكاء الاصطناعي</div>
            <p class="hero-subtitle">Acoustic &amp; Linguistic Classification (Lebanese, Saudi, Bahraini, MSA &amp; Pan-Arab Dialects) via <strong>yt-dlp</strong> • <strong>FFmpeg</strong> • <strong>VAD</strong></p>
        </div>
        <div class="hero-model-badge">🤖 Engine: {_esc(selected_model)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_analyze, tab_taxonomy = st.tabs(["🔍 Dialect Detection & Live Timeline", "📚 Dialect Taxonomy Reference"])

with tab_analyze:
    url_col, start_col, cancel_col = st.columns([3.7, 1.25, 0.95])
    with url_col:
        youtube_url = st.text_input(
            "YouTube Video URL",
            placeholder="Paste YouTube link here (e.g. https://www.youtube.com/watch?v=...)",
            label_visibility="collapsed",
        )
    with start_col:
        start_btn = st.button("🚀 Start Analysis", type="primary", use_container_width=True)
    with cancel_col:
        cancel_btn = st.button("🛑 Cancel", use_container_width=True)

    if cancel_btn:
        st.session_state.cancel_event.set()
        st.warning("🛑 Cancellation requested. Stopping pending segments and cleaning up temporary files...")

    prog_col1, prog_col2, prog_col3 = st.columns(3)
    with prog_col1:
        retrieval_prog_box = st.empty()
    with prog_col2:
        preprocess_prog_box = st.empty()
    with prog_col3:
        analysis_prog_box = st.empty()

    status_banner = st.empty()
    video_meta_box = st.empty()
    live_verdict_box = st.empty()
    summary_section_box = st.empty()
    telemetry_box = st.empty()
    live_timeline_box = st.empty()
    live_speakers_box = st.empty()

    st.markdown("### 🧩 Analyzed Audio Segments • تفاصيل المقاطع الصوتية")
    chunks_stream_container = st.container()

    def render_bilingual_summary_box(box: Any, rep: Any) -> None:
        if rep is None:
            return
        with box.container():
            st.markdown("#### 📑 Bilingual Executive Summary • الملخص التنفيذي للتحليل")
            s_col_en, s_col_ar = st.columns(2)
            with s_col_en:
                st.markdown(
                    f"""
                    <div class="summary-card-en">
                        <div style="color:#38bdf8; font-size:0.84rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.5rem;">
                            English Linguistic Summary
                        </div>
                        {_esc(rep.executive_summary_en)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s_col_ar:
                st.markdown(
                    f"""
                    <div class="summary-card-ar">
                        <div style="color:#fbbf24; font-size:0.95rem; font-weight:700; margin-bottom:0.45rem;">
                            ملخص التحليل اللهجي بالعربية
                        </div>
                        {_esc(rep.executive_summary_ar)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if start_btn:
        if not youtube_url.strip():
            st.warning("Please enter a valid YouTube URL.")
        else:
            st.session_state.cancel_event = threading.Event()
            st.session_state.chunk_records = []
            st.session_state.aggregate_summary = None
            st.session_state.final_report = None
            st.session_state.video_info = None
            st.session_state.telemetry = None
            st.session_state.temp_files_cleaned = False
            st.session_state.last_interaction_id = None

            try:
                analyzer = ArabicDialectAnalyzer(
                    api_key=api_key_input.strip() or None,
                    model=selected_model,
                    api_timeout_sec=float(api_timeout_sec),
                    max_retries=int(max_retries),
                )
            except Exception as init_err:
                st.error(f"Failed to initialize Gemini analyzer: {init_err}")
                st.stop()

            run_t0 = time.perf_counter()
            ui_render_ms_accum = 0.0

            for event in analyzer.analyze_youtube_chunks_stream(
                url=youtube_url.strip(),
                detection_mode=selected_mode,
                chunk_duration_sec=int(chunk_duration_sec),
                quick_sample_duration_sec=int(quick_sample_sec),
                max_quick_samples=int(max_quick_samples),
                start_time=start_time_input.strip() or None,
                end_time=end_time_input.strip() or None,
                max_chunks=int(max_chunks_input) if max_chunks_input > 0 else None,
                max_concurrency=int(max_concurrency),
                use_cache=bool(use_cache_flag),
                cancel_event=st.session_state.cancel_event,
                multi_speaker_mode=bool(is_interview_mode),
            ):
                ui_t0 = time.perf_counter()
                elapsed_s = time.perf_counter() - run_t0

                tel_d = event.telemetry.to_dict() if event.telemetry else {}
                ret_ms = tel_d.get("yt_dlp_retrieval_ms", 0.0)
                prep_ms = tel_d.get("ffmpeg_normalization_ms", 0.0) + tel_d.get("vad_and_chunking_ms", 0.0)
                api_ms = tel_d.get("gemini_api_network_ms", 0.0)
                reqs_sent = tel_d.get("gemini_requests_sent", 0)

                retrieval_prog_box.progress(
                    min(1.0, max(0.0, float(event.retrieval_progress))),
                    text=f"1. Audio Stream: {int(event.retrieval_progress * 100)}% ({ret_ms:.0f} ms)",
                )
                preprocess_prog_box.progress(
                    min(1.0, max(0.0, float(event.preprocess_progress))),
                    text=f"2. FFmpeg & VAD: {int(event.preprocess_progress * 100)}% ({prep_ms:.0f} ms)",
                )
                analysis_prog_box.progress(
                    min(1.0, max(0.0, float(event.analysis_progress))),
                    text=(
                        f"3. Gemini ({selected_model}): {event.chunks_completed}/{event.total_chunks} segs | "
                        f"{reqs_sent} req(s) | {api_ms:.0f} ms API ({elapsed_s:.1f}s)"
                    ),
                )

                if event.video_info and st.session_state.video_info is None:
                    st.session_state.video_info = event.video_info
                    vi = event.video_info
                    video_meta_box.info(
                        f"🎬 **Video:** {vi.get('title')} | **Channel:** {vi.get('uploader')} | "
                        f"**Audio Stream:** `{vi.get('audio_ext')}` (Retrieved in {vi.get('retrieval_ms', 0):.0f} ms)"
                    )

                if event.stage == "chunk_started":
                    status_banner.info(f"📡 {event.message}")

                elif event.stage == "chunk_error" and event.current_chunk:
                    rec = event.current_chunk
                    st.session_state.chunk_records.append(rec)
                    if rec.is_quota_exceeded:
                        retry_part = f" Retry in **{rec.quota_retry_after}**." if rec.quota_retry_after else ""
                        status_banner.error(
                            f"🚫 **API Quota Exceeded ({selected_model}):** {rec.error}{retry_part}"
                        )
                    else:
                        status_banner.error(f"❌ Segment #{rec.chunk_index + 1} Error: {rec.error}")

                    if event.aggregate_summary:
                        st.session_state.aggregate_summary = event.aggregate_summary
                        render_live_verdict_banner(
                            live_verdict_box,
                            event.aggregate_summary,
                            telemetry_dict=tel_d,
                            is_final=False,
                        )
                        render_live_timeline_and_speakers(
                            live_timeline_box, live_speakers_box, event.aggregate_summary
                        )
                    with chunks_stream_container:
                        render_single_chunk_card(rec)

                elif event.stage == "chunk_completed" and event.current_chunk:
                    rec = event.current_chunk
                    st.session_state.chunk_records.append(rec)
                    if rec.interaction_id:
                        st.session_state.last_interaction_id = rec.interaction_id
                    if event.aggregate_summary:
                        st.session_state.aggregate_summary = event.aggregate_summary
                        render_live_verdict_banner(
                            live_verdict_box,
                            event.aggregate_summary,
                            telemetry_dict=tel_d,
                            is_final=False,
                        )
                        render_live_timeline_and_speakers(
                            live_timeline_box,
                            live_speakers_box,
                            event.aggregate_summary,
                        )
                    with chunks_stream_container:
                        render_single_chunk_card(rec)
                    status_banner.info(f"✅ {event.message}")

                elif event.stage == "early_stopped":
                    status_banner.success(f"⚡ {event.message}")

                elif event.stage == "error":
                    if event.is_quota_exceeded:
                        retry_part = (
                            f" Please retry in **{event.quota_retry_after}**."
                            if event.quota_retry_after
                            else ""
                        )
                        status_banner.error(
                            f"🚫 **API Quota Exceeded ({selected_model}):** Daily/rate quota exhausted.{retry_part} "
                            f"*(Select another model in the sidebar if you want to continue immediately.)*"
                        )
                    else:
                        status_banner.error(f"❌ Analysis Failed: {event.error or event.message}")

                    if event.telemetry:
                        event.telemetry.ui_update_ms = round(ui_render_ms_accum, 1)
                        st.session_state.telemetry = event.telemetry.to_dict()
                        render_telemetry_panel(telemetry_box, st.session_state.telemetry)
                    if event.aggregate_summary:
                        st.session_state.aggregate_summary = event.aggregate_summary
                        render_live_verdict_banner(
                            live_verdict_box,
                            event.aggregate_summary,
                            telemetry_dict=st.session_state.telemetry,
                            is_final=True,
                        )
                    break

                elif event.stage == "cancelled":
                    status_banner.warning(f"🛑 {event.message}")
                    if event.telemetry:
                        st.session_state.telemetry = event.telemetry.to_dict()
                        render_telemetry_panel(telemetry_box, st.session_state.telemetry)
                    break

                elif event.stage == "completed":
                    st.session_state.final_report = event.final_report
                    st.session_state.temp_files_cleaned = event.temp_files_cleaned
                    if event.telemetry:
                        event.telemetry.ui_update_ms = round(ui_render_ms_accum, 1)
                        st.session_state.telemetry = event.telemetry.to_dict()
                        render_telemetry_panel(telemetry_box, st.session_state.telemetry)
                    if event.aggregate_summary:
                        st.session_state.aggregate_summary = event.aggregate_summary
                        render_live_verdict_banner(
                            live_verdict_box,
                            event.aggregate_summary,
                            telemetry_dict=st.session_state.telemetry,
                            is_final=True,
                            early_stop_reason=(
                                event.telemetry.early_stop_reason
                                if (event.telemetry and event.telemetry.early_stopped)
                                else ""
                            ),
                        )
                        render_live_timeline_and_speakers(
                            live_timeline_box,
                            live_speakers_box,
                            event.aggregate_summary,
                        )
                    if event.final_report:
                        render_bilingual_summary_box(summary_section_box, event.final_report)
                    if event.aggregate_summary and event.aggregate_summary.get("is_incomplete"):
                        status_banner.warning(
                            f"⚠️ Completed with partial errors ({event.aggregate_summary.get('chunks_succeeded', 0)}/{event.total_chunks} segments succeeded)."
                        )
                    else:
                        status_banner.success(f"✅ {event.message}")

                ui_render_ms_accum += (time.perf_counter() - ui_t0) * 1000.0

    elif st.session_state.aggregate_summary is not None:
        if st.session_state.video_info:
            vi = st.session_state.video_info
            video_meta_box.info(
                f"🎬 **Video:** {vi.get('title')} | **Channel:** {vi.get('uploader')} | "
                f"**Audio Stream:** `{vi.get('audio_ext')}`"
            )
        if st.session_state.telemetry:
            render_telemetry_panel(telemetry_box, st.session_state.telemetry)
        render_live_verdict_banner(
            live_verdict_box,
            st.session_state.aggregate_summary,
            telemetry_dict=st.session_state.telemetry,
            is_final=True,
            early_stop_reason=(
                st.session_state.telemetry.get("early_stop_reason", "")
                if st.session_state.telemetry
                else ""
            ),
        )
        if st.session_state.final_report is not None:
            render_bilingual_summary_box(summary_section_box, st.session_state.final_report)
        render_live_timeline_and_speakers(
            live_timeline_box,
            live_speakers_box,
            st.session_state.aggregate_summary,
        )
        with chunks_stream_container:
            for rec in st.session_state.chunk_records:
                render_single_chunk_card(rec)

    if st.session_state.final_report is not None:
        rep = st.session_state.final_report
        export_payload = {
            "model": selected_model,
            "video_info": st.session_state.video_info,
            "telemetry": st.session_state.telemetry,
            "temp_files_cleaned": st.session_state.temp_files_cleaned,
            "aggregate_summary": st.session_state.aggregate_summary,
            "final_report": rep.model_dump(),
            "chunks": [c.to_dict() for c in st.session_state.chunk_records],
        }
        st.download_button(
            "📥 Download Full JSON Dialect Report",
            data=json.dumps(export_payload, ensure_ascii=False, indent=2),
            file_name="arabic_dialect_report.json",
            mime="application/json",
        )

with tab_taxonomy:
    st.subheader("Two-Tier Arabic Dialect Taxonomy & Diagnostic Features")
    for profile in DIALECT_PROFILES.values():
        with st.expander(
            f"{profile.country_dialect} ({profile.country_dialect_ar}) — {profile.regional_group}",
            expanded=(profile.code in ("saudi", "bahraini", "lebanese", "msa")),
        ):
            st.markdown(f"**Sub-Dialects:** {', '.join(profile.sub_dialects)}")
            st.markdown("**Phonological Markers:**")
            for pm in profile.phonological_markers:
                st.markdown(f"- {pm}")
            if profile.lexical_markers:
                st.markdown(f"**Signature Lexical Items:** {', '.join(profile.lexical_markers)}")
            st.markdown(f"**Prosody & Intonation:** {profile.prosodic_notes}")
            st.info(f"**Disambiguation Tip:** {profile.disambiguation_tips}")
