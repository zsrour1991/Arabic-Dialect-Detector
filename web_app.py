"""
FastAPI Web Application & REST API for the Arabic Dialect Detector (Gemini 3.8 Flash).

Run with:
  python -m uvicorn web_app:app --reload --port 8000
  or:
  python detect_dialect.py --web
"""

import io
import csv
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from dialect_detector.analyzer import MODEL_ID, ArabicDialectAnalyzer
from dialect_detector.taxonomy import DIALECT_PROFILES, REGIONAL_GROUPS

app = FastAPI(
    title="Arabic Dialect Detector (Gemini 3.8 Flash)",
    description="Detects Arabic dialects (Saudi, Bahraini, Lebanese, MSA, and broader Arab world) from YouTube links using Gemini 3.8 Flash.",
    version="1.0.0",
)


class AnalyzeRequest(BaseModel):
    url: str = Field(..., description="YouTube video URL")
    processing_mode: str = Field(default="auto", description="'auto', 'static', or 'agentic'")
    start_time: Optional[str] = Field(default=None, description="Optional start timestamp (MM:SS or seconds)")
    end_time: Optional[str] = Field(default=None, description="Optional end timestamp (MM:SS or seconds)")
    ingest_strategy: str = Field(default="auto", description="'auto', 'native', or 'audio-fallback'")
    probe_duration: bool = Field(default=False, description="Probe video duration via yt-dlp when mode is auto")
    api_key: Optional[str] = Field(default=None, description="Optional Gemini API key override")


class FollowupRequest(BaseModel):
    previous_interaction_id: str = Field(..., description="Interaction ID from the previous analysis or turn")
    question: str = Field(..., description="Follow-up question about the video's dialect, speakers, or transcript")
    api_key: Optional[str] = Field(default=None, description="Optional Gemini API key override")


class BatchRequest(BaseModel):
    urls: List[str] = Field(..., description="List of YouTube URLs to analyze")
    processing_mode: str = Field(default="auto")
    ingest_strategy: str = Field(default="auto")
    api_key: Optional[str] = Field(default=None)


@app.get("/api/taxonomy")
def get_taxonomy() -> Dict[str, Any]:
    """Returns the supported two-tier Arabic dialect taxonomy and diagnostic profiles."""
    return {
        "model": MODEL_ID,
        "regional_groups": REGIONAL_GROUPS,
        "dialect_profiles": {
            k: {
                "code": v.code,
                "regional_group": v.regional_group,
                "regional_group_ar": v.regional_group_ar,
                "country_dialect": v.country_dialect,
                "country_dialect_ar": v.country_dialect_ar,
                "sub_dialects": v.sub_dialects,
                "sub_dialects_ar": v.sub_dialects_ar,
                "phonological_markers": v.phonological_markers,
                "morphological_markers": v.morphological_markers,
                "lexical_markers": v.lexical_markers,
                "prosodic_notes": v.prosodic_notes,
                "disambiguation_tips": v.disambiguation_tips,
            }
            for k, v in DIALECT_PROFILES.items()
        },
    }


@app.post("/api/analyze")
def analyze_video(req: AnalyzeRequest) -> Dict[str, Any]:
    """Analyzes a YouTube link with Gemini 3.8 Flash and returns the structured bilingual dialect report."""
    try:
        analyzer = ArabicDialectAnalyzer(api_key=req.api_key)
        result = analyzer.analyze_youtube(
            url=req.url,
            processing_mode=req.processing_mode,
            start_time=req.start_time or None,
            end_time=req.end_time or None,
            ingest_strategy=req.ingest_strategy,
            probe_duration=req.probe_duration,
        )
        return result.to_dict()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/followup")
def followup_question(req: FollowupRequest) -> Dict[str, str]:
    """Asks a stateful follow-up question about an already-analyzed YouTube video."""
    try:
        analyzer = ArabicDialectAnalyzer(api_key=req.api_key)
        return analyzer.ask_followup(
            previous_interaction_id=req.previous_interaction_id,
            question=req.question,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch")
def analyze_batch(req: BatchRequest) -> Dict[str, Any]:
    """Processes multiple YouTube URLs and returns structured results."""
    try:
        analyzer = ArabicDialectAnalyzer(api_key=req.api_key)
        results = analyzer.analyze_batch(
            urls=req.urls,
            processing_mode=req.processing_mode,
            ingest_strategy=req.ingest_strategy,
        )
        return {"count": len(results), "results": results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Arabic Dialect Detector — Gemini 3.8 Flash</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #131b31;
      --card-alt: #192340;
      --border: #28365e;
      --accent: #38bdf8;
      --accent-2: #a855f7;
      --gold: #fbbf24;
      --green: #22c55e;
      --text: #f1f5f9;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top right, #172554, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: rgba(19, 27, 49, 0.85);
      backdrop-filter: blur(10px);
      padding: 1.25rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 0.9rem;
    }
    .brand-badge {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #fff;
      font-weight: 800;
      padding: 0.55rem 0.85rem;
      border-radius: 10px;
      font-size: 1.15rem;
    }
    .brand h1 {
      margin: 0;
      font-size: 1.35rem;
      letter-spacing: -0.02em;
    }
    .brand p {
      margin: 0.2rem 0 0;
      color: var(--muted);
      font-size: 0.86rem;
    }
    .model-pill {
      background: rgba(56, 189, 248, 0.14);
      border: 1px solid rgba(56, 189, 248, 0.4);
      color: var(--accent);
      padding: 0.4rem 0.85rem;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
    }
    main {
      max-width: 1280px;
      margin: 0 auto;
      padding: 1.75rem;
    }
    .tabs {
      display: flex;
      gap: 0.75rem;
      margin-bottom: 1.5rem;
    }
    .tab-btn {
      background: var(--card);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 0.65rem 1.25rem;
      border-radius: 10px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.92rem;
      transition: all 0.18s;
    }
    .tab-btn.active {
      background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(168,85,247,0.22));
      color: var(--text);
      border-color: var(--accent);
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.4rem;
      margin-bottom: 1.4rem;
      box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 1rem;
    }
    .form-row {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.9rem;
    }
    label {
      display: block;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 0.35rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    input, select, textarea {
      width: 100%;
      background: #0d1428;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.72rem 0.9rem;
      border-radius: 9px;
      font-size: 0.94rem;
      outline: none;
    }
    input:focus, select:focus, textarea:focus {
      border-color: var(--accent);
    }
    .btn-primary {
      background: linear-gradient(135deg, #0284c7, #7c3aed);
      color: #fff;
      border: none;
      padding: 0.82rem 1.5rem;
      border-radius: 10px;
      font-weight: 700;
      font-size: 0.96rem;
      cursor: pointer;
      transition: opacity 0.15s;
    }
    .btn-primary:hover { opacity: 0.92; }
    .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-secondary {
      background: var(--card-alt);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 0.6rem 1.1rem;
      border-radius: 8px;
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
    }
    .verdict-grid {
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 1.25rem;
    }
    @media (max-width: 920px) {
      .verdict-grid { grid-template-columns: 1fr; }
    }
    .tier-badges {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.1rem;
    }
    .tier-card {
      background: var(--card-alt);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
    }
    .tier-card .tier-label {
      font-size: 0.75rem;
      color: var(--accent);
      text-transform: uppercase;
      font-weight: 700;
    }
    .tier-card .tier-val-en {
      font-size: 1.22rem;
      font-weight: 800;
      margin-top: 0.3rem;
    }
    .tier-card .tier-val-ar {
      font-size: 1.15rem;
      color: var(--gold);
      direction: rtl;
      margin-top: 0.15rem;
      font-family: "Noto Naskh Arabic", "Geeza Pro", Tahoma, sans-serif;
    }
    .rtl-box {
      direction: rtl;
      text-align: right;
      font-family: "Noto Naskh Arabic", "Geeza Pro", Tahoma, sans-serif;
      line-height: 1.75;
      font-size: 1.03rem;
      background: rgba(251, 191, 36, 0.06);
      border-right: 3px solid var(--gold);
      padding: 0.85rem 1rem;
      border-radius: 8px;
      margin-top: 0.8rem;
    }
    .cand-item {
      background: var(--card-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.85rem 1rem;
      margin-bottom: 0.75rem;
    }
    .cand-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.4rem;
      font-weight: 700;
    }
    .prob-bar-bg {
      height: 8px;
      background: #0d1428;
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 0.5rem;
    }
    .prob-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }
    th, td {
      border-bottom: 1px solid var(--border);
      padding: 0.7rem 0.65rem;
      text-align: left;
      vertical-align: top;
    }
    th {
      color: var(--accent);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .ts-chip {
      background: rgba(251, 191, 36, 0.16);
      color: var(--gold);
      border: 1px solid rgba(251, 191, 36, 0.4);
      padding: 0.2rem 0.55rem;
      border-radius: 6px;
      font-family: monospace;
      font-size: 0.84rem;
      cursor: pointer;
      display: inline-block;
      text-decoration: none;
    }
    .ts-chip:hover {
      background: rgba(251, 191, 36, 0.3);
    }
    .ar-inline {
      font-family: "Noto Naskh Arabic", "Geeza Pro", Tahoma, sans-serif;
      font-size: 1.08rem;
      color: var(--gold);
      direction: rtl;
      display: inline-block;
    }
    .video-frame {
      width: 100%;
      aspect-ratio: 16 / 9;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #000;
    }
    .chat-log {
      max-height: 360px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      margin-bottom: 1rem;
    }
    .chat-msg {
      padding: 0.8rem 1rem;
      border-radius: 10px;
      line-height: 1.55;
      white-space: pre-wrap;
    }
    .chat-msg.user {
      background: rgba(56, 189, 248, 0.14);
      border: 1px solid rgba(56, 189, 248, 0.35);
      align-self: flex-end;
    }
    .chat-msg.model {
      background: var(--card-alt);
      border: 1px solid var(--border);
      align-self: flex-start;
    }
    .alert-box {
      background: rgba(251, 191, 36, 0.12);
      border: 1px solid rgba(251, 191, 36, 0.45);
      color: #fde68a;
      padding: 0.9rem 1.1rem;
      border-radius: 10px;
      margin-bottom: 1.1rem;
    }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-badge">لهجات</div>
      <div>
        <h1>Arabic Dialect Detector • كاشف اللهجات العربية</h1>
        <p>Acoustic & Linguistic Dialectology (Saudi, Bahraini, Lebanese, MSA & Pan-Arab Taxonomy)</p>
      </div>
    </div>
    <div class="model-pill">Powered by Gemini 3.8 Flash (Interactions API)</div>
  </header>

  <main>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('single')">Single YouTube Analysis</button>
      <button class="tab-btn" onclick="switchTab('batch')">Batch URL Processor</button>
      <button class="tab-btn" onclick="switchTab('taxonomy')">Dialect Taxonomy Reference</button>
    </div>

    <!-- TAB 1: SINGLE VIDEO ANALYSIS -->
    <section id="tab-single">
      <div class="panel">
        <div class="form-grid">
          <div>
            <label for="yt-url">YouTube Video Link</label>
            <input id="yt-url" type="text" placeholder="https://www.youtube.com/watch?v=... or https://youtu.be/..." />
          </div>
          <div class="form-row">
            <div>
              <label for="proc-mode">Processing Mode</label>
              <select id="proc-mode">
                <option value="auto" selected>Adaptive Auto (Static &lt;5m / Agentic &ge;5m)</option>
                <option value="static">Static Mode (1 FPS Full Pass)</option>
                <option value="agentic">Agentic Mode (Long-Form Timeline Exploration)</option>
              </select>
            </div>
            <div>
              <label for="ingest-mode">YouTube Ingestion Strategy</label>
              <select id="ingest-mode">
                <option value="auto" selected>Native Gemini YouTube URI + yt-dlp Audio Fallback</option>
                <option value="native">Strictly Native Gemini YouTube URI</option>
                <option value="audio-fallback">Force yt-dlp Audio-Only Stream</option>
              </select>
            </div>
            <div>
              <label for="start-ts">Start Offset (Optional)</label>
              <input id="start-ts" type="text" placeholder="e.g. 00:30" />
            </div>
            <div>
              <label for="end-ts">End Offset (Optional)</label>
              <input id="end-ts" type="text" placeholder="e.g. 02:00" />
            </div>
            <div>
              <label for="api-key">Gemini API Key (Optional if set in env)</label>
              <input id="api-key" type="password" placeholder="Uses GEMINI_API_KEY env by default" />
            </div>
          </div>
          <div style="display:flex; gap:0.8rem; align-items:center;">
            <button id="analyze-btn" class="btn-primary" onclick="runSingleAnalysis()">Detect Spoken Arabic Dialect</button>
            <span id="status-msg" style="color:var(--muted); font-size:0.9rem;"></span>
          </div>
        </div>
      </div>

      <div id="results-container" class="hidden">
        <!-- Top Verdict & Video Player -->
        <div class="verdict-grid">
          <div class="panel">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
              <h2 style="margin:0; font-size:1.15rem;">Hierarchical Dialect Verdict</h2>
              <button class="btn-secondary" onclick="downloadJsonReport()">Download JSON Report</button>
            </div>

            <div class="tier-badges">
              <div class="tier-card">
                <div class="tier-label">Tier 1 • Regional Group</div>
                <div id="res-reg-en" class="tier-val-en"></div>
                <div id="res-reg-ar" class="tier-val-ar"></div>
              </div>
              <div class="tier-card">
                <div class="tier-label">Tier 2 • Country Dialect</div>
                <div id="res-country-en" class="tier-val-en"></div>
                <div id="res-country-ar" class="tier-val-ar"></div>
              </div>
              <div class="tier-card">
                <div class="tier-label">Sub-Dialect &amp; Confidence</div>
                <div id="res-sub-en" class="tier-val-en"></div>
                <div id="res-sub-ar" class="tier-val-ar"></div>
              </div>
            </div>

            <div id="edge-alert" class="alert-box hidden"></div>

            <div>
              <h3 style="font-size:0.92rem; color:var(--accent); margin-bottom:0.35rem;">English Linguistic Summary</h3>
              <p id="res-sum-en" style="line-height:1.6; margin:0;"></p>
              <div id="res-sum-ar" class="rtl-box"></div>
            </div>
          </div>

          <div class="panel">
            <h2 style="margin:0 0 0.8rem; font-size:1.1rem;">Video Preview (Click any timestamp below to jump)</h2>
            <iframe id="yt-iframe" class="video-frame" src="" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
            <h3 style="margin:1.1rem 0 0.6rem; font-size:0.95rem; color:var(--accent);">Top Candidate Dialects &amp; Probabilities</h3>
            <div id="candidates-list"></div>
          </div>
        </div>

        <!-- Per-Speaker & Code-Switching -->
        <div class="panel">
          <h2 style="margin:0 0 0.8rem; font-size:1.1rem;">Per-Speaker &amp; MSA Code-Switching Breakdown</h2>
          <table id="speakers-table">
            <thead>
              <tr>
                <th>Speaker</th>
                <th>Time Ranges</th>
                <th>Regional Group</th>
                <th>Country &amp; Sub-Dialect</th>
                <th>MSA Mixing</th>
                <th>Code-Switching Pattern</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>

        <!-- Phonetic & Lexical Evidence -->
        <div class="verdict-grid">
          <div class="panel">
            <h2 style="margin:0 0 0.8rem; font-size:1.1rem;">Acoustic &amp; Phonetic Markers (ق / ج / ك / إمالة)</h2>
            <table id="phonetic-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Feature</th>
                  <th>Word Heard</th>
                  <th>Realization &amp; Value</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>

          <div class="panel">
            <h2 style="margin:0 0 0.8rem; font-size:1.1rem;">Lexical &amp; Slang Markers</h2>
            <table id="lexical-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Arabic Term</th>
                  <th>Meaning</th>
                  <th>Dialect &amp; Diagnostic Note</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>

        <!-- Sample Verbatim Transcriptions -->
        <div class="panel">
          <h2 style="margin:0 0 0.8rem; font-size:1.1rem;">Sample Verbatim Arabic Transcriptions &amp; Translations</h2>
          <table id="transcript-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Speaker</th>
                <th>Dialect</th>
                <th>Verbatim Arabic Speech</th>
                <th>English Translation &amp; Notes</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>

        <!-- Stateful Follow-up Chat -->
        <div class="panel">
          <h2 style="margin:0 0 0.4rem; font-size:1.1rem;">Stateful Follow-Up Chat (Powered by Gemini Interactions API)</h2>
          <p style="margin:0 0 0.9rem; color:var(--muted); font-size:0.86rem;">
            Ask follow-up questions about specific timestamps, speakers, or why one Gulf/Levantine dialect was chosen over another.
          </p>
          <div id="chat-log" class="chat-log"></div>
          <div style="display:flex; gap:0.75rem;">
            <input id="chat-input" type="text" placeholder="e.g. Why did you classify Speaker 1 as Bahraini rather than Eastern Saudi?" onkeydown="if(event.key==='Enter') sendFollowup()" />
            <button id="chat-btn" class="btn-primary" onclick="sendFollowup()">Ask Gemini</button>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: BATCH PROCESSOR -->
    <section id="tab-batch" class="hidden">
      <div class="panel">
        <h2 style="margin:0 0 0.6rem; font-size:1.15rem;">Batch YouTube URL Dialect Processor</h2>
        <p style="color:var(--muted); font-size:0.88rem; margin-top:0;">Enter one YouTube URL per line to classify multiple videos and export to JSON.</p>
        <textarea id="batch-urls" rows="6" placeholder="https://www.youtube.com/watch?v=...\nhttps://youtu.be/..."></textarea>
        <div style="margin-top:0.9rem; display:flex; gap:0.8rem; align-items:center;">
          <button id="batch-btn" class="btn-primary" onclick="runBatchAnalysis()">Run Batch Analysis</button>
          <span id="batch-status" style="color:var(--muted); font-size:0.9rem;"></span>
        </div>
        <div id="batch-results-wrap" class="hidden" style="margin-top:1.25rem;">
          <table id="batch-table">
            <thead>
              <tr>
                <th>URL</th>
                <th>Regional Group</th>
                <th>Country Dialect</th>
                <th>Sub-Dialect</th>
                <th>Confidence</th>
                <th>Summary</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 3: TAXONOMY REFERENCE -->
    <section id="tab-taxonomy" class="hidden">
      <div class="panel">
        <h2 style="margin:0 0 0.8rem; font-size:1.15rem;">Two-Tier Arabic Dialect Taxonomy &amp; Linguistic Markers</h2>
        <div id="taxonomy-content">Loading taxonomy...</div>
      </div>
    </section>
  </main>

  <script>
    let currentResult = null;
    let currentInteractionId = null;
    let currentVideoId = null;

    function switchTab(tab) {
      ['single', 'batch', 'taxonomy'].forEach(t => {
        document.getElementById('tab-' + t).classList.toggle('hidden', t !== tab);
      });
      const btns = document.querySelectorAll('.tab-btn');
      btns[0].classList.toggle('active', tab === 'single');
      btns[1].classList.toggle('active', tab === 'batch');
      btns[2].classList.toggle('active', tab === 'taxonomy');
      if (tab === 'taxonomy') loadTaxonomy();
    }

    function mmssToSeconds(ts) {
      if (!ts) return 0;
      const clean = ts.split('-')[0].split('–')[0].trim();
      const parts = clean.split(':').map(Number);
      if (parts.length === 2) return (parts[0] * 60) + (parts[1] || 0);
      if (parts.length === 3) return (parts[0] * 3600) + (parts[1] * 60) + (parts[2] || 0);
      return Number(clean) || 0;
    }

    function seekVideo(ts) {
      if (!currentVideoId) return;
      const sec = mmssToSeconds(ts);
      const iframe = document.getElementById('yt-iframe');
      iframe.src = `https://www.youtube.com/embed/${currentVideoId}?start=${sec}&autoplay=1`;
    }

    async function runSingleAnalysis() {
      const url = document.getElementById('yt-url').value.trim();
      if (!url) { alert('Please enter a YouTube URL.'); return; }

      const btn = document.getElementById('analyze-btn');
      const status = document.getElementById('status-msg');
      btn.disabled = true;
      status.textContent = 'Listening & analyzing spoken Arabic dialect with Gemini 3.8 Flash...';

      try {
        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            url,
            processing_mode: document.getElementById('proc-mode').value,
            ingest_strategy: document.getElementById('ingest-mode').value,
            start_time: document.getElementById('start-ts').value.trim() || null,
            end_time: document.getElementById('end-ts').value.trim() || null,
            api_key: document.getElementById('api-key').value.trim() || null,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Analysis failed');

        currentResult = data;
        currentInteractionId = data.interaction_id;
        currentVideoId = data.video_id;
        renderAnalysis(data);
        status.textContent = `Done in ${data.elapsed_seconds}s (${data.processing_mode} mode, ${data.ingestion_method})`;
      } catch (err) {
        status.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    function renderAnalysis(data) {
      const r = data.analysis;
      document.getElementById('results-container').classList.remove('hidden');
      document.getElementById('yt-iframe').src = `https://www.youtube.com/embed/${data.video_id}`;

      document.getElementById('res-reg-en').textContent = r.dominant_regional_group;
      document.getElementById('res-reg-ar').textContent = r.dominant_regional_group_ar;
      document.getElementById('res-country-en').textContent = r.dominant_country_dialect;
      document.getElementById('res-country-ar').textContent = r.dominant_country_dialect_ar;
      document.getElementById('res-sub-en').textContent = `${r.dominant_sub_dialect} (${r.overall_confidence_percent}%)`;
      document.getElementById('res-sub-ar').textContent = r.dominant_sub_dialect_ar;

      document.getElementById('res-sum-en').textContent = r.executive_summary_en;
      document.getElementById('res-sum-ar').textContent = r.executive_summary_ar;

      const edgeBox = document.getElementById('edge-alert');
      const ec = r.edge_cases || {};
      if (!ec.is_arabic_speech_present || ec.has_heavy_music_or_noise || ec.is_dialect_ambiguous) {
        edgeBox.classList.remove('hidden');
        edgeBox.innerHTML = `<strong>Regional Overlap / Acoustic Note:</strong> ${ec.ambiguity_and_overlap_analysis || ''}`;
      } else {
        edgeBox.classList.add('hidden');
      }

      // Candidates
      const candList = document.getElementById('candidates-list');
      candList.innerHTML = (r.top_candidates || []).map(c => `
        <div class="cand-item">
          <div class="cand-header">
            <span>${c.country_dialect} (${c.sub_dialect}) — <span class="ar-inline">${c.country_dialect_ar}</span></span>
            <span style="color:var(--accent)">${c.probability_percent}% (${c.confidence_level})</span>
          </div>
          <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${c.probability_percent}%"></div></div>
          <div style="font-size:0.84rem; color:var(--muted);">${c.distinguishing_reasons}</div>
        </div>
      `).join('');

      // Speakers
      const spkBody = document.querySelector('#speakers-table tbody');
      spkBody.innerHTML = (r.speakers_and_code_switching || []).map(s => `
        <tr>
          <td><strong>${s.speaker_label}</strong></td>
          <td>${(s.time_ranges || []).map(t => `<a class="ts-chip" onclick="seekVideo('${t}')">${t}</a>`).join(' ')}</td>
          <td>${s.dominant_regional_group}</td>
          <td><strong>${s.dominant_country_dialect}</strong> (${s.sub_dialect})</td>
          <td>${s.msa_code_switching_percent}%</td>
          <td>${s.code_switching_pattern}</td>
        </tr>
      `).join('');

      // Phonetic
      const phonBody = document.querySelector('#phonetic-table tbody');
      phonBody.innerHTML = (r.phonetic_markers || []).map(p => `
        <tr>
          <td><a class="ts-chip" onclick="seekVideo('${p.timestamp}')">${p.timestamp}</a></td>
          <td><strong>${p.feature_name}</strong></td>
          <td><span class="ar-inline">${p.arabic_word_heard}</span></td>
          <td><strong>${p.phonetic_realization}</strong><br/><span style="color:var(--muted);font-size:0.84rem;">${p.diagnostic_value}</span></td>
        </tr>
      `).join('');

      // Lexical
      const lexBody = document.querySelector('#lexical-table tbody');
      lexBody.innerHTML = (r.lexical_markers || []).map(l => `
        <tr>
          <td><a class="ts-chip" onclick="seekVideo('${l.timestamp}')">${l.timestamp}</a></td>
          <td><span class="ar-inline">${l.word_or_phrase_ar}</span><br/><small style="color:var(--muted)">${l.transliteration}</small></td>
          <td>${l.meaning_en}</td>
          <td><strong>${l.associated_dialect}</strong><br/><span style="color:var(--muted);font-size:0.84rem;">${l.why_diagnostic}</span></td>
        </tr>
      `).join('');

      // Transcripts
      const trBody = document.querySelector('#transcript-table tbody');
      trBody.innerHTML = (r.sample_transcriptions || []).map(t => `
        <tr>
          <td><a class="ts-chip" onclick="seekVideo('${t.timestamp_start}')">${t.timestamp_start}–${t.timestamp_end}</a></td>
          <td>${t.speaker_label}</td>
          <td><strong>${t.detected_dialect}</strong></td>
          <td><div class="rtl-box" style="margin:0;">${t.arabic_transcription}</div></td>
          <td>${t.english_translation}<br/><small style="color:var(--muted)">${t.linguistic_notes}</small></td>
        </tr>
      `).join('');

      document.getElementById('chat-log').innerHTML = '';
    }

    async function sendFollowup() {
      const input = document.getElementById('chat-input');
      const q = input.value.trim();
      if (!q || !currentInteractionId) return;

      const log = document.getElementById('chat-log');
      log.innerHTML += `<div class="chat-msg user">${q}</div>`;
      input.value = '';
      const btn = document.getElementById('chat-btn');
      btn.disabled = true;

      try {
        const res = await fetch('/api/followup', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            previous_interaction_id: currentInteractionId,
            question: q,
            api_key: document.getElementById('api-key').value.trim() || null,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Follow-up failed');
        currentInteractionId = data.interaction_id;
        log.innerHTML += `<div class="chat-msg model">${data.answer}</div>`;
        log.scrollTop = log.scrollHeight;
      } catch (err) {
        log.innerHTML += `<div class="chat-msg model" style="color:#f87171;">Error: ${err.message}</div>`;
      } finally {
        btn.disabled = false;
      }
    }

    function downloadJsonReport() {
      if (!currentResult) return;
      const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `dialect-report-${currentResult.video_id}.json`;
      a.click();
    }

    async function runBatchAnalysis() {
      const raw = document.getElementById('batch-urls').value.trim();
      const urls = raw.split('\\n').map(u => u.trim()).filter(Boolean);
      if (!urls.length) { alert('Enter at least one YouTube URL.'); return; }

      const btn = document.getElementById('batch-btn');
      const status = document.getElementById('batch-status');
      btn.disabled = true;
      status.textContent = `Analyzing ${urls.length} video(s)...`;

      try {
        const res = await fetch('/api/batch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            urls,
            processing_mode: document.getElementById('proc-mode').value,
            ingest_strategy: document.getElementById('ingest-mode').value,
            api_key: document.getElementById('api-key').value.trim() || null,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Batch failed');

        document.getElementById('batch-results-wrap').classList.remove('hidden');
        const tbody = document.querySelector('#batch-table tbody');
        tbody.innerHTML = (data.results || []).map(item => {
          if (item.status !== 'ok') {
            return `<tr><td>${item.url}</td><td colspan="5" style="color:#f87171;">Error: ${item.error}</td></tr>`;
          }
          const a = item.result.analysis;
          return `<tr>
            <td><a href="${item.url}" target="_blank" style="color:var(--accent)">${item.url}</a></td>
            <td>${a.dominant_regional_group} (${a.dominant_regional_group_ar})</td>
            <td><strong>${a.dominant_country_dialect}</strong> (${a.dominant_country_dialect_ar})</td>
            <td>${a.dominant_sub_dialect}</td>
            <td>${a.overall_confidence_percent}%</td>
            <td>${a.executive_summary_en}</td>
          </tr>`;
        }).join('');
        status.textContent = `Completed ${data.count} video(s).`;
      } catch (err) {
        status.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function loadTaxonomy() {
      const wrap = document.getElementById('taxonomy-content');
      const res = await fetch('/api/taxonomy');
      const data = await res.json();
      wrap.innerHTML = Object.values(data.dialect_profiles).map(p => `
        <div class="cand-item" style="margin-bottom:1rem;">
          <div class="cand-header">
            <span style="font-size:1.05rem;">${p.country_dialect} (<span class="ar-inline">${p.country_dialect_ar}</span>) — ${p.regional_group}</span>
          </div>
          <p style="margin:0.3rem 0; font-size:0.86rem; color:var(--muted);"><strong>Sub-Dialects:</strong> ${p.sub_dialects.join(' • ')}</p>
          <p style="margin:0.3rem 0; font-size:0.86rem;"><strong>Phonological Markers:</strong> ${p.phonological_markers.join(' | ')}</p>
          <p style="margin:0.3rem 0; font-size:0.86rem;"><strong>Disambiguation Rules:</strong> ${p.disambiguation_tips}</p>
        </div>
      `).join('');
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    """Serves the interactive Bilingual Arabic Dialect Detector Web UI."""
    return HTMLResponse(content=WEB_UI_HTML)
