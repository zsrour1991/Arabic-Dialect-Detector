#!/usr/bin/env python3
"""
Minimal standalone diagnostic & end-to-end test for Gemini audio dialect detection.
Logs:
- Model ID, API endpoint, audio payload size (bytes & base64 bytes)
- Request start & end timestamps, HTTP status code, latency (ms)
- Quota / Rate-limit (429) vs. High-demand (503) vs. Success (200)
Never logs API keys or raw audio content.
"""

import argparse
import base64
import io
import json
import math
import os
import time
import wave
from datetime import datetime

import httpx
from dotenv import load_dotenv

load_dotenv(".env")
if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    load_dotenv(".env.example")

DEFAULT_MODEL = "gemini-3.8-flash"


def log_event(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)


def make_short_test_wav_bytes(duration_sec: int = 3, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = duration_sec * sample_rate
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000.0 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(val.to_bytes(2, byteorder="little", signed=True))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def run_model_audio_request(
    http_client: httpx.Client,
    api_key: str,
    model_id: str,
    wav_bytes: bytes,
    timeout_sec: float = 20.0,
) -> dict:
    b64_audio = base64.b64encode(wav_bytes).decode("utf-8")
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    payload = {
        "model": model_id,
        "input": [
            {
                "type": "audio",
                "data": b64_audio,
                "mime_type": "audio/wav",
            },
            {
                "type": "text",
                "text": "Listen to this 3-second audio clip. Is there spoken Arabic speech present? Reply with JSON.",
            },
        ],
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": {
                "type": "object",
                "properties": {
                    "is_arabic_speech_present": {"type": "boolean"},
                    "detected_dialect": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["is_arabic_speech_present", "detected_dialect", "note"],
            },
        },
        "generation_config": {"thinking_level": "low"},
        "store": False,
    }

    start_wall = datetime.now().isoformat(timespec="milliseconds")
    t0 = time.perf_counter()
    log_event(
        f"REQUEST START | model='{model_id}' | endpoint='{url}' | wav_bytes={len(wav_bytes)} | b64_bytes={len(b64_audio)} | timeout={timeout_sec}s"
    )
    resp = http_client.post(
        url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json=payload,
        timeout=timeout_sec,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    end_wall = datetime.now().isoformat(timespec="milliseconds")
    log_event(
        f"REQUEST END   | model='{model_id}' | status=HTTP {resp.status_code} | latency={latency_ms} ms | start={start_wall} | end={end_wall}"
    )

    body_text = resp.text
    if resp.status_code == 200:
        data = resp.json()
        steps = data.get("steps", [])
        out_text = ""
        for step in steps:
            if step.get("type") == "model_output":
                for part in step.get("content", []):
                    if part.get("type") == "text":
                        out_text += part.get("text", "")
        log_event(f"PARSED OUTPUT | model='{model_id}' | output_text={out_text}")
        return {"ok": True, "status_code": 200, "latency_ms": latency_ms, "output_text": out_text}
    else:
        log_event(f"ERROR BODY    | model='{model_id}' | {body_text[:500]}")
        return {"ok": False, "status_code": resp.status_code, "latency_ms": latency_ms, "error": body_text[:500]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal standalone Gemini audio diagnostic test.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model ID to test (default: {DEFAULT_MODEL})")
    parser.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")
    parser.add_argument("--scan", action="store_true", help="Scan candidate Gemini Flash/4 models for HTTP 200 availability")
    parser.add_argument("--ab-test", action="store_true", help="Compare 10s audio with no schema vs 21-field schema")
    parser.add_argument("--compare-endpoints", action="store_true", help="Compare /v1beta/interactions vs :generateContent across models")
    args = parser.parse_args()

    api_key = (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    ).strip().strip('"').strip("'")
    if not api_key or api_key == "your_gemini_api_key_here":
        log_event("ERROR: No valid GEMINI_API_KEY found in environment, .env, or .env.example.")
        return 1

    with httpx.Client(timeout=httpx.Timeout(args.timeout, connect=5.0)) as http_client:
        if args.compare_endpoints:
            wav_10s = make_short_test_wav_bytes(duration_sec=10)
            b64_10s = base64.b64encode(wav_10s).decode("utf-8")
            models_to_check = [
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
            ]
            for m in models_to_check:
                # 1. Interactions endpoint
                t0 = time.perf_counter()
                r_int = http_client.post(
                    "https://generativelanguage.googleapis.com/v1beta/interactions",
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json={
                        "model": m,
                        "input": [
                            {"type": "audio", "data": b64_10s, "mime_type": "audio/wav"},
                            {"type": "text", "text": "Reply with JSON: {\"ok\": true}"},
                        ],
                        "store": False,
                    },
                )
                ms_int = (time.perf_counter() - t0) * 1000.0
                # 2. generateContent endpoint
                t1 = time.perf_counter()
                r_gc = http_client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [
                            {
                                "parts": [
                                    {"inlineData": {"mimeType": "audio/wav", "data": b64_10s}},
                                    {"text": "Reply with JSON: {\"ok\": true}"},
                                ]
                            }
                        ]
                    },
                )
                ms_gc = (time.perf_counter() - t1) * 1000.0
                print(
                    f"{m:24s} | interactions: HTTP {r_int.status_code} ({ms_int:5.0f}ms) | generateContent: HTTP {r_gc.status_code} ({ms_gc:5.0f}ms)"
                )
            return 0
        if args.ab_test:
            wav_10s = make_short_test_wav_bytes(duration_sec=10)
            b64_10s = base64.b64encode(wav_10s).decode("utf-8")
            url = "https://generativelanguage.googleapis.com/v1beta/interactions"
            for m in ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
                t0 = time.perf_counter()
                r = http_client.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json={
                        "model": m,
                        "input": [
                            {"type": "audio", "data": b64_10s, "mime_type": "audio/wav"},
                            {"type": "text", "text": "Listen to this audio. Reply ONLY with a JSON object containing is_arabic (bool) and dialect (string)."},
                        ],
                        "generation_config": {"thinking_level": "low"},
                        "store": False,
                    },
                )
                ms = (time.perf_counter() - t0) * 1000.0
                print(f"[NO_SCHEMA 10s WAV] {m:22s} -> HTTP {r.status_code} in {ms:.0f} ms | {r.text[:160]}")
            return 0
        wav_bytes = make_short_test_wav_bytes(duration_sec=2)
        if args.scan:
            candidates = [
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-4-hydrogen",
                "gemini-4-argon",
            ]
            for m in candidates:
                res = run_model_audio_request(http_client, api_key, m, wav_bytes, timeout_sec=12.0)
                print(f"MODEL {m:24s} -> HTTP {res['status_code']} ({res['latency_ms']} ms)")
            return 0
        # 1. List all Gemini models available for this API key
        t0 = time.perf_counter()
        r_list = http_client.get(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
            headers={"x-goog-api-key": api_key},
        )
        log_event(f"Model Catalog Check: HTTP {r_list.status_code} in {(time.perf_counter()-t0)*1000.0:.1f} ms")
        if r_list.status_code == 200:
            models = [
                m.get("name", "").replace("models/", "")
                for m in r_list.json().get("models", [])
                if "gemini" in m.get("name", "").lower()
            ]
            log_event(f"Gemini models in catalog ({len(models)}): {models}")

        # 2. Verify target model metadata
        r_meta = http_client.get(
            f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}",
            headers={"x-goog-api-key": api_key},
        )
        log_event(f"Target Model '{args.model}' Metadata: HTTP {r_meta.status_code}")

        # 3. Send short 3s WAV audio clip to target model
        wav_bytes = make_short_test_wav_bytes(duration_sec=3)
        res = run_model_audio_request(http_client, api_key, args.model, wav_bytes, timeout_sec=args.timeout)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
