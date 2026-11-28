#!/usr/bin/env python3
"""
CLI Entry Point for the Optimized Arabic Dialect Detector (Gemini 3.8 Flash).

Supports:
1. Quick Detection Mode (`--detection-mode quick`, default): VAD speech sampling + immediate first result + early stop
2. Full Analysis Mode (`--detection-mode full`): Full timeline + controlled parallel Gemini requests (`--concurrency 3`)
3. Model & API Verification (`--verify-model`)
4. Launching the Streamlit Web UI (`--web`)
"""

import argparse
import json
import socket
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from dialect_detector.analyzer import (
    MODEL_ID,
    AnalysisResult,
    ArabicDialectAnalyzer,
    ChunkAnalysisRecord,
    export_batch_to_csv,
)
from dialect_detector.youtube_ingest import resolve_youtube_media_spec

console = Console()


def render_bilingual_report(result: AnalysisResult) -> None:
    """Renders a rich bilingual report and performance telemetry in the terminal."""
    r = result.report
    edge = r.edge_cases

    conf_color = "green" if r.overall_confidence_percent >= 75 else ("yellow" if r.overall_confidence_percent >= 50 else "red")
    header_text = (
        f"[bold cyan]Tier 1 — Regional Group:[/bold cyan] {r.dominant_regional_group}  [bold magenta]({r.dominant_regional_group_ar})[/bold magenta]\n"
        f"[bold cyan]Tier 2 — Country Dialect:[/bold cyan] [bold white]{r.dominant_country_dialect}[/bold white]  [bold magenta]({r.dominant_country_dialect_ar})[/bold magenta]\n"
        f"[bold cyan]Sub-Dialect / Register:[/bold cyan]  {r.dominant_sub_dialect}  [bold magenta]({r.dominant_sub_dialect_ar})[/bold magenta]\n"
        f"[bold cyan]Confidence Score:[/bold cyan]        [{conf_color}]{r.overall_confidence_percent}%[/{conf_color}]\n"
        f"[dim]Model: {result.model} | Mode: {result.media_spec.processing_mode} | Ingest: {result.media_spec.ingestion_method} | Temp Cleaned: {result.temp_files_cleaned}[/dim]"
    )
    console.print(
        Panel(
            header_text,
            title=f"[bold gold1]Arabic Dialect Verdict — {result.media_spec.canonical_url}[/bold gold1]",
            border_style="cyan",
            expand=False,
        )
    )

    if result.telemetry:
        t = result.telemetry
        tel_text = (
            f"[bold]yt-dlp Retrieval:[/bold] {t.yt_dlp_retrieval_ms:.0f} ms | "
            f"[bold]FFmpeg Normalize:[/bold] {t.ffmpeg_normalization_ms:.0f} ms | "
            f"[bold]VAD & Chunking:[/bold] {t.vad_and_chunking_ms:.0f} ms\n"
            f"[bold]Time to 1st Result:[/bold] {t.time_to_first_result_ms:.0f} ms | "
            f"[bold]Total Elapsed:[/bold] {t.total_elapsed_ms:.0f} ms | "
            f"[bold]Active Speech:[/bold] {t.total_speech_duration_sec:.1f}s ({t.overall_speech_ratio * 100:.0f}%)\n"
            f"[cyan]{t.compute_bottleneck_diagnosis()}[/cyan]"
        )
        if t.early_stopped:
            tel_text += f"\n[bold green]Early Stop:[/bold green] {t.early_stop_reason}"
        console.print(Panel(tel_text, title="[bold yellow]Performance Telemetry[/bold yellow]", border_style="yellow"))

    if not edge.is_arabic_speech_present or edge.has_heavy_music_or_noise or edge.is_dialect_ambiguous:
        flags = []
        if not edge.is_arabic_speech_present:
            flags.append(f"[bold red]No intelligible Arabic speech detected (Detected: {edge.spoken_language_detected})[/bold red]")
        if edge.has_heavy_music_or_noise:
            flags.append("[yellow]Heavy background music or acoustic noise present[/yellow]")
        if edge.is_dialect_ambiguous:
            flags.append("[yellow]Close Dialect Overlap / Ambiguity Flagged[/yellow]")
        flag_str = " | ".join(flags)
        console.print(
            Panel(
                f"{flag_str}\n\n{edge.ambiguity_and_overlap_analysis}",
                title="[bold yellow]Acoustic & Regional Overlap Notice[/bold yellow]",
                border_style="yellow",
            )
        )

    console.print(
        Panel(
            f"[bold]English Summary:[/bold]\n{r.executive_summary_en}\n\n"
            f"[bold magenta]ملخص التحليل اللهجي (Arabic Summary):[/bold magenta]\n{r.executive_summary_ar}",
            title="[bold green]Bilingual Executive Summary[/bold green]",
            border_style="green",
        )
    )

    if result.chunk_records:
        tl_table = Table(title="Timestamped Audio Segment Dialect Timeline", show_lines=True)
        tl_table.add_column("Segment", justify="center", style="bold")
        tl_table.add_column("Timestamp", style="yellow")
        tl_table.add_column("Speech Dur", justify="right", style="cyan")
        tl_table.add_column("Dialect & Sub-Dialect", style="bold white")
        tl_table.add_column("Confidence", justify="right", style="bold green")
        tl_table.add_column("Latency", justify="right")
        tl_table.add_column("Verbatim Arabic Excerpt", style="magenta")

        for rec in result.chunk_records:
            if rec.analysis:
                a = rec.analysis
                tl_table.add_row(
                    f"#{rec.chunk_index + 1}",
                    rec.label,
                    f"{rec.speech_duration_sec:.1f}s",
                    f"{a.dominant_country_dialect} ({a.dominant_sub_dialect})",
                    f"{a.confidence_percent}%",
                    "VAD skip" if rec.skipped_by_vad else f"{rec.elapsed_seconds * 1000.0:.0f} ms",
                    a.verbatim_arabic_transcript,
                )
            else:
                tl_table.add_row(
                    f"#{rec.chunk_index + 1}",
                    rec.label,
                    f"{rec.speech_duration_sec:.1f}s",
                    rec.error or "Failed",
                    "0%",
                    f"{rec.elapsed_seconds * 1000.0:.0f} ms",
                    "",
                )
        console.print(tl_table)

    if r.speakers_and_code_switching:
        spk_table = Table(title="Detected Speakers & Individual Dialects (Speaker 1 / Speaker 2)", show_lines=True)
        spk_table.add_column("Speaker", style="bold cyan")
        spk_table.add_column("Time Ranges", style="yellow")
        spk_table.add_column("Regional Group", style="cyan")
        spk_table.add_column("Country Dialect", style="bold white")
        spk_table.add_column("Sub-Dialect", style="magenta")
        spk_table.add_column("MSA %", justify="right")
        spk_table.add_column("Quotes & Linguistic Notes")

        for spk in r.speakers_and_code_switching:
            ar_tag = f" ({spk.dominant_country_dialect_ar})" if getattr(spk, "dominant_country_dialect_ar", "") else ""
            spk_table.add_row(
                spk.speaker_label,
                ", ".join(spk.time_ranges),
                spk.dominant_regional_group,
                f"{spk.dominant_country_dialect}{ar_tag}",
                spk.sub_dialect,
                f"{spk.msa_code_switching_percent}%",
                spk.code_switching_pattern,
            )
        console.print(spk_table)

    cand_table = Table(title="Top Candidate Dialects & Calibrated Probabilities", show_lines=True)
    cand_table.add_column("Rank", justify="center", style="bold")
    cand_table.add_column("Regional Group", style="cyan")
    cand_table.add_column("Country Dialect", style="bold white")
    cand_table.add_column("Sub-Dialect", style="magenta")
    cand_table.add_column("Probability", justify="right", style="bold green")
    cand_table.add_column("Confidence", justify="center")
    cand_table.add_column("Distinguishing Acoustic & Linguistic Evidence")

    for idx, c in enumerate(r.top_candidates, start=1):
        bar_blocks = max(1, int(round(c.probability_percent / 10)))
        bar = "█" * bar_blocks + "░" * (10 - bar_blocks)
        cand_table.add_row(
            f"#{idx}",
            f"{c.regional_group}\n({c.regional_group_ar})",
            f"{c.country_dialect}\n({c.country_dialect_ar})",
            c.sub_dialect,
            f"{c.probability_percent}%\n{bar}",
            c.confidence_level,
            c.distinguishing_reasons,
        )
    console.print(cand_table)


def run_interactive_followup_loop(analyzer: ArabicDialectAnalyzer, initial_interaction_id: str) -> None:
    console.print(
        Panel(
            "Ask follow-up questions about the analyzed audio.\n"
            "Type [bold yellow]exit[/bold yellow] or [bold yellow]quit[/bold yellow] to leave.",
            title="[bold cyan]Interactive Stateful Follow-Up Mode (Gemini 3.8 Flash)[/bold cyan]",
            border_style="cyan",
        )
    )
    current_id = initial_interaction_id
    while True:
        try:
            user_q = console.input("\n[bold gold1]Follow-up Question > [/bold gold1]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Exiting interactive follow-up chat.[/dim]")
            break

        if not user_q:
            continue
        if user_q.lower() in ("exit", "quit", "q"):
            console.print("[dim]Exiting interactive follow-up chat.[/dim]")
            break

        with console.status("[cyan]Thinking with retained context...[/cyan]"):
            reply = analyzer.ask_followup(previous_interaction_id=current_id, question=user_q)
            current_id = reply["interaction_id"]

        console.print(
            Panel(
                Markdown(reply["answer"]),
                title="[bold green]Gemini 3.8 Flash Dialectologist[/bold green]",
                border_style="green",
            )
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimized Arabic Dialect Detector using yt-dlp + FFmpeg + VAD + Gemini 3.8 Flash."
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="YouTube video URL (e.g., https://www.youtube.com/watch?v=... or https://youtu.be/...)",
    )
    parser.add_argument(
        "--detection-mode",
        choices=["quick", "full"],
        default="quick",
        help="Detection mode: 'quick' (default: VAD speech sampling + early stopping) or 'full' (complete timeline + parallel requests).",
    )
    parser.add_argument(
        "--ingest",
        choices=["chunked", "quick", "auto", "native", "audio-fallback"],
        default="chunked",
        help="Ingestion strategy (default: 'chunked').",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=40,
        help="Chunk duration in seconds for Full Analysis Mode (default: 40s).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Max parallel Gemini requests in Full Analysis Mode (default: 3).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional maximum number of audio chunks to analyze.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=25.0,
        help="Timeout in seconds per Gemini API request (default: 25s).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Max bounded retries per Gemini API request (default: 2).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "static", "agentic"],
        default="auto",
        help="Video processing mode for native ingestion ('auto', 'static', 'agentic').",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Optional start timestamp (e.g., '00:30' or '30').",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Optional end timestamp (e.g., '02:15' or '135').",
    )
    parser.add_argument(
        "--verify-model",
        action="store_true",
        help=f"Verify that {MODEL_ID} is available and measure API latency before exiting.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print strict JSON output to stdout.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Save output to a file (.json or .csv).",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive stateful follow-up chat session after analyzing.",
    )
    parser.add_argument(
        "--batch",
        type=str,
        default=None,
        help="Path to a text file containing one YouTube URL per line.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Gemini API key override.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_ID,
        help=f"Gemini model ID (strictly verified: {MODEL_ID}).",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the Streamlit Web UI.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port for the Streamlit Web UI when using --web (default: 8501).",
    )
    return parser


def _find_free_port(preferred_port: int = 8501) -> int:
    """Returns `preferred_port` if free, otherwise finds the next available local TCP port."""
    for port in range(preferred_port, preferred_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred_port


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.web:
        chosen_port = _find_free_port(args.port)
        if chosen_port != args.port:
            console.print(
                f"[yellow]Port {args.port} is already in use; automatically switching to port {chosen_port}.[/yellow]"
            )
        console.print(
            f"[bold green]Launching Streamlit Arabic Dialect Detector on http://localhost:{chosen_port}[/bold green]"
        )
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).parent / "streamlit_app.py"),
            "--server.port",
            str(chosen_port),
        ]
        return subprocess.call(cmd)

    try:
        analyzer = ArabicDialectAnalyzer(
            api_key=args.api_key,
            model=args.model,
            api_timeout_sec=args.timeout,
            max_retries=args.retries,
        )
    except Exception as exc:
        console.print(f"[bold red]Failed to initialize Gemini client:[/bold red] {exc}")
        return 1

    if args.verify_model:
        try:
            info = analyzer.verify_gemini_model()
            console.print(
                f"[bold green]Verified Model:[/bold green] {info['model']} | "
                f"[bold cyan]Latency:[/bold cyan] {info['latency_ms']} ms | "
                f"[bold]Response:[/bold] {info['response']}"
            )
            return 0
        except Exception as exc:
            console.print(f"[bold red]Model Verification Failed:[/bold red] {exc}")
            return 1

    if not args.url and not args.batch:
        parser.print_help()
        return 1

    if args.batch:
        batch_path = Path(args.batch)
        if not batch_path.exists():
            console.print(f"[bold red]Batch file not found:[/bold red] {batch_path}")
            return 1
        urls = [
            line.strip()
            for line in batch_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        batch_results = analyzer.analyze_batch(
            urls=urls,
            processing_mode=args.mode,
            ingest_strategy=args.ingest,
            chunk_duration_sec=args.chunk_size,
        )
        if args.output:
            out_path = Path(args.output)
            if out_path.suffix.lower() == ".csv":
                export_batch_to_csv(batch_results, out_path)
            else:
                out_path.write_text(json.dumps(batch_results, ensure_ascii=False, indent=2), encoding="utf-8")
            console.print(f"[bold green]Saved batch results to {out_path}[/bold green]")
        if args.json or not args.output:
            print(json.dumps(batch_results, ensure_ascii=False, indent=2))
        return 0

    if args.ingest in ("chunked", "quick") and not args.json:
        eff_mode = "quick" if args.ingest == "quick" else args.detection_mode
        spec = resolve_youtube_media_spec(args.url, start_time=args.start, end_time=args.end)
        spec.ingestion_method = f"ffmpeg_{eff_mode}_audio"
        spec.processing_mode = f"{eff_mode}_{args.chunk_size}s"
        chunk_records: list[ChunkAnalysisRecord] = []
        final_report = None
        final_telemetry = None
        last_id = "chunked_pipeline"
        cleaned = False

        for event in analyzer.analyze_youtube_chunks_stream(
            url=args.url,
            detection_mode=eff_mode,
            chunk_duration_sec=args.chunk_size,
            start_time=args.start,
            end_time=args.end,
            max_chunks=args.max_chunks,
            max_concurrency=args.concurrency,
        ):
            if event.stage == "error":
                console.print(f"[bold red]Error:[/bold red] {event.error or event.message}")
                return 1
            console.print(f"[cyan][{int(event.progress_ratio * 100):3d}%][/cyan] {event.message}")
            if event.stage in ("chunk_completed", "chunk_error") and event.current_chunk:
                chunk_records.append(event.current_chunk)
                if event.current_chunk.interaction_id:
                    last_id = event.current_chunk.interaction_id
            elif event.stage == "completed":
                final_report = event.final_report
                final_telemetry = event.telemetry
                cleaned = event.temp_files_cleaned

        if final_report is None:
            return 1

        result = AnalysisResult(
            report=final_report,
            interaction_id=last_id,
            media_spec=spec,
            model=args.model,
            chunk_records=sorted(chunk_records, key=lambda r: r.chunk_index),
            telemetry=final_telemetry,
            temp_files_cleaned=cleaned,
        )
    else:
        try:
            result = analyzer.analyze_youtube(
                url=args.url,
                processing_mode=args.mode,
                start_time=args.start,
                end_time=args.end,
                ingest_strategy=args.ingest,
                chunk_duration_sec=args.chunk_size,
                max_chunks=args.max_chunks,
                detection_mode=args.detection_mode,
                max_concurrency=args.concurrency,
            )
        except Exception as exc:
            if args.json:
                print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2))
            else:
                console.print(f"[bold red]Analysis Error:[/bold red] {exc}")
            return 1

    payload = result.to_dict()
    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.json:
            console.print(f"[bold green]Saved JSON report to {out_path}[/bold green]")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        render_bilingual_report(result)

    if args.chat and not args.json:
        run_interactive_followup_loop(analyzer, result.interaction_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())
