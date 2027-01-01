#!./venv/bin/python3
import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict

# Ensure the script can import src modules when run from anywhere
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.components.self_oracle import SelfOracleRunner
from src.main import _load_shared_tokenizer
from src.utils.config import load_config, set_config_path


def _trim_preview(text: str, max_chars: int) -> str:
    s = text or ""
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    head = int(max_chars * 0.7)
    tail = max_chars - head
    omitted = len(s) - (head + tail)
    return f"{s[:head].rstrip()}\n... [{omitted} chars omitted in stdout preview; pass --max-tool-preview 0 for full] ...\n{s[-tail:].lstrip()}"


def build_stdout_tracer(max_tool_preview: int):
    def _on_event(kind: str, data: Dict[str, Any]) -> None:
        if kind == "session_started":
            print("=" * 72, flush=True)
            print(
                f"[Self-Oracle Librarian] Agent={data['agent']} | "
                f"Provider={data['provider']} | Model={data['model']} | "
                f"Request={data['request_id']}",
                flush=True,
            )
            print(f"Question : {data['question']}", flush=True)
            if data.get("near_log_id") is not None or data.get("near_time"):
                print(
                    f"Anchor   : near_log_id={data.get('near_log_id')} | near_time={data.get('near_time')!r}",
                    flush=True,
                )
            print(f"Tools    : {', '.join(data['tools'])}", flush=True)
            print("=" * 72, flush=True)
            if data.get("preloaded_archive"):
                print("\n[Pre-Loaded Turn-1 Archive Window]:", flush=True)
                print(_trim_preview(data["preloaded_archive"], max_tool_preview), flush=True)

        elif kind == "scratchpad_folded":
            print(
                f"\n[Scratchpad Fold] Condensed intermediate clues "
                f"({data['before_tokens']:,} -> {data['after_tokens']:,} tokens):\n"
                f"{data['summary']}\n",
                flush=True,
            )

        elif kind == "turn_llm_completed":
            usage = data.get("usage") or {}
            p_tok = usage.get("prompt_tokens", 0)
            c_tok = usage.get("completion_tokens", 0)
            th_tok = usage.get("thinking_tokens", 0)
            print(
                f"\n--- [Turn {data['turn']}] "
                f"({data['duration_ms']:.0f} ms | prompt={p_tok:,} tok, out={c_tok:,} tok, "
                f"think={th_tok:,} tok | finish={data.get('finish_reason')}) ---",
                flush=True,
            )
            if data.get("reasoning"):
                print(f"[Thinking]:\n{data['reasoning']}\n", flush=True)
            if data.get("content") and data.get("has_tool_calls"):
                print(f"[Assistant]:\n{data['content']}\n", flush=True)

        elif kind == "tool_call_started":
            print(
                f"[Tool Call -> {data['name']}]: {data['arguments']}",
                flush=True,
            )

        elif kind == "tool_call_completed":
            preview = _trim_preview(str(data.get("output") or ""), max_tool_preview)
            print(f"[Tool Output <- {data['name']}]:\n{preview}\n", flush=True)

    return _on_event


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a standalone read-only Self-Oracle (Librarian) investigation and stream the session log + final answer."
    )
    parser.add_argument("-c", "--config", type=str, help="Path to the agent's config.toml")
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to investigate across archival_log, notes, beliefs, memories, skills, and workspace",
    )
    parser.add_argument("-q", "--query", type=str, default="", help="Alternative flag for the question string")
    parser.add_argument(
        "--near-id",
        "--near-db",
        dest="near_id",
        type=str,
        default=None,
        help="Optional archival_log ID (e.g. 212015 or #212015) to pre-load into Turn 1",
    )
    parser.add_argument(
        "--near-time",
        type=str,
        default="",
        help="Optional timestamp (e.g. '2026-12-28 22:22:00Z' or '2026-12-28 14:22:00 PST') to pre-load into Turn 1",
    )
    parser.add_argument(
        "-t",
        "--thread",
        type=str,
        default="",
        help="Optional thread focus ('mind', 'social', or omit for all threads)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Optional LLM provider override ('openai' or 'gemini')",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override (e.g. 'qwen4:latest', 'gemma4:31b', 'gemini-4-carbon')",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum read-only tool investigation turns (default: 12)",
    )
    parser.add_argument(
        "--max-tool-preview",
        type=int,
        default=2500,
        help="Max characters of each tool output printed in stdout trace (0 = full untruncated output)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the complete SelfOracleResult as JSON instead of formatted human text",
    )
    return parser


async def _async_main(args: argparse.Namespace, question_str: str) -> int:
    config = load_config()
    _load_shared_tokenizer(config)

    runner = SelfOracleRunner(
        config,
        provider=args.provider,
        model=args.model,
        max_turns=args.max_turns,
    )

    tracer = None if args.json else build_stdout_tracer(args.max_tool_preview)
    result = await runner.run_query(
        question_str,
        near_log_id=args.near_id,
        near_time=args.near_time,
        thread=args.thread,
        trace_callback=tracer,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "request_id": result.request_id,
                    "question": result.question,
                    "answer": result.answer,
                    "model": result.model,
                    "provider": result.provider,
                    "turns_used": result.turns_used,
                    "tool_calls_count": result.tool_calls_count,
                    "folds_performed": result.folds_performed,
                    "duration_ms": result.duration_ms,
                    "total_usage": result.total_usage,
                    "trace": result.trace,
                },
                indent=2,
                default=str,
            )
        )
        return 0

    print("\n" + "=" * 26 + " FINAL ANSWER " + "=" * 32)
    print(result.answer)
    print("=" * 25 + " SESSION SUMMARY " + "=" * 30)
    print(
        f"Turns: {result.turns_used} | Tool Calls: {result.tool_calls_count} | "
        f"Folds: {result.folds_performed} | Duration: {result.duration_ms / 1000.0:.2f}s"
    )
    print(
        f"Tokens: prompt={result.total_usage['prompt_tokens']:,} | "
        f"output={result.total_usage['completion_tokens']:,} | "
        f"thinking={result.total_usage['thinking_tokens']:,} | "
        f"cached={result.total_usage['cached_tokens']:,}"
    )
    print("=" * 72)
    return 0


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.config:
        set_config_path(args.config)

    question_str = (args.query or " ".join(args.question or [])).strip()
    if not question_str:
        parser.error("Provide a question as positional text or via -q/--query.")

    return asyncio.run(_async_main(args, question_str))


if __name__ == "__main__":
    raise SystemExit(main())
