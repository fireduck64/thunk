import asyncio
import json
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from scripts.query_self import build_stdout_tracer
from src.components.belief_graph import BeliefGraphComponent
from src.components.notes import StructuredNotesComponent
from src.components.self_oracle import SelfOracleComponent, SelfOracleRunner, SelfOracleToolkit
from src.components.tiered import TieredMemoryComponent


def _fast_tok():
    return SimpleNamespace(
        encode=lambda s: (s or "").split(),
        decode=lambda toks: " ".join(toks),
    )


def _make_stream_chunk(content: str = None, tool_calls: List[Any] = None, reasoning: str = None):
    async def _gen():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=content,
                        tool_calls=tool_calls,
                        reasoning_content=reasoning,
                    ),
                    finish_reason="tool_calls" if tool_calls else "stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=45),
        )

    return _gen()


def _delta_tc(index: int, tc_id: str, name: str, args_dict: Dict[str, Any]):
    return SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args_dict)),
        thought_signature=None,
    )


@pytest.mark.asyncio
async def test_self_oracle_multiturn_preload_scroll_and_zero_side_effects(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")

    mem = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_fast_tok())
    notes = StructuredNotesComponent(db_path=notes_db)
    beliefs = BeliefGraphComponent(db_path=mem_db, thread_id="mind", enabled=True)

    try:
        # Seed archival_log (20 entries)
        conn = sqlite3.connect(mem_db)
        log_ids: List[int] = []
        with conn:
            for i in range(1, 21):
                txt = (
                    "Root cause found: batch_size=64 triggered CUDA OOM in solver.py (see note 'debug/cuda_oom')."
                    if i == 5
                    else (
                        "Earlier symptom: CUDA failure surfaced during lensing run."
                        if i == 12
                        else f"Routine log entry #{i}"
                    )
                )
                cur = conn.execute(
                    "INSERT INTO archival_log (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                    ("mind", "assistant", txt, f"2026-12-28 10:{i:02d}:00"),
                )
                log_ids.append(int(cur.lastrowid))
        conn.close()

        notes.put_note(
            "debug/cuda_oom",
            "Dropping batch_size from 64 to 16 eliminated the CUDA OOM on pinkcroc. " + ("detail " * 400),
        )
        notes.assistant_put_note(
            "assistant/topics/cuda",
            "CUDA OOM history",
            "- batch_size=16 fixed pinkcroc OOM.",
            log_id=log_ids[4],
        )

        old_bid = beliefs.upsert_belief(
            claim="CUDA failure was caused by a broken NVIDIA driver.",
            epistemic_bucket="working_hypothesis",
            status="refuted",
            confidence=0.1,
            revision_note="Driver was fine; batch_size=64 exceeded VRAM.",
            evidence_refs=[log_ids[11]],
        )
        active_bid = beliefs.upsert_belief(
            claim="Reducing batch_size from 64 to 16 resolved the pinkcroc CUDA OOM.",
            epistemic_bucket="verified_fact",
            status="active",
            confidence=0.98,
            evidence_refs=[log_ids[4]],
        )

        # Snapshot initial archival_log row count & belief activation counts to verify zero side-effect writes!
        conn = sqlite3.connect(mem_db)
        initial_log_count = conn.execute("SELECT COUNT(*) FROM archival_log").fetchone()[0]
        initial_acts = dict(conn.execute("SELECT id, activation_count FROM beliefs").fetchall())
        conn.close()

        # Mock 3-turn Librarian detective sequence:
        # Turn 1: Sees pre-loaded window around #12 (preload_before=2, preload_after=2 -> #10..#14),
        #         calls scroll_archive(direction="older", count=6) + search_beliefs(query="CUDA")
        # Turn 2: Sees #5 mentioning 'debug/cuda_oom', calls get_note(key="debug/cuda_oom", max_chars=500) + search_notes("CUDA")
        # Turn 3: Emits final cited answer!
        seen_turn_messages: List[List[Dict[str, Any]]] = []
        turn_num = {"n": 0}

        async def _mock_create(**kwargs):
            turn_num["n"] += 1
            seen_turn_messages.append(kwargs["messages"])
            if turn_num["n"] == 1:
                return _make_stream_chunk(
                    reasoning="Preloaded window shows symptom at #12; let's scroll older and check beliefs.",
                    tool_calls=[
                        _delta_tc(0, "tc_1", "scroll_archive", {"direction": "older", "count": 6}),
                        _delta_tc(1, "tc_2", "search_beliefs", {"query": "CUDA"}),
                    ],
                )
            if turn_num["n"] == 2:
                return _make_stream_chunk(
                    reasoning="Log #5 points to note debug/cuda_oom; let's read it.",
                    tool_calls=[
                        _delta_tc(0, "tc_3", "get_note", {"key": "debug/cuda_oom", "max_chars": 500}),
                        _delta_tc(1, "tc_4", "search_notes", {"query": "pinkcroc"}),
                    ],
                )
            return _make_stream_chunk(
                content=(
                    f"The CUDA failure at log #{log_ids[11]} was caused by `batch_size=64` in `solver.py` "
                    f"(verified at log #{log_ids[4]}, note `debug/cuda_oom`, belief #{active_bid}; "
                    f"earlier driver theory in belief #{old_bid} was refuted)."
                )
            )

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_mock_create))
        )

        runner = SelfOracleRunner(
            client=mock_client,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
            preload_before=2,
            preload_after=2,
            vector_comp=None,
        )
        # Override vector_comp discovery so unit test is strictly local
        orig_make = runner._make_request_toolkit
        runner._make_request_toolkit = lambda: SelfOracleToolkit(
            runner.config,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
            vector_comp=False,  # truthy check in toolkit
        )
        # Ensure vector_comp=None cleanly disables search_memories when desired
        def _local_toolkit():
            tk = SelfOracleToolkit(runner.config, memory_db_path=mem_db, notes_db_path=notes_db)
            tk._vector_comp = None
            return tk

        runner._make_request_toolkit = _local_toolkit

        events_seen: List[str] = []
        stdout_tracer = build_stdout_tracer(max_tool_preview=400)

        def _combo_tracer(kind: str, data: Dict[str, Any]) -> None:
            events_seen.append(kind)
            stdout_tracer(kind, data)

        res = await runner.run_query(
            "What happened with the CUDA failure?",
            near_log_id=log_ids[11],
            trace_callback=_combo_tracer,
        )

        assert res.turns_used == 3
        assert res.tool_calls_count == 4
        assert f"log #{log_ids[4]}" in res.answer
        assert f"belief #{active_bid}" in res.answer
        assert "Pre-Loaded Archival Log Window" in seen_turn_messages[0][1]["content"]
        assert "Earlier symptom: CUDA failure" in seen_turn_messages[0][1]["content"]

        # Verify scroll_archive on Turn 1 paged backward from preloaded head (#10) and reached #5!
        turn2_wire = json.dumps(seen_turn_messages[1], default=str)
        assert "batch_size=64 triggered CUDA OOM in solver.py" in turn2_wire
        assert "Driver was fine; batch_size=64 exceeded VRAM" in turn2_wire  # Refuted tombstone visible!

        # Verify get_note pagination hint & search_notes (`assistant/*` included!) appeared in Turn 3 wire
        turn3_wire = json.dumps(seen_turn_messages[2], default=str)
        assert "offset_chars=500" in turn3_wire
        assert "assistant/topics/cuda" in turn3_wire

        # Verify ZERO writes to archival_log and ZERO bumps to belief activation_count!
        conn = sqlite3.connect(mem_db)
        after_log_count = conn.execute("SELECT COUNT(*) FROM archival_log").fetchone()[0]
        after_acts = dict(conn.execute("SELECT id, activation_count FROM beliefs").fetchall())
        conn.close()
        assert after_log_count == initial_log_count
        assert after_acts == initial_acts

        # Verify Phase 2 SelfOracleComponent exposes 0 tools to mind/social
        comp = SelfOracleComponent(thread_id="mind")
        assert comp.get_tools() == []
        assert notes.get_note("prompts/self_oracle").startswith("You are the internal Librarian")
        assert "session_started" in events_seen and "session_completed" in events_seen
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_parallel_librarian_runs_isolated_cursors_and_headers(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_fast_tok())
    StructuredNotesComponent(db_path=notes_db)

    try:
        conn = sqlite3.connect(mem_db)
        with conn:
            for i in range(1, 31):
                conn.execute(
                    "INSERT INTO archival_log (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                    ("mind", "user", f"Parallel entry #{i}", f"2026-12-29 12:{i:02d}:00"),
                )
        conn.close()

        in_flight = {"cur": 0, "peak": 0}
        seen_agent_ids: List[str] = []

        async def _parallel_mock_create(**kwargs):
            hdrs = kwargs.get("extra_headers") or {}
            seen_agent_ids.append(hdrs.get("X-Agent-ID", ""))
            in_flight["cur"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
            await asyncio.sleep(0.03)
            in_flight["cur"] -= 1

            msgs = kwargs["messages"]
            has_tool_result = any(m.get("role") == "tool" for m in msgs)
            if not has_tool_result:
                return _make_stream_chunk(
                    tool_calls=[_delta_tc(0, "tc_scroll", "scroll_archive", {"direction": "older", "count": 2})]
                )
            last_tool_txt = [m["content"] for m in msgs if m.get("role") == "tool"][-1]
            return _make_stream_chunk(content=f"Verified scroll result:\n{last_tool_txt[:180]}")

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_parallel_mock_create))
        )

        runner = SelfOracleRunner(
            client=mock_client,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
            max_concurrent=2,  # Semaphore caps peak concurrency at 2 even when 3 launch at once
            preload_before=1,
            preload_after=1,
        )
        runner._make_request_toolkit = lambda: SelfOracleToolkit(
            runner.config, memory_db_path=mem_db, notes_db_path=notes_db
        )

        r1, r2, r3 = await asyncio.gather(
            runner.run_query("Check around 6", near_log_id=6),
            runner.run_query("Check around 16", near_log_id=16),
            runner.run_query("Check around 26", near_log_id=26),
        )

        # Each run scrolled backward from its own preloaded head (5 -> 3..4, 15 -> 13..14, 25 -> 23..24) with zero cross-talk!
        assert "#3 |" in r1.answer and "#13 |" not in r1.answer
        assert "#13 |" in r2.answer and "#23 |" not in r2.answer
        assert "#23 |" in r3.answer and "#3 |" not in r3.answer
        assert in_flight["peak"] == 2
        assert len(set(seen_agent_ids)) == 3  # 3 distinct per-request X-Agent-ID headers!
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_scratchpad_fold_and_max_turns_synthesis_safety_valve(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_fast_tok())
    StructuredNotesComponent(db_path=notes_db)

    try:
        conn = sqlite3.connect(mem_db)
        with conn:
            for i in range(1, 15):
                conn.execute(
                    "INSERT INTO archival_log (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                    ("mind", "user", f"Keyword alpha beta entry #{i} " + ("word " * 40), f"2026-12-30 10:{i:02d}:00"),
                )
        conn.close()

        async def _always_tools_until_forced(**kwargs):
            msgs = kwargs["messages"]
            # Scratchpad fold call has 1 message starting with "Condense the following intermediate Librarian..."
            if len(msgs) == 1 and "Condense the following intermediate Librarian" in msgs[0]["content"]:
                return _make_stream_chunk(content="- Found alpha beta across logs #1..#14.")
            # Final tool-free synthesis turn passes no `tools`
            if not kwargs.get("tools"):
                return _make_stream_chunk(content="Synthesized answer at max_turns citing log #1..#14.")
            return _make_stream_chunk(
                tool_calls=[_delta_tc(0, "tc_s", "search_archive", {"query": "alpha beta", "limit": 5})]
            )

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_always_tools_until_forced))
        )

        runner = SelfOracleRunner(
            client=mock_client,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
            max_turns=3,
            fold_token_watermark=80,  # Low watermark so fold triggers mid-investigation
        )
        runner._make_request_toolkit = lambda: SelfOracleToolkit(
            runner.config, memory_db_path=mem_db, notes_db_path=notes_db
        )

        res = await runner.run_query("Where did alpha beta appear?")
        assert res.folds_performed >= 1
        assert res.turns_used == 4  # 3 tool turns + 1 final synthesis turn
        assert "Synthesized answer at max_turns" in res.answer
    finally:
        mem._lock_file.close()
