import asyncio
import json
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.components.notes import StructuredNotesComponent
from src.components.self_oracle import SelfOracleComponent, SelfOracleRunner, SelfOracleToolkit
from src.components.tiered import TieredMemoryComponent
from src.core.agent import AgentCore
from src.main import _register_thread_components


def _fast_tok():
    return SimpleNamespace(
        encode=lambda s: (s or "").split(),
        decode=lambda toks: " ".join(toks),
    )


def _make_stream_chunk(content: str = None, tool_calls: List[Any] = None):
    async def _gen():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=content,
                        tool_calls=tool_calls,
                        reasoning_content=None,
                    ),
                    finish_reason="tool_calls" if tool_calls else "stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30),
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
async def test_phase3_self_oracle_tool_wait_true_aliases_and_no_recursion(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    log_file = str(tmp_path / "logs" / "session.jsonl")

    mem = TieredMemoryComponent(db_path=mem_db, thread_id="social", tokenizer=_fast_tok())
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.put_note("projects/jetrover", "JetRover virtual room runs on 10.3.1.10:8192.")

    try:
        conn = sqlite3.connect(mem_db)
        with conn:
            cur = conn.execute(
                "INSERT INTO archival_log (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                ("social", "user", "fireduck switched roboctl to virtual room 10.3.1.10:8192", "2026-12-27 18:00:00"),
            )
            anchor_id = int(cur.lastrowid)
        conn.close()

        async def _mock_create(**kwargs):
            return _make_stream_chunk(
                content=f"Confirmed from log #{anchor_id}: roboctl points to 10.3.1.10:8192."
            )

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_mock_create))
        )
        runner = SelfOracleRunner(
            client=mock_client,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
            log_file=log_file,
        )
        runner._make_request_toolkit = lambda: SelfOracleToolkit(
            runner.config, memory_db_path=mem_db, notes_db_path=notes_db
        )

        # Verify _register_thread_components wires SelfOracleComponent onto both mind and social sharing `runner`
        cfg = {
            "agent": {"name": "Thunk"},
            "directives": {"file_path": "data/test/directives.md"},
            "llm": {"api_url": "http://localhost:11434/v1", "api_key": "test", "model_name": "qwen4:latest"},
            "subconscious": {"mode": "standard", "api_url": "http://localhost:11434/v1", "api_key": "test"},
            "memory": {"db_path": str(tmp_path / "reg_mem.db")},
            "logging": {"log_dir": str(tmp_path / "logs")},
            "self_oracle": {"enabled": True},
        }
        reg_social = AgentCore(thread_id="social")
        reg_mind = AgentCore(thread_id="mind")
        try:
            _register_thread_components(
                reg_social,
                cfg,
                thread_id="social",
                shared_tokenizer=_fast_tok(),
                shared_log_file=log_file,
                enabled_components=["self_oracle"],
                shared_self_oracle_runner=runner,
            )
            _register_thread_components(
                reg_mind,
                cfg,
                thread_id="mind",
                shared_tokenizer=_fast_tok(),
                shared_log_file=log_file,
                enabled_components=["self_oracle"],
                shared_self_oracle_runner=runner,
            )
            reg_social._build_tools()
            reg_mind._build_tools()
            assert "self_oracle" in reg_social.tool_map
            assert "self_oracle" in reg_mind.tool_map

            # Ensure `self_oracle` is NOT marked @read_only_tool and NEVER appears inside Librarian's own toolkit!
            so_comps = [c for c in reg_social.components if isinstance(c, SelfOracleComponent)]
            assert len(so_comps) == 1
            assert so_comps[0].get_read_only_tools() == []
            tk_tool_names = {fn.__name__ for fn in runner._make_request_toolkit().get_tools()}
            assert "self_oracle" not in tk_tool_names

            # Call via AgentCore.execute_tool using `question` and `near_db` parameter aliases!
            out = await reg_social.execute_tool(
                "self_oracle",
                json.dumps(
                    {
                        "question": "Which host/port is roboctl pointing at?",
                        "near_db": anchor_id,
                        "wait": True,
                    }
                ),
            )
            assert "[Self-Oracle Librarian Report (" in out
            assert f"Confirmed from log #{anchor_id}: roboctl points to 10.3.1.10:8192." in out

            # Verify audit event written to session.jsonl
            events = [json.loads(line) for line in open(log_file, encoding="utf-8") if line.strip()]
            so_events = [e for e in events if e.get("event") == "self_oracle_completed"]
            assert len(so_events) == 1
            assert so_events[0]["payload"]["caller_thread"] == "social"
            assert so_events[0]["payload"]["wait"] is True
        finally:
            for a in (reg_social, reg_mind):
                for c in a.components:
                    if isinstance(c, TieredMemoryComponent):
                        c._lock_file.close()
    finally:
        mem._lock_file.close()
        await runner.shutdown()


@pytest.mark.asyncio
async def test_phase3_wait_false_background_fanout_and_wait_timeout_detach(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_fast_tok())
    StructuredNotesComponent(db_path=notes_db)

    try:
        conn = sqlite3.connect(mem_db)
        with conn:
            conn.execute(
                "INSERT INTO archival_log (thread_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                ("mind", "assistant", "Background investigation fact #1", "2026-12-30 12:00:00"),
            )
        conn.close()

        gate = asyncio.Event()

        async def _slow_create(**kwargs):
            await gate.wait()
            return _make_stream_chunk(content="Delivered asynchronously from background Librarian.")

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_slow_create))
        )
        runner = SelfOracleRunner(
            client=mock_client,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
        )
        runner._make_request_toolkit = lambda: SelfOracleToolkit(
            runner.config, memory_db_path=mem_db, notes_db_path=notes_db
        )

        agent = AgentCore(thread_id="mind")
        comp = SelfOracleComponent(
            thread_id="mind",
            enabled=True,
            runner=runner,
            wait_timeout_sec=0.05,  # Short inline timeout to test smooth detach!
        )
        agent.register_component(comp)
        agent._build_tools()
        agent.suspended.clear()

        # 1. Explicit wait=False returns immediately without waking agent yet
        ack = await agent.execute_tool(
            "self_oracle",
            json.dumps({"query": "Async background question?", "near_log_id": 1, "wait": False}),
        )
        assert "Queued Self-Oracle investigation" in ack
        assert agent.inbox.qsize() == 0
        assert agent.suspended.is_set() is False

        # 2. wait=True exceeding wait_timeout_sec=0.05s detaches smoothly instead of losing the work!
        detach_msg = await agent.execute_tool(
            "self_oracle",
            json.dumps({"query": "Slow inline question?", "near_log_id": 1, "wait": True}),
        )
        assert "still digging after 0.05s and is continuing in the background" in detach_msg
        assert agent.inbox.qsize() == 0

        # Release the gate -> both investigations complete in parallel and deliver to agent.inbox!
        gate.set()
        await asyncio.sleep(0.08)

        assert agent.suspended.is_set() is True
        assert agent.inbox.qsize() == 2
        m1 = await agent.inbox.get()
        m2 = await agent.inbox.get()
        combined = f"{m1}\n{m2}"
        assert "Async background question?" in combined
        assert "Slow inline question?" in combined
        assert combined.count("Delivered asynchronously from background Librarian.") == 2
    finally:
        mem._lock_file.close()
        await runner.shutdown()


@pytest.mark.asyncio
async def test_phase3_local_model_turn1_plan_announcement_nudged_to_lookup(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_fast_tok())
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.put_note("ops/rule", "broken.git is the writable repo.")

    try:
        calls = {"n": 0}

        async def _lazy_then_lookup(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulates a local model saying "Let me check..." without attaching a tool call!
                return _make_stream_chunk(content="Let me search the structured notes for broken.git first.")
            if calls["n"] == 2:
                return _make_stream_chunk(
                    tool_calls=[_delta_tc(0, "tc_n", "search_notes", {"query": "broken.git"})]
                )
            return _make_stream_chunk(content="Verified from note `ops/rule`: broken.git is writable.")

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_lazy_then_lookup))
        )
        runner = SelfOracleRunner(
            client=mock_client,
            memory_db_path=mem_db,
            notes_db_path=notes_db,
        )
        runner._make_request_toolkit = lambda: SelfOracleToolkit(
            runner.config, memory_db_path=mem_db, notes_db_path=notes_db
        )

        res = await runner.run_query("Which git repo is writable?")
        assert calls["n"] == 3
        assert res.tool_calls_count == 1
        assert "Verified from note `ops/rule`: broken.git is writable." in res.answer
    finally:
        mem._lock_file.close()
