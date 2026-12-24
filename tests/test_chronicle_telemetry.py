import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
import pytest
from google.genai import types
from openai.types.chat.chat_completion_chunk import ChoiceDelta

from src.components.belief_graph import BeliefGraphComponent
from src.components.executive_assistant import ExecutiveAssistantComponent
from src.components.logger import AuditLogComponent
from src.components.notes import StructuredNotesComponent
from src.components.tiered import TieredMemoryComponent
from src.core.agent import AgentCore
from src.core.gemini_client import GeminiOpenAIClientAdapter


class _FastWordTokenizer:
    def encode(self, text: str):
        return (text or "").split()

    def decode(self, tokens):
        return " ".join(tokens)


@pytest.mark.asyncio
async def test_ollama_and_inline_think_reasoning_and_wire_stripping(tmp_path):
    """
    Verifies:
    1. OpenAI/Ollama `delta.reasoning` (and `delta.reasoning_content`) is accumulated separately
       from `delta.content`, even on tool-only turns (`content == None`).
    2. Leading `<think>...</think>` blocks inside `content` split cleanly into `reasoning` without
       touching mid-sentence `<think>` mentions.
    3. `TieredMemoryComponent` persists `reasoning` and `model` in `archival_log`, while
       `AgentCore.normalize_wire_messages` strips `reasoning` and `model` from future LLM prompts.
    """
    db_path = str(tmp_path / "memory.db")
    log_path = str(tmp_path / "session.jsonl")
    mem = TieredMemoryComponent(db_path=db_path, thread_id="mind", tokenizer=_FastWordTokenizer())
    logger = AuditLogComponent(log_dir=str(tmp_path), verbose=False, thread_id="mind", log_file=log_path)

    try:
        agent = AgentCore(thread_id="mind", provider="openai", model_name="qwen4:latest")
        agent.register_component(logger)
        agent.register_component(mem)

        # 1. Stream with Ollama-style `reasoning` extra field + tool call + empty content
        async def _ollama_reasoning_stream():
            d1 = ChoiceDelta.model_validate({"reasoning": "Let me inspect the library "})
            d2 = ChoiceDelta.model_validate({"reasoning": "before answering."})
            tc_delta = SimpleNamespace(
                content=None,
                reasoning=None,
                reasoning_content=None,
                model_extra={},
                tool_calls=[
                    SimpleNamespace(
                        index=0,
                        id="call_lib_1",
                        function=SimpleNamespace(name="list_libraries", arguments="{}"),
                        thought_signature=None,
                    )
                ],
            )
            yield SimpleNamespace(choices=[SimpleNamespace(delta=d1, finish_reason=None)], usage=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=d2, finish_reason=None)], usage=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=tc_delta, finish_reason="tool_calls")],
                usage={"prompt_tokens": 100, "completion_tokens": 25},
            )

        msg = await agent._accumulate_stream(_ollama_reasoning_stream())
        assert msg.content is None
        assert getattr(msg, "reasoning_content", None) == "Let me inspect the library before answering."
        assert len(msg.tool_calls) == 1

        msg_dict = {
            "role": "assistant",
            "model": "qwen4:latest",
            "reasoning": getattr(msg, "reasoning_content", None),
            "tool_calls": msg.tool_calls,
        }
        await agent._append_message(msg_dict)
        await agent._append_message(
            {
                "role": "tool",
                "tool_call_id": "call_lib_1",
                "name": "list_libraries",
                "content": "- ebook",
            }
        )

        # Verify wire_messages strips both `reasoning` and `model`
        wire = agent.normalize_wire_messages(agent.messages)
        assistant_wire = [m for m in wire if m["role"] == "assistant"]
        assert len(assistant_wire) == 1
        assert "reasoning" not in assistant_wire[0]
        assert "model" not in assistant_wire[0]

        # Verify SQLite archival_log captured `[Tool Calls Requested]` + reasoning + model
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT role, content, reasoning, model FROM archival_log WHERE role = 'assistant' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert row == (
                "assistant",
                "[Tool Calls Requested]",
                "Let me inspect the library before answering.",
                "qwen4:latest",
            )
        finally:
            conn.close()

        # 2. Inline leading <think>...</think> fallback
        async def _inline_think_stream():
            d = ChoiceDelta.model_validate(
                {"content": "<think> Weighing two hypotheses. </think>\n\nHere is my visible monologue about `<think>` tags."}
            )
            yield SimpleNamespace(choices=[SimpleNamespace(delta=d, finish_reason="stop")], usage=None)

        msg2 = await agent._accumulate_stream(_inline_think_stream())
        assert getattr(msg2, "reasoning_content", None) == "Weighing two hypotheses."
        assert msg2.content == "Here is my visible monologue about `<think>` tags."
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_gemini_thought_parts_capture_and_non_thinking_fallback():
    """
    Verifies GeminiOpenAIClientAdapter requests include_thoughts=True, streams thought=True
    parts onto reasoning_content without polluting visible content, and retries cleanly without
    thinking_config if a non-thinking model rejects it.
    """
    adapter = GeminiOpenAIClientAdapter(api_key="test-gemini-key")
    agent = AgentCore(thread_id="mind", provider="gemini", model_name="gemini-4-neon")

    seen_configs = []

    thought_part = types.Part(text="Evaluating mass-sheet degeneracy first.", thought=True)
    visible_part = types.Part.from_text(text="I will run the MCMC fit now.")

    class _DummyChunk:
        def __init__(self, parts):
            self.candidates = [
                types.Candidate(
                    content=types.Content(role="model", parts=parts),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
            self.usage_metadata = SimpleNamespace(
                prompt_token_count=200,
                candidates_token_count=40,
                cached_content_token_count=100,
                thoughts_token_count=18,
            )

    class _DummyAioModels:
        def __init__(self, reject_thinking_first: bool = False):
            self.reject_thinking_first = reject_thinking_first
            self.calls = 0

        async def generate_content_stream(self, model, contents, config):
            self.calls += 1
            seen_configs.append(config)
            if self.reject_thinking_first and getattr(config, "thinking_config", None) is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: Thinking config include_thoughts is not supported by this model")

            async def _gen():
                yield _DummyChunk([thought_part, visible_part])

            return _gen()

    # 1. Standard thinking model path
    models_ok = _DummyAioModels(reject_thinking_first=False)
    adapter._genai_client = SimpleNamespace(aio=SimpleNamespace(models=models_ok))

    stream = await adapter.chat.completions.create(
        model="gemini-4-neon",
        messages=[{"role": "user", "content": "Run the fit."}],
        stream=True,
    )
    msg = await agent._accumulate_stream(stream)
    assert seen_configs[0].thinking_config.include_thoughts is True
    assert getattr(msg, "reasoning_content", None) == "Evaluating mass-sheet degeneracy first."
    assert msg.content == "I will run the MCMC fit now."

    # 2. Non-thinking model fallback path
    seen_configs.clear()
    models_fallback = _DummyAioModels(reject_thinking_first=True)
    adapter._genai_client = SimpleNamespace(aio=SimpleNamespace(models=models_fallback))
    stream2 = await adapter.chat.completions.create(
        model="gemini-legacy-non-thinking",
        messages=[{"role": "user", "content": "Hello"}],
        stream=True,
    )
    msg2 = await agent._accumulate_stream(stream2)
    assert models_fallback.calls == 2
    assert getattr(seen_configs[1], "thinking_config", None) is None
    assert msg2.content == "I will run the MCMC fit now."


@pytest.mark.asyncio
async def test_boost_events_lightweight_audit_logs_and_extract_monolog(tmp_path):
    """
    Verifies:
    - boost_activated and boost_deactivated are both logged to session.jsonl (without dumping giant agent_state).
    - subconscious_recall_injected and worldview_injected are logged even when verbose=False.
    - scripts/extract-monolog.py renders thinking, model tags, Boost transitions, Recall, Briefing, and Worldview.
    """
    log_file = str(tmp_path / "session_chronicle.jsonl")
    mem_db = str(tmp_path / "chronicle_mem.db")
    notes_db = str(tmp_path / "chronicle_notes.db")

    agent = AgentCore(thread_id="mind", provider="openai", model_name="qwen4:latest")
    agent._boost_client = agent.client
    agent._boost_exec_location = "cloud"

    # Use verbose=True specifically to verify lightweight events do NOT bloat with agent_state!
    logger = AuditLogComponent(log_dir=str(tmp_path), verbose=True, thread_id="mind", log_file=log_file)
    belief_comp = BeliefGraphComponent(db_path=mem_db, thread_id="mind", enabled=True)
    notes_comp = StructuredNotesComponent(db_path=notes_db)

    # Seed an active belief directly in SQLite so worldview spidering triggers deterministically
    conn = sqlite3.connect(mem_db)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO beliefs (claim, epistemic_bucket, status, confidence, revision_note, evidence_refs)
                VALUES (?, 'verified_fact', 'active', 0.95, 'Measured on bench', '[]')
                """,
                ("Moorebot Scout needs |vtheta| >= 1.8 rad/s to overcome carpet friction.",),
            )
            bid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "INSERT INTO beliefs_fts(rowid, claim, revision_note) VALUES (?, ?, ?)",
                (bid, "Moorebot Scout needs |vtheta| >= 1.8 rad/s to overcome carpet friction.", "Measured on bench"),
            )
    finally:
        conn.close()

    ea = ExecutiveAssistantComponent(
        thread_id="mind",
        notes_comp=notes_comp,
        belief_comp=belief_comp,
        enabled=True,
    )

    class _DummySubconscious:
        def get_system_prompt_addition(self):
            return ""

        def get_tools(self):
            return []

        async def on_event(self, event_name, payload):
            if event_name == "before_user_message_added":
                orig = payload["content"]
                payload["content"] = (
                    "--- Subconscious Associative Recall ---\n"
                    "- Scout stalled at 0.8 rad/s on carpet yesterday.\n"
                    "--- End Recall ---\n\n"
                    + orig
                )

    agent.register_component(logger)
    agent.register_component(_DummySubconscious())
    agent.register_component(belief_comp)
    agent.register_component(notes_comp)
    agent.register_component(ea)

    # 1. Drain an incoming message -> triggers subconscious_recall_injected
    await agent.resume("Let's test Moorebot Scout turning on carpet.")
    await agent._drain_inbox()

    # 2. Trigger worldview injection (with notes empty so EA doesn't call external LLM)
    await ea._handle_before_llm_call({"agent": agent, "messages": agent.messages})

    # 3. Activate Boost Mode -> schedules boost_activated
    res_on = agent.activate_boost(turns=2, reason="deep kinematics check", triggered_by="agent")
    assert res_on["ok"] is True
    await asyncio.sleep(0)  # allow scheduled boost_activated publish task to flush

    # 4. Append a boosted assistant turn with reasoning + model
    await agent._append_message(
        {
            "role": "assistant",
            "model": agent.model,
            "reasoning": "Recall and worldview both confirm 1.8..2.5 rad/s duty cycle.",
            "content": "Setting angular velocity to 2.0 rad/s.",
        }
    )

    # 5. Deactivate Boost Mode -> publishes boost_deactivated
    await agent.deactivate_boost(reason="kinematics verified", append_notice=False)

    with open(log_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    events_seen = [r["event"] for r in records]
    assert "subconscious_recall_injected" in events_seen
    assert "worldview_injected" in events_seen
    assert "boost_activated" in events_seen
    assert "boost_deactivated" in events_seen

    # Verify boost_deactivated stayed compact (no giant agent_state dump even with verbose=True)
    deact_rec = next(r for r in records if r["event"] == "boost_deactivated")
    assert "agent_state" not in deact_rec["payload"]
    assert deact_rec["payload"]["boost_model"] == "gemini-4-neon"
    assert deact_rec["payload"]["base_model"] == "qwen4:latest"

    asst_rec = next(
        r for r in records if r["event"] == "message_added" and r["payload"]["message"]["role"] == "assistant"
    )
    assert asst_rec["payload"]["message"]["model"] == "gemini-4-neon"
    assert "1.8..2.5 rad/s" in asst_rec["payload"]["message"]["reasoning"]

    # Verify scripts/extract-monolog.py formats all new chronicle elements cleanly
    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "extract-monolog.py"))
    rendered = subprocess.check_output([sys.executable, script_path, log_file], text=True)
    assert "[SUBCONSCIOUS RECALL]" in rendered
    assert "[WORLDVIEW / STANCES]" in rendered
    assert "[BOOST ACTIVATED]" in rendered
    assert "[AGENT THINKING (gemini-4-neon)]" in rendered
    assert "[AGENT MONOLOGUE (gemini-4-neon)]" in rendered
    assert "[BOOST ENDED]" in rendered


def test_notes_timestamps_honest_migration_and_dump_notes(tmp_path, monkeypatch):
    """
    Verifies:
    - Pre-existing legacy `notes` table `(key, value, summary)` migrates cleanly with NULL timestamps on old rows.
    - Updating a legacy row sets `updated_at` while keeping `created_at = None`.
    - New rows get `created_at` and `updated_at`; updates and renames bump `updated_at` while preserving `created_at`.
    - `scripts/dump-notes.py` outputs `created_at` and `updated_at`.
    """
    import src.components.notes as notes_mod

    notes_db = str(tmp_path / "legacy_notes.db")
    conn = sqlite3.connect(notes_db)
    try:
        with conn:
            conn.execute("CREATE TABLE notes (key TEXT PRIMARY KEY, value TEXT, summary TEXT DEFAULT '')")
            conn.execute(
                "INSERT INTO notes (key, value, summary) VALUES (?, ?, ?)",
                ("legacy/era_one", "Ancient pre-timestamp note", "Ancient note"),
            )
    finally:
        conn.close()

    clock = iter(
        ["2026-12-10T10:00:00Z"] * len(notes_mod.DEFAULT_SEED_PROMPTS)
        + [
            "2026-12-10T11:00:00Z",  # put_note new note
            "2026-12-10T12:30:00Z",  # put_note update new note
            "2026-12-10T13:45:00Z",  # rename_note
            "2026-12-10T14:15:00Z",  # put_note update legacy note
        ]
    )
    monkeypatch.setattr(notes_mod, "_utc_now_iso", lambda: next(clock, "2026-12-10T15:00:00Z"))

    notes = StructuredNotesComponent(db_path=notes_db)

    # 1. Legacy row initially keeps NULL timestamps (no fake "created today" stamp)
    by_key = {n["key"]: n for n in notes.get_all_notes()}
    assert by_key["legacy/era_one"]["created_at"] is None
    assert by_key["legacy/era_one"]["updated_at"] is None

    # 2. Brand-new note gets created_at == updated_at
    notes.put_note("research/lensing", "v1 draft")
    by_key = {n["key"]: n for n in notes.get_all_notes()}
    assert by_key["research/lensing"]["created_at"] == "2026-12-10T11:00:00Z"
    assert by_key["research/lensing"]["updated_at"] == "2026-12-10T11:00:00Z"

    # 3. Overwriting updates updated_at while preserving created_at
    notes.put_note("research/lensing", "v2 revised")
    by_key = {n["key"]: n for n in notes.get_all_notes()}
    assert by_key["research/lensing"]["created_at"] == "2026-12-10T11:00:00Z"
    assert by_key["research/lensing"]["updated_at"] == "2026-12-10T12:30:00Z"

    # 4. Renaming updates updated_at while preserving created_at
    notes.rename_note("research/lensing", "research/rxj1131")
    by_key = {n["key"]: n for n in notes.get_all_notes()}
    assert by_key["research/rxj1131"]["created_at"] == "2026-12-10T11:00:00Z"
    assert by_key["research/rxj1131"]["updated_at"] == "2026-12-10T13:45:00Z"

    # 5. Updating legacy note sets updated_at while keeping unknown created_at as None
    notes.put_note("legacy/era_one", "Updated legacy note")
    by_key = {n["key"]: n for n in notes.get_all_notes()}
    assert by_key["legacy/era_one"]["created_at"] is None
    assert by_key["legacy/era_one"]["updated_at"] == "2026-12-10T14:15:00Z"

    # 6. scripts/dump-notes.py includes created_at and updated_at
    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "dump-notes.py"))
    dumped = json.loads(subprocess.check_output([sys.executable, script_path, "-d", notes_db, "research"], text=True))
    assert len(dumped) == 1
    assert dumped[0]["key"] == "research/rxj1131"
    assert dumped[0]["created_at"] == "2026-12-10T11:00:00Z"
    assert dumped[0]["updated_at"] == "2026-12-10T13:45:00Z"


@pytest.mark.asyncio
async def test_thinking_streams_live_to_stdout_console(capsys):
    agent = AgentCore(thread_id="mind", provider="openai", model_name="qwen4:latest")
    agent.debug_stream = True
    capsys.readouterr()  # clear init stdout

    async def _stream():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=ChoiceDelta.model_validate({"reasoning": "First I think... "}), finish_reason=None)],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=ChoiceDelta.model_validate({"reasoning": "then I decide."}), finish_reason=None)],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=ChoiceDelta.model_validate({"content": "Visible reply."}), finish_reason="stop")],
            usage=None,
        )

    await agent._accumulate_stream(_stream())
    out = capsys.readouterr().out
    assert "[Thinking:mind] First I think... then I decide." in out
    assert "[Monologue:mind] Visible reply." in out


@pytest.mark.asyncio
async def test_context_injections_archived_in_sqlite_while_transient_in_working_memory(tmp_path):
    """
    Verifies:
    - Subconscious recall, worldview, and assistant briefing are all injected transiently into `agent.messages`
      (leaving the incoming `user` message clean for KV prefix caching and `archival_log.content`)
      and stripped by `agent._clear_ephemeral_images()` after the turn.
    - All three injections are permanently archived in `memory.db`'s append-only `context_injections` table,
      linked via `archival_log_id` to the triggering `user` row in `archival_log`.
    """
    mem_db = str(tmp_path / "injections_mem.db")
    notes_db = str(tmp_path / "injections_notes.db")

    class _LocalFastTok:
        def encode(self, text: str):
            return (text or "").split()

        def decode(self, tokens):
            return " ".join(tokens)

    agent = AgentCore(thread_id="mind", provider="openai", model_name="qwen4:latest")
    tiered = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_LocalFastTok())
    belief_comp = BeliefGraphComponent(db_path=mem_db, thread_id="mind", enabled=True)
    notes_comp = StructuredNotesComponent(db_path=notes_db)
    notes_comp.assistant_put_note(
        "assistant/people/fireduck",
        "Operator and infrastructure architect",
        "- Runs Crabshack cluster on generator backup.",
    )

    conn = sqlite3.connect(mem_db)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO beliefs (claim, epistemic_bucket, status, confidence, revision_note, evidence_refs)
                VALUES (?, 'verified_fact', 'active', 0.99, 'Confirmed', '[]')
                """,
                ("Crabshack UPS units bridge power transfer to the backup generator.",),
            )
            bid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "INSERT INTO beliefs_fts(rowid, claim, revision_note) VALUES (?, ?, ?)",
                (bid, "Crabshack UPS units bridge power transfer to the backup generator.", "Confirmed"),
            )
    finally:
        conn.close()

    ea = ExecutiveAssistantComponent(
        thread_id="mind",
        notes_comp=notes_comp,
        memory_comp=tiered,
        belief_comp=belief_comp,
        enabled=True,
    )

    async def mock_ea_llm(system_prompt, user_prompt, max_tokens, span_type, disable_thinking=False):
        if span_type == "assistant_note_select":
            return '{"assistant_keys": ["assistant/people/fireduck"], "queries": []}'
        return "- fireduck operates the Crabshack generator cluster."

    ea._call_llm = mock_ea_llm

    class _DummySubconscious:
        def get_system_prompt_addition(self):
            return ""

        def get_tools(self):
            return []

        async def on_event(self, event_name, payload):
            if event_name == "before_user_message_added":
                payload["content"] = (
                    "[Subconscious Recall Triggered by below message:]\n"
                    "- Last generator test transferred cleanly in 40ms.\n"
                    "--- End Recall ---\n\n"
                    + payload["content"]
                )

    agent.register_component(tiered)
    agent.register_component(_DummySubconscious())
    agent.register_component(belief_comp)
    agent.register_component(notes_comp)
    agent.register_component(ea)

    await agent.resume("Did fireduck test the Crabshack generator today?")
    await agent._drain_inbox()
    await ea._handle_before_llm_call({"agent": agent, "messages": agent.messages})

    # Working memory should have clean user message + 3 transient tail injections
    assert agent.messages[0]["content"] == "Did fireduck test the Crabshack generator today?"
    assert any(m.get("_transient_recall") for m in agent.messages)
    assert any(m.get("_transient_worldview") for m in agent.messages)
    assert any(m.get("_transient_briefing") for m in agent.messages)

    # Post-turn cleanup removes all transient tail messages, leaving only the clean user message
    agent._clear_ephemeral_images()
    assert len(agent.messages) == 1
    assert agent.messages[0]["content"] == "Did fireduck test the Crabshack generator today?"

    # SQLite memory.db permanently retains the clean archival_log row AND all 3 linked context_injections
    conn = sqlite3.connect(mem_db)
    try:
        user_row = conn.execute("SELECT id, role, content FROM archival_log").fetchone()
        assert user_row == (1, "user", "Did fireduck test the Crabshack generator today?")

        inj_rows = conn.execute(
            "SELECT archival_log_id, kind, content, metadata FROM context_injections ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    assert [r[1] for r in inj_rows] == ["subconscious_recall", "worldview", "assistant_briefing"]
    assert all(r[0] == 1 for r in inj_rows)
    assert "40ms" in inj_rows[0][2]
    assert "UPS units bridge power transfer" in inj_rows[1][2]
    assert json.loads(inj_rows[1][3]) == {"belief_ids": [bid]}
    assert "Crabshack generator cluster" in inj_rows[2][2]
    assert json.loads(inj_rows[2][3]) == {"candidate_keys": ["assistant/people/fireduck"]}

