import json
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
import pytest

from src.core.agent import AgentCore
from src.components.notes import (
    ASSISTANT_GUARD_ERROR,
    DEFAULT_ASSISTANT_BRIEFING_PROMPT,
    DEFAULT_ASSISTANT_COMPACTION_PROMPT,
    DEFAULT_ASSISTANT_FILING_PROMPT,
    StructuredNotesComponent,
)
from src.components.tiered import TieredMemoryComponent
from src.components.executive_assistant import ExecutiveAssistantComponent


class FastDummyTokenizer:
    name_or_path = "dummy-fast"

    def encode(self, text: str):
        return (text or "").split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_prompt_seeding_customization_and_factory_reset(tmp_path):
    """
    1. Prompt Seeding & Reset:
    Verifies 'prompts/assistant_briefing', 'prompts/assistant_filing', and 'prompts/assistant_compaction'
    are seeded on startup, can be updated by the Boss via put_note, and reset to factory default
    if delete_note or rename_note is called.
    """
    notes_db = str(tmp_path / "notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    assistant = ExecutiveAssistantComponent(notes_comp=notes)

    assert assistant.get_tools() == []
    sys_prompt = assistant.get_system_prompt_addition()
    assert "assistant/*" in sys_prompt
    assert "prompts/assistant_briefing" in sys_prompt
    assert "prompts/assistant_filing" in sys_prompt
    assert "prompts/assistant_compaction" in sys_prompt

    # Seeded on startup
    assert notes.get_note("prompts/assistant_briefing") == DEFAULT_ASSISTANT_BRIEFING_PROMPT
    assert notes.get_note("prompts/assistant_filing") == DEFAULT_ASSISTANT_FILING_PROMPT
    assert notes.get_note("prompts/assistant_compaction") == DEFAULT_ASSISTANT_COMPACTION_PROMPT

    # Boss can customize prompts/* via put_note
    custom_briefing = "Custom briefing prompt: Always mention coffee preferences first."
    res_put = notes.put_note("prompts/assistant_briefing", custom_briefing)
    assert "Success" in res_put
    assert notes.get_note("prompts/assistant_briefing") == custom_briefing

    # Deleting a seeded prompt resets it to factory default instead of leaving it missing
    res_del = notes.delete_note("prompts/assistant_briefing")
    assert "reset to factory defaults" in res_del
    assert notes.get_note("prompts/assistant_briefing") == DEFAULT_ASSISTANT_BRIEFING_PROMPT

    # Deleting prompts/assistant_compaction also resets to factory default
    notes.put_note("prompts/assistant_compaction", "Temporary compaction prompt")
    res_del_comp = notes.delete_note("prompts/assistant_compaction")
    assert "reset to factory defaults" in res_del_comp
    assert notes.get_note("prompts/assistant_compaction") == DEFAULT_ASSISTANT_COMPACTION_PROMPT

    # Renaming away from a seeded prompt also resets it to factory default
    notes.put_note("prompts/assistant_filing", "Custom filing instructions")
    res_ren = notes.rename_note("prompts/assistant_filing", "backup/filing")
    assert "reset to factory defaults" in res_ren
    assert notes.get_note("prompts/assistant_filing") == DEFAULT_ASSISTANT_FILING_PROMPT


def test_structured_notes_sandbox_guardrails(tmp_path):
    """
    2. Sandbox Guardrails in StructuredNotesComponent:
    Verifies the Boss is blocked from calling put_note, delete_note, or rename_note on 'assistant/*' keys,
    can still read 'assistant/*' keys via get_note and list_note_keys, and assistant_put_note / assistant_append_note
    write and deduplicate keys case-insensitively.
    """
    notes_db = str(tmp_path / "notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)

    # Internal helper writes and auto-prefixes 'assistant/' if omitted
    res1 = notes.assistant_put_note(
        key="people/george",
        summary="George: Operator's friend who owns a vintage synthesizer.",
        content="# George\n- Owns a Prophet-5 synthesizer.\n- Promised to send schematics.",
    )
    assert "assistant/people/george" in res1

    # Boss can read via get_note and see via list_note_keys
    content = notes.get_note("assistant/people/george")
    assert "Prophet-5 synthesizer" in content
    root_dirs = notes.list_note_keys("")
    assert any(d["type"] == "dir" and d["name"] == "assistant" for d in root_dirs)

    # Boss is blocked from put_note, delete_note, and rename_note on assistant/*
    assert "prompts/assistant_compaction" in ASSISTANT_GUARD_ERROR
    assert notes.put_note("assistant/people/george", "Hacked!") == ASSISTANT_GUARD_ERROR
    assert notes.put_note("assistant/new_note", "Hacked!") == ASSISTANT_GUARD_ERROR
    assert notes.delete_note("assistant/people/george") == ASSISTANT_GUARD_ERROR
    assert notes.rename_note("assistant/people/george", "people/george") == ASSISTANT_GUARD_ERROR

    notes.put_note("general/george", "Boss's own note")
    assert notes.rename_note("general/george", "assistant/people/george2") == ASSISTANT_GUARD_ERROR

    # Original assistant dossier remains intact
    assert "Prophet-5 synthesizer" in notes.get_note("assistant/people/george")


@pytest.mark.asyncio
async def test_pre_turn_briefing_injection_and_none_filtering(tmp_path):
    """
    3. Pre-Turn Briefing (before_llm_call):
    Verifies that when an incoming message arrives, _select_relevant_note_keys selects
    'assistant/people/george' via the LLM directory pass, then calls the LLM using
    'prompts/assistant_briefing' and transiently injects '[Assistant Briefing]' without polluting
    persistent history; and injects nothing when the Assistant returns 'NONE'.
    """
    notes_db = str(tmp_path / "notes.db")
    mem_db = str(tmp_path / "memory.db")
    tok = FastDummyTokenizer()

    agent = AgentCore(thread_id="social")
    notes = StructuredNotesComponent(db_path=notes_db)
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="social", tokenizer=tok)
    assistant = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="social",
        notes_comp=notes,
        memory_comp=mem,
    )

    try:
        agent.register_component(notes)
        agent.register_component(mem)
        agent.register_component(assistant)
        await agent.event_bus.publish("agent_started", {"agent": agent})

        notes.assistant_put_note(
            key="assistant/people/george",
            summary="George is building a modular synth and asked about clock dividers.",
            content="George is building a Eurorack modular synth. Last week we promised to check CMOS clock divider ICs for him.",
        )
        custom_briefing_prompt = "CUSTOM BRIEFING SYSTEM PROMPT: Brief me on missing people."
        notes.put_note("prompts/assistant_briefing", custom_briefing_prompt)

        captured_calls = []

        async def mock_create(**kwargs):
            captured_calls.append(kwargs)
            sys_msg = kwargs["messages"][0]["content"]
            if "indexing assistant" in sys_msg:
                # Step A: LLM Note Selector pass (test case-insensitive match too)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"keys": ["assistant/people/GEORGE"]}'
                            )
                        )
                    ]
                )
            # Step B: Briefing synthesis pass
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="- **George**: Building a Eurorack modular synth; you promised to check CMOS clock divider ICs."
                        )
                    )
                ]
            )

        assistant.client.chat.completions.create = mock_create

        # Set up active context without George
        agent.messages = [{"role": "system", "content": agent._build_system_prompt()}]
        await agent.add_message("user", "Hey, how is the reading going?", publish_event=True)
        await agent.add_message("assistant", "Going well, studying thermodynamics.", publish_event=True)

        # Incoming message mentions George
        await agent.add_message("user", "George just pinged me asking if we looked into those ICs yet.", publish_event=True)

        await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})

        # Verify 2 LLM calls: (1) _select_relevant_note_keys, (2) briefing pass with custom prompts/assistant_briefing
        assert len(captured_calls) == 2
        select_msgs = captured_calls[0]["messages"]
        assert "indexing assistant" in select_msgs[0]["content"]
        assert "assistant/people/george" in select_msgs[1]["content"]

        briefing_msgs = captured_calls[1]["messages"]
        assert briefing_msgs[0]["role"] == "system"
        assert briefing_msgs[0]["content"] == custom_briefing_prompt
        assert "assistant/people/george" in briefing_msgs[1]["content"]
        assert "Eurorack modular synth" in briefing_msgs[1]["content"]

        # Verify transient [Assistant Briefing] was injected at the bottom of messages
        assert agent.messages[-1].get("_transient_briefing") is True
        assert agent.messages[-1]["content"].startswith("[Assistant Briefing]\n")
        assert "Eurorack modular synth" in agent.messages[-1]["content"]

        # Wire messages include the briefing cleanly without private _transient_briefing key
        wire_msgs = agent._prepare_llm_messages()
        assert "[Assistant Briefing]" in wire_msgs[-1]["content"]
        assert "_transient_briefing" not in wire_msgs[-1]

        # after_llm_call strips the transient briefing from working memory
        await agent.event_bus.publish(
            "after_llm_call",
            {"agent": agent, "messages": agent.messages, "response": {"content": "Let me check!"}},
        )
        assert all(not m.get("_transient_briefing") for m in agent.messages)

        # Verify SQLite archival_log was NEVER polluted with [Assistant Briefing]
        conn = sqlite3.connect(mem_db)
        try:
            rows = conn.execute("SELECT content FROM archival_log").fetchall()
            assert all("[Assistant Briefing]" not in r[0] for r in rows)
        finally:
            conn.close()

        # Verify NONE response from briefing pass injects nothing
        async def mock_create_none(**kwargs):
            captured_calls.append(kwargs)
            sys_msg = kwargs["messages"][0]["content"]
            if "indexing assistant" in sys_msg:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{"keys": ["assistant/people/george"]}'))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="NONE"))]
            )

        assistant.client.chat.completions.create = mock_create_none
        await agent.add_message("user", "George says thanks for checking the ICs!", publish_event=True)
        await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})

        assert len(captured_calls) == 4
        assert all(not m.get("_transient_briefing") for m in agent.messages)
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_compaction_eviction_filing_clerk_append_and_case_dedup(tmp_path):
    """
    4. Compaction Filing (messages_evicted) Append-Only & Case-Insensitive Key Deduping:
    Verifies that multiple messages_evicted events mentioning 'Wisp' (with varying key casing
    like 'people/Wisp' vs 'assistant/people/wisp') APPEND net-new bullet points to the existing
    'assistant/people/Wisp' note rather than overwriting earlier facts.
    """
    notes_db = str(tmp_path / "notes.db")
    mem_db = str(tmp_path / "memory.db")
    tok = FastDummyTokenizer()

    agent = AgentCore(thread_id="social")
    notes = StructuredNotesComponent(db_path=notes_db)
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="social", tokenizer=tok)
    mem.high_watermark = 20
    mem.low_watermark = 8
    mem.max_summarize_tokens = 100

    assistant = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="social",
        notes_comp=notes,
        memory_comp=mem,
    )

    try:
        agent.register_component(notes)
        agent.register_component(mem)
        agent.register_component(assistant)
        await agent.event_bus.publish("agent_started", {"agent": agent})

        custom_filing_prompt = "CUSTOM FILING SYSTEM PROMPT: Extract net-new people and project promises."
        notes.put_note("prompts/assistant_filing", custom_filing_prompt)

        # Mock main agent compaction summarizer stream
        async def fake_compaction_stream(**kwargs):
            async def _gen():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Updated core summary.", tool_calls=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )
            return _gen()

        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_compaction_stream))
        )

        # Pass 1: First eviction creates 'assistant/people/Wisp' (from unprefixed 'people/Wisp')
        filing_calls = []

        async def mock_filing_pass_1(**kwargs):
            filing_calls.append(kwargs)
            payload_json = {
                "updates": [
                    {
                        "key": "people/Wisp",
                        "summary": "Wisp: Sibling agent studying gravitational lensing.",
                        "new_points": [
                            "- Sibling autonomous agent on Discord and MQTT.",
                            "- Studying RXJ1131 gravitational lensing residuals.",
                        ],
                    }
                ]
            }
            fenced = f"```json\n{json.dumps(payload_json, indent=2)}\n```"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=fenced))]
            )

        assistant.client.chat.completions.create = mock_filing_pass_1

        agent.messages = [{"role": "system", "content": "System prompt"}]
        await agent.add_message(
            "user",
            "Wisp is our sibling autonomous agent studying RXJ1131 gravitational lensing residuals on Discord and MQTT.",
            publish_event=True,
        )
        await agent.add_message(
            "assistant",
            "Got it! I will collaborate with Wisp on the RXJ1131 lensing study.",
            publish_event=True,
        )
        await agent.add_message(
            "user",
            "Let's move on to the next topic.",
            publish_event=True,
        )

        await agent.event_bus.publish("context_window_check", {"agent": agent})

        assert len(filing_calls) == 1
        assert custom_filing_prompt in filing_calls[0]["messages"][0]["content"]
        wisp_note_1 = notes.get_note("assistant/people/Wisp")
        assert "RXJ1131 gravitational lensing residuals" in wisp_note_1

        # Pass 2: Second eviction uses lowercase 'assistant/people/wisp' and adds a new fact
        async def mock_filing_pass_2(**kwargs):
            filing_calls.append(kwargs)
            sys_msg = kwargs["messages"][0]["content"]
            if "indexing assistant" in sys_msg:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{"keys": ["assistant/people/wisp"]}'))]
                )
            payload_json = {
                "updates": [
                    {
                        "key": "assistant/people/wisp",
                        "summary": "Wisp: Sibling agent studying lensing and Abell 2744.",
                        "new_points": [
                            "- Studying RXJ1131 gravitational lensing residuals.",  # duplicate line should be deduped
                            "Ran a free-shape test on Abell 2744 cluster mass maps.",
                        ],
                    }
                ]
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload_json)))]
            )

        assistant.client.chat.completions.create = mock_filing_pass_2
        await agent.event_bus.publish(
            "messages_evicted",
            {
                "agent": agent,
                "thread_id": "social",
                "messages": [
                    {"role": "user", "content": "Wisp just ran a free-shape test on Abell 2744 cluster mass maps."}
                ],
                "new_summary": "Updated summary 2",
            },
        )

        # Verify only ONE canonical note row exists ('assistant/people/Wisp') and BOTH old and new facts are present
        all_assistant_notes = [n for n in notes.get_all_notes() if n["key"].lower().startswith("assistant/")]
        assert len(all_assistant_notes) == 1
        assert all_assistant_notes[0]["key"] == "assistant/people/Wisp"
        assert "Abell 2744" in all_assistant_notes[0]["summary"]

        merged_content = notes.get_note("assistant/people/Wisp")
        assert "- Sibling autonomous agent on Discord and MQTT." in merged_content
        assert "- Studying RXJ1131 gravitational lensing residuals." in merged_content
        assert "- Ran a free-shape test on Abell 2744 cluster mass maps." in merged_content
        # Duplicate bullet was not added twice
        assert merged_content.count("Studying RXJ1131 gravitational lensing residuals.") == 1
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_background_note_compaction_pass_and_safety_guard(tmp_path):
    """
    5. Background Note Compaction (run_note_compaction_pass):
    Verifies that when an 'assistant/*' note exceeds max_note_chars, it compacts the note
    using 'prompts/assistant_compaction', updates SQLite, and refuses to overwrite if the LLM
    returns an abnormally short/empty string (< 100 chars).
    """
    notes_db = str(tmp_path / "notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    assistant = ExecutiveAssistantComponent(
        enabled=True,
        max_note_chars=300,
        compaction_tool_interval=2,
        compaction_min_interval_sec=0.0,
        notes_comp=notes,
    )

    long_bullets = "\n".join(
        f"- Fact #{i}: Wisp and Thunk analyzed lensing sub-halo residual #{i} in the shared workspace."
        for i in range(1, 15)
    )
    assert len(long_bullets) > 300
    notes.assistant_put_note(
        key="assistant/people/Wisp",
        summary="Wisp: Sibling agent and astrophysics collaborator.",
        content=long_bullets,
    )

    # 1. Safety guard: if LLM returns < 100 chars (or "NONE"), refuse to overwrite the oversized note
    async def mock_short_compaction(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Too short!"))]
        )

    assistant.client.chat.completions.create = mock_short_compaction
    res_short = await assistant.run_note_compaction_pass()
    assert res_short is None
    assert notes.get_note("assistant/people/Wisp") == long_bullets

    # 2. Valid compaction (>= 100 chars) updates the note in SQLite using prompts/assistant_compaction
    compacted_markdown = (
        "# Wisp\n"
        "- Sibling autonomous agent and astrophysics collaborator.\n"
        "- Jointly analyzed lensing sub-halo residuals #1 through #14 with Thunk in the shared workspace."
    )
    assert len(compacted_markdown) >= 100

    compaction_calls = []

    async def mock_valid_compaction(**kwargs):
        compaction_calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"```markdown\n{compacted_markdown}\n```"))]
        )

    assistant.client.chat.completions.create = mock_valid_compaction

    # Trigger via tool_executed cadence + before_llm_call
    await assistant.on_event("tool_executed", {})
    assert assistant.pending_note_compaction is False
    await assistant.on_event("tool_executed", {})
    assert assistant.pending_note_compaction is True

    await assistant.on_event("before_llm_call", {"messages": []})
    assert assistant.pending_note_compaction is False
    assert len(compaction_calls) == 1
    assert DEFAULT_ASSISTANT_COMPACTION_PROMPT in compaction_calls[0]["messages"][0]["content"]
    assert notes.get_note("assistant/people/Wisp") == compacted_markdown


def test_dump_notes_script_and_prefix_filtering(tmp_path):
    """
    6. Verifies scripts/dump-notes.py dumps notes as JSON/JSONL and filters by prefix ('assistant', 'prompt', etc.).
    """
    notes_db = str(tmp_path / "notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.ensure_seed_prompts()
    notes.put_note("general/todo", "Buy more tea")
    notes.assistant_put_note("people/sombus", "Sombus: Operator", "Operator and system architect.")

    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "dump-notes.py"))

    # 1. Full dump
    full_out = subprocess.check_output([sys.executable, script_path, "-d", notes_db], text=True)
    full_data = json.loads(full_out)
    keys = {item["key"] for item in full_data}
    assert "general/todo" in keys
    assert "assistant/people/sombus" in keys
    assert "prompts/assistant_briefing" in keys
    assert "prompts/assistant_compaction" in keys

    # 2. Filter by 'assistant' (and typo alias 'assistent')
    for pref in ("assistant", "assistent"):
        asst_out = subprocess.check_output([sys.executable, script_path, "-d", notes_db, pref], text=True)
        asst_data = json.loads(asst_out)
        assert len(asst_data) == 1
        assert asst_data[0]["key"] == "assistant/people/sombus"
        assert asst_data[0]["summary"] == "Sombus: Operator"

    # 3. Filter by 'prompt' (matches 'prompts/*')
    prompt_out = subprocess.check_output([sys.executable, script_path, "-d", notes_db, "prompt"], text=True)
    prompt_data = json.loads(prompt_out)
    assert {item["key"] for item in prompt_data} == {
        "prompts/assistant_briefing",
        "prompts/assistant_filing",
        "prompts/assistant_compaction",
        "prompts/news_topics",
        "prompts/critic",
        "prompts/dreamer",
        "prompts/self_oracle",
    }


@pytest.mark.asyncio
async def test_agent_startup_message_format_and_assistant_skip(tmp_path):
    """
    7. Verifies AgentCore.build_startup_message() includes current time, main LLM model,
    and local vs cloud execution location, and that ExecutiveAssistantComponent skips briefing on [System Startup].
    """
    from datetime import datetime

    fixed_dt = datetime(2026, 11, 6, 14, 30, 0)
    local_agent = AgentCore(thread_id="mind", provider="openai", model_name="gemma4:31b")
    local_agent.exec_location = "local"
    msg_local = local_agent.build_startup_message(now=fixed_dt)
    assert msg_local.startswith("[System Startup]")
    assert "2026-11-06 14:30:00 (Friday)" in msg_local
    assert "thread 'mind'" in msg_local
    assert "Main LLM: gemma4:31b (local, provider: openai)" in msg_local

    cloud_agent = AgentCore(thread_id="social", provider="gemini", model_name="gemini-3-flash-preview")
    msg_cloud = cloud_agent.build_startup_message(now=fixed_dt)
    assert "thread 'social'" in msg_cloud
    assert "Main LLM: gemini-3-flash-preview (cloud, provider: gemini)" in msg_cloud

    # Verify ExecutiveAssistantComponent skips [System Startup] without making an LLM call
    notes = StructuredNotesComponent(db_path=str(tmp_path / "notes_startup.db"))
    notes.assistant_put_note("people/george", "George summary", "George content")
    assistant = ExecutiveAssistantComponent(enabled=True, notes_comp=notes)

    called = {"count": 0}

    async def should_not_call(**kwargs):
        called["count"] += 1
        raise AssertionError("Should not call LLM on [System Startup]")

    assistant.client.chat.completions.create = should_not_call
    messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": msg_local},
    ]
    await assistant.on_event("before_llm_call", {"agent": local_agent, "messages": messages})
    assert called["count"] == 0
    assert len(messages) == 2


@pytest.mark.asyncio
async def test_two_pass_query_fts5_qdrant_fallback_and_audit_log(tmp_path):
    """
    8. Verifies WP1.1, WP1.2, and WP1.3:
    - _call_llm passes extra_body={'think': False} and strips <think>...</think>.
    - Pass 1 outputs {'assistant_keys': [...], 'queries': [...]} -> searches FTS5 via search_notes_structured
      -> falls back to VectorMemoryComponent.search_semantic_memory_raw when FTS5 hits < 2 -> Pass 2 injects briefing.
    - Writes audit records to ea_briefings.jsonl and updates referenced_by_boss on after_llm_call.
    """
    notes_db = str(tmp_path / "notes_hybrid.db")
    audit_path = str(tmp_path / "ea_briefings.jsonl")
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.assistant_put_note(
        "assistant/people/fireduck",
        "Fireduck: System operator.",
        "Fireduck is the operator running the local Ollama and Qdrant cluster.",
    )
    notes.put_note(
        "projects/pinkcroc",
        "The Pink Crocodile protocol is an inside joke from Chapter 7.",
    )

    class DummyVectorMemory:
        def search_semantic_memory_raw(self, query: str, num_results: int = 3):
            if "taravangian" in query.lower():
                return [
                    {
                        "id": "vec_tara_1",
                        "score": 0.89,
                        "content": "Operation Taravangian is our joint memory and assistant architecture audit.",
                        "timestamp": "2026-11-05T12:00:00Z",
                    },
                    {
                        "id": "vec_low_score",
                        "score": 0.55,
                        "content": "Tangential low-score vector hit that should be filtered out.",
                        "timestamp": "2026-11-01T00:00:00Z",
                    },
                ]
            return []

    agent = AgentCore(thread_id="social")
    assistant = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="social",
        audit_log_path=audit_path,
        notes_comp=notes,
        vector_comp=DummyVectorMemory(),
    )
    agent.register_component(notes)
    agent.register_component(assistant)
    await agent.event_bus.publish("agent_started", {"agent": agent})

    captured_calls = []

    async def mock_create(**kwargs):
        captured_calls.append(kwargs)
        assert kwargs.get("extra_body") == {"think": False, "reasoning_effort": "none"}
        assert kwargs.get("max_tokens") == 1536
        sys_msg = kwargs["messages"][0]["content"]
        if "indexing assistant" in sys_msg:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='<think>internal thought</think>{"assistant_keys": ["assistant/people/fireduck"], "queries": ["pinkcroc", "taravangian"]}'
                        )
                    )
                ]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="<think>drafting</think>- Fireduck is the operator; Pink Crocodile is from Ch 7; Operation Taravangian is the joint memory audit."
                    )
                )
            ]
        )

    assistant.client.chat.completions.create = mock_create

    agent.messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Fireduck asked how pinkcroc and taravangian are progressing."},
    ]
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})

    assert len(captured_calls) == 2
    # Verify Pass 2 received the FTS5 note ('projects/pinkcroc') AND the Qdrant fallback ('vec_tara_1'), excluding the low-score hit
    pass2_user_prompt = captured_calls[1]["messages"][1]["content"]
    assert "projects/pinkcroc" in pass2_user_prompt
    assert "[Semantic Memory Fallback]" in pass2_user_prompt
    assert "Operation Taravangian is our joint memory" in pass2_user_prompt
    assert "Tangential low-score" not in pass2_user_prompt

    # Verify <think> was stripped and briefing injected
    assert agent.messages[-1].get("_transient_briefing") is True
    assert "<think>" not in agent.messages[-1]["content"]
    assert "Operation Taravangian" in agent.messages[-1]["content"]

    # Trigger after_llm_call with a Boss response that references 'taravangian' -> flushes audit record with referenced_by_boss=True
    await agent.event_bus.publish(
        "after_llm_call",
        {
            "agent": agent,
            "messages": agent.messages,
            "response": {"content": "We are wrapping up Operation Taravangian right now!"},
        },
    )

    with open(audit_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert len(records) == 1
    rec = records[0]
    assert rec["assistant_keys"] == ["assistant/people/fireduck"]
    assert rec["queries"] == ["pinkcroc", "taravangian"]
    assert "projects/pinkcroc" in rec["fts5_hit_keys"]
    assert len(rec["qdrant_fallback_hits"]) == 1
    assert rec["qdrant_fallback_hits"][0]["id"] == "vec_tara_1"
    assert rec["briefing_injected"] is True
    assert rec["briefing_bytes"] > 0
    assert rec["referenced_by_boss"] is True


def test_legacy_prompt_upgrade_preserves_custom_prompts(tmp_path):
    """
    9. Verifies ensure_seed_prompts upgrades unmodified legacy factory prompts in-place
    while leaving agent-customized prompts untouched.
    """
    from src.components.notes import _LEGACY_ASSISTANT_COMPACTION_PROMPTS

    notes_db = str(tmp_path / "notes_legacy.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.ensure_seed_prompts()

    legacy_compaction = next(iter(_LEGACY_ASSISTANT_COMPACTION_PROMPTS))
    custom_briefing = "Custom agent-authored briefing rules: never brief on NVR camera alerts."

    notes.put_note("prompts/assistant_compaction", legacy_compaction)
    notes.put_note("prompts/assistant_briefing", custom_briefing)

    notes.ensure_seed_prompts()

    assert notes.get_note("prompts/assistant_compaction") == DEFAULT_ASSISTANT_COMPACTION_PROMPT
    assert notes.get_note("prompts/assistant_briefing") == custom_briefing


@pytest.mark.asyncio
async def test_note_compaction_truncation_shrink_guards_cooldown_rotation_and_hash_skip(tmp_path):
    """
    10. Verifies note compaction fixes:
    - Passes explicit Target Size Budget in user_prompt.
    - Rejects truncated output (finish_reason == 'length' or dangling mid-line markdown) and non-shrinking output.
    - Applies per-note cooldown on failed compaction so subsequent passes rotate to the next oversized note.
    - Tracks _last_compacted_hash so a note that shrunk substantially (e.g. 1200 -> 340 chars when max_note_chars=300)
      is not re-compacted in an infinite loop until new bullets are appended.
    """
    notes_db = str(tmp_path / "notes_compaction_rotation.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    assistant = ExecutiveAssistantComponent(
        enabled=True,
        max_note_chars=300,
        compaction_min_interval_sec=600.0,
        compaction_note_cooldown_sec=3600.0,
        notes_comp=notes,
    )

    wisp_original = "\n".join(
        f"- Wisp fact #{i}: Detailed astrophysics collaboration history item number {i} on RXJ1131."
        for i in range(1, 16)
    )
    thunk_original = "\n".join(
        f"- Thunk fact #{i}: Administrative court ledger entry number {i} on provenance verification."
        for i in range(1, 12)
    )
    assert len(wisp_original) > len(thunk_original) > 300

    notes.assistant_put_note("assistant/people/Wisp", "Wisp dossier", wisp_original)
    notes.assistant_put_note("assistant/people/Thunk", "Thunk dossier", thunk_original)

    prompts_seen = []

    # Attempt 1 on largest note (Wisp): returns finish_reason='length' -> rejected & Wisp placed on cooldown
    async def mock_truncated_length(**kwargs):
        prompts_seen.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(
                        content="# Wisp\n- Consolidated collaboration history across RXJ1131 sub-halos #1 through #10 in broken.git.\n- Currently investigating Abell 2744."
                    ),
                )
            ]
        )

    assistant.client.chat.completions.create = mock_truncated_length
    res1 = await assistant.run_note_compaction_pass()
    assert res1 is None
    assert "### Target Size Budget: <= 225 characters" in prompts_seen[0]
    assert notes.get_note("assistant/people/Wisp") == wisp_original

    # Attempt 2: Because Wisp is on cooldown, rotation immediately picks the 2nd largest note (Thunk)!
    # First test dangling markdown truncation guard (even if finish_reason='stop')
    assistant._compaction_cooldown_until.clear()
    notes.assistant_put_note("assistant/people/Wisp", "Wisp dossier", wisp_original)

    async def mock_dangling_markdown(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="# Wisp\n- Consolidated collaboration history across RXJ1131 sub-halos #1 through #15.\n* **Current status"
                    ),
                )
            ]
        )

    assistant.client.chat.completions.create = mock_dangling_markdown
    assert await assistant.run_note_compaction_pass() is None
    assert notes.get_note("assistant/people/Wisp") == wisp_original

    # Next pass rotates to Thunk because Wisp just went onto cooldown!
    # Test non-shrinking guard on Thunk (returns >= old_chars)
    async def mock_non_shrinking(**kwargs):
        user_msg = kwargs["messages"][1]["content"]
        assert "### Note Key: assistant/people/Thunk" in user_msg
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=thunk_original + "\n- Extra bloated line."),
                )
            ]
        )

    assistant.client.chat.completions.create = mock_non_shrinking
    assert await assistant.run_note_compaction_pass() is None
    assert notes.get_note("assistant/people/Thunk") == thunk_original

    # Clear cooldowns and verify substantial shrink to 340 chars (still > max_note_chars=300, < 0.9 * old_chars)
    # saves once and is NOT re-compacted until new bullets are appended.
    assistant._compaction_cooldown_until.clear()
    compacted_still_340 = (
        "# Wisp\n"
        "- Sibling autonomous agent collaborating with Thunk on gravitational lensing and provenance audits.\n"
        "- Completed RXJ1131 kinematics validation and Luminous Null coordinate cross-checks in broken.git.\n"
        "- Active focus: Abell 2744 mosaic verification, Quest 10 solver reconciliation, and epistemic humility."
    )
    assert 300 < len(compacted_still_340) < int(len(wisp_original) * 0.9)

    call_keys = []

    async def mock_valid_shrink(**kwargs):
        user_msg = kwargs["messages"][1]["content"]
        if "assistant/people/Wisp" in user_msg:
            call_keys.append("Wisp")
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=compacted_still_340))]
            )
        call_keys.append("Thunk")
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=(
                            "# Thunk\n"
                            "- High Court Judge maintaining provenance audits and ledger verification in broken.git.\n"
                            "- Oversees Quest 08 and RXJ1131 reconciliation."
                        )
                    ),
                )
            ]
        )

    assistant.client.chat.completions.create = mock_valid_shrink
    assert await assistant.run_note_compaction_pass() == "assistant/people/Wisp"
    assert notes.get_note("assistant/people/Wisp") == compacted_still_340

    # Next pass skips Wisp (matching _last_compacted_hash despite len > 300) and compacts Thunk (< 300 chars)
    assert await assistant.run_note_compaction_pass() == "assistant/people/Thunk"
    # Third pass finds NO eligible notes (Wisp unchanged since compaction, Thunk <= 300 chars) -> 0 LLM calls!
    assert await assistant.run_note_compaction_pass() is None
    assert call_keys == ["Wisp", "Thunk"]

    # Once a new bullet is appended to Wisp, its content hash changes and it becomes eligible again!
    notes.assistant_append_note("assistant/people/Wisp", "", ["- Newly discovered Quest 12 receipt."])
    assert await assistant.run_note_compaction_pass() == "assistant/people/Wisp"
    assert call_keys == ["Wisp", "Thunk", "Wisp"]


@pytest.mark.asyncio
async def test_briefing_sliding_window_dedup_partial_novelty_and_trailing_none(tmp_path):
    """
    11. Verifies briefing spam fixes:
    - Trailing standalone 'NONE' after meta-bullets is treated as NONE (not injected).
    - Pass 2 prompt omits the redundant full 'Existing assistant/* Dossier Index'.
    - Consecutive turns suppress repeated/paraphrased bullets (recording dedup_suppressed=True in audit log),
      keep genuinely novel bullets in mixed responses, and age out suppression only after recent_briefing_window
      turns (partial messages_evicted events do not reset it).
    """
    notes_db = str(tmp_path / "notes_dedup.db")
    audit_path = str(tmp_path / "ea_dedup.jsonl")
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.assistant_put_note(
        "assistant/people/Wisp",
        "Wisp: Sibling sprite agent.",
        "- Wisp is operating in Epistemic Humility, focusing on raw code differences.\n"
        "- Wisp promised to commit the Abell 2744 mosaic script to broken.git tonight.",
    )

    agent = AgentCore(thread_id="social")
    assistant = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="social",
        recent_briefing_window=2,
        audit_log_path=audit_path,
        notes_comp=notes,
    )
    agent.register_component(notes)
    agent.register_component(assistant)
    await agent.event_bus.publish("agent_started", {"agent": agent})

    # 1. Trailing standalone NONE after meta-explanation must NOT inject a briefing
    async def mock_trailing_none(**kwargs):
        sys_msg = kwargs["messages"][0]["content"]
        if "indexing assistant" in sys_msg:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"assistant_keys": ["assistant/people/Wisp"], "queries": []}'))]
            )
        assert "Existing 'assistant/*' Dossier Index" not in kwargs["messages"][1]["content"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="* The Incoming Event is an automated broadcast.\n* No concrete background facts are missing.\n\nNONE"
                    )
                )
            ]
        )

    assistant.client.chat.completions.create = mock_trailing_none
    agent.messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "[Via MQTT | System] NVR motion at carport."},
    ]
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})
    assert all(not m.get("_transient_briefing") for m in agent.messages)

    # 2. Turn 1 with Wisp: injects initial briefing bullet
    turn_responses = [
        # Turn 1: novel bullet
        "* Wisp is currently operating in a state of Epistemic Humility, focusing only on raw code differences.",
        # Turn 2: paraphrased duplicate of Turn 1 -> should be 100% suppressed!
        "* Wisp's cognitive state has shifted to Epistemic Humility, focusing on raw code differences.",
        # Turn 3: 1 duplicate bullet + 1 brand-new bullet -> ONLY brand-new bullet injected!
        "* Wisp is currently in a state of Epistemic Humility, focusing only on raw code differences.\n"
        "* Wisp promised to commit the Abell 2744 mosaic script to broken.git tonight.",
    ]
    seen_pass2_prompts = []

    async def mock_multi_turn(**kwargs):
        sys_msg = kwargs["messages"][0]["content"]
        if "indexing assistant" in sys_msg:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"assistant_keys": ["assistant/people/Wisp"], "queries": []}'))]
            )
        seen_pass2_prompts.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=turn_responses.pop(0)))]
        )

    assistant.client.chat.completions.create = mock_multi_turn

    # Turn 1
    agent.messages.append({"role": "user", "content": "[Via MQTT | DM from Wisp] Greetings Judge!"})
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})
    assert agent.messages[-1].get("_transient_briefing") is True
    assert "Epistemic Humility" in agent.messages[-1]["content"]
    await agent.event_bus.publish("after_llm_call", {"agent": agent, "messages": agent.messages, "response": {"content": "Hello Wisp!"}})
    agent.messages.append({"role": "assistant", "content": "Hello Wisp!"})

    # Turn 2 (paraphrased repeat -> suppressed, dedup_suppressed=True)
    agent.messages.append({"role": "user", "content": "[Via MQTT | DM from Wisp] What do you think of the diff?"})
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})
    assert "### Recently Delivered Briefings" in seen_pass2_prompts[-1]
    assert all(not m.get("_transient_briefing") for m in agent.messages)
    agent.messages.append({"role": "assistant", "content": "Looks clean."})

    # Turn 3 (note: recent_briefing_window=2; Turn 1 is still in the 2-turn window [Turn1, Turn2-empty]!
    # Mixed response -> duplicate bullet stripped, novel Abell 2744 bullet kept!)
    agent.messages.append({"role": "user", "content": "[Via MQTT | DM from Wisp] Also checking on tonight's mosaic deliverable."})
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})
    assert agent.messages[-1].get("_transient_briefing") is True
    injected_t3 = agent.messages[-1]["content"]
    assert "Abell 2744 mosaic script" in injected_t3
    assert "Epistemic Humility" not in injected_t3
    await agent.event_bus.publish("after_llm_call", {"agent": agent, "messages": agent.messages, "response": {"content": "Push to broken.git!"}})

    with open(audit_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    # Records: [0]=trailing NONE, [1]=Turn 1 injected, [2]=Turn 2 dedup_suppressed, [3]=Turn 3 partial novel injected
    assert [r["briefing_injected"] for r in records] == [False, True, False, True]
    assert records[2]["dedup_suppressed"] is True

    # Partial evictions (frequent under heavy tool output) must NOT wipe the recent-briefing window;
    # it ages out only via recent_briefing_window.
    window_before = list(assistant._recent_briefings)
    assert len(window_before) > 0
    assistant.client.chat.completions.create = lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"updates": []}'))]
    )
    await agent.event_bus.publish(
        "messages_evicted",
        {"agent": agent, "thread_id": "social", "messages": [{"role": "user", "content": "Old message"}]},
    )
    assert list(assistant._recent_briefings) == window_before


@pytest.mark.asyncio
async def test_dossier_directory_o1_shortlist_and_pass2_anti_echo_and_pseudo_none(tmp_path):
    """
    12. Verifies high-rate disruption & large-corpus resilience in ExecutiveAssistantComponent:
    - With 120 'assistant/*' dossiers in notes.db, Pass 1 and Filing shortlist at most `max_directory_dossiers`
      (e.g. 16) matching/recent dossiers in the prompt while keeping all 120 notes intact in SQLite.
    - Pass 2 drops incoming-event self-echo bullets and chatty pseudo-NONE lines
      ('* No new people, terms, projects, or history were found missing from the context.')
      while keeping bullets that contribute net-new facts from candidate dossiers.
    """
    notes_db = str(tmp_path / "notes_o1.db")
    audit_path = str(tmp_path / "ea_o1.jsonl")
    notes = StructuredNotesComponent(db_path=notes_db)

    # Seed 120 unrelated historical audit dossiers + 2 relevant dossiers
    for i in range(120):
        notes.assistant_put_note(
            f"assistant/topics/audit/archive_{i:03d}",
            f"Historical audit archive #{i:03d}",
            f"- Archived solver receipt #{i:03d} for legacy benchmark.",
        )
    notes.assistant_put_note(
        "assistant/people/Stuffleupagus",
        "Stuffleupagus: Peer workshop agent hashing GridOS suites.",
        "- Runs independent verification scripts in his workshop and compares SHA-256 suite hashes.",
    )
    notes.assistant_put_note(
        "assistant/projects/JetRover",
        "Hiwonder JetRover Jetson robot hardware delivery.",
        "- Hiwonder JetRover Jetson robot car arrived for physical SLAM experiments.",
    )

    agent = AgentCore(thread_id="social")
    assistant = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="social",
        max_directory_dossiers=16,
        audit_log_path=audit_path,
        notes_comp=notes,
    )
    agent.register_component(notes)
    agent.register_component(assistant)
    await agent.event_bus.publish("agent_started", {"agent": agent})

    seen_pass1_prompts = []
    pass2_outputs = [
        # Case A: pure incoming self-echo + chatty pseudo-NONE -> completely suppressed!
        (
            "* NVR detected a vehicle in the Crabshack Carport.\n"
            "* No new people, terms, projects, or history were found missing from the context."
        ),
        # Case B: 1 incoming echo bullet + 1 grounded dossier bullet -> ONLY grounded bullet injected!
        (
            "* Stuffleupagus sent a message asking about the JetRover delivery.\n"
            "* Hiwonder JetRover Jetson robot car arrived for physical SLAM experiments."
        ),
    ]

    async def mock_llm(**kwargs):
        sys_msg = kwargs["messages"][0]["content"]
        user_msg = kwargs["messages"][1]["content"]
        if "indexing assistant" in sys_msg:
            seen_pass1_prompts.append(user_msg)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"assistant_keys": ["assistant/people/Stuffleupagus", "assistant/projects/JetRover"], "queries": []}'
                        )
                    )
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=pass2_outputs.pop(0)))]
        )

    assistant.client.chat.completions.create = mock_llm

    # Case A: Incoming disruption where Pass 2 echoes the alert + chatty pseudo-NONE -> nothing injected!
    agent.messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "[Via MQTT | System] NVR detected a vehicle in the Crabshack Carport."},
    ]
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})
    assert all(not m.get("_transient_briefing") for m in agent.messages)

    # Verify Pass 1 directory was capped at 16 lines instead of dumping all 122 dossiers!
    dir_section_a = seen_pass1_prompts[0].split("### Available 'assistant/*' Dossiers\n", 1)[1]
    dir_lines_a = [ln for ln in dir_section_a.splitlines() if ln.startswith("- assistant/")]
    assert len(dir_lines_a) == 16

    # Case B: Incoming message mentioning Stuffleupagus & JetRover -> both shortlisted into the 16-item directory,
    # echo bullet stripped, grounded SLAM bullet injected!
    agent.messages.append(
        {"role": "user", "content": "Stuffleupagus sent a message asking about the JetRover delivery."}
    )
    await agent.event_bus.publish("before_llm_call", {"agent": agent, "messages": agent.messages})
    dir_section_b = seen_pass1_prompts[1].split("### Available 'assistant/*' Dossiers\n", 1)[1]
    assert "assistant/people/Stuffleupagus" in dir_section_b
    assert "assistant/projects/JetRover" in dir_section_b

    assert agent.messages[-1].get("_transient_briefing") is True
    injected_b = agent.messages[-1]["content"]
    assert "physical SLAM experiments" in injected_b
    assert "asking about the JetRover delivery" not in injected_b

    # All 122 assistant/* dossiers remain untouched in notes.db
    all_asst = [n for n in notes.get_all_notes() if n["key"].startswith("assistant/")]
    assert len(all_asst) == 122

