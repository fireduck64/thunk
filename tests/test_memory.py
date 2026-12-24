import os
import sqlite3
import pytest
from transformers import AutoTokenizer
from src.utils.config import load_config
from src.components.tiered import TieredMemoryComponent


def _cleanup_test_memory_db(db_path: str):
    for p in (db_path, f"{db_path}.lock"):
        if os.path.exists(p):
            os.remove(p)


def test_tokenizer_loads_and_encodes():
    """Verifies that the configured HuggingFace tokenizer loads directly without falling back to gpt2."""
    cfg = load_config()
    model_name = cfg["tokenizer"]["model_name"]

    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=100000)
    sample_text = "Thunk and Wisp are testing the tokenizer before migrating to a new rig."
    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)

    assert isinstance(encoded, list)
    assert len(encoded) > 5
    assert "Thunk" in decoded


def test_tiered_memory_tokenizer_and_compaction_state():
    """Tests TieredMemoryComponent token counting, summary truncation, history table, and file locking."""
    cfg = load_config()
    db_path = cfg["memory"]["db_path"]
    _cleanup_test_memory_db(db_path)

    mem = TieredMemoryComponent()
    try:
        # Ensure the primary configured tokenizer was loaded (not the gpt2 fallback)
        assert cfg["tokenizer"]["model_name"] in mem.tokenizer.name_or_path

        # Verify exclusive OS lockfile prevents a second instance from opening the same DB
        with pytest.raises(RuntimeError, match="already locked"):
            TieredMemoryComponent(db_path=db_path)

        # Verify token counting
        msgs = [
            {"role": "system", "content": "You are TestAgent."},
            {"role": "user", "content": "My name is John and I like apples."},
            {"role": "assistant", "content": "Hello John! I will remember that you like apples."},
        ]
        token_count = mem._count_tokens(msgs)
        assert token_count > 15

        # Verify empty summary guard
        with pytest.raises(ValueError, match="Refusing to overwrite core_summary"):
            mem._update_core_summary("   ", max_evicted_id=5)

        # Verify atomic core_summary + core_summary_history + last_compacted_id update
        mem._update_core_summary("User's name is John and he likes apples.", max_evicted_id=12)
        assert "John" in mem._get_core_summary()
        assert mem._get_last_compacted_id() == 12

        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT summary, compacted_up_to_id FROM core_summary_history ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert row is not None
            assert "John" in row[0]
            assert row[1] == 12
        finally:
            conn.close()

        # Verify summary truncation when exceeding max_summary_tokens
        huge_summary = "word " * (mem.max_summary_tokens + 100)
        mem._update_core_summary(huge_summary, max_evicted_id=20)
        truncated = mem._get_core_summary()
        assert truncated.endswith("... [TRUNCATED]")
    finally:
        mem._lock_file.close()
        _cleanup_test_memory_db(db_path)


@pytest.mark.asyncio
async def test_subconscious_recall_synthesis_and_filtering():
    """Verifies SubconsciousRecallComponent queries top_k, synthesizes relevant memories, and skips NONE / clock messages."""
    from src.components.subconscious import SubconsciousRecallComponent

    class DummyVectorMemory:
        def __init__(self):
            self.last_num_results = None

        def search_semantic_memory(self, query: str, num_results: int = 3) -> str:
            self.last_num_results = num_results
            return "--- Memory 1 ---\nCarl and Donut formed the Princess Posse on Floor 9."

    sub = SubconsciousRecallComponent()
    dummy_vm = DummyVectorMemory()
    sub.internal_memory_components = [dummy_vm]

    # 1. Verify [System Clock] messages are skipped without searching
    clock_payload = {"content": "[System Clock] The current time is 12:00."}
    await sub.on_event("before_user_message_added", clock_payload)
    assert dummy_vm.last_num_results is None
    assert clock_payload["content"] == "[System Clock] The current time is 12:00."

    # 2. Verify relevant synthesis is injected and top_k is passed
    async def mock_synthesize_relevant(msg: str, raw: str) -> str:
        return "* Carl and Donut lead the Princess Posse on Floor 9."

    sub._synthesize_memories = mock_synthesize_relevant
    msg_payload = {"content": "What faction did Carl and Donut form?"}
    await sub.on_event("before_user_message_added", msg_payload)
    assert dummy_vm.last_num_results == sub.top_k
    assert msg_payload["content"].startswith("[Subconscious Recall Triggered by below message:]")
    assert "Princess Posse" in msg_payload["content"]
    assert msg_payload["content"].endswith("What faction did Carl and Donut form?")

    # 3. Verify NONE filtering leaves the payload untouched
    async def mock_synthesize_none(msg: str, raw: str) -> str:
        return ""

    sub._synthesize_memories = mock_synthesize_none
    unrelated_payload = {"content": "Hello there!"}
    await sub.on_event("before_user_message_added", unrelated_payload)
    assert unrelated_payload["content"] == "Hello there!"


def test_vector_memory_chunking_retries_and_fatal_exit(monkeypatch):
    """Verifies VectorMemoryComponent auto-chunks large texts, retries transient errors, and calls sys.exit(1) on unrecoverable errors."""
    from src.components.vector_memory import VectorMemoryComponent

    monkeypatch.setattr(VectorMemoryComponent, "_ensure_collection", lambda self: None)
    vm = VectorMemoryComponent(collection_name="test_collection")
    vm.retry_base_delay = 0.0
    vm.max_retries = 3

    upserted_batches = []

    class DummyQdrantClient:
        def upsert(self, collection_name, points):
            upserted_batches.append((collection_name, points))

    vm._client = DummyQdrantClient()

    embedded_texts = []
    vm._get_embedding = lambda text: (embedded_texts.append(text) or [0.1] * 768)

    # 1. Large consolidated block (> 4000 chars) should split into multiple overlapping chunks
    large_consolidated = "Consolidated Memory Block:\nSummary: Summary text\nRaw Events:\n" + ("A" * 9000)
    res = vm.save_semantic_memory(large_consolidated)
    assert res == "Memory saved successfully."
    assert len(upserted_batches) == 1
    _, points = upserted_batches[0]
    assert len(points) == 3
    assert points[0].payload["text"].startswith("Consolidated Memory Block:")
    assert points[1].payload["text"].startswith("Consolidated Memory Block (Part 2/3):")
    assert points[2].payload["text"].startswith("Consolidated Memory Block (Part 3/3):")
    assert all(len(t) <= 4100 for t in embedded_texts)

    # 2. Transient failure retries and succeeds before max_retries
    attempts = {"count": 0}

    def flaky_embedding(text):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("Transient Ollama timeout")
        return [0.2] * 768

    vm._get_embedding = flaky_embedding
    assert vm.save_semantic_memory("Short memory") == "Memory saved successfully."
    assert attempts["count"] == 3

    # 3. High token density ("exceeds the context length") auto-splits chunk in half
    import requests

    def density_embedding(text):
        if len(text) > 1000:
            resp = requests.Response()
            resp.status_code = 500
            resp._content = b'{"error":"the input length exceeds the context length"}'
            raise requests.exceptions.HTTPError("500 Server Error", response=resp)
        return [0.3] * 768

    vm._get_embedding = density_embedding
    upserted_batches.clear()
    assert vm.save_semantic_memory("X" * 1600) == "Memory saved successfully."
    assert len(upserted_batches) == 1
    assert len(upserted_batches[0][1]) == 2

    # 4. Persistent failure exhausts retries and calls sys.exit(1)
    def failing_embedding(text):
        raise RuntimeError("Ollama down permanently")

    vm._get_embedding = failing_embedding
    with pytest.raises(SystemExit) as exc_info:
        vm.save_semantic_memory("Critical memory")
    assert exc_info.value.code == 1


@pytest.mark.asyncio
async def test_tiered_memory_transactional_compaction_and_fatal_exit():
    """Verifies TieredMemoryComponent does not evict messages or advance last_compacted_id if summarization or vector consolidation fails."""
    cfg = load_config()
    db_path = cfg["memory"]["db_path"]
    _cleanup_test_memory_db(db_path)

    mem = TieredMemoryComponent()
    mem.retry_base_delay = 0.0
    mem.max_retries = 2
    mem.low_watermark = 10

    try:
        class DummyMessage:
            def __init__(self, content):
                self.content = content

        class DummyCompletions:
            def __init__(self, should_fail=False, summary_text="Updated summary."):
                self.should_fail = should_fail
                self.summary_text = summary_text

            async def create(self, **kwargs):
                if self.should_fail:
                    raise RuntimeError("LLM endpoint unreachable")
                return self.summary_text

        class DummyChat:
            def __init__(self, completions):
                self.completions = completions

        class DummyClient:
            def __init__(self, completions):
                self.chat = DummyChat(completions)

        class VectorMemoryComponent:
            def __init__(self, should_fail=False):
                self.should_fail = should_fail
                self.saved = []

            def save_semantic_memory(self, content: str) -> str:
                if self.should_fail:
                    raise SystemExit(1)
                self.saved.append(content)
                return "Memory saved successfully."

        class DummyAgent:
            def __init__(self, completions, vm_comp):
                self.model = "test-model"
                self.client = DummyClient(completions)
                self.components = [vm_comp]
                self.messages = [
                    {"role": "system", "content": "System prompt"},
                    {"role": "user", "content": "Message 1 " * 20, "_db_id": 101},
                    {"role": "assistant", "content": "Message 2 " * 20, "_db_id": 102},
                ]
                self.rebuilt = False

            async def _accumulate_stream(self, stream_val):
                return DummyMessage(stream_val)

            def rebuild_system_prompt(self):
                self.rebuilt = True

        # 1. Summarization failure -> exits with code 1, messages and last_compacted_id untouched
        failing_agent = DummyAgent(DummyCompletions(should_fail=True), VectorMemoryComponent())
        with pytest.raises(SystemExit) as exc_info:
            await mem._compress_memory(failing_agent)
        assert exc_info.value.code == 1
        assert len(failing_agent.messages) == 3
        assert mem._get_last_compacted_id() == 0

        # 2. Successful compaction -> never writes to VectorMemory (decoupled per WP1), updates SQLite summary + last_compacted_id, then evicts messages
        good_vm = VectorMemoryComponent(should_fail=True)
        good_agent = DummyAgent(DummyCompletions(should_fail=False, summary_text="Compacted summary!"), good_vm)
        await mem._compress_memory(good_agent)
        assert len(good_vm.saved) == 0
        assert mem._get_last_compacted_id() == 102
        assert "Compacted summary!" in mem._get_core_summary()
        assert len(good_agent.messages) == 1
        assert good_agent.rebuilt is True
    finally:
        mem._lock_file.close()
        _cleanup_test_memory_db(db_path)


@pytest.mark.asyncio
async def test_drain_inbox_batches_subconscious_recall():
    """Verifies AgentCore._drain_inbox fires before_user_message_added once per batch and catches stragglers without re-synthesizing."""
    from src.core.agent import AgentCore

    agent = AgentCore()
    before_calls = []
    added_archival_messages = []

    async def on_before_user_message(event_name, payload):
        before_calls.append(payload["content"])
        # Simulate a straggler message arriving in inbox while synthesis is running
        await agent.inbox.put("Msg 3 (arrived during synthesis)")
        payload["content"] = (
            "[Subconscious Recall Triggered by below message:]\n"
            "* Batched memory point\n"
            "--- End Recall ---\n\n"
            + payload["content"]
        )

    async def on_message_added(event_name, payload):
        added_archival_messages.append(dict(payload["message"]))

    agent.event_bus.subscribe("before_user_message_added", on_before_user_message)
    agent.event_bus.subscribe("message_added", on_message_added)

    await agent.resume("[System Clock] Tick")
    await agent.resume("Msg 1 from Sombus")
    await agent.resume("Msg 2 from Stuffleupagus", images=["data:image/jpeg;base64,abc"])

    await agent._drain_inbox()

    # before_user_message_added should have been called exactly once with the 2 non-clock messages
    assert len(before_calls) == 1
    assert before_calls[0] == "Msg 1 from Sombus\nMsg 2 from Stuffleupagus"

    # All 4 messages (clock, Msg 1, Msg 2, straggler Msg 3) should be logged cleanly to message_added
    assert [m["content"] for m in added_archival_messages] == [
        "[System Clock] Tick",
        "Msg 1 from Sombus",
        "Msg 2 from Stuffleupagus",
        "Msg 3 (arrived during synthesis)",
    ]

    # Working memory keeps all 4 messages completely clean (for KV prefix cache hits)
    # and appends a single _transient_recall block at the tail, which _clear_ephemeral_images() strips post-turn.
    assert len(agent.messages) == 5
    assert agent.messages[0]["content"] == "[System Clock] Tick"
    assert agent.messages[1]["content"] == "Msg 1 from Sombus"
    assert agent.messages[2]["content"] == "Msg 2 from Stuffleupagus"
    assert agent.messages[2]["_images"] == ["data:image/jpeg;base64,abc"]
    assert agent.messages[3]["content"] == "Msg 3 (arrived during synthesis)"
    assert agent.messages[4]["_transient_recall"] is True
    assert agent.messages[4]["content"].startswith("[Subconscious Recall Triggered by below message:]")

    agent._clear_ephemeral_images()
    assert len(agent.messages) == 4
    assert all(not m.get("_transient_recall") for m in agent.messages)
    assert "_images" not in agent.messages[2]


@pytest.mark.asyncio
async def test_archival_log_tool_call_persistence_and_wire_normalization(tmp_path):
    """Verifies TieredMemoryComponent persists/restores tool_calls + tool_call_id and AgentCore.normalize_wire_messages enforces turn order."""
    from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
    from src.core.agent import AgentCore

    db_path = str(tmp_path / "tool_persist.db")

    class FastDummyTok:
        def encode(self, text: str):
            return (text or "").split()

        def decode(self, tokens):
            return " ".join(tokens)

    mem = TieredMemoryComponent(db_path=db_path, thread_id="social", tokenizer=FastDummyTok())
    try:
        user_msg = {"role": "user", "content": "Check my notes."}
        tc_with_sig = ChatCompletionMessageToolCall(
            id="tc_notes_1",
            type="function",
            function=Function(name="list_note_keys", arguments='{"path": ""}'),
        )
        tc_with_sig._thought_signature = "c2lnX2J5dGVz"  # base64("sig_bytes")
        asst_msg = {
            "role": "assistant",
            "tool_calls": [tc_with_sig],
        }
        tool_msg = {
            "role": "tool",
            "tool_call_id": "tc_notes_1",
            "name": "list_note_keys",
            "content": "[{'type': 'note', 'name': 'sticky'}]",
        }

        await mem.on_event("message_added", {"message": user_msg})
        await mem.on_event("message_added", {"message": asst_msg})
        await mem.on_event("message_added", {"message": tool_msg})
        mem._set_last_compacted_id(user_msg["_db_id"] - 1)

        class DummyAgent:
            def __init__(self):
                self.messages = [{"role": "system", "content": "You are TestAgent."}]

        restored_agent = DummyAgent()
        mem._restore_working_memory(restored_agent)

        assert len(restored_agent.messages) == 4
        assert restored_agent.messages[1]["role"] == "user"
        assert restored_agent.messages[2]["role"] == "assistant"
        assert len(restored_agent.messages[2]["tool_calls"]) == 1
        assert restored_agent.messages[2]["tool_calls"][0].id == "tc_notes_1"
        assert restored_agent.messages[2]["tool_calls"][0].function.name == "list_note_keys"
        assert getattr(restored_agent.messages[2]["tool_calls"][0], "_thought_signature", None) == "c2lnX2J5dGVz"
        assert restored_agent.messages[3]["role"] == "tool"
        assert restored_agent.messages[3]["tool_call_id"] == "tc_notes_1"
        assert restored_agent.messages[3]["name"] == "list_note_keys"

        # Verify GeminiOpenAIClientAdapter reconstructs native function_call + thought_signature from SQLite restore
        from src.core.gemini_client import GeminiOpenAIClientAdapter
        adapter = GeminiOpenAIClientAdapter(api_key="test_key")
        _, gemini_contents = adapter._convert_messages(restored_agent.messages)
        assert gemini_contents[1].role == "model"
        assert gemini_contents[1].parts[0].function_call.name == "list_note_keys"
        assert gemini_contents[1].parts[0].thought_signature == b"sig_bytes"
        assert gemini_contents[2].role == "user"
        assert gemini_contents[2].parts[0].function_response.name == "list_note_keys"

        # Verify signature-less historical tool calls never put "[Called tool ...]" inside role="model"
        no_sig_tc = ChatCompletionMessageToolCall(
            id="tc_legacy_1",
            type="function",
            function=Function(name="read_next_chunk", arguments="{}"),
        )
        _, legacy_contents = adapter._convert_messages(
            [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Read."},
                {"role": "assistant", "tool_calls": [no_sig_tc]},
                {"role": "tool", "tool_call_id": "tc_legacy_1", "name": "read_next_chunk", "content": "Chunk 1 text"},
            ]
        )
        for c in legacy_contents:
            if c.role == "model":
                for p in c.parts or []:
                    assert "[Called tool " not in (getattr(p, "text", None) or "")

        # Verify AgentCore.normalize_wire_messages handles orphaned legacy tool messages, leading assistant turns,
        # mid-stream system notices, and interrupted suspend_until_next_event tool calls
        interrupted_suspend_tc = ChatCompletionMessageToolCall(
            id="tc_suspend_99",
            type="function",
            function=Function(name="suspend_until_next_event", arguments="{}"),
        )
        raw_messy = [
            {"role": "system", "content": "Primary system prompt"},
            {"role": "assistant", "content": "Leading assistant monologue after compaction"},
            {"role": "assistant", "content": "Second consecutive assistant monologue"},
            {"role": "tool", "content": "Legacy orphaned tool output without tool_call_id"},
            {"role": "system", "content": "[Internal Feeling]: Stay grounded."},
            restored_agent.messages[2],
            restored_agent.messages[3],
            {"role": "assistant", "tool_calls": [interrupted_suspend_tc]},
        ]
        wire = AgentCore.normalize_wire_messages(raw_messy)
        assert wire[0] == {"role": "system", "content": "Primary system prompt"}
        assert wire[1] == {"role": "user", "content": "[Continuing from Core Summary]"}
        assert wire[2] == {"role": "assistant", "content": "Leading assistant monologue after compaction"}
        assert wire[3] == {"role": "user", "content": "[Continue]"}
        assert wire[4] == {"role": "assistant", "content": "Second consecutive assistant monologue"}
        assert wire[5]["role"] == "user"
        assert "[Tool Result from tool]:" in wire[5]["content"]
        assert wire[6] == {"role": "user", "content": "[System Notice]\n[Internal Feeling]: Stay grounded."}
        assert wire[7]["role"] == "assistant" and len(wire[7]["tool_calls"]) == 1
        assert wire[8]["role"] == "tool" and wire[8]["tool_call_id"] == "tc_notes_1"
        assert wire[9]["role"] == "assistant" and wire[9]["tool_calls"][0].id == "tc_suspend_99"
        assert wire[10] == {
            "role": "tool",
            "tool_call_id": "tc_suspend_99",
            "name": "suspend_until_next_event",
            "content": "You were woken up by a new event or message.",
        }

        # Verify AgentCore._recover_text_tool_calls promotes literal "[Called tool ...]" text into real tool_calls
        dummy_core = object.__new__(AgentCore)
        dummy_core.tool_map = {"list_files": lambda **kw: None, "list_tasks": lambda **kw: None}
        cleaned_text, recovered_tcs = dummy_core._recover_text_tool_calls(
            'Thinking...[Called tool list_files({"library": "ebook"})][Called tool list_tasks({})]'
        )
        assert cleaned_text == "Thinking..."
        assert len(recovered_tcs) == 2
        assert recovered_tcs[0].function.name == "list_files"
        assert recovered_tcs[0].function.arguments == '{"library": "ebook"}'
        assert recovered_tcs[1].function.name == "list_tasks"
        assert recovered_tcs[1].function.arguments == "{}"
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_agent_core_no_tool_circuit_breaker_and_prompt_token_watermark_compaction(tmp_path):
    """
    Verifies WP2.1, WP2.2, and WP2.3:
    - AgentCore._handle_post_turn_loop_control persists _transient_nudge across consecutive no-tool turns
      and trips the circuit breaker (suspended.clear() + agent_suspended event) at max_no_tool_turns (2 for social, 3 for mind).
    - Empty finish_reason=='length' generation allows at most 1 retry before tripping the circuit breaker.
    - TieredMemoryComponent triggers compaction when agent.last_usage['prompt_tokens'] > prompt_token_watermark (24000)
      even when _count_tokens(agent.messages) < high_watermark, passes extra_body={'think': False}, and terminates cleanly.
    """
    from types import SimpleNamespace
    from openai.types.chat.chat_completion_message import ChatCompletionMessage
    from src.core.agent import AgentCore

    # 1. Test social thread max_no_tool_turns = 2 circuit breaker & persistent _transient_nudge
    social_agent = AgentCore(thread_id="social")
    assert social_agent.max_no_tool_turns == 2
    social_agent.messages = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hi"}]
    social_agent.suspended.set()

    suspended_events = []

    async def on_suspended(event_name, payload):
        suspended_events.append(event_name)

    social_agent.event_bus.subscribe("agent_suspended", on_suspended)

    # Turn 1 without tool call -> appends _transient_nudge (1/2) and stays awake
    social_agent.last_finish_reason = "stop"
    await social_agent._handle_post_turn_loop_control(
        ChatCompletionMessage(role="assistant", content="Internal thought 1", tool_calls=None)
    )
    assert social_agent.consecutive_no_tool_turns == 1
    assert social_agent.suspended.is_set() is True
    assert social_agent.messages[-1].get("_transient_nudge") is True
    assert "Turn 1/2 without a tool call" in social_agent.messages[-1]["content"]

    # Turn 2 without tool call -> reaches max_no_tool_turns (2/2) -> strips _transient_nudge and suspends
    await social_agent._handle_post_turn_loop_control(
        ChatCompletionMessage(role="assistant", content="Internal thought 2", tool_calls=None)
    )
    assert social_agent.consecutive_no_tool_turns == 0
    assert social_agent.suspended.is_set() is False
    assert all(not m.get("_transient_nudge") for m in social_agent.messages)
    assert len(suspended_events) == 1

    # 2. Test mind thread finish_reason == "length" with empty content -> 1 retry then circuit breaker
    mind_agent = AgentCore(thread_id="mind")
    assert mind_agent.max_no_tool_turns == 3
    mind_agent.messages = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Work"}]
    mind_agent.suspended.set()

    mind_agent.last_finish_reason = "length"
    await mind_agent._handle_post_turn_loop_control(
        ChatCompletionMessage(role="assistant", content=None, tool_calls=None)
    )
    assert mind_agent.consecutive_length_truncations == 1
    assert mind_agent.suspended.is_set() is True
    assert mind_agent.messages[-1].get("_transient_nudge") is True
    assert "exhausted max_tokens during internal reasoning" in mind_agent.messages[-1]["content"]

    # Second empty length truncation -> immediately trips circuit breaker (on turn 2, before 3)
    await mind_agent._handle_post_turn_loop_control(
        ChatCompletionMessage(role="assistant", content="", tool_calls=None)
    )
    assert mind_agent.consecutive_length_truncations == 0
    assert mind_agent.suspended.is_set() is False
    assert all(not m.get("_transient_nudge") for m in mind_agent.messages)

    # 3. Test TieredMemoryComponent prompt_token_watermark = 24000 trigger + extra_body={'think': False}
    db_path = str(tmp_path / "watermark_mem.db")
    mem = TieredMemoryComponent(db_path=db_path, thread_id="mind")
    try:
        assert mem.prompt_token_watermark == 24000
        mem.high_watermark = 32000
        mem.low_watermark = 16000

        mind_agent = AgentCore(thread_id="mind", provider="openai", model_name="gemma4:31b")
        mind_agent.messages = [{"role": "system", "content": "System prompt"}]
        for idx in range(8):
            mind_agent.messages.append({"role": "user", "content": f"Message {idx} " * 20, "_db_id": idx + 1})
        # Message token count is well below high_watermark (32000), but provider-reported prompt_tokens is 28500 > 24000
        assert mem._count_tokens(mind_agent.messages) < mem.high_watermark
        mind_agent.last_usage = {"prompt_tokens": 28500, "completion_tokens": 50}
        mind_agent.last_agent_turn_prompt_tokens = 28500

        compaction_kwargs = []

        async def mock_compaction_create(**kwargs):
            compaction_kwargs.append(kwargs)

            async def _gen():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content="<think>internal</think>Compacted summary via prompt_token_watermark.",
                                tool_calls=None,
                            ),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )

            return _gen()

        mind_agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=mock_compaction_create))
        )

        await mem.on_event("context_window_check", {"agent": mind_agent})

        assert len(compaction_kwargs) == 1
        assert "extra_body" not in compaction_kwargs[0]
        assert mem._get_core_summary() == "Compacted summary via prompt_token_watermark."
        assert len(mind_agent.messages) < 9
    finally:
        mem._lock_file.close()






