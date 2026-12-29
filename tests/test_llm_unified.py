import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.components.critic import CriticComponent
from src.components.executive_assistant import ExecutiveAssistantComponent
from src.components.notes import StructuredNotesComponent
from src.components.tiered import TieredMemoryComponent
from src.core.agent import AgentCore
from src.core.gemini_client import GeminiOpenAIClientAdapter
from src.core.llm import (
    accumulate_llm_stream,
    build_llm_client,
    complete_stateless,
    split_inline_thinking,
)
from src.utils.metrics import MetricSpan


def test_split_inline_thinking_closed_and_unclosed_truncation():
    clean, thought, unclosed = split_inline_thinking(
        "<think>Let me analyze step 1.\nStep 2.</think>\nFinal concise answer.",
        strip_all_blocks=True,
    )
    assert clean == "Final concise answer."
    assert thought == "Let me analyze step 1.\nStep 2."
    assert unclosed is False

    # Unclosed <think> when cut off at max_tokens
    clean_cut, thought_cut, unclosed_cut = split_inline_thinking(
        "<think>Rambling forever until max_tokens cuts us off mid-sen",
        strip_all_blocks=True,
    )
    assert clean_cut == ""
    assert "Rambling forever" in (thought_cut or "")
    assert unclosed_cut is True

    # Stateful AgentCore mode (strip_all_blocks=False) preserves mid-message literal `<think>` discussion
    prose = "We noticed `gemma4:e2b` emitted `<think>` tags mid-turn."
    clean_agent, thought_agent, unclosed_agent = split_inline_thinking(prose, strip_all_blocks=False)
    assert clean_agent == prose
    assert thought_agent is None
    assert unclosed_agent is False


@pytest.mark.asyncio
async def test_complete_stateless_thinking_off_inline_think_metrics_and_retries(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    monkeypatch.setattr(
        "src.utils.metrics.resolve_metrics_dir",
        lambda explicit_dir=None: str(metrics_dir),
    )

    seen_kwargs: List[Dict[str, Any]] = []
    attempt_counter = {"n": 0}

    async def _flaky_create(**kwargs):
        seen_kwargs.append(kwargs)
        attempt_counter["n"] += 1
        if attempt_counter["n"] == 1:
            raise RuntimeError("Transient 502 proxy hiccup")

        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="<think>Hidden chain of thought tokens here</think>Clean JSON output",
                            tool_calls=None,
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=18),
            )

        return _gen()

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky_create))
    )

    with MetricSpan(
        operation="llm_call",
        agent="Thunk",
        thread="mind",
        component="unit_test",
        type="stateless_helper",
        model="gemma4:e2b",
    ) as span:
        res = await complete_stateless(
            mock_client,
            model="gemma4:e2b",
            messages=[{"role": "user", "content": "Summarize cleanly"}],
            max_tokens=512,
            temperature=0.2,
            thinking="off",
            agent_id="Thunk-mind-unit_test",
            retries=2,
            retry_base_delay=0.01,
            span=span,
        )

    assert res.text == "Clean JSON output"
    assert res.reasoning == "Hidden chain of thought tokens here"
    assert res.usage["thinking_tokens"] > 0
    assert seen_kwargs[-1]["extra_body"] == {"think": False, "reasoning_effort": "none"}
    assert seen_kwargs[-1]["extra_headers"]["X-Cache-Scope"] == "stateless"
    assert seen_kwargs[-1]["extra_headers"]["X-Agent-ID"] == "Thunk-mind-unit_test"

    metric_files = list(metrics_dir.glob("metrics-*.jsonl"))
    assert len(metric_files) == 1
    rec = json.loads(metric_files[0].read_text().splitlines()[-1])
    assert rec["error"] == 0
    assert rec["finish_reason"] == "stop"
    assert rec["counters"]["retries"] == 1
    assert rec["counters"]["thinking_tokens"] > 0
    assert rec["counters"]["request_tokens"] == 120


@pytest.mark.asyncio
async def test_executive_assistant_disables_thinking_on_filing_and_compaction(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    monkeypatch.setattr(
        "src.utils.metrics.resolve_metrics_dir",
        lambda explicit_dir=None: str(metrics_dir),
    )

    notes_comp = StructuredNotesComponent(db_path=str(tmp_path / "notes.db"))
    notes_comp.assistant_put_note(
        "assistant/topics/bloated",
        "Bloated dossier",
        "\n".join(f"- Fact bullet number {i} with plenty of extra padding text." for i in range(45)),
    )

    ea = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="mind",
        max_note_chars=800,
        notes_comp=notes_comp,
        audit_log_path=str(tmp_path / "ea_audit.jsonl"),
    )

    recorded_calls: List[Dict[str, Any]] = []

    async def _mock_ea_create(**kwargs):
        recorded_calls.append(kwargs)
        msgs = kwargs["messages"]
        sys_text = msgs[0]["content"]
        if "OUTPUT FORMAT (STRICT JSON ONLY)" in sys_text:
            body = json.dumps(
                {
                    "updates": [
                        {
                            "key": "assistant/people/fireduck",
                            "summary": "Operator fireduck",
                            "new_points": ["- Visited MoPOP Studio LAIKA exhibit in Seattle."],
                        }
                    ]
                }
            )
        elif "indexing assistant" in sys_text or "relevant" in sys_text.lower() and "JSON array" in sys_text:
            body = "[]"
        else:
            body = "- Condensed high-signal bullet 1 preserving every key number and date.\n- Condensed high-signal bullet 2 ending cleanly."
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")]
        )

    ea.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_mock_ea_create))
    )

    # 1. Filing pass sends think=False
    updated = await ea._handle_messages_evicted(
        {
            "messages": [
                {"role": "user", "content": "fireduck visited the MoPOP Studio LAIKA exhibit in Seattle."}
            ]
        }
    )
    assert updated == ["assistant/people/fireduck"]

    # 2. Dossier compaction pass ALSO sends think=False and records compaction_status="ok"
    compacted_key = await ea.run_note_compaction_pass()
    assert compacted_key == "assistant/topics/bloated"

    assert len(recorded_calls) >= 2
    for call_kw in recorded_calls:
        assert call_kw.get("extra_body") == {"think": False, "reasoning_effort": "none"}
        assert call_kw.get("extra_headers", {}).get("X-Cache-Scope") == "stateless"

    metric_files = list(metrics_dir.glob("metrics-*.jsonl"))
    spans = [json.loads(line) for line in metric_files[0].read_text().splitlines() if line.strip()]
    comp_spans = [s for s in spans if s.get("type") == "assistant_note_compaction"]
    assert len(comp_spans) == 1
    assert comp_spans[0]["compaction_status"] == "ok"


@pytest.mark.asyncio
async def test_critic_and_tiered_memory_do_not_clobber_agent_last_usage(tmp_path, monkeypatch):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    monkeypatch.setattr(
        "src.utils.metrics.resolve_metrics_dir",
        lambda explicit_dir=None: str(metrics_dir),
    )

    agent = AgentCore(thread_id="mind")
    fast_tok = SimpleNamespace(encode=lambda s: (s or "").split(), decode=lambda t: " ".join(t))
    mem = TieredMemoryComponent(
        db_path=str(tmp_path / "mem.db"),
        thread_id="mind",
        tokenizer=fast_tok,
    )
    mem.high_watermark = 30
    mem.low_watermark = 10
    critic = CriticComponent(frequency=1)
    agent.register_component(mem)
    agent.register_component(critic)

    try:
        async def _mock_agent_client_create(**kwargs):
            prompt_text = kwargs["messages"][0]["content"]
            if "Current Core Summary" in prompt_text or "Summarize" in prompt_text or "condense" in prompt_text.lower():
                reply = "Concise updated rolling core summary."
            else:
                reply = "NONE"

            async def _gen():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content=reply, tool_calls=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=999, completion_tokens=11),
                )

            return _gen()

        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_mock_agent_client_create))
        )

        sentinel_usage = {"prompt_tokens": 4321, "completion_tokens": 88}
        agent.last_usage = dict(sentinel_usage)
        agent.last_finish_reason = "tool_calls"
        agent.last_reasoning = "main turn thought"

        agent.messages = [{"role": "system", "content": "sys"}]
        for i in range(6):
            await agent.add_message("user", f"Message number {i} with several words to exceed watermark.")

        # 1. Critic runs and outputs NONE -> records injected=0 without touching agent.last_usage
        await critic.on_event("tool_executed", {})
        await critic.on_event("before_llm_call", {"agent": agent, "messages": agent.messages})
        assert agent.last_usage == sentinel_usage
        assert agent.last_finish_reason == "tool_calls"
        assert agent.last_reasoning == "main turn thought"

        # 2. TieredMemory compresses working memory -> ALSO leaves agent.last_usage untouched!
        await mem._compress_memory(agent)
        assert agent.last_usage == sentinel_usage
        assert agent.last_finish_reason == "tool_calls"
        assert agent.last_reasoning == "main turn thought"

        metric_files = list(metrics_dir.glob("metrics-*.jsonl"))
        spans = [json.loads(line) for line in metric_files[0].read_text().splitlines() if line.strip()]
        critic_spans = [s for s in spans if s.get("component") == "critic"]
        assert len(critic_spans) == 1
        assert critic_spans[0]["counters"]["injected"] == 0
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_gemini_adapter_supports_thinking_level_and_google_search_via_complete_stateless():
    adapter = GeminiOpenAIClientAdapter(api_key="unit-test-gemini-key")
    captured_configs: List[Any] = []

    async def _fake_stream(model: str, contents: Any, config: Any):
        captured_configs.append(config)

        async def _gen():
            yield SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        finish_reason=SimpleNamespace(name="STOP"),
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(text="Grounded Gemini response", thought=False)]
                        ),
                    )
                ],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=50,
                    candidates_token_count=12,
                    cached_content_token_count=0,
                    thoughts_token_count=30,
                ),
            )

        return _gen()

    adapter._genai_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=_fake_stream))
    )

    res = await complete_stateless(
        adapter,
        model="gemini-4-neon",
        messages=[{"role": "user", "content": "What happened today?"}],
        max_tokens=4096,
        thinking="HIGH",
        google_search=True,
        agent_id="Thunk-mind-test",
    )
    assert res.text == "Grounded Gemini response"
    assert res.usage["thinking_tokens"] == 30
    cfg = captured_configs[-1]
    assert cfg.thinking_config is not None
    assert str(cfg.thinking_config.thinking_level).upper().endswith("HIGH")
    assert getattr(cfg.thinking_config, "thinking_budget", None) is None
    assert cfg.tools and cfg.tools[0].google_search is not None
