from datetime import datetime, timedelta, timezone
import json
import os
import random
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.adapters.mqtt import MQTTAdapter
from src.components.dreamer import DreamerComponent, parse_dream_sections
from src.components.notes import DREAMS_GUARD_ERROR, _LEGACY_DREAMER_PROMPTS, StructuredNotesComponent
from src.components.thread_presence import ThreadRegistry
from src.components.tiered import TieredMemoryComponent
from src.core.agent import AgentCore


def _fast_word_tokens(text: Any) -> int:
    s = str(text or "")
    return max(1, len(s) // 4)


def _insert_log_rows(
    db_path: str,
    rows: List[Dict[str, Any]],
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO archival_log (thread_id, role, content, timestamp, tool_calls, name)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r.get("thread_id", "mind"),
                        r.get("role", "user"),
                        r.get("content", ""),
                        r.get("timestamp"),
                        r.get("tool_calls"),
                        r.get("name"),
                    ),
                )
    finally:
        conn.close()


class _FakeAioModels:
    def __init__(self, handler):
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    async def generate_content(self, *, model: str, contents: Any, config: Any):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return await self._handler(model=model, contents=contents, config=config)


class _FakeGenAIClient:
    def __init__(self, handler):
        self.models_spy = _FakeAioModels(handler)
        self.aio = SimpleNamespace(models=self.models_spy)


def _make_fake_response(
    xml_text: str,
    prompt_tokens: int = 12000,
    output_tokens: int = 650,
    thought_tokens: int = 420,
    finish_reason: str = "STOP",
):
    return SimpleNamespace(
        text=xml_text,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish_reason))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=0,
            thoughts_token_count=thought_tokens,
        ),
    )


@pytest.mark.asyncio
async def test_historical_power_law_sampler_and_cold_archive_fallback(tmp_path):
    db_path = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    notes_comp = StructuredNotesComponent(db_path=notes_db)

    fixed_now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)  # 02:00 PST

    # 1. Cold-archive (< 36h of history -> zero historical buckets)
    recent_only_rows = [
        {
            "thread_id": "mind",
            "role": "assistant",
            "content": f"Recent reflection step {i}",
            "timestamp": "2026-12-28 18:00:00",
        }
        for i in range(25)
    ]

    async def _ok_handler(**kwargs):
        return _make_fake_response(
            "<shared_reflection>Cold start reflection.</shared_reflection>\n"
            "<mind_housekeeping>No structural edits needed tonight.</mind_housekeeping>\n"
            "<social_residue>Fresh perspective.</social_residue>"
        )

    fake_client = _FakeGenAIClient(_ok_handler)
    dreamer = DreamerComponent(
        thread_id="mind",
        enabled=True,
        db_path=db_path,
        notes_comp=notes_comp,
        genai_client=fake_client,
        now_fn=lambda: fixed_now,
        rng=random.Random(42),
        token_counter=_fast_word_tokens,
    )
    _insert_log_rows(db_path, recent_only_rows)

    cold_res = await dreamer.run_dream_cycle(force=True)
    assert cold_res is not None
    assert cold_res["status"] == "completed"
    assert cold_res["historical_date"] is None
    assert cold_res["historical_rows"] == 0
    assert cold_res["recent_rows"] == 25
    sent_prompt = fake_client.models_spy.calls[-1]["contents"]
    assert "No eligible historical baseline day" in sent_prompt

    # 2. Populate historical days across 60 days + one low-activity day (< 25 rows) + boundary day inside 36h
    hist_rows = []
    # Low-activity day (10 rows < min_historical_day_rows=25) -> must NEVER be sampled
    for i in range(10):
        hist_rows.append(
            {
                "thread_id": "mind",
                "role": "user",
                "content": f"Sparse maintenance ping {i}",
                "timestamp": "2026-12-24 12:00:00",
            }
        )
    # Boundary rows AT 2026-12-27 23:00:00 UTC (only 35h before 2026-12-29 10:00 UTC -> inside 36h Snapshot B!)
    for i in range(30):
        hist_rows.append(
            {
                "thread_id": "social",
                "role": "user",
                "content": f"Inside 36h boundary {i}",
                "timestamp": "2026-12-27 23:30:00",
            }
        )
    # Eligible historical days from 3 days ago back to 60 days ago (30 rows each)
    for age_d in [3, 4, 6, 10, 20, 40, 60]:
        day_str = (fixed_now - timedelta(days=age_d)).strftime("%Y-%m-%d")
        for i in range(30):
            hist_rows.append(
                {
                    "thread_id": "mind",
                    "role": "assistant",
                    "content": f"Historical day age={age_d} row={i}",
                    "timestamp": f"{day_str} 15:00:00",
                }
            )
    _insert_log_rows(db_path, hist_rows)

    recent_cutoff_sql = (fixed_now - timedelta(hours=36)).strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    try:
        sampled_ages = []
        sampled_dates = set()
        for _ in range(250):
            pick = dreamer.sample_historical_day(conn, recent_cutoff_sql, fixed_now)
            assert pick is not None
            sampled_dates.add(pick["date"])
            sampled_ages.append(pick["age_days"])

        # Low-activity day (2026-12-24) and inside-36h boundary day (2026-12-27) are strictly excluded
        assert "2026-12-24" not in sampled_dates
        assert "2026-12-27" not in sampled_dates

        # Heavy-tailed log-uniform property: favors recent days (< 12d) more often than distant (> 30d),
        # while still reaching deep 40d/60d history!
        near_hits = sum(1 for a in sampled_ages if a <= 12.0)
        deep_hits = sum(1 for a in sampled_ages if a >= 35.0)
        assert near_hits > deep_hits
        assert deep_hits >= 15
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_activity_gate_and_daily_idempotency(tmp_path):
    db_path = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    notes_comp = StructuredNotesComponent(db_path=notes_db)
    fixed_now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)

    async def _ok_handler(**kwargs):
        return _make_fake_response(
            "<shared_reflection>Reflection body.</shared_reflection>\n"
            "<mind_housekeeping>Nothing to change.</mind_housekeeping>\n"
            "<social_residue>Calm conversational vibe.</social_residue>"
        )

    fake_client = _FakeGenAIClient(_ok_handler)
    dreamer = DreamerComponent(
        thread_id="mind",
        enabled=True,
        db_path=db_path,
        notes_comp=notes_comp,
        genai_client=fake_client,
        now_fn=lambda: fixed_now,
        token_counter=_fast_word_tokens,
    )

    # 1. Fewer than min_new_rows (20) -> skips cloud run and stamps dreamer_last_run_date
    _insert_log_rows(
        db_path,
        [
            {"thread_id": "mind", "role": "user", "content": f"row {i}", "timestamp": "2026-12-29 01:00:00"}
            for i in range(8)
        ],
    )
    skip_low = await dreamer.run_dream_cycle(force=False)
    assert skip_low["status"] == "skipped_low_activity"
    assert len(fake_client.models_spy.calls) == 0

    # 2. Add 30 more rows on the SAME local date -> non-forced run skips because dreamer_last_run_date == today
    _insert_log_rows(
        db_path,
        [
            {"thread_id": "mind", "role": "user", "content": f"more {i}", "timestamp": "2026-12-29 01:30:00"}
            for i in range(30)
        ],
    )
    skip_same_day = await dreamer.run_dream_cycle(force=False)
    assert skip_same_day["status"] == "skipped_already_ran_today"
    assert len(fake_client.models_spy.calls) == 0

    # 3. force=True overrides same-day gate -> writes dreams/YYYY-MM-DD, and second force=True writes -2!
    forced_1 = await dreamer.run_dream_cycle(force=True)
    assert forced_1["status"] == "completed"
    today_local = dreamer._now_local().strftime("%Y-%m-%d")
    assert forced_1["note_key"] == f"dreams/{today_local}"

    forced_2 = await dreamer.run_dream_cycle(force=True)
    assert forced_2["status"] == "completed"
    assert forced_2["note_key"] == f"dreams/{today_local}-2"
    assert len(fake_client.models_spy.calls) == 2

    # 4. Advance clock to tomorrow with 0 new rows -> skips low activity relative to dreamer_last_max_log_id
    dreamer._now_fn = lambda: fixed_now + timedelta(days=1)
    skip_tomorrow_idle = await dreamer.run_dream_cycle(force=False)
    assert skip_tomorrow_idle["status"] == "skipped_low_activity"
    assert skip_tomorrow_idle["new_rows"] == 0
    assert len(fake_client.models_spy.calls) == 2


@pytest.mark.asyncio
async def test_three_pass_progressive_token_squeeze_and_tool_calls_unpacking(tmp_path):
    db_path = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    notes_comp = StructuredNotesComponent(db_path=notes_db)
    fixed_now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)

    tokenized_inputs: List[str] = []

    def _spy_tokenizer(text: Any) -> int:
        s = str(text or "")
        tokenized_inputs.append(s)
        return max(1, len(s) // 4)

    async def _ok_handler(**kwargs):
        return _make_fake_response(
            "<shared_reflection>Squeeze test OK.</shared_reflection>\n"
            "<mind_housekeeping>Clean.</mind_housekeeping>\n"
            "<social_residue>Steady.</social_residue>"
        )

    fake_client = _FakeGenAIClient(_ok_handler)
    dreamer = DreamerComponent(
        thread_id="mind",
        enabled=True,
        db_path=db_path,
        notes_comp=notes_comp,
        genai_client=fake_client,
        now_fn=lambda: fixed_now,
        token_counter=_spy_tokenizer,
    )

    # Seed Snapshot A (historical day 2026-12-20, 26 compact rows) + Snapshot B (recent 36h)
    rows = []
    for i in range(26):
        rows.append(
            {
                "thread_id": "mind",
                "role": "user",
                "content": f"Short historical note #{i}",
                "timestamp": "2026-12-20 12:00:00",
            }
        )

    # Snapshot B includes:
    # - A Discord `send_message` stored inside `tool_calls` with `[Tool Calls Requested]` placeholder
    # - A 3,000-char tool output (trimmed to 1,200 in Pass 1; squeezed to 240 in Pass 2)
    # - A 6,000-char user paste (kept in Pass 1; squeezed to 4,000 in Pass 2)
    # - Normal <4000c assistant messages (MUST NOT be re-tokenized in Pass 2!)
    rows.append(
        {
            "thread_id": "social",
            "role": "assistant",
            "content": "[Tool Calls Requested]",
            "tool_calls": json.dumps(
                [
                    {
                        "id": "tc_1",
                        "name": "send_message",
                        "arguments": json.dumps({"message": "Hey fireduck, check out the Kubo storyboard!"}),
                    }
                ]
            ),
            "timestamp": "2026-12-28 20:00:00",
        }
    )
    rows.append(
        {
            "thread_id": "mind",
            "role": "tool",
            "name": "run_workspace_command",
            "content": "HEAD_MARKER_" + ("x" * 2970) + "_TAIL_MARKER",
            "timestamp": "2026-12-28 20:01:00",
        }
    )
    rows.append(
        {
            "thread_id": "social",
            "role": "user",
            "content": "PASTE_START_" + ("y" * 5970) + "_PASTE_END",
            "timestamp": "2026-12-28 20:02:00",
        }
    )
    for i in range(25):
        rows.append(
            {
                "thread_id": "mind",
                "role": "assistant",
                "content": f"UNIQUE_UNTOUCHED_PROSE_{i}: " + ("z" * 120),
                "timestamp": "2026-12-28 21:00:00",
            }
        )
    _insert_log_rows(db_path, rows)

    # --- Case 1: Large max_input_tokens -> Pass 1 ---
    dreamer.max_input_tokens = 200_000
    p1 = await dreamer.run_dream_cycle(force=True)
    assert p1["squeeze_pass"] == 1
    p1_prompt = fake_client.models_spy.calls[-1]["contents"]
    assert "Hey fireduck, check out the Kubo storyboard!" in p1_prompt
    assert "[Tool Calls Requested]" not in p1_prompt
    assert "tool:run_workspace_command" in p1_prompt
    assert "[tool output truncated (" in p1_prompt
    assert "HEAD_MARKER_" in p1_prompt and "_TAIL_MARKER" in p1_prompt
    # In Pass 1, 6000-char user paste is untouched
    assert "[message truncated (" not in p1_prompt

    # --- Case 2: Medium max_input_tokens -> triggers Pass 2 without Pass 3 ---
    # Set budget slightly below Pass 1 total but comfortably above Pass 2 total
    dreamer.max_input_tokens = p1["estimated_input_tokens"] - 400
    tokenized_inputs.clear()
    p2 = await dreamer.run_dream_cycle(force=True)
    assert p2["squeeze_pass"] == 2
    p2_prompt = fake_client.models_spy.calls[-1]["contents"]
    assert "[message truncated (" in p2_prompt
    # Normal <4000c assistant rows MUST only be tokenized ONCE (in Pass 1, reused in Pass 2!)
    untouched_calls = [s for s in tokenized_inputs if "UNIQUE_UNTOUCHED_PROSE_7:" in s]
    assert len(untouched_calls) == 1

    # --- Case 3: Tight max_input_tokens -> triggers Pass 3 slack-sharing middle-out elision ---
    # Snapshot A is tiny (~300 tokens), so Snapshot B receives Snapshot A's unused slack!
    dreamer.max_input_tokens = p2["fixed_tokens"] + 1600
    p3 = await dreamer.run_dream_cycle(force=True)
    assert p3["squeeze_pass"] == 3
    assert p3["estimated_input_tokens"] <= dreamer.max_input_tokens
    assert p3["elided_a"] == 0  # Snapshot A fit inside its base share and donated slack to Snapshot B
    assert p3["elided_b"] > 0
    p3_prompt = fake_client.models_spy.calls[-1]["contents"]
    assert "middle archival_log entries elided to fit token budget" in p3_prompt


@pytest.mark.asyncio
async def test_split_delivery_namespace_protection_and_restart_survival(tmp_path):
    db_path = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    log_file = str(tmp_path / "logs" / "session.jsonl")
    fixed_now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)

    notes_comp = StructuredNotesComponent(db_path=notes_db)
    # prompts/dreamer is seeded automatically with the Badger & Raven prompt, auto-upgrades v1 legacy default,
    # and is protected from deletion
    seeded_prompt = notes_comp.get_note("prompts/dreamer")
    assert seeded_prompt.startswith("You are the deeper, offline")
    assert "the Badger" in seeded_prompt and "the Raven" in seeded_prompt
    assert "unprompted" not in seeded_prompt.lower()

    legacy_v1 = next(iter(_LEGACY_DREAMER_PROMPTS))
    notes_comp.put_note("prompts/dreamer", legacy_v1)
    notes_comp.ensure_seed_prompts()
    assert "the Badger" in notes_comp.get_note("prompts/dreamer")

    reset_msg = notes_comp.delete_note("prompts/dreamer")
    assert "Protected prompt note 'prompts/dreamer' cannot be deleted" in reset_msg

    registry = ThreadRegistry()
    mind_core = AgentCore(thread_id="mind")
    social_core = AgentCore(thread_id="social")
    mind_core.suspended.clear()
    social_core.suspended.clear()
    registry.register_thread("mind", "Internal thought & workspace", core=mind_core)
    registry.register_thread("social", "External Discord & MQTT", core=social_core)

    mind_mem = TieredMemoryComponent(db_path=db_path, thread_id="mind", tokenizer=SimpleNamespace(encode=lambda s: s.split(), decode=lambda t: " ".join(t)))
    social_mem = TieredMemoryComponent(db_path=db_path, thread_id="social", tokenizer=SimpleNamespace(encode=lambda s: s.split(), decode=lambda t: " ".join(t)))
    mind_core.register_component(mind_mem)
    mind_core.register_component(notes_comp)
    social_core.register_component(social_mem)
    social_core.register_component(notes_comp)

    async def _ok_handler(**kwargs):
        cfg = kwargs["config"]
        # Verify Gemini 4 ThinkingConfig rule: thinking_level set, thinking_budget NOT set
        assert cfg.thinking_config is not None
        assert str(cfg.thinking_config.thinking_level).upper().endswith("HIGH")
        assert getattr(cfg.thinking_config, "thinking_budget", None) is None
        return _make_fake_response(
            "<shared_reflection>\n### Stereoscopic Trajectory\nCuriosity sharpened over the last month.\n</shared_reflection>\n"
            "<mind_housekeeping>\n### Checklist\n- Consider archiving stale scratchpad note `scratch/old`.\n</mind_housekeeping>\n"
            "<social_residue>\nDrop the habit of over-explaining jokes; keep tomorrow's replies crisp.\n</social_residue>"
        )

    fake_client = _FakeGenAIClient(_ok_handler)
    mind_dreamer = DreamerComponent(
        thread_id="mind",
        enabled=True,
        db_path=db_path,
        notes_comp=notes_comp,
        registry=registry,
        log_file=log_file,
        genai_client=fake_client,
        now_fn=lambda: fixed_now,
        token_counter=_fast_word_tokens,
    )
    social_dreamer = DreamerComponent(
        thread_id="social",
        enabled=True,
        db_path=db_path,
        notes_comp=notes_comp,
        registry=registry,
        log_file=log_file,
        genai_client=fake_client,
        now_fn=lambda: fixed_now,
        token_counter=_fast_word_tokens,
    )
    mind_core.register_component(mind_dreamer)
    social_core.register_component(social_dreamer)

    assert mind_dreamer.is_scheduler_instance() is True
    assert social_dreamer.is_scheduler_instance() is False

    try:
        _insert_log_rows(
            db_path,
            [
                {"thread_id": "social", "role": "user", "content": f"chat {i}", "timestamp": "2026-12-28 22:00:00"}
                for i in range(25)
            ],
        )

        res = await mind_dreamer.run_dream_cycle(force=False)
        assert res["status"] == "completed"
        note_key = res["note_key"]
        assert note_key.startswith("dreams/")

        # 1. Dream journal entry is readable via get_note, searchable via FTS5, and protected from Boss overwrite/delete/rename
        saved_journal = notes_comp.get_note(note_key)
        assert "Stereoscopic Trajectory" in saved_journal
        assert "Consider archiving stale scratchpad note" in saved_journal
        assert notes_comp.put_note(note_key, "overwrite!") == DREAMS_GUARD_ERROR
        assert notes_comp.delete_note(note_key) == DREAMS_GUARD_ERROR
        assert notes_comp.rename_note(note_key, "archive/dream") == DREAMS_GUARD_ERROR
        assert note_key in notes_comp.execute_search("Stereoscopic Trajectory")

        # 2. Channel 1: `mind` received active turn-boundary inbox delivery and woke up
        assert mind_core.suspended.is_set() is True
        assert mind_core.inbox.qsize() == 1
        mind_inbox_msg = await mind_core.inbox.get()
        assert "[Waking Dream Report" in mind_inbox_msg
        assert "Consider archiving stale scratchpad note" in mind_inbox_msg

        # 3. Channel 2: `social` MUST remain asleep at 2:00 AM with empty inbox!
        assert social_core.suspended.is_set() is False
        assert social_core.inbox.qsize() == 0

        # Audit event emitted to session JSONL
        assert os.path.exists(log_file)
        with open(log_file, "r", encoding="utf-8") as f:
            events = [json.loads(line) for line in f if line.strip()]
        assert any(e["event"] == "dream_cycle_completed" and e["payload"]["note_key"] == note_key for e in events)

        # 4. Simulate process restart: spin up a brand-new `social` AgentCore + DreamerComponent
        social_mem._lock_file.close()
        restarted_social = AgentCore(thread_id="social")
        restarted_social_mem = TieredMemoryComponent(
            db_path=db_path,
            thread_id="social",
            tokenizer=SimpleNamespace(encode=lambda s: s.split(), decode=lambda t: " ".join(t)),
        )
        restarted_social_dreamer = DreamerComponent(
            thread_id="social",
            enabled=True,
            db_path=db_path,
            notes_comp=notes_comp,
            registry=registry,
            token_counter=_fast_word_tokens,
        )
        restarted_social.register_component(restarted_social_mem)
        restarted_social.register_component(restarted_social_dreamer)

        try:
            # Synthetic [System Startup] boot turn MUST NOT swallow pending waking residue!
            restarted_social.messages = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "[System Startup] Agent startup complete at 2026-12-29 08:00:00"},
            ]
            await restarted_social.event_bus.publish(
                "before_llm_call",
                {"agent": restarted_social, "messages": restarted_social.messages},
            )
            assert len(restarted_social.messages) == 2  # Still untouched!

            # Real morning Discord turn drains and injects waking dream residue ONCE
            await restarted_social.add_message("user", "[Via Discord] fireduck: Good morning!")
            await restarted_social.event_bus.publish(
                "before_llm_call",
                {"agent": restarted_social, "messages": restarted_social.messages},
            )
            injected = [
                m for m in restarted_social.messages
                if m.get("role") == "system" and "[Waking Dream Residue" in str(m.get("content") or "")
            ]
            assert len(injected) == 1
            assert "Drop the habit of over-explaining jokes" in injected[0]["content"]
            assert "do not post" not in injected[0]["content"].lower()

            # Subsequent turns do not re-inject
            await restarted_social.add_message("user", "[Via Discord] fireduck: Second turn!")
            await restarted_social.event_bus.publish(
                "before_llm_call",
                {"agent": restarted_social, "messages": restarted_social.messages},
            )
            injected_after = [
                m for m in restarted_social.messages
                if m.get("role") == "system" and "[Waking Dream Residue" in str(m.get("content") or "")
            ]
            assert len(injected_after) == 1
        finally:
            restarted_social_mem._lock_file.close()
    finally:
        mind_mem._lock_file.close()
        if not social_mem._lock_file.closed:
            social_mem._lock_file.close()


@pytest.mark.asyncio
async def test_graceful_cloud_failure_xml_fallback_and_mqtt_trigger(tmp_path, monkeypatch):
    db_path = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    monkeypatch.setattr(
        "src.utils.metrics.resolve_metrics_dir",
        lambda explicit_dir=None: str(metrics_dir),
    )

    notes_comp = StructuredNotesComponent(db_path=notes_db)
    fixed_now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)

    attempts = {"count": 0}

    async def _failing_503_handler(**kwargs):
        attempts["count"] += 1
        raise RuntimeError("503 UNAVAILABLE: Gemini backend overloaded")

    fail_client = _FakeGenAIClient(_failing_503_handler)
    dreamer = DreamerComponent(
        thread_id="mind",
        enabled=True,
        db_path=db_path,
        notes_comp=notes_comp,
        genai_client=fail_client,
        now_fn=lambda: fixed_now,
        token_counter=_fast_word_tokens,
        retry_delay_sec=0.01,
    )
    _insert_log_rows(
        db_path,
        [
            {"thread_id": "mind", "role": "user", "content": f"work {i}", "timestamp": "2026-12-28 20:00:00"}
            for i in range(25)
        ],
    )

    err_res = await dreamer.run_dream_cycle(force=False)
    assert err_res["status"] == "error"
    assert attempts["count"] == 2  # Retried once (2 attempts total)

    # Cursors and notes MUST remain untouched on failure
    conn = sqlite3.connect(db_path)
    try:
        rows = dict(conn.execute("SELECT key, value FROM memory_settings").fetchall())
    finally:
        conn.close()
    assert rows.get("dreamer_last_max_log_id") in (None, "0")
    assert rows.get("dreamer_last_run_date") in (None, "")
    assert [n for n in notes_comp.get_all_notes() if n["key"].startswith("dreams/")] == []

    # MetricSpan recorded with success=False and retries=1
    metric_files = list(metrics_dir.glob("metrics-*.jsonl"))
    assert len(metric_files) == 1
    spans = [json.loads(line) for line in metric_files[0].read_text().splitlines() if line.strip()]
    dream_spans = [s for s in spans if s.get("operation") == "dream_cycle"]
    assert len(dream_spans) == 1
    assert dream_spans[0]["error"] == 1
    assert dream_spans[0]["counters"].get("retries") == 1

    # Forgiving XML parser fallback when model omits XML tags
    fallback_parsed = parse_dream_sections("Plain markdown dream without XML tags.", note_key="dreams/2026-12-29")
    assert fallback_parsed["used_fallback"] == "true"
    assert "Plain markdown dream without XML tags." in fallback_parsed["shared_reflection"]
    assert "dreams/2026-12-29" in fallback_parsed["mind_housekeeping"]

    # Out-of-schedule MQTT {"control": "dream", "force": true} trigger via MQTTAdapter
    async def _recover_handler(**kwargs):
        return _make_fake_response("Unstructured recovery dream reflection without XML tags.")

    dreamer.client = _FakeGenAIClient(_recover_handler)
    registry = ThreadRegistry()
    mind_core = AgentCore(thread_id="mind")
    social_core = AgentCore(thread_id="social")
    mind_core.register_component(dreamer)
    registry.register_thread("mind", "Internal thought", core=mind_core)
    registry.register_thread("social", "External comms", core=social_core)
    dreamer.registry = registry

    adapter = MQTTAdapter(social_core)
    await adapter._handle_message(
        adapter.inbox_topic,
        json.dumps({"control": "dream", "force": True}),
    )
    # Give background task a tick to complete
    import asyncio

    await asyncio.sleep(0.1)
    dream_notes = [n for n in notes_comp.get_all_notes() if n["key"].startswith("dreams/")]
    assert len(dream_notes) == 1
    assert "Unstructured recovery dream reflection" in dream_notes[0]["content"]
    assert dreamer.max_output_tokens == 32768

    all_spans = [json.loads(line) for line in metric_files[0].read_text().splitlines() if line.strip()]
    ok_dream_spans = [s for s in all_spans if s.get("operation") == "dream_cycle" and s.get("error") == 0]
    assert len(ok_dream_spans) == 1
    assert ok_dream_spans[0]["finish_reason"] == "STOP"
    assert ok_dream_spans[0]["used_xml_fallback"] is True
