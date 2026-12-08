import asyncio
from datetime import datetime
import json
import time
import pytest

from src.components.system import SystemComponent, parse_suspend_until
from src.components.thread_presence import ThreadPresenceComponent, ThreadRegistry
from src.core.agent import AgentCore
from src.utils.schema import function_to_schema


def test_parse_suspend_until_formats_and_clock_truncation_guard():
    now = datetime(2026, 12, 7, 14, 47, 12)

    # 1. Empty / omitted -> indefinite suspension
    assert parse_suspend_until("", now=now) == (None, None, None)
    assert parse_suspend_until("   ", now=now) == (None, None, None)
    assert parse_suspend_until(None, now=now) == (None, None, None)

    # 2. Relative durations
    dt, delay, msg = parse_suspend_until("+30m", now=now)
    assert msg is None
    assert delay == pytest.approx(1800.0)
    assert dt == datetime(2026, 12, 7, 15, 17, 12)

    dt, delay, msg = parse_suspend_until("in 1h 15m 30s", now=now)
    assert msg is None
    assert delay == pytest.approx(4530.0)
    assert dt == datetime(2026, 12, 7, 16, 2, 42)

    dt, delay, msg = parse_suspend_until("1.5 hours from now", now=now)
    assert msg is None
    assert delay == pytest.approx(5400.0)

    # 3. Bare time-of-day ahead today
    dt, delay, msg = parse_suspend_until("17:30", now=now)
    assert msg is None
    assert dt == datetime(2026, 12, 7, 17, 30, 0)
    assert delay == pytest.approx((dt - now).total_seconds())

    dt, delay, msg = parse_suspend_until("5:30pm", now=now)
    assert msg is None
    assert dt == datetime(2026, 12, 7, 17, 30, 0)

    # 4. ClockComponent hour-truncation guard: prompt says 14:00:00, real time is 14:47:12,
    #    agent asks for "14:30" -> must NOT silently sleep ~23h43m until tomorrow!
    dt, delay, msg = parse_suspend_until("14:30", now=now)
    assert dt is None and delay is None
    assert msg is not None
    assert "has already passed today" in msg
    assert "2026-12-07 14:47:12" in msg

    # 5. Overnight time-of-day rollover (e.g. 23:30 asking for "07:00" tomorrow morning)
    late_now = datetime(2026, 12, 7, 23, 30, 0)
    dt, delay, msg = parse_suspend_until("07:00", now=late_now)
    assert msg is None
    assert dt == datetime(2026, 12, 8, 7, 0, 0)
    assert delay == pytest.approx(7.5 * 3600)

    # 6. Explicit "tomorrow HH:MM" works even within the 2h guard window
    dt, delay, msg = parse_suspend_until("tomorrow at 14:30", now=now)
    assert msg is None
    assert dt == datetime(2026, 12, 8, 14, 30, 0)

    # 7. Full ISO timestamps (future vs past)
    dt, delay, msg = parse_suspend_until("2026-12-07 18:00:00", now=now)
    assert msg is None
    assert dt == datetime(2026, 12, 7, 18, 0, 0)

    dt, delay, msg = parse_suspend_until("2026-12-07T14:15:00", now=now)
    assert dt is None and delay is None
    assert msg is not None
    assert "has already passed" in msg
    assert "2026-12-07 14:47:12" in msg

    # 8. Invalid or bare ambiguous integer without units
    dt, delay, msg = parse_suspend_until("30", now=now)
    assert dt is None and delay is None
    assert msg is not None
    assert "Invalid 'until' value '30'" in msg


def test_suspend_schema_until_is_optional_and_prompt_is_open_ended():
    comp = SystemComponent()
    schema = function_to_schema(comp.suspend_until_next_event)
    fn_schema = schema["function"]
    assert fn_schema["name"] == "suspend_until_next_event"
    assert "until" in fn_schema["parameters"]["properties"]
    assert fn_schema["parameters"]["required"] == []

    prompt = comp.get_system_prompt_addition()
    assert "suspend_until_next_event(until=...)" in prompt
    assert "last resort" not in prompt.lower()


@pytest.mark.asyncio
async def test_timed_suspend_wakes_on_timeout_and_updates_thread_presence():
    registry = ThreadRegistry()
    agent = AgentCore(thread_id="mind")
    sys_comp = SystemComponent()
    presence = ThreadPresenceComponent(registry=registry, thread_id="mind", role="Deep exploration")
    agent.register_component(sys_comp)
    agent.register_component(presence)
    agent._build_tools()
    registry.update_status("mind", "Charging Scout on dock")

    suspended_events = []

    async def on_suspended(event_name, payload):
        suspended_events.append(dict(payload))
        # Snapshot status while suspended before tool_executed wakes it
        suspended_events[-1]["status_snapshot"] = registry.statuses["mind"]["status"]

    agent.event_bus.subscribe("agent_suspended", on_suspended)

    t0 = time.monotonic()
    res = await agent.execute_tool(
        "suspend_until_next_event",
        json.dumps({"until": "+0.05s"}),
    )
    elapsed = time.monotonic() - t0

    assert "Scheduled wake-up time reached" in res
    assert 0.04 <= elapsed < 1.5
    assert len(suspended_events) == 1
    assert suspended_events[0].get("until")
    assert "sleeping until " in suspended_events[0]["status_snapshot"]
    assert "Charging Scout on dock" in suspended_events[0]["status_snapshot"]
    # Once execute_tool finishes and publishes tool_executed, presence restores active status
    assert registry.statuses["mind"]["status"] == "Charging Scout on dock"


@pytest.mark.asyncio
async def test_timed_suspend_wakes_early_on_external_event_and_supports_aliases():
    agent = AgentCore(thread_id="social")
    sys_comp = SystemComponent()
    agent.register_component(sys_comp)
    agent._build_tools()

    async def send_early_wake():
        await asyncio.sleep(0.04)
        await agent.resume("[Via Discord | Operator]: Hey Thunk, wake up!")

    t0 = time.monotonic()
    wake_task = asyncio.create_task(send_early_wake())
    res = await agent.execute_tool(
        "suspend_until_next_event",
        json.dumps({"duration": "+15s"}),
    )
    await wake_task
    elapsed = time.monotonic() - t0

    assert elapsed < 1.5
    assert "woken up early by a new event or message" in res
    assert not agent.inbox.empty()

    # Non-empty inbox skips subsequent suspension immediately
    res_skip = await agent.execute_tool("suspend_until_next_event", json.dumps({"until": "+10m"}))
    assert "skipping suspension" in res_skip

    # Drain inbox and verify past timestamp returns immediately without clearing suspended flag
    await agent.inbox.get()
    agent.suspended.set()
    res_past = await agent.execute_tool(
        "suspend_until_next_event",
        json.dumps({"wake_at": "2020-01-01 00:00:00"}),
    )
    assert "has already passed" in res_past
    assert agent.suspended.is_set() is True
