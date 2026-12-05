import asyncio
from datetime import datetime, timezone
import json
import httpx
import pytest

from src.utils.monitoring import ProcessReporter


@pytest.mark.asyncio
async def test_process_reporter_url_payload_and_disabled_noop():
    calls = []

    def _handler(request: httpx.Request) -> httpx.Response:
        raw = request.content.decode("utf-8")
        calls.append(
            {
                "method": request.method,
                "url": str(request.url),
                "content_type": request.headers.get("content-type"),
                "raw": raw,
                "json": json.loads(raw),
            }
        )
        return httpx.Response(201, json={"relayed": 1})

    transport = httpx.MockTransport(_handler)

    # 1. Disabled by default -> no network calls
    disabled = ProcessReporter(enabled=False, transport=transport)
    assert await disabled.report_once() is False
    assert len(calls) == 0

    # 2. Default process_name derives "agent-<[agent].name>"
    default_named = ProcessReporter(enabled=True, transport=transport)
    assert default_named.process_name.startswith("agent-")
    assert default_named.index_base == "process-report"

    # 3. Explicit Thunk & Wisp reports verify exact URL, JSON fields, and floating-point 1.0
    fixed_local = datetime(2026, 12, 4, 13, 45, 0)
    fixed_utc = datetime(2026, 12, 4, 21, 45, 0, 123456, tzinfo=timezone.utc)

    for agent_proc in ("agent-Thunk", "agent-Wisp"):
        rep = ProcessReporter(
            enabled=True,
            es_url="http://metrics.1209k.com:9200/",
            index_base="process-report",
            process_name=agent_proc,
            host="spark",
            transport=transport,
        )
        ok = await rep.report_once(success=1.0, now_local=fixed_local, now_utc=fixed_utc)
        assert ok is True

    assert len(calls) == 2
    assert calls[0]["method"] == "POST"
    assert calls[0]["url"] == "http://metrics.1209k.com:9200/process-report-2026.12.04/_doc"
    assert "application/json" in (calls[0]["content_type"] or "")
    assert calls[0]["json"]["process"] == "agent-Thunk"
    assert calls[1]["json"]["process"] == "agent-Wisp"
    for c in calls:
        doc = c["json"]
        assert doc["timestamp"] == "2026-12-04T21:45:00.123456Z"
        assert isinstance(doc["time_ms"], int)
        assert doc["host"] == "spark"
        assert isinstance(doc["success"], float) and doc["success"] == 1.0
        assert '"success":1.0' in c["raw"].replace(" ", "")


@pytest.mark.asyncio
async def test_process_reporter_run_startup_ping_and_error_resilience():
    seen = []

    def _flaky_handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        if len(seen) == 1:
            return httpx.Response(503, text="temporary relay hiccup")
        return httpx.Response(200, json={"relayed": 1})

    rep = ProcessReporter(
        enabled=True,
        process_name="agent-Thunk",
        interval_sec=60.0,
        transport=httpx.MockTransport(_flaky_handler),
    )

    # HTTP 503 returns False cleanly without raising
    assert await rep.report_once() is False
    assert len(seen) == 1

    # run() fires immediate startup heartbeat and cancels cleanly
    task = asyncio.create_task(rep.run())
    for _ in range(20):
        if len(seen) >= 2:
            break
        await asyncio.sleep(0.02)
    assert len(seen) == 2
    assert seen[1]["process"] == "agent-Thunk"
    assert seen[1]["success"] == 1.0

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
