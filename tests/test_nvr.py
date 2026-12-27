import io
import json
import os
import httpx
import pytest
from PIL import Image, ImageDraw

from src.components.nvr import NVRComponent
from src.core.agent import AgentCore
from src.main import _register_thread_components


def _make_jpeg_bytes(width: int = 1280, height: int = 720, color=(45, 95, 150)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(im)
    draw.rectangle((100, 100, width - 100, height - 100), outline=(240, 200, 60), width=8)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_nvr_disabled_placeholder_and_per_thread_rolling_filenames(tmp_path, monkeypatch):
    monkeypatch.delenv("NVR_BASE_URL", raising=False)
    monkeypatch.delenv("NVR_API_TOKEN", raising=False)

    disabled = NVRComponent(
        base_url="http://nvr.test.local:27271",
        api_token="test-secret-token",
        enabled=False,
        images_dir=str(tmp_path),
    )
    assert disabled.get_system_prompt_addition() == ""
    assert disabled.get_tools() == []

    missing_token = NVRComponent(
        base_url="http://nvr.test.local:27271",
        api_token="",
        enabled=True,
        images_dir=str(tmp_path),
    )
    assert missing_token.get_system_prompt_addition() == ""
    assert missing_token.get_tools() == []

    # Per-thread rolling filenames keep `social` and `mind` from clobbering each other's snapshot
    social_nvr = NVRComponent(
        thread_id="social",
        base_url="http://nvr.test.local:27271",
        api_token="test-secret-token",
        enabled=True,
        images_dir=str(tmp_path),
    )
    mind_nvr = NVRComponent(
        thread_id="mind",
        base_url="http://nvr.test.local:27271",
        api_token="test-secret-token",
        enabled=True,
        images_dir=str(tmp_path),
    )
    assert social_nvr.snapshot_filename == "nvr_latest.jpg"
    assert mind_nvr.snapshot_filename == "nvr_mind_latest.jpg"
    assert [t.__name__ for t in social_nvr.get_tools()] == ["nvr_list_cameras", "nvr_get_image"]
    assert "nvr_mind_latest.jpg" in mind_nvr.get_system_prompt_addition()


@pytest.mark.asyncio
async def test_nvr_list_cameras_live_and_historical_snapshots_and_errors(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    live_jpg = _make_jpeg_bytes(1920, 1080, color=(30, 120, 80))
    hist_jpg = _make_jpeg_bytes(1280, 720, color=(140, 70, 40))

    seen = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params), request.headers.get("Authorization")))
        if request.headers.get("Authorization") != "Bearer unit-test-bearer":
            return httpx.Response(401, json={"error": "Missing or invalid token", "code": "UNAUTHORIZED"})

        if request.method == "GET" and request.url.path == "/api/v1/cameras":
            cams = [
                {
                    "camera": "Home.Driveway",
                    "id": "cam_1",
                    "site": "Home",
                    "name": "Driveway",
                    "online": True,
                    "state": "CONNECTED",
                    "supports_historical": True,
                    "first_timestamp_ms": 1798000000000,
                    "last_timestamp_ms": 1798399800000,
                    "first_timestamp": "2026-12-22T20:26:40Z",
                    "last_timestamp": "2026-12-27T19:30:00Z",
                },
                {
                    "camera": "Cabin.Carport",
                    "id": "cam_2",
                    "site": "Cabin",
                    "name": "Carport",
                    "online": True,
                    "state": "CONNECTED",
                    "supports_historical": True,
                    "first_timestamp": "2026-11-01T00:00:00Z",
                    "last_timestamp": "2026-12-27T19:30:00Z",
                },
            ]
            site_filter = (request.url.params.get("site") or "").lower()
            if site_filter:
                cams = [c for c in cams if c["site"].lower() == site_filter]
            return httpx.Response(200, json={"cameras": cams})

        if request.method == "GET" and request.url.path == "/api/v1/snapshot":
            cam = request.url.params.get("camera")
            ts = request.url.params.get("ts")

            if cam == "Driveway":
                return httpx.Response(
                    409,
                    json={
                        "error": "Camera 'Driveway' exists on multiple sites; use '<site>.<camera>'",
                        "code": "AMBIGUOUS_CAMERA",
                        "matching_cameras": ["Home.Driveway", "Cabin.Driveway"],
                        "matching_sites": ["Home", "Cabin"],
                    },
                )
            if cam == "Cabin Carport":
                # Simulate strict canonical dot requirement to test automatic space->dot fallback!
                return httpx.Response(
                    404,
                    json={"error": "Camera 'Cabin Carport' not found", "code": "CAMERA_NOT_FOUND"},
                )
            if cam not in ("Home.Driveway", "Cabin.Carport"):
                return httpx.Response(
                    404,
                    json={"error": f"Camera '{cam}' not found", "code": "CAMERA_NOT_FOUND"},
                )
            if ts == "1999-01-01T00:00:00Z":
                return httpx.Response(
                    404,
                    json={"error": "No recording at requested timestamp", "code": "NO_RECORDING"},
                )

            is_hist = bool(ts)
            return httpx.Response(
                200,
                content=hist_jpg if is_hist else live_jpg,
                headers={
                    "Content-Type": "image/jpeg",
                    "X-Camera": cam,
                    "X-Snapshot-Source": "historical" if is_hist else "live",
                    "X-Snapshot-Timestamp": "1798399800000",
                },
            )

        return httpx.Response(404, json={"error": "Not found", "code": "NOT_FOUND"})

    comp = NVRComponent(
        thread_id="social",
        base_url="http://nvr.test.local:27271/",
        api_token="unit-test-bearer",
        enabled=True,
        images_dir=str(images_dir),
        transport=httpx.MockTransport(_handler),
    )
    agent = AgentCore(thread_id="social")
    agent.register_component(comp)
    agent._build_tools()

    # 1. List cameras (all + filtered by site + refresh)
    all_cams = json.loads(await agent.execute_tool("nvr_list_cameras", "{}"))
    assert all_cams["count"] == 2
    assert all_cams["cameras"][0]["camera"] == "Home.Driveway"

    cabin_cams = json.loads(
        await agent.execute_tool("nvr_list_cameras", json.dumps({"site": "Cabin", "refresh": True}))
    )
    assert cabin_cams["count"] == 1
    assert cabin_cams["cameras"][0]["camera"] == "Cabin.Carport"
    assert seen[-1][2] == {"site": "Cabin", "refresh": "true"}

    # 2. Live snapshot (omitted timestamp) -> vision context + rolling nvr_latest.jpg
    live_out = await agent.execute_tool("nvr_get_image", json.dumps({"camera": "Home.Driveway"}))
    assert "Captured NVR snapshot from 'Home.Driveway'" in live_out
    assert "source=live" in live_out
    assert "2026-12-27T19:30:00.000Z" in live_out
    assert "saved in library 'discord_file' as 'nvr_latest.jpg'" in live_out
    assert len(agent.pending_tool_images) == 1
    assert (images_dir / "nvr_latest.jpg").read_bytes() == live_jpg
    agent.pending_tool_images.clear()

    # 3. Historical snapshot using `ts` parameter alias + space-separated `<site> <camera>` auto-fallback!
    hist_out = await agent.execute_tool(
        "nvr_get_image",
        json.dumps({"camera": "Cabin Carport", "ts": "2026-12-27T19:30:00Z", "high_quality": True}),
    )
    assert "Captured NVR snapshot from 'Cabin.Carport'" in hist_out
    assert "source=historical" in hist_out
    assert "high_quality=True" in hist_out
    assert len(agent.pending_tool_images) == 1
    assert os.listdir(images_dir) == ["nvr_latest.jpg"]
    assert (images_dir / "nvr_latest.jpg").read_bytes() == hist_jpg

    # 4. Structured error recovery messages (409 AMBIGUOUS_CAMERA & 404 NO_RECORDING)
    ambig_err = await agent.execute_tool("nvr_get_image", json.dumps({"camera": "Driveway"}))
    assert "HTTP 409 [AMBIGUOUS_CAMERA]" in ambig_err
    assert "matching_cameras=['Home.Driveway', 'Cabin.Driveway']" in ambig_err

    norec_err = await agent.execute_tool(
        "nvr_get_image",
        json.dumps({"camera": "Home.Driveway", "timestamp": "1999-01-01T00:00:00Z"}),
    )
    assert "HTTP 404 [NO_RECORDING]" in norec_err


def test_nvr_registered_on_both_mind_and_social_threads(tmp_path):
    """Verifies main.py registers NVRComponent on BOTH mind and social threads with isolated rolling filenames."""
    from src.components.tiered import TieredMemoryComponent

    class FastTok:
        def encode(self, t):
            return (t or "").split()

        def decode(self, toks):
            return " ".join(toks)

    cfg = {
        "agent": {"name": "Thunk"},
        "directives": {"file_path": "data/test/directives.md"},
        "llm": {"api_url": "http://localhost:11434/v1", "api_key": "test", "model_name": "gemma4:31b"},
        "subconscious": {"mode": "standard", "api_url": "http://localhost:11434/v1", "api_key": "test"},
        "memory": {"db_path": str(tmp_path / "mem.db")},
        "logging": {"log_dir": str(tmp_path / "logs")},
        "nvr": {
            "enabled": True,
            "base_url": "http://nvr.test.local:27271",
            "api_token": "unit-test-token",
        },
    }

    social = AgentCore(thread_id="social")
    mind = AgentCore(thread_id="mind")
    tok = FastTok()
    log_file = str(tmp_path / "logs" / "session.jsonl")

    try:
        _register_thread_components(
            social,
            cfg,
            thread_id="social",
            shared_tokenizer=tok,
            shared_log_file=log_file,
            enabled_components=["nvr"],
        )
        _register_thread_components(
            mind,
            cfg,
            thread_id="mind",
            shared_tokenizer=tok,
            shared_log_file=log_file,
            enabled_components=["nvr"],
        )

        social_nvrs = [c for c in social.components if isinstance(c, NVRComponent)]
        mind_nvrs = [c for c in mind.components if isinstance(c, NVRComponent)]
        assert len(social_nvrs) == 1
        assert len(mind_nvrs) == 1
        assert social_nvrs[0].snapshot_filename == "nvr_latest.jpg"
        assert mind_nvrs[0].snapshot_filename == "nvr_mind_latest.jpg"
    finally:
        for a in (social, mind):
            for c in a.components:
                if isinstance(c, TieredMemoryComponent):
                    c._lock_file.close()
