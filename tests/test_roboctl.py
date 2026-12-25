import io
import json
import os
import httpx
import pytest
from PIL import Image, ImageDraw

from src.components.roboctl import RoboctlComponent
from src.components.robot import RobotComponent
from src.core.agent import AgentCore
from src.core.gemini_client import GeminiOpenAIClientAdapter
from src.main import _register_thread_components
from src.utils.schema import function_to_schema


def _make_jpeg_bytes(width: int = 1280, height: int = 720, color=(40, 110, 185)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(im)
    draw.rectangle((120, 100, width - 120, height - 100), outline=(255, 210, 50), width=10)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_png_bytes(width: int = 800, height: int = 640, color=(235, 238, 242, 255)) -> bytes:
    im = Image.new("RGBA", (width, height), color)
    draw = ImageDraw.Draw(im)
    draw.ellipse((380, 300, 420, 340), fill=(220, 45, 45, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_roboctl_dispatcher_pair_schema_help_and_mutual_exclusion(tmp_path):
    disabled = RoboctlComponent(base_url="http://10.3.1.10:8192", enabled=False, images_dir=str(tmp_path))
    assert disabled.get_system_prompt_addition() == ""
    assert disabled.get_tools() == []

    no_url = RoboctlComponent(base_url="", enabled=True, images_dir=str(tmp_path))
    assert no_url.get_system_prompt_addition() == ""
    assert no_url.get_tools() == []

    active = RoboctlComponent(base_url="http://10.3.1.10:8192", enabled=True, images_dir=str(tmp_path))
    sys_prompt = active.get_system_prompt_addition()
    assert "robot_help" in sys_prompt and "robot_exec" in sys_prompt

    tools = active.get_tools()
    assert [t.__name__ for t in tools] == ["robot_help", "robot_exec"]

    # Verify JSON schema keeps prompt minimal (2 tools) and allows arbitrary keys inside `params`
    schemas = [function_to_schema(t) for t in tools]
    exec_schema = schemas[1]["function"]["parameters"]
    assert exec_schema["required"] == ["action"]
    assert exec_schema["properties"]["params"]["type"] == "object"
    assert exec_schema["properties"]["params"]["additionalProperties"] is True

    # Verify Gemini Boost tool conversion succeeds cleanly
    gemini_tools = GeminiOpenAIClientAdapter._convert_tools(schemas)
    assert len(gemini_tools[0].function_declarations) == 2

    # Verify robot_help() overview, category lookup, action lookup, and unknown topic fallback
    full_help = active.robot_help()
    for cat in ("core", "camera", "motion", "navigation", "places", "arm"):
        assert f"[Category: {cat}]" in full_help
    assert "jetrover_camera_latest.jpg" in full_help
    assert "jetrover_map_latest.png" in full_help

    arm_help = active.robot_help("arm")
    assert "arm_preset" in arm_help and "arm_gripper" in arm_help
    assert "[Category: places]" not in arm_help

    nav_action_help = active.robot_help("navigate")
    assert "Action 'navigate' belongs to category 'navigation'" in nav_action_help

    bad_help = active.robot_help("hyperdrive")
    assert "Unknown robot_help topic" in bad_help

    # Mutual exclusion between RobotComponent and RoboctlComponent on the same AgentCore thread
    agent = AgentCore(thread_id="social")
    agent.register_component(active)
    with pytest.raises(ValueError, match="mutually exclusive"):
        agent.register_component(RobotComponent(base_url="http://ogog.1209k.com:8737", enabled=True))


@pytest.mark.asyncio
async def test_roboctl_all_20_actions_visual_snapshots_param_coercion_and_errors(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    cam_jpg = _make_jpeg_bytes(1280, 720)
    map_png = _make_png_bytes(800, 640)

    seen = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        m, p = request.method, request.url.path

        if m == "GET" and p == "/health":
            return httpx.Response(200, json={"status": "ok", "backend": "mock", "ros_connected": True})
        if m == "GET" and p == "/status":
            return httpx.Response(200, json={"backend": "mock", "map_available": True, "places_count": 2})
        if m == "GET" and p == "/sensors":
            return httpx.Response(200, json={"battery": {"percentage": 95.0}, "pose": {"x": 1.0, "y": -0.5, "yaw": 0.2}})
        if m == "GET" and p == "/ros/graph":
            return httpx.Response(200, json={"backend": "mock", "topics": [{"name": "/scan", "types": ["LaserScan"]}]})
        if m == "GET" and p == "/camera/snapshot":
            return httpx.Response(
                200,
                content=cam_jpg,
                headers={
                    "Content-Type": "image/jpeg",
                    "X-Frame-Sequence": "42",
                    "X-Frame-Age-Ms": "12",
                    "X-Frame-Width": "1280",
                    "X-Frame-Height": "720",
                    "X-Depth-Center-M": "1.640",
                },
            )
        if m == "GET" and p == "/camera/depth":
            return httpx.Response(200, json={"available": True, "center_m": 1.64, "min_m": 0.8, "max_m": 3.4})
        if m == "POST" and p == "/move":
            return httpx.Response(200, json={"accepted": True, "commanded": body, "completed": True, "stopped_reason": "duration_elapsed"})
        if m == "POST" and p == "/stop":
            return httpx.Response(200, json={"stopped": True, "canceled_navigation": True})
        if m == "GET" and p == "/map":
            return httpx.Response(200, json={"available": True, "width": 160, "height": 120, "resolution_m": 0.05})
        if m == "GET" and p == "/map/image":
            return httpx.Response(
                200,
                content=map_png,
                headers={
                    "Content-Type": "image/png",
                    "X-Image-Width": "800",
                    "X-Image-Height": "640",
                    "X-Map-Bounds": "-4.0000,4.0000,-3.0000,3.0000",
                    "X-Map-Resolution-M": "0.0500",
                    "X-Plot-Box": "60,30,770,580",
                },
            )
        if m == "POST" and p == "/navigate":
            if body.get("place") == "atlantis":
                return httpx.Response(404, json={"detail": "Unknown place 'atlantis'."})
            return httpx.Response(200, json={"state": "navigating", "active": True, "goal": body})
        if m == "GET" and p == "/navigate/status":
            return httpx.Response(200, json={"state": "succeeded", "active": False, "distance_remaining_m": 0.02})
        if m == "POST" and p == "/navigate/cancel":
            return httpx.Response(200, json={"state": "canceled", "active": False})
        if m == "GET" and p == "/places":
            return httpx.Response(200, json={"places": [{"name": "desk", "x": 1.5, "y": 0.4, "yaw": 0.0}]})
        if m == "POST" and p == "/places":
            return httpx.Response(200, json={"name": body["name"], "x": body.get("x", 1.0), "y": body.get("y", -0.5)})
        if m == "DELETE" and p.startswith("/places/"):
            assert request.url.raw_path == b"/places/reading%20nook"
            return httpx.Response(200, json={"deleted": True, "name": p.split("/places/", 1)[1]})
        if m == "GET" and p == "/arm/status":
            return httpx.Response(200, json={"available": True, "active_preset": "home", "gripper": 0.5})
        if m == "POST" and p == "/arm/preset":
            return httpx.Response(200, json={"available": True, "active_preset": body["name"]})
        if m == "POST" and p == "/arm/joints":
            return httpx.Response(200, json={"available": True, "joints_deg": body["joints_deg"]})
        if m == "POST" and p == "/arm/pose":
            return httpx.Response(200, json={"available": True, "pose_m": body})
        if m == "POST" and p == "/arm/gripper":
            return httpx.Response(200, json={"available": True, "gripper": 1.0 if body.get("action") == "open" else body.get("position", 0.0)})
        return httpx.Response(404, json={"detail": "Not found"})

    comp = RoboctlComponent(
        base_url="http://10.3.1.10:8192/",
        enabled=True,
        images_dir=str(images_dir),
        transport=httpx.MockTransport(_handler),
    )
    agent = AgentCore(thread_id="social")
    agent.register_component(comp)
    agent._build_tools()

    # 1. Core endpoints (including zero-arg `params` omitted)
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "health"})))["backend"] == "mock"
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "status"})))["places_count"] == 2
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "sensors"})))["battery"]["percentage"] == 95.0
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "ros/graph"})))["topics"][0]["name"] == "/scan"

    # 2. Camera snapshot + depth (slash alias + rolling file + vision context)
    snap_out = await agent.execute_tool(
        "robot_exec",
        json.dumps({"action": "/camera/snapshot", "params": {"fresh": True, "max_width": 1280}}),
    )
    assert "frame_seq=42" in snap_out
    assert "depth_center_m=1.640" in snap_out
    assert "saved in library 'discord_file' as 'jetrover_camera_latest.jpg'" in snap_out
    assert len(agent.pending_tool_images) == 1
    assert (images_dir / "jetrover_camera_latest.jpg").read_bytes() == cam_jpg
    agent.pending_tool_images.clear()

    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "camera_depth"})))["center_m"] == 1.64

    # 3. Motion (also test flattened top-level args without nesting under `params`!)
    move_flat = json.loads(
        await agent.execute_tool(
            "robot_exec",
            json.dumps({"action": "move", "vx": 0.2, "vtheta": 0.5, "duration_ms": 600}),
        )
    )
    assert move_flat["accepted"] is True
    assert move_flat["commanded"]["vx"] == 0.2
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "stop"})))["stopped"] is True

    # 4. Map, SLAM map PNG into vision context, and Nav2 lifecycle
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "map"})))["width"] == 160
    map_out = await agent.execute_tool("robot_exec", json.dumps({"action": "map_image", "params": {"width": 800}}))
    assert "bounds_m=[min_x,max_x,min_y,max_y]=-4.0000,4.0000,-3.0000,3.0000" in map_out
    assert "saved in library 'discord_file' as 'jetrover_map_latest.png'" in map_out
    assert len(agent.pending_tool_images) == 1
    assert (images_dir / "jetrover_map_latest.png").read_bytes() == map_png
    agent.pending_tool_images.clear()

    # Stringified JSON `params` coercion + FastAPI 404 `detail` extraction
    nav_ok = json.loads(
        await agent.execute_tool(
            "robot_exec",
            json.dumps({"action": "navigate", "params": '{"place": "desk"}'}),
        )
    )
    assert nav_ok["state"] == "navigating"
    nav_404 = await agent.execute_tool("robot_exec", json.dumps({"action": "navigate", "params": {"place": "atlantis"}}))
    assert "HTTP 404" in nav_404 and "Unknown place 'atlantis'." in nav_404

    assert "requires either `place`" in await comp.robot_exec("navigate", {})
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "navigate_status"})))["state"] == "succeeded"
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "navigate_cancel"})))["state"] == "canceled"

    # 5. Places (including URL-encoded name on DELETE)
    assert len(json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "places_list"})))["places"]) == 1
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "place_save", "params": {"name": "reading nook"}})))["name"] == "reading nook"
    del_res = json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "place_delete", "params": {"name": "reading nook"}})))
    assert del_res == {"deleted": True, "name": "reading nook"}

    # 6. 6-DOF Arm & Gripper
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "arm_status"})))["active_preset"] == "home"
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "arm_preset", "params": {"name": "ready"}})))["active_preset"] == "ready"
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "arm_joints", "params": {"joints_deg": {"joint1": 30.0}}})))["joints_deg"]["joint1"] == 30.0
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "arm_pose", "params": {"x": 0.18, "y": 0.0, "z": 0.14}})))["pose_m"]["x"] == 0.18
    assert json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "arm_gripper", "params": {"action": "open"}})))["gripper"] == 1.0

    # Unknown action returns helpful guidance
    unknown = await agent.execute_tool("robot_exec", json.dumps({"action": "self_destruct"}))
    assert "Unknown robot action" in unknown and "robot_help()" in unknown


def test_roboctl_registered_only_on_social_thread(tmp_path):
    """Verifies main.py attaches RoboctlComponent to social and NEVER to mind (even if mistakenly requested)."""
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
        "robot": {"enabled": False, "base_url": "http://ogog.1209k.com:8737"},
        "roboctl": {"enabled": True, "base_url": "http://10.3.1.10:8192"},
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
            enabled_components=["roboctl"],
        )
        _register_thread_components(
            mind,
            cfg,
            thread_id="mind",
            shared_tokenizer=tok,
            shared_log_file=log_file,
            enabled_components=["roboctl"],
        )

        assert any(isinstance(c, RoboctlComponent) for c in social.components)
        assert not any(isinstance(c, RobotComponent) for c in social.components)
        assert not any(isinstance(c, RoboctlComponent) for c in mind.components)
    finally:
        for a in (social, mind):
            for c in a.components:
                if isinstance(c, TieredMemoryComponent):
                    c._lock_file.close()


@pytest.mark.asyncio
async def test_roboctl_live_mock_gateway_smoke(tmp_path):
    """Non-destructive read-only smoke test against http://10.3.1.10:8192 (auto-skips if unreachable)."""
    base_url = "http://10.3.1.10:8192"
    try:
        r = httpx.get(f"{base_url}/health", timeout=1.5)
        r.raise_for_status()
    except Exception as exc:
        pytest.skip(f"Mock roboctl gateway at {base_url} not reachable: {exc}")

    comp = RoboctlComponent(base_url=base_url, enabled=True, images_dir=str(tmp_path))
    agent = AgentCore(thread_id="social")
    agent.register_component(comp)
    agent._build_tools()

    status = json.loads(await agent.execute_tool("robot_exec", json.dumps({"action": "status"})))
    assert "health" in status and "sensors" in status

    snap_msg = await agent.execute_tool("robot_exec", json.dumps({"action": "camera_snapshot"}))
    assert "Captured JetRover camera snapshot" in snap_msg
    assert (tmp_path / "jetrover_camera_latest.jpg").exists()

    map_msg = await agent.execute_tool("robot_exec", json.dumps({"action": "map_image"}))
    assert "Rendered JetRover SLAM map image" in map_msg
    assert (tmp_path / "jetrover_map_latest.png").exists()
    assert len(agent.pending_tool_images) == 2
