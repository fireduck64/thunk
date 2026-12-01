import io
import json
import os
import httpx
import pytest
from PIL import Image, ImageDraw

from src.components.robot import RobotComponent
from src.core.agent import AgentCore
from src.main import _register_thread_components


def _make_hd_jpeg_bytes(width: int = 1920, height: int = 1080, color=(35, 90, 170)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(im)
    draw.rectangle((200, 200, width - 200, height - 200), outline=(255, 220, 60), width=12)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def test_robot_disabled_and_manual_contents(tmp_path):
    disabled = RobotComponent(base_url="http://ogog.1209k.com:8737", enabled=False, images_dir=str(tmp_path))
    assert disabled.get_system_prompt_addition() == ""
    assert disabled.get_tools() == []

    no_url = RobotComponent(base_url="", enabled=True, images_dir=str(tmp_path))
    assert no_url.get_system_prompt_addition() == ""
    assert no_url.get_tools() == []

    active = RobotComponent(base_url="http://ogog.1209k.com:8737", enabled=True, images_dir=str(tmp_path))
    sys_prompt = active.get_system_prompt_addition()
    assert "robot_manual()" in sys_prompt
    assert len(active.get_tools()) == 11

    manual = active.robot_manual()
    assert "-0.47" in manual and "+0.47" in manual
    assert "-0.20" in manual and "+0.20" in manual
    assert "1.8" in manual and "2.5" in manual
    assert "tof.range_m" in manual
    assert "scout_latest.jpg" in manual
    assert "robot_dock_status" in manual


@pytest.mark.asyncio
async def test_robot_all_endpoints_rolling_snapshot_and_error_handling(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    hd_frame_1 = _make_hd_jpeg_bytes(1920, 1080, color=(20, 80, 160))
    hd_frame_2 = _make_hd_jpeg_bytes(1280, 720, color=(160, 50, 40))

    requests_seen = []
    snap_counter = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        requests_seen.append((request.method, request.url.path, dict(request.url.params), body))

        p = request.url.path
        if request.method == "GET" and p == "/health":
            return httpx.Response(
                200,
                json={"ok": True, "ros_ok": True, "motor_connected": True, "camera_frames_received": 42},
            )
        if request.method == "GET" and p == "/status":
            return httpx.Response(
                200,
                json={"ok": True, "motion": {"moving": False}, "docking": {"state": "idle"}},
            )
        if request.method == "GET" and p == "/sensors":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "sensors": {
                        "tof": {"range_m": 0.85},
                        "battery": {"percentage": 88, "state": "discharging", "externally_powered": False},
                    },
                },
            )
        if request.method == "GET" and p == "/camera/snapshot":
            if request.url.params.get("timeout_ms") == "100":
                return httpx.Response(504, json={"ok": False, "error": "timed out waiting for fresh camera frame"})
            snap_counter["n"] += 1
            frame = hd_frame_1 if snap_counter["n"] == 1 else hd_frame_2
            w, h = ("1920", "1080") if snap_counter["n"] == 1 else ("1280", "720")
            return httpx.Response(
                200,
                content=frame,
                headers={
                    "Content-Type": "image/jpeg",
                    "X-Frame-Sequence": str(100 + snap_counter["n"]),
                    "X-Frame-Age-Ms": "7",
                    "X-Frame-Width": w,
                    "X-Frame-Height": h,
                },
            )
        if request.method == "POST" and p == "/move":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "applied": {"vx": body["vx"], "vy": body["vy"], "vtheta": body["vtheta"]},
                    "duration_ms": body["duration_ms"],
                    "elapsed_ms": body["duration_ms"] + 2,
                    "waited": body["wait"],
                    "interrupted": False,
                    "sensors": {"tof": {"range_m": 0.62}},
                },
            )
        if request.method == "POST" and p == "/stop":
            return httpx.Response(200, json={"ok": True, "was_moving": True, "sensors": {}})
        if request.method == "POST" and p == "/dock":
            return httpx.Response(
                200,
                json={"ok": True, "mode": body["mode"], "docking": {"active": True, "state": "detect"}},
            )
        if request.method == "GET" and p == "/dock/status":
            return httpx.Response(
                200,
                json={"ok": True, "docking": {"active": False, "state": "success"}, "battery": {"state": "charging"}},
            )
        if request.method == "POST" and p == "/dock/cancel":
            return httpx.Response(200, json={"ok": True, "cancelled": True})
        if request.method == "GET" and p == "/ros/graph":
            return httpx.Response(200, json={"ok": True, "topics": ["/cmd_vel", "/CoreNode/going_home_status"]})
        return httpx.Response(404, json={"ok": False, "error": "not found"})

    transport = httpx.MockTransport(_handler)
    comp = RobotComponent(
        base_url="http://ogog.1209k.com:8737/",
        enabled=True,
        images_dir=str(images_dir),
        transport=transport,
    )
    agent = AgentCore(thread_id="social")
    agent.register_component(comp)
    agent._build_tools()

    # 1. Read-only telemetry & status tools
    assert json.loads(await agent.execute_tool("robot_health", "{}"))["motor_connected"] is True
    assert json.loads(await agent.execute_tool("robot_status", "{}"))["docking"]["state"] == "idle"
    assert json.loads(await agent.execute_tool("robot_sensors", "{}"))["sensors"]["tof"]["range_m"] == 0.85
    assert "/cmd_vel" in json.loads(await agent.execute_tool("robot_ros_graph", "{}"))["topics"]

    # 2. Camera snapshot -> downsized preview into pending_tool_images + full HD rolling scout_latest.jpg on disk
    snap1 = await agent.execute_tool("robot_camera_snapshot", json.dumps({"fresh": True, "timeout_ms": 3000}))
    assert "frame_seq=101" in snap1
    assert "source=1920x1080px" in snap1
    assert "preview=1024x576px" in snap1
    assert "saved in library 'discord_file' as 'scout_latest.jpg'" in snap1
    assert len(agent.pending_tool_images) == 1
    assert agent.pending_tool_images[0].startswith("data:image/jpeg;base64,")
    assert (images_dir / "scout_latest.jpg").read_bytes() == hd_frame_1

    # Second snapshot atomically overwrites scout_latest.jpg without accumulating extra files
    agent.pending_tool_images.clear()
    snap2 = await comp.robot_camera_snapshot(fresh=False, timeout_ms=2500)
    assert "frame_seq=102" in snap2
    assert "fresh=False" in snap2
    assert os.listdir(images_dir) == ["scout_latest.jpg"]
    assert (images_dir / "scout_latest.jpg").read_bytes() == hd_frame_2

    # Gateway 504 timeout error surfaced cleanly
    snap_err = await comp.robot_camera_snapshot(fresh=True, timeout_ms=50)  # clamps to 100 -> 504 mock
    assert "HTTP 504" in snap_err and "timed out" in snap_err

    # 3. Motion & validation
    assert "between 1 and 5000" in await comp.robot_move(duration_ms=0, vx=0.2)
    assert "between 1 and 5000" in await comp.robot_move(duration_ms=6000, vx=0.2)
    assert "finite" in await comp.robot_move(duration_ms=500, vx=float("nan"))

    move_res = json.loads(
        await agent.execute_tool(
            "robot_move",
            json.dumps({"vx": 0.2, "vtheta": 2.0, "duration_ms": 600}),
        )
    )
    assert move_res["ok"] is True
    assert move_res["applied"]["vtheta"] == 2.0
    assert json.loads(await agent.execute_tool("robot_stop", "{}"))["was_moving"] is True

    # 4. Docking lifecycle & mode validation
    assert "Error" in await comp.robot_dock(mode="orbit")
    assert json.loads(await agent.execute_tool("robot_dock", json.dumps({"mode": "search"})))["docking"]["state"] == "detect"
    assert json.loads(await agent.execute_tool("robot_dock_status", "{}"))["docking"]["state"] == "success"
    assert json.loads(await agent.execute_tool("robot_dock_cancel", "{}"))["cancelled"] is True


def test_robot_registered_only_on_social_thread(tmp_path):
    """Verifies main.py attaches RobotComponent to social (when listed) and NOT to mind."""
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
        "robot": {"enabled": True, "base_url": "http://ogog.1209k.com:8737"},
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
            enabled_components=["robot"],
        )
        _register_thread_components(
            mind,
            cfg,
            thread_id="mind",
            shared_tokenizer=tok,
            shared_log_file=log_file,
            enabled_components=[],
        )

        assert any(isinstance(c, RobotComponent) for c in social.components)
        assert not any(isinstance(c, RobotComponent) for c in mind.components)
    finally:
        for a in (social, mind):
            for c in a.components:
                if isinstance(c, TieredMemoryComponent):
                    c._lock_file.close()
