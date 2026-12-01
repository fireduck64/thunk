import json
import math
import os
from typing import Any, Callable, Dict, List, Optional
import httpx

from src.components.base import BaseComponent
from src.utils.config import load_config
from src.utils.image import downsize_image_bytes, encode_jpeg_data_url, save_image_atomic
from src.utils.metrics import MetricSpan

SCOUT_OPERATOR_MANUAL = """=== MOOREBOT SCOUT OPERATOR MANUAL ===
Overview:
- Physical Moorebot Scout omnidirectional (mecanum-wheel) mobile robot with onboard camera, forward ToF rangefinder, IMU, light sensor, battery telemetry, and autonomous charging dock.

1. Coordinate Frame & Velocity Clamps (`robot_move`):
- `vx` (m/s): Forward (`+`) / Backward (`-`), clamped to `[-0.47, +0.47]`.
- `vy` (m/s): Strafe Left (`+`) / Strafe Right (`-`), clamped to `[-0.20, +0.20]`.
- `vtheta` (rad/s): Turn Counter-Clockwise / Left (`+`) / Clockwise / Right (`-`), clamped to `[-2.90, +2.90]`.
- `duration_ms` (int, required): `1..5000` ms. Safety deadman automatically commands `[0, 0, 0]` as soon as `duration_ms` elapses or `robot_stop()` is called. Calling `robot_move` during an active move safely supersedes the prior move.

2. Critical Driving & Camera Rules:
- MINIMUM TURN SPEED: Pure rotation (`vx=0, vy=0`) below `|vtheta| < 1.5` rad/s can stall under the motor driver's minimum duty cycle. Use `|vtheta|` between `1.8` and `2.5` rad/s (e.g., `vtheta=2.0, duration_ms=500`) for crisp in-place turns.
- OBSTACLE CHECK: Always inspect `sensors.tof.range_m` (`0.03..2.0` m forward Time-of-Flight distance) before driving forward (`vx > 0`). Drive in short, bounded increments (`vx=0.15..0.25`, `duration_ms=400..1000`, `wait=True`).
- FRESH POST-MOVE FRAMES: Always call `robot_camera_snapshot(fresh=True)` after moving so you receive a newly captured frame after the robot stops rather than a buffered pre-move frame.
- SHARING PHOTOS: Every `robot_camera_snapshot` loads the frame into your visual context AND atomically saves it to library `'discord_file'` as `'scout_latest.jpg'` (shareable via `send_message(..., attachment_library='discord_file', attachment_path='scout_latest.jpg')` or copyable via `copy_to_workspace`).
- EMERGENCY HALT: Call `robot_stop()` at any time to immediately halt motion (`[0, 0, 0]`).

3. Battery & Autonomous Docking (`robot_dock`, `robot_dock_status`, `robot_dock_cancel`):
- Monitor `battery.percentage`, `battery.state` (`"charging"`, `"discharging"`, `"full"`), and `battery.externally_powered`.
- `robot_dock(mode="search")` (default): rotates to locate the dock chessboard target, aligns, turns 180°, and backs onto the charger. Use `mode="direct"` only when the dock target is already visible in frame.
- Hands off the wheel while docking: do NOT call `robot_move` during active docking so the Scout's onboard controller can drive freely.
- Poll `robot_dock_status()`: in-progress states are `"detect"`, `"align"`, `"back"`, `"redetect"` (`active=true`); terminal states are `"success"`, `"fail"`, `"inactive"`, `"cancel"` (`active=false`). Verify `docking.state == "success"` or `battery.externally_powered == true`. Call `robot_dock_cancel()` to abort docking.

4. Standard Sense-Think-Act Loop:
1) `robot_sensors()` -> check `battery.percentage` and `tof.range_m`.
2) `robot_camera_snapshot(fresh=True)` -> inspect surroundings visually.
3) `robot_move(...)` -> execute one short bounded move (`wait=True`) and check returned post-move `sensors`.
4) `robot_camera_snapshot(fresh=True)` -> confirm new view before the next move."""


class RobotComponent(BaseComponent):
    """
    Connects an agent thread to a physical Moorebot Scout mobile vision robot
    via its HTTP/REST ROS gateway (`robot-api.md`).
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        enabled: Optional[bool] = None,
        timeout_sec: Optional[float] = None,
        images_dir: Optional[str] = None,
        snapshot_filename: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        super().__init__()
        self.config = load_config()
        robot_cfg = self.config.get("robot", {})

        raw_url = (
            base_url
            if base_url is not None
            else (robot_cfg.get("base_url") or robot_cfg.get("api_url") or "")
        )
        self.base_url = str(raw_url).strip().rstrip("/")
        self.enabled = bool(
            enabled
            if enabled is not None
            else robot_cfg.get("enabled", bool(self.base_url))
        )
        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else robot_cfg.get("timeout_sec", 15.0)
        )
        self._transport = transport

        discord_cfg = self.config.get("discord", {})
        libs_cfg = self.config.get("file_reader", {}).get("libraries", {})
        resolved_images_dir = (
            images_dir
            if images_dir is not None
            else (
                robot_cfg.get("images_dir")
                or discord_cfg.get("files_dir")
                or discord_cfg.get("images_dir")
                or libs_cfg.get("discord_file")
                or libs_cfg.get("discord_images")
            )
        )
        self.images_dir = str(resolved_images_dir).strip() if resolved_images_dir else ""
        if self.images_dir:
            os.makedirs(self.images_dir, exist_ok=True)

        raw_snap = (
            snapshot_filename
            if snapshot_filename is not None
            else (robot_cfg.get("snapshot_filename") or "scout_latest.jpg")
        )
        clean_snap = os.path.basename(str(raw_snap).strip()) or "scout_latest.jpg"
        self.snapshot_filename = clean_snap

        if self.enabled and not self.base_url:
            print(
                "[Robot] Warning: [robot].enabled is true, but no base_url is configured. Robot tools will be disabled."
            )

    def _is_active(self) -> bool:
        return bool(self.enabled and self.base_url)

    def get_system_prompt_addition(self) -> str:
        if not self._is_active():
            return ""
        return (
            "--- PHYSICAL ROBOT (MOOREBOT SCOUT) ---\n"
            "You have control of a physical wheeled vision robot (Moorebot Scout) in the real world via the `robot_*` tools.\n"
            "IMPORTANT: Before driving or operating the robot in a session, call `robot_manual()` first to load the condensed "
            "Operator Manual (coordinate axes, minimum turn-speed duty threshold, ToF obstacle checks, fresh post-move camera snapshots, and docking)."
        )

    def get_tools(self) -> List[Callable]:
        if not self._is_active():
            return []
        return [
            self.robot_manual,
            self.robot_health,
            self.robot_status,
            self.robot_sensors,
            self.robot_camera_snapshot,
            self.robot_move,
            self.robot_stop,
            self.robot_dock,
            self.robot_dock_status,
            self.robot_dock_cancel,
            self.robot_ros_graph,
        ]

    def _agent_identity(self) -> tuple[str, str]:
        agent_obj = getattr(self, "agent", None)
        agent_name = getattr(agent_obj, "name", None) or self.config.get("agent", {}).get("name", "Thunk")
        thread_id = getattr(agent_obj, "thread_id", None) or "main"
        return str(agent_name), str(thread_id)

    def _make_client(self, timeout_sec: float) -> httpx.AsyncClient:
        kwargs: Dict[str, Any] = {"timeout": timeout_sec}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def _request_json(
        self,
        method: str,
        endpoint: str,
        metric_type: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        timeout_sec: Optional[float] = None,
    ) -> str:
        if not self._is_active():
            return "Error: Robot gateway base_url is not configured."

        agent_name, thread_id = self._agent_identity()
        url = f"{self.base_url}{endpoint}"
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.timeout_sec)

        with MetricSpan(
            operation="robot_call",
            agent=agent_name,
            thread=thread_id,
            component="robot",
            type=metric_type,
        ) as span:
            if json_body is not None:
                span.inc("request_bytes", len(json.dumps(json_body).encode("utf-8")))
            try:
                async with self._make_client(eff_timeout) as client:
                    response = await client.request(
                        method=method.upper(),
                        url=url,
                        json=json_body,
                        params=params,
                    )
                span.inc("response_bytes", len(response.content or b""))
                span.inc("status_code", int(response.status_code))

                parsed_json = None
                try:
                    parsed_json = response.json()
                except Exception:
                    parsed_json = None

                if response.status_code >= 400:
                    span.fail()
                    if isinstance(parsed_json, dict):
                        err_detail = parsed_json.get("error") or json.dumps(parsed_json)
                        return (
                            f"Error from robot gateway (HTTP {response.status_code} on {method.upper()} {endpoint}): "
                            f"{err_detail}\n{json.dumps(parsed_json, indent=2)}"
                        )
                    return (
                        f"Error from robot gateway (HTTP {response.status_code} on {method.upper()} {endpoint}): "
                        f"{(response.text or '').strip()}"
                    )

                if parsed_json is not None:
                    return json.dumps(parsed_json, indent=2)
                return (response.text or "").strip()
            except Exception as e:
                span.fail()
                return f"Error calling robot gateway ({method.upper()} {endpoint}): {str(e)}"

    def robot_manual(self) -> str:
        """
        Returns the condensed Moorebot Scout Operator Manual (coordinate axes, velocity clamps,
        minimum turn-speed threshold, obstacle safety, camera freshness, and autonomous docking).
        Call this before operating the robot.
        """
        return SCOUT_OPERATOR_MANUAL

    async def robot_health(self) -> str:
        """
        Lightweight readiness check (`GET /health`): checks whether ROS, motor controller,
        camera stream, and onboard sensors are connected.
        """
        return await self._request_json("GET", "/health", metric_type="health")

    async def robot_status(self) -> str:
        """
        Returns complete robot status (`GET /status`): safety limits, active motion state,
        docking state, latest camera frame metadata, and sensor readings.
        """
        return await self._request_json("GET", "/status", metric_type="status")

    async def robot_sensors(self) -> str:
        """
        Returns the latest onboard sensor readings (`GET /sensors`): forward Time-of-Flight
        distance (`tof.range_m`), IMU, light sensor, and battery percentage/charging state.
        """
        return await self._request_json("GET", "/sensors", metric_type="sensors")

    async def robot_camera_snapshot(self, fresh: bool = True, timeout_ms: int = 3000) -> str:
        """
        Captures a JPEG image from the Scout's front camera (`GET /camera/snapshot`), attaches it
        to your visual context for this turn, and saves it atomically as 'scout_latest.jpg' in 'discord_file'.

        Args:
            fresh: Wait for a newly captured frame after this request starts (default True; recommended after moving).
            timeout_ms: Maximum milliseconds to wait for a frame (100..15000, default 3000).
        """
        if not self._is_active():
            return "Error: Robot gateway base_url is not configured."

        try:
            clamped_timeout_ms = max(100, min(15000, int(timeout_ms)))
        except (TypeError, ValueError):
            return f"Error: timeout_ms must be an integer between 100 and 15000 (got {timeout_ms!r})."

        agent_name, thread_id = self._agent_identity()
        url = f"{self.base_url}/camera/snapshot"
        params = {
            "fresh": "true" if bool(fresh) else "false",
            "timeout_ms": str(clamped_timeout_ms),
        }
        eff_timeout = max(self.timeout_sec, (clamped_timeout_ms / 1000.0) + 5.0)

        with MetricSpan(
            operation="robot_call",
            agent=agent_name,
            thread=thread_id,
            component="robot",
            type="camera_snapshot",
        ) as span:
            try:
                async with self._make_client(eff_timeout) as client:
                    response = await client.get(url, params=params)
                raw_bytes = response.content or b""
                span.inc("response_bytes", len(raw_bytes))
                span.inc("status_code", int(response.status_code))

                if response.status_code >= 400:
                    span.fail()
                    try:
                        err_json = response.json()
                        detail = err_json.get("error") if isinstance(err_json, dict) else err_json
                    except Exception:
                        detail = (response.text or "").strip()
                    return f"Error capturing robot camera snapshot (HTTP {response.status_code}): {detail}"

                if not raw_bytes:
                    span.fail()
                    return "Error capturing robot camera snapshot: gateway returned empty image payload."

                preview_bytes, width, height = downsize_image_bytes(raw_bytes, max_edge=1024)
                data_url = encode_jpeg_data_url(preview_bytes)
                if getattr(self, "agent", None) is not None:
                    self.agent.pending_tool_images.append(data_url)

                saved_info = ""
                if self.images_dir:
                    dest_path = os.path.join(self.images_dir, self.snapshot_filename)
                    save_image_atomic(raw_bytes, dest_path)
                    saved_info = f", saved in library 'discord_file' as '{self.snapshot_filename}'"

                seq = response.headers.get("X-Frame-Sequence", "?")
                age_ms = response.headers.get("X-Frame-Age-Ms", "?")
                orig_w = response.headers.get("X-Frame-Width") or str(width)
                orig_h = response.headers.get("X-Frame-Height") or str(height)
                return (
                    f"Captured Scout camera snapshot (frame_seq={seq}, age_ms={age_ms}, "
                    f"source={orig_w}x{orig_h}px, preview={width}x{height}px, fresh={bool(fresh)}{saved_info}) "
                    "and loaded it into your visual context."
                )
            except Exception as e:
                span.fail()
                return f"Error capturing robot camera snapshot: {str(e)}"

    async def robot_move(
        self,
        duration_ms: int,
        vx: float = 0.0,
        vy: float = 0.0,
        vtheta: float = 0.0,
        wait: bool = True,
    ) -> str:
        """
        Executes a bounded velocity move (`POST /move`) and automatically stops when `duration_ms` elapses.

        Args:
            duration_ms: Move duration in milliseconds (1..5000).
            vx: Forward (+) / backward (-) velocity in m/s (clamped to -0.47..+0.47).
            vy: Strafe left (+) / right (-) velocity in m/s (clamped to -0.20..+0.20).
            vtheta: Turn CCW/left (+) / CW/right (-) in rad/s (clamped to -2.90..+2.90; use |vtheta| >= 1.8 for pure rotation).
            wait: Wait until motion completes and return post-move sensor readings (default True).
        """
        try:
            dur = int(duration_ms)
            vx_f = float(vx)
            vy_f = float(vy)
            vt_f = float(vtheta)
        except (TypeError, ValueError) as e:
            return f"Error: Invalid numeric argument to robot_move: {e}"

        if not (math.isfinite(vx_f) and math.isfinite(vy_f) and math.isfinite(vt_f)):
            return "Error: vx, vy, and vtheta must be finite numbers."
        if dur < 1 or dur > 5000:
            return "Error: duration_ms must be between 1 and 5000."

        body = {
            "vx": vx_f,
            "vy": vy_f,
            "vtheta": vt_f,
            "duration_ms": dur,
            "wait": bool(wait),
        }
        eff_timeout = max(self.timeout_sec, (dur / 1000.0) + 10.0)
        return await self._request_json(
            "POST",
            "/move",
            metric_type="move",
            json_body=body,
            timeout_sec=eff_timeout,
        )

    async def robot_stop(self) -> str:
        """
        Immediate emergency stop (`POST /stop`): cancels any active motion, commands `[0, 0, 0]`,
        and returns the latest sensor readings.
        """
        return await self._request_json("POST", "/stop", metric_type="stop")

    async def robot_dock(self, mode: str = "search") -> str:
        """
        Triggers autonomous return-to-charger (`POST /dock`). Do not send `robot_move` while docking.

        Args:
            mode: 'search' (default; actively rotates to find dock target) or 'direct' (when dock target is already visible).
        """
        clean_mode = (mode or "search").strip().lower()
        if clean_mode not in ("search", "direct"):
            return f"Error: mode must be 'search' or 'direct' (got {mode!r})."
        return await self._request_json(
            "POST",
            "/dock",
            metric_type="dock",
            json_body={"mode": clean_mode},
        )

    async def robot_dock_status(self) -> str:
        """
        Polls autonomous docking progress and battery/charging state (`GET /dock/status`).
        """
        return await self._request_json("GET", "/dock/status", metric_type="dock_status")

    async def robot_dock_cancel(self) -> str:
        """
        Aborts an active autonomous docking routine and stops the robot (`POST /dock/cancel`).
        """
        return await self._request_json("POST", "/dock/cancel", metric_type="dock_cancel")

    async def robot_ros_graph(self) -> str:
        """
        Diagnostic check (`GET /ros/graph`): lists active Scout ROS topics and services.
        """
        return await self._request_json("GET", "/ros/graph", metric_type="ros_graph")
