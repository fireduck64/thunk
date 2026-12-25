import json
import math
import os
import re
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from src.components.base import BaseComponent
from src.utils.config import load_config
from src.utils.image import downsize_image_bytes, encode_jpeg_data_url, save_image_atomic
from src.utils.metrics import MetricSpan


ROBOCTL_OVERVIEW_HEADER = """=== ROBOCTL — HIWONDER JETROVER ROS 2 OPERATOR GUIDE ===
Hardware & Backend:
- Hiwonder JetRover Ultimate running ROS 2 Humble (`roboctl` HTTP/REST gateway): Mecanum omnidirectional chassis, 360° LiDAR, RGB-D 3D depth camera, SLAM occupancy map + Nav2 autonomous navigation, persistent named places, and 6-DOF robotic arm (5 joints + gripper).
- Note: Check `robot_exec("status")` (`backend` field) to see whether you are currently connected to `"mock"` (2D virtual test room) or `"ros2"` (live physical hardware on Raspberry Pi 5).

Coordinate Frames & Units:
- World / Map frame (`map`): Right-handed 2D meters (`x`, `y`) and radians (`yaw`, CCW positive; `0` = `+X`, `+pi/2` = `+Y`).
- Robot body frame (`base_footprint`):
  * `vx` (m/s): Forward (`+`) / Backward (`-`), clamped to `limits.max_vx_mps` (`±0.35` m/s).
  * `vy` (m/s): Strafe Left (`+`) / Strafe Right (`-`), clamped to `limits.max_vy_mps` (`±0.25` m/s).
  * `vtheta` (rad/s): Rotate CCW/Left (`+`) / CW/Right (`-`), clamped to `limits.max_vtheta_rps` (`±1.80` rad/s).
- LiDAR sectors: Robot frame (`0°` = front, `+90°` = left, `-90°` = right, `±180°` = rear), distances in meters.
- Arm: `joint1` (base pan `[-120..120]°`), `joint2` (shoulder `[-90..90]°`), `joint3` (elbow `[-110..110]°`), `joint4` (wrist pitch `[-90..90]°`), `joint5` (wrist roll `[-120..120]°`). Gripper: `0.0` (closed) .. `1.0` (open). Presets: `home`, `stow`, `ready`, `look_down`.

Recommended Sense -> Map -> Navigate -> Act Loop:
1) `robot_exec("status")` — check `backend`, `health`, battery, current `pose`, and `limits`.
2) `robot_exec("map_image")` — render the annotated SLAM floorplan PNG into your vision context (shows meter grid axes, red robot circle + yellow heading arrow, green place pins, and active blue Nav2 path) and save `'jetrover_map_latest.png'` in library `'discord_file'`.
3) `robot_exec("navigate", {"place": "desk"})` or `robot_exec("navigate", {"x": 1.6, "y": 0.5, "yaw": 0.0})` — let Nav2 plan around obstacles; poll `robot_exec("navigate_status")` until `active == false` (or pass `"wait": true` for short trips).
4) `robot_exec("camera_snapshot", {"fresh": true})` — inspect post-arrival RGB camera view in your vision context (also saved to `'discord_file'` as `'jetrover_camera_latest.jpg'` for sharing via `send_message`). Use `robot_exec("camera_depth")` for 3x3 metric depth distances.
5) `robot_exec("place_save", {"name": "desk", "description": "..."})` — bookmark interesting spots at the robot's current pose.
6) For fine local alignment (e.g. positioning the arm), use bounded `robot_exec("move", {"vx": 0.15, "duration_ms": 500, "wait": true})` pulses while watching `sensors.lidar.sectors_m`. Call `robot_exec("stop")` anytime for immediate emergency halt (stops both manual motion and Nav2)."""


ROBOCTL_SECTIONS: Dict[str, str] = {
    "core": """[Category: core] Diagnostics & Telemetry
- `health` (`GET /health`, params: `{}`)
  Readiness flags: `status` ("ok"|"degraded"), `backend` ("mock"|"ros2"), `ros_connected`, `sensors_fresh`, `camera_ready`, `map_ready`, `nav_ready`, `arm_ready`, `uptime_sec`.
- `status` (`GET /status`, params: `{}`)
  Full snapshot: `backend`, `health`, `limits` (`max_vx_mps`, `max_vy_mps`, `max_vtheta_rps`, `max_duration_ms`), `motion`, `navigation`, `arm`, `camera`, `sensors`, `map_available`, `places_count`.
- `sensors` (`GET /sensors`, params: `{}`)
  Latest telemetry: `battery` (`voltage_v`, `percentage`, `charging`, `state`), `pose` (`x, y, yaw, frame_id`), `odom_velocity`, `imu`, `lidar` (`min_range_m`, `closest_angle_deg`, 8 `sectors_m`, 72-bin `polar_bins_m`), and `depth_center_m`.
- `ros_graph` (`GET /ros/graph`, params: `{}`)
  Active ROS 2 `topics`, `services`, and `actions`.""",
    "camera": """[Category: camera] RGB Vision & 3D Depth
- `camera_snapshot` (`GET /camera/snapshot`, params: `{"fresh": true, "timeout_ms": 3000, "max_width": 1280}`)
  Captures a JPEG frame, loads it directly into your visual context for this turn, and saves it atomically to library `'discord_file'` as `'jetrover_camera_latest.jpg'` (shareable via `send_message(..., attachment_library='discord_file', attachment_path='jetrover_camera_latest.jpg')`).
  * `fresh` (bool, default `true`): wait for a newly captured frame after request arrives (always use `true` after moving).
  * `timeout_ms` (int, `100..15000`, default `3000`).
  * `max_width` (int, `160..1920`, default `1280`).
- `camera_depth` (`GET /camera/depth`, params: `{}`)
  Returns metric depth summary in meters: `available`, `center_m`, `min_m`, `max_m`, and `grid_3x3_m` (3x3 regional median grid: top/mid/bottom rows x left/center/right cols).""",
    "motion": """[Category: motion] Bounded Mecanum Driving & Emergency Stop
- `move` (`POST /move`, params: `{"duration_ms": 600, "vx": 0.2, "vy": 0.0, "vtheta": 0.0, "wait": true}`)
  Bounded Mecanum velocity command with automatic deadman stop when `duration_ms` elapses. Cancels any active Nav2 goal and supersedes any prior move.
  * `duration_ms` (int, REQUIRED, `1..10000`; clamped by server safety `limits.max_duration_ms`).
  * `vx` (float, default `0.0`): forward `+` / backward `-` (m/s).
  * `vy` (float, default `0.0`): strafe left `+` / right `-` (m/s).
  * `vtheta` (float, default `0.0`): rotate CCW/left `+` / CW/right `-` (rad/s).
  * `wait` (bool, default `true`): wait for completion and return post-move `sensors`.
- `stop` (`POST /stop`, params: `{}`)
  Immediate emergency halt: cancels active manual move AND active Nav2 goal, commands `[0, 0, 0]`, and returns current `sensors`.""",
    "navigation": """[Category: navigation] SLAM Map & Autonomous Nav2 Navigation
- `map` (`GET /map`, params: `{}`)
  Occupancy grid metadata (`available`, `width`, `height`, `resolution_m`, `origin`, `bounds_m` `min_x..max_x`/`min_y..max_y`), current `robot_pose`, saved `places`, and `navigation` status.
- `map_image` (`GET /map/image`, params: `{"width": 800, "grid_step_m": null, "show_places": true, "show_path": true, "show_robot": true}`)
  Renders an annotated PNG floorplan (light=free, dark=walls, slate=unknown, labeled `X (m)` / `Y (m)` axes, red robot circle + yellow heading arrow, green place pins, blue planned path + amber goal), loads it into your visual context, and saves `'jetrover_map_latest.png'` in `'discord_file'`.
- `navigate` (`POST /navigate`, params: `{"place": "desk", "wait": false, "timeout_ms": 60000}` OR `{"x": 1.6, "y": 0.5, "yaw": 0.0, "wait": false, "timeout_ms": 60000}`)
  Sends an autonomous Nav2 goal by saved `place` name OR `(x, y[, yaw])` map coordinates in meters/radians. Returns `NavigationStatus` (`state`: `"idle"|"navigating"|"succeeded"|"failed"|"canceled"`).
- `navigate_status` (`GET /navigate/status`, params: `{}`)
  Polls Nav2 progress: `state`, `active`, `goal`, `distance_remaining_m`, `elapsed_sec`, `message`, `planned_path`.
- `navigate_cancel` (`POST /navigate/cancel`, params: `{}`)
  Cancels active Nav2 navigation goal and halts the chassis.""",
    "places": """[Category: places] Persistent Named Waypoints
- `places_list` (`GET /places`, params: `{}`)
  Lists all saved places (`name, x, y, yaw, description, created_at, updated_at`).
- `place_save` (`POST /places`, params: `{"name": "desk", "description": "Office desk"}` OR `{"name": "doorway", "x": 0.2, "y": 0.0, "yaw": 0.0, "description": "..."}`)
  Creates or updates a named place. Omit `x` and `y` to bookmark the robot's CURRENT pose!
- `place_delete` (`DELETE /places/{name}`, params: `{"name": "desk"}`)
  Deletes a saved place by `name`.""",
    "arm": """[Category: arm] 6-DOF Robotic Arm & Gripper
- `arm_status` (`GET /arm/status`, params: `{}`)
  Returns `available`, `busy`, `driver`, `joints_deg` (`joint1..joint5`), `gripper` (`0.0..1.0`), `active_preset`, `pose_m` (`x, y, z, pitch_deg, roll_deg`), `limits_deg`, and `presets`.
- `arm_preset` (`POST /arm/preset`, params: `{"name": "ready", "duration_ms": 1000}`)
  Moves arm to a named preset (`"home"`, `"stow"`, `"ready"`, `"look_down"`). `duration_ms` optional (`100..10000`).
- `arm_joints` (`POST /arm/joints`, params: `{"joints_deg": {"joint1": 25.0, "joint2": -15.0}, "duration_ms": 800}`)
  Moves one or more joints in degrees (partial dict updates allowed; clamped to joint limits).
- `arm_pose` (`POST /arm/pose`, params: `{"x": 0.18, "y": 0.0, "z": 0.14, "pitch_deg": 0.0, "roll_deg": 0.0, "duration_ms": 1000}`)
  Moves end-effector via Cartesian IK (`x, y, z` in meters required; `pitch_deg`, `roll_deg`, `duration_ms` optional).
- `arm_gripper` (`POST /arm/gripper`, params: `{"action": "open"}` OR `{"position": 0.35, "duration_ms": 500}`)
  Controls gripper via `action` (`"open"` | `"close"`) or normalized `position` (`0.0` closed .. `1.0` open).""",
}


ACTION_TO_CATEGORY: Dict[str, str] = {
    "health": "core",
    "status": "core",
    "sensors": "core",
    "ros_graph": "core",
    "camera_snapshot": "camera",
    "camera_depth": "camera",
    "move": "motion",
    "stop": "motion",
    "map": "navigation",
    "map_image": "navigation",
    "navigate": "navigation",
    "navigate_status": "navigation",
    "navigate_cancel": "navigation",
    "places_list": "places",
    "place_save": "places",
    "place_delete": "places",
    "arm_status": "arm",
    "arm_preset": "arm",
    "arm_joints": "arm",
    "arm_pose": "arm",
    "arm_gripper": "arm",
}


ACTION_ALIASES: Dict[str, str] = {
    "health": "health",
    "status": "status",
    "sensors": "sensors",
    "sensor": "sensors",
    "ros_graph": "ros_graph",
    "ros": "ros_graph",
    "graph": "ros_graph",
    "camera_snapshot": "camera_snapshot",
    "snapshot": "camera_snapshot",
    "camera": "camera_snapshot",
    "photo": "camera_snapshot",
    "camera_depth": "camera_depth",
    "depth": "camera_depth",
    "move": "move",
    "drive": "move",
    "stop": "stop",
    "halt": "stop",
    "estop": "stop",
    "e_stop": "stop",
    "map": "map",
    "map_info": "map",
    "map_metadata": "map",
    "map_image": "map_image",
    "map_png": "map_image",
    "map_render": "map_image",
    "floorplan": "map_image",
    "navigate": "navigate",
    "nav": "navigate",
    "goto": "navigate",
    "go_to": "navigate",
    "navigate_status": "navigate_status",
    "nav_status": "navigate_status",
    "navigate_cancel": "navigate_cancel",
    "nav_cancel": "navigate_cancel",
    "places_list": "places_list",
    "places": "places_list",
    "list_places": "places_list",
    "get_places": "places_list",
    "place_save": "place_save",
    "places_save": "place_save",
    "save_place": "place_save",
    "place_create": "place_save",
    "create_place": "place_save",
    "places_post": "place_save",
    "bookmark_place": "place_save",
    "place_delete": "place_delete",
    "places_delete": "place_delete",
    "delete_place": "place_delete",
    "remove_place": "place_delete",
    "arm_status": "arm_status",
    "arm": "arm_status",
    "arm_preset": "arm_preset",
    "preset": "arm_preset",
    "arm_joints": "arm_joints",
    "joints": "arm_joints",
    "arm_pose": "arm_pose",
    "pose": "arm_pose",
    "arm_gripper": "arm_gripper",
    "gripper": "arm_gripper",
}


class RoboctlComponent(BaseComponent):
    """
    Connects a `social` agent thread to a ROS 2 robot (Hiwonder JetRover Ultimate or virtual mock room)
    via the `roboctl` HTTP/REST gateway using the compact two-tool Dispatcher Pair pattern:
      - `robot_help(topic="")`
      - `robot_exec(action, params=None)`
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        enabled: Optional[bool] = None,
        timeout_sec: Optional[float] = None,
        images_dir: Optional[str] = None,
        camera_snapshot_filename: Optional[str] = None,
        map_snapshot_filename: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        super().__init__()
        self.config = load_config()
        roboctl_cfg = self.config.get("roboctl", {})

        raw_url = (
            base_url
            if base_url is not None
            else (roboctl_cfg.get("base_url") or roboctl_cfg.get("api_url") or "")
        )
        self.base_url = str(raw_url).strip().rstrip("/")
        self.enabled = bool(
            enabled
            if enabled is not None
            else roboctl_cfg.get("enabled", bool(self.base_url))
        )
        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else roboctl_cfg.get("timeout_sec", 15.0)
        )
        self._transport = transport

        discord_cfg = self.config.get("discord", {})
        libs_cfg = self.config.get("file_reader", {}).get("libraries", {})
        resolved_images_dir = (
            images_dir
            if images_dir is not None
            else (
                roboctl_cfg.get("images_dir")
                or discord_cfg.get("files_dir")
                or discord_cfg.get("images_dir")
                or libs_cfg.get("discord_file")
                or libs_cfg.get("discord_images")
            )
        )
        self.images_dir = str(resolved_images_dir).strip() if resolved_images_dir else ""
        if self.images_dir:
            os.makedirs(self.images_dir, exist_ok=True)

        raw_cam = (
            camera_snapshot_filename
            if camera_snapshot_filename is not None
            else (roboctl_cfg.get("camera_snapshot_filename") or "jetrover_camera_latest.jpg")
        )
        self.camera_snapshot_filename = (
            os.path.basename(str(raw_cam).strip()) or "jetrover_camera_latest.jpg"
        )

        raw_map = (
            map_snapshot_filename
            if map_snapshot_filename is not None
            else (roboctl_cfg.get("map_snapshot_filename") or "jetrover_map_latest.png")
        )
        self.map_snapshot_filename = (
            os.path.basename(str(raw_map).strip()) or "jetrover_map_latest.png"
        )

        if self.enabled and not self.base_url:
            print(
                "[Roboctl] Warning: [roboctl].enabled is true, but no base_url is configured. Roboctl tools will be disabled."
            )

    def _is_active(self) -> bool:
        return bool(self.enabled and self.base_url)

    def get_system_prompt_addition(self) -> str:
        if not self._is_active():
            return ""
        return (
            "--- ROS 2 ROBOT (HIWONDER JETROVER / ROBOCTL) ---\n"
            "You have control of a ROS 2 robot (Hiwonder JetRover: Mecanum chassis, 360° LiDAR, RGB-D depth camera, "
            "SLAM map + Nav2 autonomous navigation, named places, and 6-DOF robotic arm + gripper) via two dispatcher tools: "
            "`robot_help` and `robot_exec`.\n"
            "IMPORTANT: Before driving, navigating, or moving the arm in a session, call `robot_help()` first to load the "
            "coordinate frames, action names, and parameter schemas."
        )

    def get_tools(self) -> List[Callable]:
        if not self._is_active():
            return []
        return [self.robot_help, self.robot_exec]

    def _agent_identity(self) -> Tuple[str, str]:
        agent_obj = getattr(self, "agent", None)
        agent_name = getattr(agent_obj, "name", None) or self.config.get("agent", {}).get("name", "Thunk")
        thread_id = getattr(agent_obj, "thread_id", None) or "main"
        return str(agent_name), str(thread_id)

    def _make_client(self, timeout_sec: float) -> httpx.AsyncClient:
        kwargs: Dict[str, Any] = {"timeout": timeout_sec}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    @staticmethod
    def _normalize_action(action: str) -> str:
        raw = str(action or "").strip().lower()
        if not raw:
            return ""
        # Strip leading HTTP verb if a model wrote e.g. "POST /move" or "GET /camera/snapshot"
        raw = re.sub(r"^(?:get|post|delete|put)\s+", "", raw)
        raw = raw.strip("/")
        slug = re.sub(r"[/.\-\s]+", "_", raw)
        return ACTION_ALIASES.get(slug, slug)

    @staticmethod
    def _coerce_params(
        params: Optional[Any], extra_params: Optional[Dict[str, Any]] = None
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        merged: Dict[str, Any] = {}
        if params is None:
            pass
        elif isinstance(params, dict):
            merged.update(params)
        elif isinstance(params, str):
            s = params.strip()
            if s:
                try:
                    parsed = json.loads(s)
                except Exception as e:
                    return None, f"Error: `params` must be a JSON object/dict (failed to parse string {params!r}: {e})."
                if not isinstance(parsed, dict):
                    return None, f"Error: `params` must decode to a JSON object/dict (got {type(parsed).__name__})."
                merged.update(parsed)
        else:
            return None, f"Error: `params` must be a dict/object (got {type(params).__name__})."

        if extra_params:
            for k, v in extra_params.items():
                merged.setdefault(k, v)
        return merged, None

    @staticmethod
    def _extract_error_detail(parsed_json: Any, fallback_text: str) -> str:
        if isinstance(parsed_json, dict):
            if "detail" in parsed_json:
                det = parsed_json["detail"]
                return det if isinstance(det, str) else json.dumps(det)
            if "error" in parsed_json:
                err = parsed_json["error"]
                return err if isinstance(err, str) else json.dumps(err)
            return json.dumps(parsed_json)
        return (fallback_text or "").strip()

    async def _request_json(
        self,
        method: str,
        endpoint: str,
        metric_type: str,
        json_body: Optional[Dict[str, Any]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        timeout_sec: Optional[float] = None,
    ) -> str:
        if not self._is_active():
            return "Error: Roboctl gateway base_url is not configured."

        agent_name, thread_id = self._agent_identity()
        url = f"{self.base_url}{endpoint}"
        eff_timeout = float(timeout_sec if timeout_sec is not None else self.timeout_sec)

        with MetricSpan(
            operation="robot_call",
            agent=agent_name,
            thread=thread_id,
            component="roboctl",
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
                        params=query_params,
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
                    detail = self._extract_error_detail(parsed_json, response.text or "")
                    body_dump = (
                        f"\n{json.dumps(parsed_json, indent=2)}"
                        if isinstance(parsed_json, (dict, list))
                        else ""
                    )
                    return (
                        f"Error from roboctl gateway (HTTP {response.status_code} on {method.upper()} {endpoint}): "
                        f"{detail}{body_dump}"
                    )

                if parsed_json is not None:
                    return json.dumps(parsed_json, indent=2)
                return (response.text or "").strip()
            except Exception as e:
                span.fail()
                return f"Error calling roboctl gateway ({method.upper()} {endpoint}): {str(e)}"

    def robot_help(self, topic: str = "") -> str:
        """
        Returns documentation, coordinate frames, safety rules, and action/parameter schemas for the ROS 2 robot (`roboctl`).
        Pass an empty `topic` for the full operator guide and action catalog, or pass a category
        ('core', 'camera', 'motion', 'navigation', 'places', 'arm') or specific action name (e.g. 'navigate', 'arm_pose').
        """
        clean = str(topic or "").strip().lower()
        if not clean or clean in ("all", "overview", "manual", "help", "actions"):
            sections_str = "\n\n".join(
                ROBOCTL_SECTIONS[k]
                for k in ("core", "camera", "motion", "navigation", "places", "arm")
            )
            return f"{ROBOCTL_OVERVIEW_HEADER}\n\n=== ACTION REFERENCE (`robot_exec(action, params)`) ===\n\n{sections_str}"

        if clean in ROBOCTL_SECTIONS:
            return f"{ROBOCTL_OVERVIEW_HEADER}\n\n{ROBOCTL_SECTIONS[clean]}"

        norm_action = self._normalize_action(clean)
        if norm_action in ACTION_TO_CATEGORY:
            cat = ACTION_TO_CATEGORY[norm_action]
            return (
                f"Action '{norm_action}' belongs to category '{cat}':\n\n"
                f"{ROBOCTL_SECTIONS[cat]}"
            )

        valid_cats = ", ".join(ROBOCTL_SECTIONS.keys())
        valid_actions = ", ".join(ACTION_TO_CATEGORY.keys())
        return (
            f"Unknown robot_help topic {topic!r}.\n"
            f"Valid categories: {valid_cats}\n"
            f"Valid actions: {valid_actions}\n"
            "Call `robot_help()` with no arguments for the complete operator manual."
        )

    async def _exec_camera_snapshot(self, p: Dict[str, Any]) -> str:
        fresh = bool(p.get("fresh", True))
        try:
            clamped_timeout_ms = max(100, min(15000, int(p.get("timeout_ms", 3000))))
        except (TypeError, ValueError):
            return f"Error: timeout_ms must be an integer between 100 and 15000 (got {p.get('timeout_ms')!r})."

        try:
            clamped_max_width = max(160, min(1920, int(p.get("max_width", 1280))))
        except (TypeError, ValueError):
            return f"Error: max_width must be an integer between 160 and 1920 (got {p.get('max_width')!r})."

        agent_name, thread_id = self._agent_identity()
        url = f"{self.base_url}/camera/snapshot"
        query = {
            "fresh": "true" if fresh else "false",
            "timeout_ms": str(clamped_timeout_ms),
            "max_width": str(clamped_max_width),
        }
        eff_timeout = max(self.timeout_sec, (clamped_timeout_ms / 1000.0) + 5.0)

        with MetricSpan(
            operation="robot_call",
            agent=agent_name,
            thread=thread_id,
            component="roboctl",
            type="camera_snapshot",
        ) as span:
            try:
                async with self._make_client(eff_timeout) as client:
                    response = await client.get(url, params=query)
                raw_bytes = response.content or b""
                span.inc("response_bytes", len(raw_bytes))
                span.inc("status_code", int(response.status_code))

                if response.status_code >= 400:
                    span.fail()
                    try:
                        parsed = response.json()
                    except Exception:
                        parsed = None
                    detail = self._extract_error_detail(parsed, response.text or "")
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
                    dest_path = os.path.join(self.images_dir, self.camera_snapshot_filename)
                    save_image_atomic(raw_bytes, dest_path)
                    saved_info = f", saved in library 'discord_file' as '{self.camera_snapshot_filename}'"

                seq = response.headers.get("X-Frame-Sequence", "?")
                age_ms = response.headers.get("X-Frame-Age-Ms", "?")
                orig_w = response.headers.get("X-Frame-Width") or str(width)
                orig_h = response.headers.get("X-Frame-Height") or str(height)
                depth_center = response.headers.get("X-Depth-Center-M")
                depth_info = f", depth_center_m={depth_center}" if depth_center is not None else ""
                return (
                    f"Captured JetRover camera snapshot (frame_seq={seq}, age_ms={age_ms}, "
                    f"source={orig_w}x{orig_h}px, preview={width}x{height}px, fresh={fresh}{depth_info}{saved_info}) "
                    "and loaded it into your visual context."
                )
            except Exception as e:
                span.fail()
                return f"Error capturing robot camera snapshot: {str(e)}"

    async def _exec_map_image(self, p: Dict[str, Any]) -> str:
        try:
            clamped_width = max(320, min(2000, int(p.get("width", 800))))
        except (TypeError, ValueError):
            return f"Error: width must be an integer between 320 and 2000 (got {p.get('width')!r})."

        query: Dict[str, str] = {
            "width": str(clamped_width),
            "show_places": "true" if bool(p.get("show_places", True)) else "false",
            "show_path": "true" if bool(p.get("show_path", True)) else "false",
            "show_robot": "true" if bool(p.get("show_robot", True)) else "false",
        }
        if p.get("grid_step_m") is not None:
            try:
                gs = float(p["grid_step_m"])
            except (TypeError, ValueError):
                return f"Error: grid_step_m must be a number between 0.1 and 20.0 (got {p.get('grid_step_m')!r})."
            if not math.isfinite(gs) or gs <= 0.1 or gs > 20.0:
                return f"Error: grid_step_m must be > 0.1 and <= 20.0 (got {gs})."
            query["grid_step_m"] = str(gs)

        agent_name, thread_id = self._agent_identity()
        url = f"{self.base_url}/map/image"

        with MetricSpan(
            operation="robot_call",
            agent=agent_name,
            thread=thread_id,
            component="roboctl",
            type="map_image",
        ) as span:
            try:
                async with self._make_client(self.timeout_sec) as client:
                    response = await client.get(url, params=query)
                raw_bytes = response.content or b""
                span.inc("response_bytes", len(raw_bytes))
                span.inc("status_code", int(response.status_code))

                if response.status_code >= 400:
                    span.fail()
                    try:
                        parsed = response.json()
                    except Exception:
                        parsed = None
                    detail = self._extract_error_detail(parsed, response.text or "")
                    return f"Error rendering robot SLAM map image (HTTP {response.status_code}): {detail}"

                if not raw_bytes:
                    span.fail()
                    return "Error rendering robot SLAM map image: gateway returned empty image payload."

                preview_bytes, width, height = downsize_image_bytes(raw_bytes, max_edge=1024)
                data_url = encode_jpeg_data_url(preview_bytes)
                if getattr(self, "agent", None) is not None:
                    self.agent.pending_tool_images.append(data_url)

                saved_info = ""
                if self.images_dir:
                    dest_path = os.path.join(self.images_dir, self.map_snapshot_filename)
                    save_image_atomic(raw_bytes, dest_path)
                    saved_info = f", saved in library 'discord_file' as '{self.map_snapshot_filename}'"

                orig_w = response.headers.get("X-Image-Width") or str(width)
                orig_h = response.headers.get("X-Image-Height") or str(height)
                bounds = response.headers.get("X-Map-Bounds", "?")
                res_m = response.headers.get("X-Map-Resolution-M", "?")
                plot_box = response.headers.get("X-Plot-Box", "?")
                return (
                    f"Rendered JetRover SLAM map image (size={orig_w}x{orig_h}px, preview={width}x{height}px, "
                    f"bounds_m=[min_x,max_x,min_y,max_y]={bounds}, resolution_m={res_m}, plot_box_px={plot_box}{saved_info}) "
                    "and loaded it into your visual context."
                )
            except Exception as e:
                span.fail()
                return f"Error rendering robot SLAM map image: {str(e)}"

    async def robot_exec(
        self,
        action: str,
        params: Optional[Dict[str, Any]] = None,
        **extra_params: Any,
    ) -> str:
        """
        Executes an action on the ROS 2 robot (`roboctl` gateway).
        Call `robot_help()` first to view all 20 supported actions across core, camera, motion,
        navigation, places, and arm, along with their `params` fields.

        Args:
            action: Action name (e.g. 'status', 'sensors', 'camera_snapshot', 'camera_depth',
                'move', 'stop', 'map', 'map_image', 'navigate', 'navigate_status', 'navigate_cancel',
                'places_list', 'place_save', 'place_delete', 'arm_status', 'arm_preset',
                'arm_joints', 'arm_pose', 'arm_gripper').
            params: Optional dictionary of parameters for the chosen action.
        """
        if not self._is_active():
            return "Error: Roboctl gateway base_url is not configured."

        canonical = self._normalize_action(action)
        if not canonical:
            return "Error: `action` must not be empty. Call `robot_help()` to see available actions."

        p, err = self._coerce_params(params, extra_params)
        if err is not None or p is None:
            return err or "Error: Invalid `params`."

        # 1. Core & Diagnostics
        if canonical == "health":
            return await self._request_json("GET", "/health", metric_type="health")
        if canonical == "status":
            return await self._request_json("GET", "/status", metric_type="status")
        if canonical == "sensors":
            return await self._request_json("GET", "/sensors", metric_type="sensors")
        if canonical == "ros_graph":
            return await self._request_json("GET", "/ros/graph", metric_type="ros_graph")

        # 2. Camera & Depth
        if canonical == "camera_snapshot":
            return await self._exec_camera_snapshot(p)
        if canonical == "camera_depth":
            return await self._request_json("GET", "/camera/depth", metric_type="camera_depth")

        # 3. Motion
        if canonical == "move":
            if "duration_ms" not in p:
                return "Error: `move` requires `duration_ms` (integer 1..10000) in `params`."
            try:
                dur = int(p["duration_ms"])
                vx = float(p.get("vx", 0.0))
                vy = float(p.get("vy", 0.0))
                vtheta = float(p.get("vtheta", 0.0))
            except (TypeError, ValueError) as e:
                return f"Error: Invalid numeric argument for `move`: {e}"
            if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vtheta)):
                return "Error: `vx`, `vy`, and `vtheta` must be finite numbers."
            if dur < 1 or dur > 10000:
                return "Error: `duration_ms` for `move` must be between 1 and 10000."
            wait = bool(p.get("wait", True))
            eff_timeout = max(self.timeout_sec, (dur / 1000.0) + 10.0) if wait else self.timeout_sec
            return await self._request_json(
                "POST",
                "/move",
                metric_type="move",
                json_body={
                    "vx": vx,
                    "vy": vy,
                    "vtheta": vtheta,
                    "duration_ms": dur,
                    "wait": wait,
                },
                timeout_sec=eff_timeout,
            )

        if canonical == "stop":
            return await self._request_json("POST", "/stop", metric_type="stop")

        # 4. Map & Navigation
        if canonical == "map":
            return await self._request_json("GET", "/map", metric_type="map")
        if canonical == "map_image":
            return await self._exec_map_image(p)
        if canonical == "navigate":
            place = str(p.get("place") or "").strip() or None
            has_xy = p.get("x") is not None and p.get("y") is not None
            if not place and not has_xy:
                return (
                    "Error: `navigate` requires either `place` (saved place name) OR both `x` and `y` "
                    "(meters in map frame) in `params`."
                )
            body: Dict[str, Any] = {}
            if place is not None:
                body["place"] = place
            if p.get("x") is not None or p.get("y") is not None:
                if not has_xy:
                    return "Error: `navigate` coordinate goals require both `x` and `y`."
                try:
                    xf = float(p["x"])
                    yf = float(p["y"])
                except (TypeError, ValueError) as e:
                    return f"Error: Invalid `x`/`y` coordinates for `navigate`: {e}"
                if not (math.isfinite(xf) and math.isfinite(yf)):
                    return "Error: `x` and `y` must be finite numbers."
                body["x"] = xf
                body["y"] = yf
            if p.get("yaw") is not None:
                try:
                    yawf = float(p["yaw"])
                except (TypeError, ValueError) as e:
                    return f"Error: Invalid `yaw` for `navigate`: {e}"
                if not math.isfinite(yawf):
                    return "Error: `yaw` must be a finite number."
                body["yaw"] = yawf

            wait = bool(p.get("wait", False))
            try:
                timeout_ms = max(500, min(300000, int(p.get("timeout_ms", 60000))))
            except (TypeError, ValueError):
                return f"Error: `timeout_ms` for `navigate` must be an integer 500..300000 (got {p.get('timeout_ms')!r})."
            body["wait"] = wait
            body["timeout_ms"] = timeout_ms
            eff_timeout = max(self.timeout_sec, (timeout_ms / 1000.0) + 10.0) if wait else self.timeout_sec
            return await self._request_json(
                "POST",
                "/navigate",
                metric_type="navigate",
                json_body=body,
                timeout_sec=eff_timeout,
            )

        if canonical == "navigate_status":
            return await self._request_json("GET", "/navigate/status", metric_type="navigate_status")
        if canonical == "navigate_cancel":
            return await self._request_json("POST", "/navigate/cancel", metric_type="navigate_cancel")

        # 5. Places
        if canonical == "places_list":
            return await self._request_json("GET", "/places", metric_type="places_list")
        if canonical == "place_save":
            name = str(p.get("name") or "").strip()
            if not name:
                return "Error: `place_save` requires non-empty `name` in `params`."
            body = {
                "name": name,
                "description": str(p.get("description") or "").strip(),
            }
            if p.get("x") is not None or p.get("y") is not None:
                if p.get("x") is None or p.get("y") is None:
                    return "Error: Provide both `x` and `y` for explicit coordinates, or omit both to save current pose."
                try:
                    xf = float(p["x"])
                    yf = float(p["y"])
                except (TypeError, ValueError) as e:
                    return f"Error: Invalid `x`/`y` for `place_save`: {e}"
                if not (math.isfinite(xf) and math.isfinite(yf)):
                    return "Error: `x` and `y` must be finite numbers."
                body["x"] = xf
                body["y"] = yf
            if p.get("yaw") is not None:
                try:
                    yawf = float(p["yaw"])
                except (TypeError, ValueError) as e:
                    return f"Error: Invalid `yaw` for `place_save`: {e}"
                if not math.isfinite(yawf):
                    return "Error: `yaw` must be a finite number."
                body["yaw"] = yawf
            return await self._request_json("POST", "/places", metric_type="place_save", json_body=body)

        if canonical == "place_delete":
            name = str(p.get("name") or "").strip()
            if not name:
                return "Error: `place_delete` requires non-empty `name` in `params`."
            encoded = urllib.parse.quote(name, safe="")
            return await self._request_json(
                "DELETE",
                f"/places/{encoded}",
                metric_type="place_delete",
            )

        # 6. 6-DOF Arm & Gripper
        if canonical == "arm_status":
            return await self._request_json("GET", "/arm/status", metric_type="arm_status")
        if canonical == "arm_preset":
            name = str(p.get("name") or p.get("preset") or "").strip()
            if not name:
                return "Error: `arm_preset` requires `name` (e.g. 'home', 'stow', 'ready', 'look_down') in `params`."
            body = {"name": name}
            if p.get("duration_ms") is not None:
                try:
                    dur = int(p["duration_ms"])
                except (TypeError, ValueError):
                    return f"Error: `duration_ms` must be an integer 100..10000 (got {p.get('duration_ms')!r})."
                if dur < 100 or dur > 10000:
                    return "Error: `duration_ms` for `arm_preset` must be between 100 and 10000."
                body["duration_ms"] = dur
            return await self._request_json("POST", "/arm/preset", metric_type="arm_preset", json_body=body)

        if canonical == "arm_joints":
            raw_joints = p.get("joints_deg")
            if not isinstance(raw_joints, dict) or not raw_joints:
                return (
                    "Error: `arm_joints` requires a non-empty `joints_deg` dict in `params` "
                    "(e.g. `{'joints_deg': {'joint1': 25.0, 'joint2': -15.0}}`)."
                )
            clean_joints: Dict[str, float] = {}
            for jk, jv in raw_joints.items():
                try:
                    jf = float(jv)
                except (TypeError, ValueError):
                    return f"Error: Joint angle for {jk!r} must be numeric (got {jv!r})."
                if not math.isfinite(jf):
                    return f"Error: Joint angle for {jk!r} must be finite."
                clean_joints[str(jk)] = jf
            body = {"joints_deg": clean_joints}
            if p.get("duration_ms") is not None:
                try:
                    dur = int(p["duration_ms"])
                except (TypeError, ValueError):
                    return f"Error: `duration_ms` must be an integer 100..10000 (got {p.get('duration_ms')!r})."
                if dur < 100 or dur > 10000:
                    return "Error: `duration_ms` for `arm_joints` must be between 100 and 10000."
                body["duration_ms"] = dur
            return await self._request_json("POST", "/arm/joints", metric_type="arm_joints", json_body=body)

        if canonical == "arm_pose":
            if p.get("x") is None or p.get("y") is None or p.get("z") is None:
                return "Error: `arm_pose` requires `x`, `y`, and `z` (meters) in `params`."
            try:
                xf = float(p["x"])
                yf = float(p["y"])
                zf = float(p["z"])
                pitch = float(p.get("pitch_deg", 0.0))
                roll = float(p.get("roll_deg", 0.0))
            except (TypeError, ValueError) as e:
                return f"Error: Invalid numeric coordinate for `arm_pose`: {e}"
            if not all(math.isfinite(v) for v in (xf, yf, zf, pitch, roll)):
                return "Error: `arm_pose` coordinates and angles must be finite numbers."
            body = {
                "x": xf,
                "y": yf,
                "z": zf,
                "pitch_deg": pitch,
                "roll_deg": roll,
            }
            if p.get("duration_ms") is not None:
                try:
                    dur = int(p["duration_ms"])
                except (TypeError, ValueError):
                    return f"Error: `duration_ms` must be an integer 100..10000 (got {p.get('duration_ms')!r})."
                if dur < 100 or dur > 10000:
                    return "Error: `duration_ms` for `arm_pose` must be between 100 and 10000."
                body["duration_ms"] = dur
            return await self._request_json("POST", "/arm/pose", metric_type="arm_pose", json_body=body)

        if canonical == "arm_gripper":
            g_act = p.get("action") if p.get("action") is not None else (p.get("gripper_action") or p.get("state"))
            g_pos = p.get("position")
            if g_act is None and g_pos is None:
                return "Error: `arm_gripper` requires either `action` ('open' or 'close') or `position` (0.0..1.0) in `params`."
            body = {}
            if g_act is not None:
                g_act_str = str(g_act).strip().lower()
                if g_act_str not in ("open", "close"):
                    return f"Error: `arm_gripper` `action` must be 'open' or 'close' (got {g_act!r})."
                body["action"] = g_act_str
            if g_pos is not None:
                try:
                    pos_f = float(g_pos)
                except (TypeError, ValueError):
                    return f"Error: `arm_gripper` `position` must be a number between 0.0 and 1.0 (got {g_pos!r})."
                if not math.isfinite(pos_f) or pos_f < 0.0 or pos_f > 1.0:
                    return f"Error: `arm_gripper` `position` must be between 0.0 and 1.0 (got {pos_f})."
                body["position"] = pos_f
            if p.get("duration_ms") is not None:
                try:
                    dur = int(p["duration_ms"])
                except (TypeError, ValueError):
                    return f"Error: `duration_ms` must be an integer 100..5000 (got {p.get('duration_ms')!r})."
                if dur < 100 or dur > 5000:
                    return "Error: `duration_ms` for `arm_gripper` must be between 100 and 5000."
                body["duration_ms"] = dur
            return await self._request_json("POST", "/arm/gripper", metric_type="arm_gripper", json_body=body)

        valid_actions = ", ".join(ACTION_TO_CATEGORY.keys())
        return (
            f"Error: Unknown robot action {action!r}. "
            f"Supported actions: {valid_actions}. Call `robot_help()` for parameter details."
        )
