from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from src.components.base import BaseComponent
from src.utils.config import load_config
from src.utils.image import downsize_image_bytes, encode_jpeg_data_url, save_image_atomic
from src.utils.metrics import MetricSpan


_PLACEHOLDER_VALUES = {
    "",
    "your_nvr_api_token_here",
    "your_nvr_url_here",
    "http://nvr.example.local:27271",
}


class NVRComponent(BaseComponent):
    """
    Connects agent threads (`mind` and `social`) to the authenticated UniFi Protect NVR
    snapshot HTTP gateway (`nvr-mqtt`), providing two tools:
      - `nvr_list_cameras(site="", refresh=False)`
      - `nvr_get_image(camera, timestamp="", high_quality=False)`
    """

    def __init__(
        self,
        thread_id: str = "main",
        base_url: Optional[str] = None,
        api_token: Optional[str] = None,
        enabled: Optional[bool] = None,
        timeout_sec: Optional[float] = None,
        high_quality: Optional[bool] = None,
        images_dir: Optional[str] = None,
        snapshot_filename: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        super().__init__()
        self.config = load_config()
        self.thread_id = (thread_id or "main").strip() or "main"
        nvr_cfg = self.config.get("nvr", {})

        if base_url is not None:
            raw_url = base_url
        else:
            cfg_url = str(nvr_cfg.get("base_url") or nvr_cfg.get("api_url") or "").strip()
            raw_url = (
                os.environ.get("NVR_BASE_URL", "")
                if cfg_url.lower() in _PLACEHOLDER_VALUES
                else cfg_url
            )
        self.base_url = str(raw_url or "").strip().rstrip("/")

        if api_token is not None:
            raw_token = api_token
        else:
            cfg_token = str(nvr_cfg.get("api_token") or nvr_cfg.get("bearer_token") or "").strip()
            raw_token = (
                os.environ.get("NVR_API_TOKEN", "")
                if cfg_token.lower() in _PLACEHOLDER_VALUES
                else cfg_token
            )
        self.api_token = str(raw_token or "").strip()

        self.enabled = bool(
            enabled
            if enabled is not None
            else nvr_cfg.get("enabled", bool(self.base_url and self.api_token))
        )
        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else nvr_cfg.get("timeout_sec", 25.0)
        )
        self.default_high_quality = bool(
            high_quality
            if high_quality is not None
            else nvr_cfg.get("high_quality", False)
        )
        self._transport = transport

        discord_cfg = self.config.get("discord", {})
        libs_cfg = self.config.get("file_reader", {}).get("libraries", {})
        resolved_images_dir = (
            images_dir
            if images_dir is not None
            else (
                nvr_cfg.get("images_dir")
                or discord_cfg.get("files_dir")
                or discord_cfg.get("images_dir")
                or libs_cfg.get("discord_file")
                or libs_cfg.get("discord_images")
            )
        )
        self.images_dir = str(resolved_images_dir).strip() if resolved_images_dir else ""
        if self.images_dir:
            os.makedirs(self.images_dir, exist_ok=True)

        if snapshot_filename is not None:
            clean_snap = os.path.basename(str(snapshot_filename).strip()) or "nvr_latest.jpg"
        else:
            cfg_snap = os.path.basename(str(nvr_cfg.get("snapshot_filename") or "").strip())
            base_snap = cfg_snap or "nvr_latest.jpg"
            if self.thread_id in ("main", "social"):
                clean_snap = base_snap
            else:
                stem, ext = os.path.splitext(base_snap)
                ext = ext or ".jpg"
                safe_tid = re.sub(r"[^A-Za-z0-9_-]+", "_", self.thread_id)
                if stem.endswith("_latest"):
                    clean_snap = f"{stem[:-len('_latest')]}_{safe_tid}_latest{ext}"
                else:
                    clean_snap = f"{stem}_{safe_tid}{ext}"
        self.snapshot_filename = clean_snap

        if self.enabled and (not self.base_url or not self.api_token):
            print(
                f"[NVR:{self.thread_id}] Warning: [nvr].enabled is true, but base_url or api_token is missing. NVR tools will be disabled."
            )

    def _is_active(self) -> bool:
        return bool(self.enabled and self.base_url and self.api_token)

    def get_system_prompt_addition(self) -> str:
        if not self._is_active():
            return ""
        return (
            "--- UNIFI NVR SECURITY CAMERAS ---\n"
            "You can inspect permitted UniFi Protect NVR cameras across sites using `nvr_list_cameras` and `nvr_get_image`.\n"
            "Cameras use canonical `<site>.<camera>` identifiers (matching MQTT event names); `nvr_get_image` fetches either a "
            "live ('now') or historical (`timestamp` in ISO-8601 UTC/offset or Unix epoch s/ms) JPEG into your vision context "
            f"and saves a rolling copy in library 'discord_file' as '{self.snapshot_filename}'."
        )

    def get_tools(self) -> List[Callable]:
        if not self._is_active():
            return []
        return [self.nvr_list_cameras, self.nvr_get_image]

    def _agent_identity(self) -> Tuple[str, str]:
        agent_obj = getattr(self, "agent", None)
        agent_name = getattr(agent_obj, "name", None) or self.config.get("agent", {}).get("name", "Thunk")
        thread_id = getattr(agent_obj, "thread_id", None) or self.thread_id or "main"
        return str(agent_name), str(thread_id)

    def _auth_headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_token}"}

    def _make_client(self, timeout_sec: float) -> httpx.AsyncClient:
        kwargs: Dict[str, Any] = {"timeout": timeout_sec}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    @staticmethod
    def _format_error_response(status_code: int, endpoint: str, response: httpx.Response) -> str:
        parsed: Any = None
        try:
            parsed = response.json()
        except Exception:
            parsed = None

        if isinstance(parsed, dict):
            err_msg = parsed.get("error") or parsed.get("detail") or json.dumps(parsed)
            code = parsed.get("code")
            code_tag = f" [{code}]" if code else ""
            extras: List[str] = []
            if parsed.get("matching_cameras"):
                extras.append(f"matching_cameras={parsed['matching_cameras']}")
            if parsed.get("matching_sites"):
                extras.append(f"matching_sites={parsed['matching_sites']}")
            extra_str = f" ({', '.join(extras)})" if extras else ""
            return f"Error from NVR API (HTTP {status_code}{code_tag} on GET {endpoint}): {err_msg}{extra_str}"

        text = (response.text or "").strip()
        return f"Error from NVR API (HTTP {status_code} on GET {endpoint}): {text}"

    @staticmethod
    def _format_epoch_ms_iso(ts_ms_str: Optional[str]) -> str:
        if not ts_ms_str:
            return "?"
        s = str(ts_ms_str).strip()
        if not s.isdigit():
            return s
        try:
            ms = int(s)
            dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
            iso = dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            return f"{iso} ({ms} ms)"
        except Exception:
            return s

    async def nvr_list_cameras(self, site: str = "", refresh: bool = False) -> str:
        """
        Lists all permitted UniFi Protect NVR cameras across configured sites (`GET /api/v1/cameras`),
        including each camera's canonical `<site>.<camera>` identifier, online status, and earliest/latest
        available historical recording timestamps (`first_timestamp` .. `last_timestamp`).

        Args:
            site: Optional NVR site name filter (case-insensitive).
            refresh: Set True to bypass the server's 30-second metadata cache.
        """
        if not self._is_active():
            return "Error: NVR API is not configured."

        agent_name, thread_id = self._agent_identity()
        endpoint = "/api/v1/cameras"
        url = f"{self.base_url}{endpoint}"
        query: Dict[str, str] = {}
        if site and str(site).strip():
            query["site"] = str(site).strip()
        if bool(refresh):
            query["refresh"] = "true"

        with MetricSpan(
            operation="nvr_call",
            agent=agent_name,
            thread=thread_id,
            component="nvr",
            type="list_cameras",
        ) as span:
            try:
                async with self._make_client(self.timeout_sec) as client:
                    response = await client.get(url, headers=self._auth_headers(), params=query)
                span.inc("response_bytes", len(response.content or b""))
                span.inc("status_code", int(response.status_code))

                if response.status_code >= 400:
                    span.fail()
                    return self._format_error_response(response.status_code, endpoint, response)

                data = response.json()
                cameras = data.get("cameras", []) if isinstance(data, dict) else []
                compact = [
                    {
                        "camera": c.get("camera"),
                        "site": c.get("site"),
                        "name": c.get("name"),
                        "online": c.get("online"),
                        "state": c.get("state"),
                        "supports_historical": c.get("supports_historical"),
                        "first_timestamp": c.get("first_timestamp"),
                        "last_timestamp": c.get("last_timestamp"),
                    }
                    for c in cameras
                    if isinstance(c, dict)
                ]
                return json.dumps({"count": len(compact), "cameras": compact}, indent=2)
            except Exception as e:
                span.fail()
                return f"Error calling NVR API (GET {endpoint}): {str(e)}"

    async def nvr_get_image(
        self,
        camera: str,
        timestamp: str = "",
        high_quality: bool = False,
    ) -> str:
        """
        Fetches a live or historical JPEG snapshot from a UniFi NVR camera (`GET /api/v1/snapshot`),
        loads it into your visual context for this turn, and saves a rolling copy in library 'discord_file'.

        Args:
            camera: Canonical `<site>.<camera>` identifier from `nvr_list_cameras()` or MQTT events
                (or unambiguous bare camera name / camera ID).
            timestamp: Optional target time. Omit or pass 'now' for a live snapshot, or pass an ISO-8601
                timestamp (e.g. '2026-12-27T19:30:00Z' or '2026-12-27T11:30:00-08:00') or Unix epoch
                seconds/milliseconds within the camera's `[first_timestamp, last_timestamp]` window.
            high_quality: Request full-HD / channel-0 stream quality (default False).
        """
        if not self._is_active():
            return "Error: NVR API is not configured."

        clean_camera = str(camera or "").strip()
        if not clean_camera:
            return "Error: `camera` must not be empty. Call `nvr_list_cameras()` to see valid `<site>.<camera>` names."

        clean_ts = str(timestamp or "").strip()
        is_live = clean_ts.lower() in ("", "now", "live")
        use_hq = bool(high_quality) or self.default_high_quality

        def _build_query(cam_name: str) -> Dict[str, str]:
            q: Dict[str, str] = {
                "camera": cam_name,
                "format": "jpeg",
            }
            if not is_live:
                q["ts"] = clean_ts
            if use_hq:
                q["highQuality"] = "true"
            return q

        agent_name, thread_id = self._agent_identity()
        endpoint = "/api/v1/snapshot"
        url = f"{self.base_url}{endpoint}"

        with MetricSpan(
            operation="nvr_call",
            agent=agent_name,
            thread=thread_id,
            component="nvr",
            type="get_image_live" if is_live else "get_image_historical",
        ) as span:
            try:
                async with self._make_client(self.timeout_sec) as client:
                    response = await client.get(
                        url,
                        headers=self._auth_headers(),
                        params=_build_query(clean_camera),
                    )
                    # Convenience fallback: older MQTT notifications formatted `<site> <camera>` with a space
                    # instead of `<site>.<camera>`. If a space-separated name returns 404 CAMERA_NOT_FOUND,
                    # retry once with the first space converted to '.'.
                    if (
                        response.status_code == 404
                        and "." not in clean_camera
                        and " " in clean_camera
                    ):
                        try:
                            err_code = (response.json() or {}).get("code")
                        except Exception:
                            err_code = None
                        if err_code in (None, "CAMERA_NOT_FOUND"):
                            dotted_camera = clean_camera.replace(" ", ".", 1)
                            retry_resp = await client.get(
                                url,
                                headers=self._auth_headers(),
                                params=_build_query(dotted_camera),
                            )
                            if retry_resp.status_code < 400:
                                response = retry_resp

                raw_bytes = response.content or b""
                span.inc("response_bytes", len(raw_bytes))
                span.inc("status_code", int(response.status_code))

                if response.status_code >= 400:
                    span.fail()
                    return self._format_error_response(response.status_code, endpoint, response)

                if not raw_bytes:
                    span.fail()
                    return "Error fetching NVR camera image: server returned empty image payload."

                preview_bytes, width, height = downsize_image_bytes(raw_bytes, max_edge=1024)
                data_url = encode_jpeg_data_url(preview_bytes)
                if getattr(self, "agent", None) is not None:
                    self.agent.pending_tool_images.append(data_url)

                saved_info = ""
                if self.images_dir:
                    dest_path = os.path.join(self.images_dir, self.snapshot_filename)
                    save_image_atomic(raw_bytes, dest_path)
                    saved_info = f", saved in library 'discord_file' as '{self.snapshot_filename}'"

                resolved_cam = response.headers.get("X-Camera") or clean_camera
                source = response.headers.get("X-Snapshot-Source") or ("live" if is_live else "historical")
                snap_ts = self._format_epoch_ms_iso(response.headers.get("X-Snapshot-Timestamp"))

                return (
                    f"Captured NVR snapshot from '{resolved_cam}' (source={source}, timestamp={snap_ts}, "
                    f"preview={width}x{height}px, high_quality={use_hq}{saved_info}) "
                    "and loaded it into your visual context."
                )
            except Exception as e:
                span.fail()
                return f"Error calling NVR API (GET {endpoint}): {str(e)}"
