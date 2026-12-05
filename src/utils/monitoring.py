import asyncio
from datetime import datetime, timezone
import socket
import time
from typing import Any, Dict, Optional
import httpx

from src.utils.config import load_config


class ProcessReporter:
    """
    Periodically posts process heartbeat documents (`process-report-YYYY.MM.DD/_doc`)
    to the es-stats / lert HTTP relay so `ConfigProcess("agent-<Name>")` can monitor
    agent liveness (expects `success = 1.0` every 5 minutes, alerts after 15 minutes).
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        es_url: Optional[str] = None,
        index_base: Optional[str] = None,
        process_name: Optional[str] = None,
        interval_sec: Optional[float] = None,
        timeout_sec: Optional[float] = None,
        host: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.config = load_config()
        agent_name = str(self.config.get("agent", {}).get("name") or "Thunk").strip()
        mon_cfg = self.config.get("monitoring", {})

        self.enabled = bool(
            enabled if enabled is not None else mon_cfg.get("enabled", False)
        )
        raw_url = (
            es_url
            if es_url is not None
            else (mon_cfg.get("es_url") or mon_cfg.get("url") or "http://metrics.1209k.com:9200")
        )
        self.es_url = str(raw_url).strip().rstrip("/")
        self.index_base = str(
            index_base if index_base is not None else (mon_cfg.get("index_base") or "process-report")
        ).strip()
        self.process_name = str(
            process_name
            if process_name is not None
            else (mon_cfg.get("process_name") or f"agent-{agent_name}")
        ).strip()
        self.interval_sec = float(
            interval_sec if interval_sec is not None else mon_cfg.get("interval_sec", 300.0)
        )
        self.timeout_sec = float(
            timeout_sec if timeout_sec is not None else mon_cfg.get("timeout_sec", 10.0)
        )
        self.host = str(
            host if host is not None else (mon_cfg.get("host") or socket.gethostname())
        ).strip()
        self._transport = transport
        self._started_monotonic = time.monotonic()

    def build_url(self, now_local: Optional[datetime] = None) -> str:
        date_str = (now_local or datetime.now()).strftime("%Y.%m.%d")
        return f"{self.es_url}/{self.index_base}-{date_str}/_doc"

    def build_payload(
        self,
        success: float = 1.0,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        dt_utc = now_utc or datetime.now(timezone.utc)
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        else:
            dt_utc = dt_utc.astimezone(timezone.utc)

        uptime_sec = round(max(0.0, time.monotonic() - self._started_monotonic), 1)
        return {
            "timestamp": dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "time_ms": int(dt_utc.timestamp() * 1000),
            "host": self.host,
            "process": self.process_name,
            "success": float(success),
            "uptime_sec": uptime_sec,
        }

    async def report_once(
        self,
        success: float = 1.0,
        now_local: Optional[datetime] = None,
        now_utc: Optional[datetime] = None,
    ) -> bool:
        if not self.enabled or not self.es_url:
            return False

        url = self.build_url(now_local=now_local)
        payload = self.build_payload(success=success, now_utc=now_utc)
        client_kwargs: Dict[str, Any] = {"timeout": self.timeout_sec}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                response = await client.post(
                    url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
            if response.status_code >= 400:
                print(
                    f"[Monitoring Warning] POST {url} returned HTTP {response.status_code}: "
                    f"{(response.text or '').strip()[:200]}",
                    flush=True,
                )
                return False
            return True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[Monitoring Warning] Failed posting heartbeat to {url}: {e}", flush=True)
            return False

    async def run(self) -> None:
        if not self.enabled or not self.es_url:
            return

        sleep_sec = max(5.0, self.interval_sec)
        print(
            f"[Monitoring] Reporting '{self.process_name}' to "
            f"{self.es_url}/{self.index_base}-YYYY.MM.DD/_doc every {sleep_sec:.0f}s.",
            flush=True,
        )
        while True:
            await self.report_once(success=1.0)
            await asyncio.sleep(sleep_sec)
