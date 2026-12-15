import os
import warnings
from typing import Any, Dict, Optional

from qdrant_client import QdrantClient

from src.utils.config import load_config


def resolve_qdrant_settings(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Resolves Qdrant connection parameters (`host`, `port`, `api_key`, `https`) from `[vectordb]` and env."""
    cfg = config if config is not None else load_config()
    vcfg = cfg.get("vectordb", {}) if isinstance(cfg, dict) else {}
    host = str(vcfg.get("host", "localhost")).strip() or "localhost"
    port = int(vcfg.get("port", 6333))
    raw_key = str(vcfg.get("api_key") or "").strip()
    if raw_key in ("YOUR_QDRANT_API_KEY_HERE", "YOUR_API_KEY_HERE"):
        raw_key = ""
    if not raw_key:
        raw_key = os.environ.get("QDRANT_API_KEY", "").strip()
    return {
        "host": host,
        "port": port,
        "api_key": raw_key or None,
        "https": bool(vcfg.get("https", False)),
    }


def create_qdrant_client(
    config: Optional[Dict[str, Any]] = None,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    api_key: Optional[str] = None,
    https: Optional[bool] = None,
) -> QdrantClient:
    """
    Constructs a `QdrantClient` using `[vectordb]` settings (`host`, `port`, `api_key`, `https`).

    Explicitly passes `https=False` by default so supplying `api_key` against a local loopback
    or Docker-bridge HTTP Qdrant instance does not silently switch `qdrant-client` to `https://`.
    """
    settings = resolve_qdrant_settings(config)
    eff_host = host if host is not None else settings["host"]
    eff_port = int(port if port is not None else settings["port"])
    eff_key = (api_key.strip() or None) if api_key is not None else settings["api_key"]
    eff_https = bool(https if https is not None else settings["https"])

    with warnings.catch_warnings():
        if eff_key and not eff_https:
            warnings.filterwarnings(
                "ignore",
                message="Api key is used with unsecure connection.*",
                category=UserWarning,
            )
        return QdrantClient(
            host=eff_host,
            port=eff_port,
            api_key=eff_key,
            https=eff_https,
        )
