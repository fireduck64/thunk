import warnings
from src.utils.qdrant import create_qdrant_client, resolve_qdrant_settings


def test_qdrant_client_preserves_http_with_api_key_and_suppresses_loopback_warning(monkeypatch):
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)

    cfg = {
        "vectordb": {
            "host": "localhost",
            "port": 6333,
            "api_key": "local-test-secret",
        }
    }
    settings = resolve_qdrant_settings(cfg)
    assert settings == {
        "host": "localhost",
        "port": 6333,
        "api_key": "local-test-secret",
        "https": False,
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client = create_qdrant_client(cfg)

    unsecure_warnings = [
        w for w in caught if "Api key is used with unsecure connection" in str(w.message)
    ]
    assert unsecure_warnings == []
    assert client._client.rest_uri == "http://localhost:6333"
    assert client._client._api_key == "local-test-secret"


def test_qdrant_settings_env_fallback_and_unauthenticated_jail_mode(monkeypatch):
    # 1. Placeholder / empty api_key falls back to QDRANT_API_KEY env var if set
    monkeypatch.setenv("QDRANT_API_KEY", "env-fallback-secret")
    cfg_placeholder = {
        "vectordb": {
            "host": "localhost",
            "port": 6333,
            "api_key": "YOUR_QDRANT_API_KEY_HERE",
        }
    }
    assert resolve_qdrant_settings(cfg_placeholder)["api_key"] == "env-fallback-secret"

    # 2. Unauthenticated mode (e.g. jail-vectordb inside jail_net) leaves api_key=None
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    cfg_jail = {
        "vectordb": {
            "host": "jail-vectordb",
            "port": 6333,
            "api_key": "",
        }
    }
    settings = resolve_qdrant_settings(cfg_jail)
    assert settings["api_key"] is None
    client = create_qdrant_client(cfg_jail)
    assert client._client.rest_uri == "http://jail-vectordb:6333"
    assert client._client._api_key is None
