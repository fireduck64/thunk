from datetime import datetime, timezone
import json
import httpx
import pytest

from src.components.notes import DEFAULT_NEWS_TOPICS_PROMPT, StructuredNotesComponent
from src.utils.news import (
    NEWS_TOPICS_PROMPT_KEY,
    build_exa_search_payload,
    fetch_exa_news_digest,
    parse_news_topics,
    read_news_topics_from_db,
)


def test_notes_seeds_and_protects_news_topics_prompt(tmp_path):
    notes_db = str(tmp_path / "notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)

    # Seeded automatically on init without needing ExecutiveAssistantComponent
    assert notes.get_note(NEWS_TOPICS_PROMPT_KEY) == DEFAULT_NEWS_TOPICS_PROMPT
    assert NEWS_TOPICS_PROMPT_KEY in notes.get_system_prompt_addition()

    # Agent can customize via put_note
    custom_topics = "- Gravitational Lensing: Time-delay cosmography and fastell4py\n- Weird Biology: Slime mold computation"
    notes.put_note(NEWS_TOPICS_PROMPT_KEY, custom_topics)
    assert notes.get_note(NEWS_TOPICS_PROMPT_KEY) == custom_topics
    assert read_news_topics_from_db(notes_db) == custom_topics

    # Re-initializing StructuredNotesComponent does NOT overwrite agent customizations
    notes_reloaded = StructuredNotesComponent(db_path=notes_db)
    assert notes_reloaded.get_note(NEWS_TOPICS_PROMPT_KEY) == custom_topics

    # Deleting or renaming resets to factory defaults instead of leaving it missing
    del_msg = notes.delete_note(NEWS_TOPICS_PROMPT_KEY)
    assert "reset to factory defaults" in del_msg
    assert notes.get_note(NEWS_TOPICS_PROMPT_KEY) == DEFAULT_NEWS_TOPICS_PROMPT

    notes.put_note(NEWS_TOPICS_PROMPT_KEY, custom_topics)
    ren_msg = notes.rename_note(NEWS_TOPICS_PROMPT_KEY, "archive/old_topics")
    assert "reset to factory defaults" in ren_msg
    assert notes.get_note(NEWS_TOPICS_PROMPT_KEY) == DEFAULT_NEWS_TOPICS_PROMPT


def test_parse_news_topics_bullets_paragraphs_and_caps():
    bullet_note = """
    # My News Feed
    # Comments are ignored
    - AI & Robotics: Breakthroughs in agentic systems,
      embodiment, and mekanum navigation
    - Cosmology: Strong gravitational lensing time delays
    - Cosmology: Strong gravitational lensing time delays
    - Weird Anomalies: Experimental physics results that defy intuition
    """
    topics, total = parse_news_topics(bullet_note, max_topics=2)
    assert total == 3  # duplicate Cosmology bullet deduplicated
    assert len(topics) == 2
    assert topics[0]["label"] == "AI & Robotics"
    assert topics[0]["query"] == (
        "AI & Robotics: Breakthroughs in agentic systems, embodiment, and mekanum navigation"
    )
    assert topics[1]["label"] == "Cosmology"

    # Free-form prose with short heading paragraph (Wisp style)
    prose_note = """
    Sideways News

    I want the anomalies, the strange contradictions, and scientific discoveries that make physicists scratch their heads.

    Unusual maritime or ecological mysteries from around the world.
    """
    p_topics, p_total = parse_news_topics(prose_note, max_topics=5)
    assert p_total == 2
    assert p_topics[0]["label"] == "Sideways News"
    assert "anomalies" in p_topics[0]["query"]


def test_build_exa_search_payload_omits_empty_category_and_nests_highlights():
    payload = build_exa_search_payload(
        "Breakthroughs in LLMs",
        num_results=6,
        search_type="auto",
        category="",
        start_published_date="2026-12-07T13:13:00Z",
    )
    assert payload == {
        "query": "Breakthroughs in LLMs",
        "type": "auto",
        "numResults": 6,
        "contents": {"highlights": True},
        "startPublishedDate": "2026-12-07T13:13:00Z",
    }
    assert "category" not in payload
    assert "highlights" not in payload  # must stay nested under contents


def test_fetch_exa_news_digest_deduplicates_urls_and_handles_errors(tmp_path):
    notes_db = str(tmp_path / "notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    notes.put_note(
        NEWS_TOPICS_PROMPT_KEY,
        (
            "- Robotics: Mecanum indoor robots and visual SLAM\n"
            "- Astrophysics: Quadruply lensed quasars and H0 tension\n"
            "- Extra Topic: Should be capped when max_topics=2"
        ),
    )

    recorded_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append(
            {
                "url": str(request.url),
                "api_key": request.headers.get("x-api-key"),
                "body": body,
            }
        )
        q = body["query"]
        if q.startswith("Robotics:"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Compact Mecanum Scout Navigates Cluttered Rooms",
                            "url": "https://example.org/robotics/scout-slam",
                            "publishedDate": "2026-12-08T19:20:00.000Z",
                            "highlights": [
                                "Researchers demonstrated reliable 2.0 rad/s turn duty cycles\non carpet and tile."
                            ],
                        },
                        {
                            "title": "Shared Overlap Story Across Topics",
                            "url": "https://example.org/shared/story/",
                            "publishedDate": "2026-12-08T10:00:00.000Z",
                            "highlights": ["First appearance of the shared URL."],
                        },
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Shared Overlap Story Across Topics",
                        "url": "https://example.org/shared/story#section-2",
                        "publishedDate": "2026-12-08T10:00:00.000Z",
                        "highlights": ["Duplicate URL with fragment should be skipped."],
                    },
                    {
                        "title": "JWST Measures Time Delays in RXJ1131-1231",
                        "url": "https://arxiv.org/abs/2612.01234",
                        "publishedDate": "2026-12-09T04:00:00.000Z",
                        "highlights": [
                            "New stellar kinematics tighten the mass-sheet degeneracy constraint."
                        ],
                    },
                ]
            },
        )

    cfg = {
        "agent": {"name": "Thunk"},
        "notes": {"db_path": notes_db},
        "news": {
            "exa_api_key": "exa-test-secret",
            "search_type": "auto",
            "category": "",
            "lookback_hours": 48,
            "results_per_topic": 2,
            "max_topics": 2,
            "max_excerpt_chars": 300,
        },
    }
    fixed_now = datetime(2026, 12, 9, 13, 13, 0, tzinfo=timezone.utc)
    digest = fetch_exa_news_digest(
        cfg,
        now_utc=fixed_now,
        transport=httpx.MockTransport(handler),
    )

    assert len(recorded_requests) == 2
    for req in recorded_requests:
        assert req["api_key"] == "exa-test-secret"
        assert "category" not in req["body"]
        assert req["body"]["startPublishedDate"] == "2026-12-07T13:13:00Z"
        assert req["body"]["contents"] == {"highlights": True}

    assert digest.startswith("daily news report (")
    assert "### Robotics" in digest
    assert "### Astrophysics" in digest
    assert "Compact Mecanum Scout Navigates Cluttered Rooms" in digest
    assert "JWST Measures Time Delays in RXJ1131-1231" in digest
    # Shared URL appeared under Robotics and was deduplicated from Astrophysics
    assert digest.count("Shared Overlap Story Across Topics") == 1
    assert "Queried first 2 of 3 topics" in digest
    assert "prompts/news_topics" in digest

    # Total API failure raises RuntimeError instead of returning an empty report
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Invalid API key"})

    with pytest.raises(RuntimeError, match="All Exa news searches failed"):
        fetch_exa_news_digest(
            cfg,
            now_utc=fixed_now,
            transport=httpx.MockTransport(failing_handler),
        )


def test_send_news_cli_mqtt_topic_override(monkeypatch):
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "send-news.py"
    spec = importlib.util.spec_from_file_location("send_news_cli", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    published = []

    class _FakeMQTTClient:
        def __init__(self, hostname, port):
            self.hostname = hostname
            self.port = port

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def publish(self, topic, payload, qos=1, retain=False):
            published.append(
                {
                    "host": self.hostname,
                    "port": self.port,
                    "topic": topic,
                    "payload": payload.decode("utf-8"),
                    "qos": qos,
                    "retain": retain,
                }
            )

    monkeypatch.setattr(mod.aiomqtt, "Client", _FakeMQTTClient)
    monkeypatch.setattr(
        mod,
        "load_config",
        lambda: {"mqtt": {"host": "mqtt.local", "port": 1883, "inbox_topic": "thunk/agent/inbox"}},
    )
    monkeypatch.setattr(mod, "fetch_exa_news_digest", lambda cfg, **kw: "daily news report (2026-12-09)")

    # 1. Default uses [mqtt].inbox_topic
    monkeypatch.setattr("sys.argv", ["send-news.py"])
    assert mod.main() == 0
    assert published[-1]["topic"] == "thunk/agent/inbox"

    # 2. --mqtt-topic overrides [mqtt].inbox_topic
    monkeypatch.setattr("sys.argv", ["send-news.py", "--mqtt-topic", "sandbox/test/news"])
    assert mod.main() == 0
    assert published[-1]["topic"] == "sandbox/test/news"
