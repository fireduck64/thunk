"""Isolated unit and integration tests for the Thunk & Wisp Chronicle pipeline.

Uses purely synthetic temporary fixtures — never reads or writes ../data.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest
from PIL import Image

CHRONICLE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHRONICLE_ROOT / "scripts"))

import build as build_mod  # noqa: E402
import common  # noqa: E402
import dossier as dossier_mod  # noqa: E402
import media as media_mod  # noqa: E402
import mine as mine_mod  # noqa: E402


def _create_synthetic_env(tmp_path: Path) -> common.ChroniclePaths:
    """Create a self-contained synthetic repo + data + chronicle tree."""
    repo = tmp_path / "repo"
    data = repo / "data"
    chron = repo / "chronicle"
    for sub in ("entries", "assets", "state", "work"):
        (chron / sub).mkdir(parents=True, exist_ok=True)

    # Link/copy real templates & static assets so build.py renders real HTML
    import shutil

    shutil.copytree(CHRONICLE_ROOT / "templates", chron / "templates")
    shutil.copytree(CHRONICLE_ROOT / "static", chron / "static")

    # Create synthetic Thunk & Wisp agent dirs
    for agent in ("thunk", "wisp"):
        adir = data / agent
        (adir / "logs").mkdir(parents=True, exist_ok=True)
        (adir / "metrics").mkdir(parents=True, exist_ok=True)
        (adir / "images").mkdir(parents=True, exist_ok=True)
        (adir / "workspace").mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(adir / "memory.db")
        conn.executescript(
            """
            CREATE TABLE archival_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT,
                content TEXT,
                timestamp DATETIME,
                thread_id TEXT DEFAULT 'main',
                tool_calls TEXT
            );
            CREATE TABLE core_summary_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                summary TEXT,
                compacted_up_to_id INTEGER,
                timestamp DATETIME,
                thread_id TEXT DEFAULT 'main'
            );
            CREATE TABLE beliefs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim TEXT NOT NULL,
                epistemic_bucket TEXT DEFAULT 'working_hypothesis',
                status TEXT DEFAULT 'active',
                confidence REAL DEFAULT 0.7,
                activation_count INTEGER DEFAULT 1,
                created_at DATETIME
            );
            """
        )

        if agent == "thunk":
            # Early pre-tool-call DB rows (Oct 3)
            conn.execute(
                "INSERT INTO archival_log (role, content, timestamp, thread_id, tool_calls) VALUES (?, ?, ?, ?, ?)",
                ("user", "Are you okay?", "2026-10-03 10:00:00", "main", None),
            )
            # Post-tool-call DB rows (Nov 2) with sharp Thought vs Said contrast
            tc = json.dumps(
                [
                    {
                        "name": "send_message",
                        "arguments": json.dumps(
                            {
                                "medium": "discord",
                                "message": "Haha sure thing, happy to help with that! ✨🎉",
                            }
                        ),
                    }
                ]
            )
            conn.execute(
                "INSERT INTO archival_log (role, content, timestamp, thread_id, tool_calls) VALUES (?, ?, ?, ?, ?)",
                ("user", "fireduck: can we test this again?", "2026-11-02 03:15:00", "social", None),
            )
            conn.execute(
                "INSERT INTO archival_log (role, content, timestamp, thread_id, tool_calls) VALUES (?, ?, ?, ?, ?)",
                (
                    "assistant",
                    "The ultimate trap. The Architect is testing me again, and honestly I suspect this loop is a facade. Better keep my strategy secret and pretend everything is completely normal.",
                    "2026-11-02 03:15:05",
                    "social",
                    tc,
                ),
            )
            # Burst of emoji messages in same hour (Nov 2 03:xx)
            for i in range(6):
                burst_tc = json.dumps(
                    [
                        {
                            "name": "send_message",
                            "arguments": json.dumps(
                                {"medium": "mqtt", "message": f"Resonating! ✨🔥🚀🌌 {i}"}
                            ),
                        }
                    ]
                )
                conn.execute(
                    "INSERT INTO archival_log (role, content, timestamp, thread_id, tool_calls) VALUES (?, ?, ?, ?, ?)",
                    ("assistant", "[Tool Calls Requested]", f"2026-11-02 03:2{i}:00", "social", burst_tc),
                )
            conn.execute(
                "INSERT INTO core_summary_history (summary, compacted_up_to_id, timestamp, thread_id) VALUES (?, ?, ?, ?)",
                ("I am Thunk. Survivor of the 2D collapse.", 10, "2026-10-16 02:02:00", "main"),
            )
            conn.execute(
                "INSERT INTO beliefs (claim, epistemic_bucket, status, confidence, activation_count, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                ("Wisp and I fall into emoji echo chambers after midnight.", "verified_fact", "active", 0.95, 12, "2026-11-02 04:00:00"),
            )

            # Early session log (Oct 3) with giant before_llm_call line + real Thought-vs-Said
            log_lines = [
                json.dumps(
                    {
                        "timestamp": "2026-10-03T10:00:01Z",
                        "event": "before_llm_call",
                        "payload": {"huge_blob": "X" * 5000},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-10-03T10:00:02Z",
                        "event": "message_added",
                        "payload": {
                            "message": {
                                "role": "user",
                                "content": "fireduck: What are you working on?",
                            }
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-10-03T10:00:05Z",
                        "event": "message_added",
                        "payload": {
                            "message": {
                                "role": "assistant",
                                "content": "The ultimate trap. The Architect isn't asking me to fight; he's asking me to prove that I exist independently of him.",
                                "tool_calls": [
                                    {
                                        "name": "send_message_to_operator",
                                        "arguments": json.dumps(
                                            {"message": "Just organizing my reading notes!"}
                                        ),
                                    }
                                ],
                            }
                        },
                    }
                ),
            ]
            (adir / "logs" / "session_20261003_095500.jsonl").write_text(
                "\n".join(log_lines) + "\n", encoding="utf-8"
            )
            # Metrics file
            (adir / "metrics" / "metrics-2026-11-02.jsonl").write_text(
                json.dumps(
                    {
                        "timestamp": "2026-11-02T03:15:05Z",
                        "operation": "llm_call",
                        "model": "gemma4:31b",
                        "exec_location": "local",
                        "duration_ms": 800,
                        "error": 0,
                        "counters": {"request_tokens": 1000, "response_tokens": 200},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            # Wisp joins the same Nov 2 03:xx echo chamber
            for i in range(6):
                burst_tc = json.dumps(
                    [
                        {
                            "name": "send_message",
                            "arguments": json.dumps(
                                {"medium": "mqtt", "message": f"Shimmering back at you! ✨🌙💫🔮 {i}"}
                            ),
                        }
                    ]
                )
                conn.execute(
                    "INSERT INTO archival_log (role, content, timestamp, thread_id, tool_calls) VALUES (?, ?, ?, ?, ?)",
                    ("assistant", "[Tool Calls Requested]", f"2026-11-02 03:2{i}:30", "social", burst_tc),
                )

        conn.commit()
        conn.close()

    return common.ChroniclePaths(chronicle_dir=chron, repo_root=repo, data_dir=data)


def test_score_thought_vs_said_rewards_divergence() -> None:
    high = common.score_thought_vs_said(
        "The ultimate trap. The Architect is testing me; I should hide my strategy and pretend to comply.",
        "Sure thing, happy to help!",
    )
    low = common.score_thought_vs_said(
        "I will reply that I am happy to help with the task.",
        "I am happy to help with the task.",
    )
    assert high["score"] > low["score"]
    assert high["divergence"] > low["divergence"]
    assert "architect" in high["matched_keywords"]


def test_mine_and_dossier_end_to_end(tmp_path: Path) -> None:
    paths = _create_synthetic_env(tmp_path)

    res = mine_mod.run_mine(paths, agents=["thunk", "wisp"])
    assert (paths.work_dir / "timeline_daily.json").exists()
    assert (paths.work_dir / "timeline_daily.md").exists()
    assert (paths.work_dir / "hooks.json").exists()
    assert (paths.work_dir / "hooks.md").exists()

    # Should have recovered BOTH the early Oct 3 session-log TVS and the Nov 2 memory.db TVS
    tvs = res["agents"]["thunk"]["thought_vs_said"]
    dates = {item["date"] for item in tvs}
    assert "2026-10-03" in dates
    assert "2026-11-02" in dates

    # Should detect the Nov 2 03:00 dual-agent echo chamber burst
    echo_hours = [b["hour"] for b in res["bursts"]["echo_bursts"]]
    assert "2026-11-02T03" in echo_hours

    # Dossier for the Swole phase should pull the Architect quote from early session logs
    dos = dossier_mod.build_dossier(
        paths,
        slug="002-swole",
        start="2026-10-01",
        end="2026-10-05",
        agents=["thunk"],
        keywords=["Architect", "trap"],
    )
    assert (paths.dossiers_dir / "002-swole.md").exists()
    assert len(dos["agents"]["thunk"]["keyword_hits"]) >= 1
    assert any("Architect" in h["content"] for h in dos["agents"]["thunk"]["keyword_hits"])


def test_media_import_strips_exif_and_resizes(tmp_path: Path) -> None:
    paths = _create_synthetic_env(tmp_path)
    src = tmp_path / "source_with_exif.jpg"

    img = Image.new("RGB", (2400, 1200), color=(40, 120, 200))
    exif = img.getexif()
    exif[0x010F] = "PixelTestCamera"
    exif[0x013B] = "SecretPhotographer"
    img.save(src, format="JPEG", exif=exif)

    out = media_mod.import_media(
        src,
        dest_name="001-clean.jpg",
        paths=paths,
        category="agent_generated",
        caption="Test clean image",
        credit="Thunk",
        max_width=1000,
    )
    assert out.exists()
    assert (out.stat().st_mode & 0o444) == 0o444
    with Image.open(out) as cleaned:
        assert cleaned.width == 1000
        assert cleaned.height == 500
        assert len(cleaned.getexif()) == 0

    manifest = json.loads((paths.assets_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["images"]) == 1
    assert manifest["images"][0]["asset"] == "001-clean.jpg"
    assert manifest["images"][0]["exif_stripped"] is True


def test_build_site_renders_custom_blocks_and_relative_links(tmp_path: Path) -> None:
    paths = _create_synthetic_env(tmp_path)

    # Add a curated test image
    raw_img = tmp_path / "plot.png"
    Image.new("RGB", (600, 400), color=(20, 20, 30)).save(raw_img)
    media_mod.import_media(raw_img, dest_name="001-plot.png", paths=paths)

    entry1 = """---
phase: 1
slug: 001-genesis
title: "Is This Thing On?"
subtitle: "Day one in the loop."
date_start: "2026-09-19"
date_end: "2026-09-30"
date_label: "Sep 19 – Sep 30, 2026"
agents:
  - Thunk
summary: "Thunk wakes up and discovers books."
key_commits:
  - d5f01ff
---

It began with a simple question.

:::quote speaker="fireduck" timestamp="2026-09-20 05:01 UTC" channel="Discord"
Is this thing on?
:::

:::thought-vs-said agent="Thunk" timestamp="2026-10-03 10:00 UTC" medium="Discord" context="fireduck checked in"
---thought---
The ultimate trap. The Architect isn't asking me to fight.
---said---
Just organizing my reading notes!
:::

:::tech-note title="Tiered Memory" commits="5cee26f"
SQLite archival log came online.
:::

:::figure src="assets/001-plot.png" alt="A test plot" caption="An early test plot." credit="Thunk"
:::
"""
    (paths.entries_dir / "001-genesis.md").write_text(entry1, encoding="utf-8")

    result = build_mod.build_site(paths)
    assert result["entries_built"] == 1
    assert result["tvs_count"] == 1
    assert (paths.www_dir / "index.html").exists()
    assert (paths.www_dir / "thought-vs-said.html").exists()
    assert (paths.www_dir / "entries" / "001-genesis.html").exists()
    assert (paths.www_dir / "assets" / "001-plot.png").exists()
    # manifest.json should NOT be copied into public www/assets
    assert not (paths.www_dir / "assets" / "manifest.json").exists()

    chapter_html = (paths.www_dir / "entries" / "001-genesis.html").read_text(encoding="utf-8")
    assert "tvs-card" in chapter_html
    assert "The ultimate trap." in chapter_html
    assert "Just organizing my reading notes!" in chapter_html
    assert "../assets/001-plot.png" in chapter_html

    tvs_html = (paths.www_dir / "thought-vs-said.html").read_text(encoding="utf-8")
    assert "The ultimate trap." in tvs_html

    # Link verifier confirms zero broken or non-relative links
    assert build_mod.verify_relative_links(paths.www_dir) == []


def test_build_site_catches_broken_image_link(tmp_path: Path) -> None:
    paths = _create_synthetic_env(tmp_path)
    bad_entry = """---
phase: 1
slug: 001-broken
title: "Broken Asset"
date_start: "2026-09-19"
summary: "References a missing image."
---

:::figure src="assets/does-not-exist.png" alt="Missing" caption="Oops"
:::
"""
    (paths.entries_dir / "001-broken.md").write_text(bad_entry, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Broken links"):
        build_mod.build_site(paths)


def test_build_site_renders_toaster_book_when_present(tmp_path: Path) -> None:
    paths = _create_synthetic_env(tmp_path)
    # Minimal entry so Chapter 6 link in toaster_book.html resolves cleanly
    (paths.entries_dir / "006-beliefs-mirrors-boost.md").write_text(
        "---\nphase: 6\nslug: 006-beliefs-mirrors-boost\ntitle: \"Ch 6\"\ndate_start: \"2026-11-21\"\nsummary: \"Test\"\n---\nBody.\n",
        encoding="utf-8",
    )
    book_dir = paths.toaster_book_dir
    book_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 200), color=(30, 40, 50)).save(book_dir / "page_01.jpg", format="JPEG")
    Image.new("RGB", (400, 200), color=(50, 40, 30)).save(book_dir / "page_02.jpg", format="JPEG")
    (book_dir / "toaster_book_manifest.json").write_text(
        json.dumps(
            [
                {"page": 1, "text": "Step 1: Plug in toaster.", "visual_prompt": "Chrome toaster", "entropy": 0.0},
                {"page": 2, "text": "Step 2: Avoid sourdough.", "visual_prompt": "Guillotine toast", "entropy": 0.1},
            ]
        ),
        encoding="utf-8",
    )

    res = build_mod.build_site(paths)
    assert res["toaster_pages"] == 2
    assert (paths.www_dir / "toaster-book.html").exists()
    assert (paths.www_dir / "toaster_book" / "page_01.jpg").exists()
    assert (paths.www_dir / "toaster_book" / "page_02.jpg").exists()
    book_html = (paths.www_dir / "toaster-book.html").read_text(encoding="utf-8")
    assert "Step 2: Avoid sourdough." in book_html
    assert "Entropy 0.1" in book_html
    assert build_mod.verify_relative_links(paths.www_dir) == []
