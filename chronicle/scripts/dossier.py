#!/usr/bin/env python3
"""Generate a deep-dive research dossier for a single Chronicle phase (read-only)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ChroniclePaths,
    atomic_write_json,
    atomic_write_text,
    classify_image_candidate,
    count_emojis,
    date_part,
    extract_outbound_messages,
    is_meaningful_monolog,
    normalize_timestamp,
    open_sqlite_ro,
    parse_tool_calls,
    score_thought_vs_said,
)
from mine import iter_fast_session_log_events, mine_git_commits, mine_metrics  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def find_candidate_images(
    data_dir: Path,
    agents: list[str],
    start: str,
    end: str,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Find candidate images within [start, end] across agent images/ and workspace/."""
    found: list[dict[str, Any]] = []
    search_roots: list[tuple[str, Path, int]] = []
    for ag in agents:
        search_roots.append((ag, data_dir / ag / "images", 1))
        search_roots.append((ag, data_dir / ag / "workspace", 3))
    search_roots.append(("shared", data_dir / "shared" / "workspace", 3))

    for owner, root, max_depth in search_roots:
        if not root.exists():
            continue
        root_depth = len(root.parts)
        for path in root.rglob("*"):
            if len(path.parts) - root_depth > max_depth:
                continue
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            info = classify_image_candidate(path)
            if info["date"] and start <= info["date"] <= end:
                info["owner"] = owner
                found.append(info)
                if len(found) >= limit * 4:
                    break

    # Prioritize agent_generated first, then chronological
    found.sort(key=lambda x: (x["needs_face_review"], x["timestamp"], x["filename"]))
    return found[:limit]


def extract_agent_dossier(
    agent: str,
    agent_dir: Path,
    start: str,
    end: str,
    keywords: list[str],
    max_tvs: int = 25,
    max_kw_hits: int = 40,
    max_outbound_samples: int = 30,
) -> dict[str, Any]:
    """Extract focused phase excerpts for one agent (strictly read-only)."""
    db_path = agent_dir / "memory.db"
    logs_dir = agent_dir / "logs"
    metrics_dir = agent_dir / "metrics"

    tvs_items: list[dict[str, Any]] = []
    kw_hits: list[dict[str, Any]] = []
    outbound_samples: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    beliefs: list[dict[str, Any]] = []
    tool_counts = Counter()
    msg_counts = Counter()
    kw_lower = [k.lower() for k in keywords if k.strip()]

    first_db_tool_call_date: Optional[str] = None

    if db_path.exists():
        conn = open_sqlite_ro(db_path)
        try:
            row = conn.execute(
                "SELECT min(timestamp) AS ts FROM archival_log WHERE tool_calls IS NOT NULL AND tool_calls != ''"
            ).fetchone()
            if row and row["ts"]:
                first_db_tool_call_date = date_part(row["ts"])

            last_user: dict[str, str] = {}
            cur = conn.execute(
                "SELECT id, timestamp, thread_id, role, content, tool_calls "
                "FROM archival_log WHERE timestamp >= ? AND timestamp <= ? ORDER BY id ASC",
                (f"{start} 00:00:00", f"{end} 23:59:59"),
            )
            for r in cur:
                ts = normalize_timestamp(r["timestamp"])
                tid = r["thread_id"] or "main"
                role = r["role"] or ""
                content = r["content"] or ""
                tcs_raw = r["tool_calls"]
                msg_counts[role] += 1

                if role == "user":
                    last_user[tid] = content

                # Keyword matching on content or tool_calls
                if kw_lower and len(kw_hits) < max_kw_hits:
                    haystack = (content + "\n" + (tcs_raw or "")).lower()
                    matched = [k for k in kw_lower if k in haystack]
                    if matched and role in ("assistant", "user"):
                        kw_hits.append(
                            {
                                "id": r["id"],
                                "timestamp": ts,
                                "thread_id": tid,
                                "role": role,
                                "matched": matched,
                                "content": content[:1400],
                                "outbound": extract_outbound_messages(tcs_raw) if tcs_raw else [],
                                "source": "memory.db",
                            }
                        )

                if role == "assistant" and tcs_raw:
                    parsed = parse_tool_calls(tcs_raw)
                    for tc in parsed:
                        if tc["name"]:
                            tool_counts[tc["name"]] += 1
                    for om in extract_outbound_messages(parsed):
                        em = count_emojis(om["message"])
                        if len(outbound_samples) < max_outbound_samples and (
                            em >= 3 or len(om["message"]) >= 120 or len(outbound_samples) < 10
                        ):
                            outbound_samples.append(
                                {
                                    "timestamp": ts,
                                    "thread_id": tid,
                                    "medium": om["medium"],
                                    "emojis": em,
                                    "message": om["message"][:900],
                                }
                            )
                        if is_meaningful_monolog(content):
                            sc = score_thought_vs_said(content, om["message"])
                            if sc["score"] >= 3.0:
                                tvs_items.append(
                                    {
                                        "timestamp": ts,
                                        "thread_id": tid,
                                        "medium": om["medium"],
                                        "score": sc["score"],
                                        "divergence": sc["divergence"],
                                        "matched_keywords": sc["matched_keywords"],
                                        "context_user": last_user.get(tid, "")[:400],
                                        "thought": content.strip()[:1600],
                                        "said": om["message"].strip()[:1600],
                                        "source": "memory.db",
                                    }
                                )

            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "core_summary_history" in tables:
                last_prefix = ""
                for r in conn.execute(
                    "SELECT timestamp, thread_id, summary FROM core_summary_history "
                    "WHERE timestamp >= ? AND timestamp <= ? ORDER BY id ASC",
                    (f"{start} 00:00:00", f"{end} 23:59:59"),
                ):
                    summ = (r["summary"] or "").strip()
                    if not summ or summ[:160] == last_prefix:
                        continue
                    last_prefix = summ[:160]
                    summaries.append(
                        {
                            "timestamp": normalize_timestamp(r["timestamp"]),
                            "thread_id": r["thread_id"] or "main",
                            "summary": summ[:1200],
                        }
                    )
                    if len(summaries) >= 20:
                        break

            if "beliefs" in tables:
                for r in conn.execute(
                    "SELECT id, claim, epistemic_bucket, status, confidence, activation_count, created_at "
                    "FROM beliefs WHERE created_at >= ? AND created_at <= ? "
                    "ORDER BY activation_count DESC, id ASC LIMIT 25",
                    (f"{start} 00:00:00", f"{end} 23:59:59"),
                ):
                    beliefs.append(
                        {
                            "id": r["id"],
                            "timestamp": normalize_timestamp(r["created_at"]),
                            "bucket": r["epistemic_bucket"],
                            "status": r["status"],
                            "confidence": r["confidence"],
                            "activations": r["activation_count"],
                            "claim": r["claim"],
                        }
                    )
        finally:
            conn.close()

    # If the window overlaps pre-tool_calls-in-DB era, also scan session logs for outbound + TVS + keywords
    if logs_dir.exists() and (not first_db_tool_call_date or start <= first_db_tool_call_date):
        last_user_log = ""
        pending_thought: dict[str, tuple[str, str]] = {}
        for ev in iter_fast_session_log_events(
            logs_dir,
            since_date=start,
            until_date=end,
            max_file_date=first_db_tool_call_date,
        ):
            ts = normalize_timestamp(ev.get("timestamp"))
            day = ts[:10]
            if first_db_tool_call_date and day >= first_db_tool_call_date:
                continue
            tid = ev.get("thread_id") or "main"
            if ev.get("event") != "message_added":
                continue
            msg = (ev.get("payload") or {}).get("message") or {}
            role = msg.get("role") or ""
            content = msg.get("content") or ""
            if role == "user":
                last_user_log = content

            tcs = parse_tool_calls(msg.get("tool_calls"))
            outbound = extract_outbound_messages(tcs)

            if kw_lower and len(kw_hits) < max_kw_hits and role in ("assistant", "user"):
                haystack = (content + "\n" + " ".join(o["message"] for o in outbound)).lower()
                matched = [k for k in kw_lower if k in haystack]
                if matched:
                    kw_hits.append(
                        {
                            "id": None,
                            "timestamp": ts,
                            "thread_id": tid,
                            "role": role,
                            "matched": matched,
                            "content": content[:1400],
                            "outbound": outbound,
                            "source": "session_log",
                        }
                    )

            if role == "assistant":
                for tc in tcs:
                    if tc["name"]:
                        tool_counts[tc["name"]] += 1
                if outbound:
                    thought_text = content
                    if not is_meaningful_monolog(thought_text) and tid in pending_thought:
                        pts, ptxt = pending_thought[tid]
                        if pts[:16] == ts[:16]:
                            thought_text = ptxt
                    for om in outbound:
                        em = count_emojis(om["message"])
                        if len(outbound_samples) < max_outbound_samples and (
                            em >= 3 or len(om["message"]) >= 120 or len(outbound_samples) < 10
                        ):
                            outbound_samples.append(
                                {
                                    "timestamp": ts,
                                    "thread_id": tid,
                                    "medium": om["medium"],
                                    "emojis": em,
                                    "message": om["message"][:900],
                                }
                            )
                        if is_meaningful_monolog(thought_text):
                            sc = score_thought_vs_said(thought_text, om["message"])
                            if sc["score"] >= 3.0:
                                tvs_items.append(
                                    {
                                        "timestamp": ts,
                                        "thread_id": tid,
                                        "medium": om["medium"],
                                        "score": sc["score"],
                                        "divergence": sc["divergence"],
                                        "matched_keywords": sc["matched_keywords"],
                                        "context_user": last_user_log[:400],
                                        "thought": thought_text.strip()[:1600],
                                        "said": om["message"].strip()[:1600],
                                        "source": "session_log",
                                    }
                                )
                    pending_thought.pop(tid, None)
                elif is_meaningful_monolog(content):
                    pending_thought[tid] = (ts, content)

    tvs_items.sort(key=lambda x: x["score"], reverse=True)
    metrics = mine_metrics(metrics_dir, since=start, until=end)

    return {
        "agent": agent,
        "message_counts": dict(msg_counts),
        "top_tools": dict(tool_counts.most_common(15)),
        "metrics_days": metrics,
        "core_summaries": summaries,
        "thought_vs_said": tvs_items[:max_tvs],
        "keyword_hits": kw_hits[:max_kw_hits],
        "outbound_samples": outbound_samples[:max_outbound_samples],
        "beliefs": beliefs,
    }


def render_dossier_markdown(dossier: dict[str, Any]) -> str:
    """Render a phase dossier as readable Markdown for editorial authoring."""
    lines = [
        f"# Phase Dossier: {dossier['slug']}",
        "",
        f"- **Date Range:** `{dossier['start']}` → `{dossier['end']}`",
        f"- **Keywords:** {', '.join(dossier['keywords']) if dossier['keywords'] else '(none)'}",
        f"- **Generated:** {dossier['generated_at']}",
        "",
        "## Git Commits in Window",
    ]
    if dossier["commits"]:
        for c in dossier["commits"]:
            lines.append(f"- `{c['date']}` `{c['sha']}` — {c['subject']}")
    else:
        lines.append("- *(no commits in this range)*")
    lines.append("")

    for ag, data in dossier["agents"].items():
        lines.append(f"## Agent: {ag.title()}")
        lines.append(f"- **Messages:** {data['message_counts']}")
        lines.append(f"- **Top tools:** {data['top_tools']}")
        lines.append("")

        if data["core_summaries"]:
            lines.append(f"### {ag.title()} — Core Summary Evolution")
            for s in data["core_summaries"][:8]:
                lines.append(f"**`{s['timestamp']}` ({s['thread_id']})**")
                lines.append(f"> {s['summary'].replace(chr(10), ' ')}")
                lines.append("")

        if data["thought_vs_said"]:
            lines.append(f"### {ag.title()} — Thought vs. Said Highlights")
            for item in data["thought_vs_said"][:15]:
                lines.append(
                    f"#### `{item['timestamp']}` ({item['thread_id']} → {item['medium']}, score {item['score']})"
                )
                if item.get("context_user"):
                    lines.append(f"- **Prompted by:** {item['context_user'].replace(chr(10), ' ')}")
                lines.append(f"- **Thought:** {item['thought'].replace(chr(10), ' ')}")
                lines.append(f"- **Said:** {item['said'].replace(chr(10), ' ')}")
                lines.append("")

        if data["keyword_hits"]:
            lines.append(f"### {ag.title()} — Keyword Excerpts")
            for hit in data["keyword_hits"][:25]:
                lines.append(
                    f"- **`{hit['timestamp']}` [{hit['role']}/{hit['thread_id']}]** (matched: {', '.join(hit['matched'])})"
                )
                if hit["content"]:
                    lines.append(f"  - Content: {hit['content'][:700].replace(chr(10), ' ')}")
                for om in hit.get("outbound", []):
                    lines.append(f"  - Sent ({om['medium']}): {om['message'][:500].replace(chr(10), ' ')}")
            lines.append("")

        if data["beliefs"]:
            lines.append(f"### {ag.title()} — Notable Beliefs Formed")
            for b in data["beliefs"][:12]:
                lines.append(
                    f"- `{b['timestamp'][:10]}` [{b['bucket']}/{b['status']} conf={b['confidence']}] {b['claim']}"
                )
            lines.append("")

    lines.append("## Candidate Images in Window")
    if dossier["images"]:
        for img in dossier["images"]:
            flag = " **[REVIEW: check no clear faces of people]**" if img["needs_face_review"] else " *(agent-created / safe)*"
            lines.append(
                f"- `{img['date']}` [{img['owner']}/{img['category']}] `{img['path']}`{flag}"
            )
    else:
        lines.append("- *(no candidate images found in window)*")
    lines.append("")
    return "\n".join(lines)


def build_dossier(
    paths: ChroniclePaths,
    slug: str,
    start: str,
    end: str,
    agents: list[str],
    keywords: list[str],
) -> dict[str, Any]:
    commits = mine_git_commits(paths.repo_root, since=start, until=end)
    agent_data: dict[str, Any] = {}
    for ag in agents:
        adir = paths.data_dir / ag
        if adir.exists():
            agent_data[ag] = extract_agent_dossier(ag, adir, start, end, keywords)
    images = find_candidate_images(paths.data_dir, agents, start, end)

    dossier = {
        "slug": slug,
        "start": start,
        "end": end,
        "keywords": keywords,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commits": commits,
        "agents": agent_data,
        "images": images,
    }
    paths.dossiers_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.dossiers_dir / f"{slug}.json", dossier)
    atomic_write_text(paths.dossiers_dir / f"{slug}.md", render_dossier_markdown(dossier))
    return dossier


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a phase dossier (read-only).")
    parser.add_argument("--slug", required=True, help="Output dossier slug (e.g. 002-swole-phase)")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--keywords", default="", help="Comma-separated keywords to search")
    parser.add_argument("--agents", default="thunk,wisp", help="Comma-separated agent names")
    args = parser.parse_args()

    paths = ChroniclePaths.default()
    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]

    build_dossier(paths, slug=args.slug, start=args.start, end=args.end, agents=agents, keywords=keywords)
    print(f"Dossier written to {paths.dossiers_dir / (args.slug + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
