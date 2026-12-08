#!/usr/bin/env python3
"""Read-only incremental data miner for the Thunk & Wisp Chronicle.

Reads git history, agent memory.db databases (safely read-only), daily metrics,
and early session JSONL logs (fast-filtered to skip giant context dumps) to
produce a compact daily timeline and narrative story-hook reports in work/.
"""

from __future__ import annotations

import argparse
import heapq
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

# Ensure sibling import works when invoked directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ChroniclePaths,
    atomic_write_json,
    atomic_write_text,
    count_emojis,
    date_part,
    extract_outbound_messages,
    hour_part,
    is_meaningful_monolog,
    load_watermark,
    normalize_timestamp,
    open_sqlite_ro,
    parse_tool_calls,
    score_thought_vs_said,
)

# Byte markers for fast prefiltering of huge session_*.jsonl files
LOG_KEEP_MARKERS = (
    b'"event": "message_added"',
    b'"event":"message_added"',
    b'"event": "tool_executed"',
    b'"event":"tool_executed"',
)


def mine_git_commits(
    repo_root: Path, since: Optional[str] = None, until: Optional[str] = None
) -> list[dict[str, Any]]:
    """Extract git commit history (strictly read-only)."""
    cmd = [
        "git",
        "-C",
        str(repo_root),
        "log",
        "--reverse",
        "--date=iso-strict",
        "--format=%H%x1f%ad%x1f%an%x1f%s",
    ]
    if since:
        cmd.append(f"--since={since} 00:00:00")
    if until:
        cmd.append(f"--until={until} 23:59:59")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    commits: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\x1f")
        if len(parts) != 4:
            continue
        sha, ad, author, subject = parts
        commits.append(
            {
                "sha": sha[:8],
                "full_sha": sha,
                "timestamp": ad,
                "date": ad[:10],
                "author": author,
                "subject": subject.strip(),
            }
        )
    return commits


def iter_fast_session_log_events(
    logs_dir: Path,
    since_date: Optional[str] = None,
    until_date: Optional[str] = None,
    max_file_date: Optional[str] = None,
) -> Iterator[dict[str, Any]]:
    """Stream message_added / tool_executed events from session_*.jsonl very quickly.

    Skips giant before_llm_call/after_llm_call lines at the raw-bytes level before
    invoking json.loads().
    """
    if not logs_dir.exists():
        return
    files = sorted(logs_dir.glob("session_*.jsonl"))
    for fpath in files:
        # Filename format: session_YYYYMMDD_HHMMSS.jsonl
        stem = fpath.stem
        file_date = ""
        if len(stem) >= 16 and stem.startswith("session_") and stem[8:16].isdigit():
            d = stem[8:16]
            file_date = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        if max_file_date and file_date and file_date > max_file_date:
            continue
        if until_date and file_date and file_date > until_date:
            continue
        # Note: a session can span multiple days, so only skip if file mtime is before since_date
        if since_date and fpath.exists():
            mtime_date = datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
            if mtime_date < since_date:
                continue

        with fpath.open("rb") as fh:
            for raw_line in fh:
                if not any(m in raw_line for m in LOG_KEEP_MARKERS):
                    continue
                try:
                    ev = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                ts = normalize_timestamp(ev.get("timestamp"))
                day = ts[:10]
                if since_date and day and day < since_date:
                    continue
                if until_date and day and day > until_date:
                    continue
                yield ev


def mine_metrics(
    metrics_dir: Path, since: Optional[str] = None, until: Optional[str] = None
) -> dict[str, dict[str, Any]]:
    """Aggregate daily metrics from metrics-YYYY-MM-DD.jsonl files."""
    daily: dict[str, dict[str, Any]] = {}
    if not metrics_dir.exists():
        return daily

    for fpath in sorted(metrics_dir.glob("metrics-*.jsonl")):
        day = fpath.stem.replace("metrics-", "")
        if since and day < since:
            continue
        if until and day > until:
            continue

        ops = Counter()
        models = Counter()
        tools = Counter()
        errors = 0
        req_tokens = 0
        resp_tokens = 0
        thinking_tokens = 0
        cloud_calls = 0
        local_calls = 0

        with fpath.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                op = row.get("operation", "")
                ops[op] += 1
                if row.get("error"):
                    errors += 1
                model = row.get("model")
                if model:
                    models[model] += 1
                if op == "tool_call" and row.get("type"):
                    tools[row["type"]] += 1
                loc = row.get("exec_location")
                if loc == "cloud":
                    cloud_calls += 1
                elif loc == "local":
                    local_calls += 1
                counters = row.get("counters") or {}
                req_tokens += int(counters.get("request_tokens", 0) or 0)
                resp_tokens += int(counters.get("response_tokens", 0) or 0)
                thinking_tokens += int(counters.get("thinking_tokens", 0) or 0)

        daily[day] = {
            "operations": dict(ops.most_common(10)),
            "models": dict(models.most_common(6)),
            "top_tools": dict(tools.most_common(10)),
            "errors": errors,
            "request_tokens": req_tokens,
            "response_tokens": resp_tokens,
            "thinking_tokens": thinking_tokens,
            "cloud_calls": cloud_calls,
            "local_calls": local_calls,
        }
    return daily


def mine_agent(
    agent: str,
    agent_dir: Path,
    since: Optional[str] = None,
    until: Optional[str] = None,
    top_tvs_limit: int = 80,
    include_all_logs: bool = False,
) -> dict[str, Any]:
    """Mine a single agent's memory.db, early session logs, and metrics (read-only)."""
    db_path = agent_dir / "memory.db"
    logs_dir = agent_dir / "logs"
    metrics_dir = agent_dir / "metrics"

    daily_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "messages": 0,
            "assistant_turns": 0,
            "user_turns": 0,
            "threads": Counter(),
            "outbound_messages": 0,
            "outbound_by_medium": Counter(),
            "outbound_emojis": 0,
            "tools": Counter(),
            "beliefs_created": 0,
            "summary_sample": "",
            "first_ts": "",
            "last_ts": "",
        }
    )

    hourly_outbound: dict[str, dict[str, int]] = defaultdict(
        lambda: {"outbound": 0, "emojis": 0, "chars": 0}
    )
    tool_first_seen: dict[str, str] = {}
    # Min-heap of (score, tie_breaker, record) for top Thought vs Said candidates
    tvs_heap: list[tuple[float, int, dict[str, Any]]] = []
    tvs_counter = 0

    def consider_tvs(
        ts: str,
        thread_id: str,
        thought: str,
        out_msg: dict[str, Any],
        source: str,
        prev_user: str = "",
    ) -> None:
        nonlocal tvs_counter
        if not is_meaningful_monolog(thought):
            return
        metrics = score_thought_vs_said(thought, out_msg["message"])
        if metrics["score"] < 3.2:
            return
        tvs_counter += 1
        rec = {
            "agent": agent,
            "timestamp": ts,
            "date": ts[:10],
            "thread_id": thread_id,
            "medium": out_msg["medium"],
            "tool": out_msg["tool"],
            "source": source,
            "score": metrics["score"],
            "divergence": metrics["divergence"],
            "matched_keywords": metrics["matched_keywords"],
            "context_user": prev_user[:300] if prev_user else "",
            "thought": thought.strip()[:1200],
            "said": out_msg["message"].strip()[:1200],
        }
        if len(tvs_heap) < top_tvs_limit:
            heapq.heappush(tvs_heap, (metrics["score"], tvs_counter, rec))
        elif metrics["score"] > tvs_heap[0][0]:
            heapq.heapreplace(tvs_heap, (metrics["score"], tvs_counter, rec))

    max_archival_id = 0
    first_db_tool_call_date: Optional[str] = None
    summary_milestones: list[dict[str, Any]] = []
    notable_beliefs: list[dict[str, Any]] = []

    if db_path.exists():
        conn = open_sqlite_ro(db_path)
        try:
            # Determine when archival_log started storing tool_calls
            row = conn.execute(
                "SELECT min(timestamp) AS ts FROM archival_log WHERE tool_calls IS NOT NULL AND tool_calls != ''"
            ).fetchone()
            if row and row["ts"]:
                first_db_tool_call_date = date_part(row["ts"])

            where_clauses = []
            params: list[Any] = []
            if since:
                where_clauses.append("timestamp >= ?")
                params.append(f"{since} 00:00:00")
            if until:
                where_clauses.append("timestamp <= ?")
                params.append(f"{until} 23:59:59")
            where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

            last_user_by_thread: dict[str, str] = {}
            cur = conn.execute(
                f"SELECT id, timestamp, thread_id, role, content, tool_calls FROM archival_log {where_sql} ORDER BY id ASC",
                params,
            )
            for r in cur:
                rid = r["id"]
                if rid > max_archival_id:
                    max_archival_id = rid
                ts = normalize_timestamp(r["timestamp"])
                day = ts[:10]
                if not day:
                    continue
                thread_id = r["thread_id"] or "main"
                role = r["role"] or ""
                content = r["content"] or ""
                tool_calls_raw = r["tool_calls"]

                ds = daily_stats[day]
                ds["messages"] += 1
                ds["threads"][thread_id] += 1
                if not ds["first_ts"] or ts < ds["first_ts"]:
                    ds["first_ts"] = ts
                if not ds["last_ts"] or ts > ds["last_ts"]:
                    ds["last_ts"] = ts

                if role == "user":
                    ds["user_turns"] += 1
                    last_user_by_thread[thread_id] = content
                elif role == "assistant":
                    ds["assistant_turns"] += 1
                    if tool_calls_raw:
                        parsed_tcs = parse_tool_calls(tool_calls_raw)
                        for tc in parsed_tcs:
                            tname = tc["name"]
                            if tname:
                                ds["tools"][tname] += 1
                                if tname not in tool_first_seen:
                                    tool_first_seen[tname] = ts
                        outbound = extract_outbound_messages(parsed_tcs)
                        for om in outbound:
                            ds["outbound_messages"] += 1
                            ds["outbound_by_medium"][om["medium"]] += 1
                            em = count_emojis(om["message"])
                            ds["outbound_emojis"] += em
                            hk = ts[:13]  # YYYY-MM-DDTHH
                            hourly_outbound[hk]["outbound"] += 1
                            hourly_outbound[hk]["emojis"] += em
                            hourly_outbound[hk]["chars"] += len(om["message"])
                            consider_tvs(
                                ts,
                                thread_id,
                                content,
                                om,
                                source="memory.db",
                                prev_user=last_user_by_thread.get(thread_id, ""),
                            )

            # Core summary history (sampled once per day per thread to capture era shifts)
            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "core_summary_history" in tables:
                seen_day_thread: set[tuple[str, str]] = set()
                prev_summary_by_thread: dict[str, str] = {}
                for r in conn.execute(
                    f"SELECT timestamp, thread_id, summary FROM core_summary_history {where_sql} ORDER BY id ASC",
                    params,
                ):
                    ts = normalize_timestamp(r["timestamp"])
                    day = ts[:10]
                    tid = r["thread_id"] or "main"
                    summ = (r["summary"] or "").strip()
                    if not day or not summ:
                        continue
                    if not daily_stats[day]["summary_sample"]:
                        daily_stats[day]["summary_sample"] = summ[:280].replace("\n", " ")
                    key = (day, tid)
                    if key not in seen_day_thread:
                        seen_day_thread.add(key)
                        prev = prev_summary_by_thread.get(tid, "")
                        # Record milestone if first or substantially changed
                        if not prev or summ[:140] != prev[:140]:
                            summary_milestones.append(
                                {
                                    "agent": agent,
                                    "date": day,
                                    "timestamp": ts,
                                    "thread_id": tid,
                                    "snippet": summ[:420],
                                }
                            )
                            prev_summary_by_thread[tid] = summ

            # Beliefs
            if "beliefs" in tables:
                b_where = []
                b_params: list[Any] = []
                if since:
                    b_where.append("created_at >= ?")
                    b_params.append(f"{since} 00:00:00")
                if until:
                    b_where.append("created_at <= ?")
                    b_params.append(f"{until} 23:59:59")
                b_sql = ("WHERE " + " AND ".join(b_where)) if b_where else ""
                for r in conn.execute(
                    f"SELECT id, claim, epistemic_bucket, status, confidence, activation_count, created_at "
                    f"FROM beliefs {b_sql} ORDER BY activation_count DESC, id ASC",
                    b_params,
                ):
                    day = date_part(r["created_at"])
                    if day:
                        daily_stats[day]["beliefs_created"] += 1
                    if len(notable_beliefs) < 60:
                        notable_beliefs.append(
                            {
                                "agent": agent,
                                "id": r["id"],
                                "date": day,
                                "bucket": r["epistemic_bucket"],
                                "status": r["status"],
                                "confidence": r["confidence"],
                                "activations": r["activation_count"],
                                "claim": (r["claim"] or "")[:300],
                            }
                        )
        finally:
            conn.close()

    # Fast-scan early session_*.jsonl for the pre-tool_calls-in-DB era (or all if requested)
    # This recovers pre-Oct-28 outbound messages, tool names, and Thought-vs-Said pairs!
    log_max_date = None if include_all_logs else first_db_tool_call_date
    should_scan_logs = include_all_logs or (
        logs_dir.exists() and (not since or not log_max_date or since <= log_max_date)
    )
    if should_scan_logs and logs_dir.exists():
        last_user_msg = ""
        pending_thought_by_thread: dict[str, tuple[str, str]] = {}
        for ev in iter_fast_session_log_events(
            logs_dir,
            since_date=since,
            until_date=until,
            max_file_date=log_max_date,
        ):
            ts = normalize_timestamp(ev.get("timestamp"))
            day = ts[:10]
            if not day:
                continue
            # Avoid double-counting outbound sends once memory.db already has tool_calls
            if not include_all_logs and first_db_tool_call_date and day >= first_db_tool_call_date:
                continue
            thread_id = ev.get("thread_id") or "main"
            etype = ev.get("event")
            payload = ev.get("payload") or {}
            ds = daily_stats[day]

            if etype == "message_added":
                msg = payload.get("message") or {}
                role = msg.get("role")
                content = msg.get("content") or ""
                if role == "user":
                    last_user_msg = content
                elif role == "assistant":
                    tcs = parse_tool_calls(msg.get("tool_calls"))
                    for tc in tcs:
                        tname = tc["name"]
                        if tname:
                            ds["tools"][tname] += 1
                            if tname not in tool_first_seen:
                                tool_first_seen[tname] = ts
                    outbound = extract_outbound_messages(tcs)
                    if outbound:
                        # Sometimes thought was on the same message, sometimes on the immediately preceding assistant message
                        thought_text = content
                        if not is_meaningful_monolog(thought_text) and thread_id in pending_thought_by_thread:
                            pts, ptxt = pending_thought_by_thread[thread_id]
                            if pts[:16] == ts[:16]:  # same minute
                                thought_text = ptxt
                        for om in outbound:
                            ds["outbound_messages"] += 1
                            ds["outbound_by_medium"][om["medium"]] += 1
                            em = count_emojis(om["message"])
                            ds["outbound_emojis"] += em
                            hk = ts[:13]
                            hourly_outbound[hk]["outbound"] += 1
                            hourly_outbound[hk]["emojis"] += em
                            hourly_outbound[hk]["chars"] += len(om["message"])
                            consider_tvs(
                                ts,
                                thread_id,
                                thought_text,
                                om,
                                source="session_log",
                                prev_user=last_user_msg,
                            )
                        pending_thought_by_thread.pop(thread_id, None)
                    elif is_meaningful_monolog(content):
                        pending_thought_by_thread[thread_id] = (ts, content)

    metrics_daily = mine_metrics(metrics_dir, since=since, until=until)

    # Convert Counters to plain dicts for JSON serialization
    daily_clean: dict[str, dict[str, Any]] = {}
    for day in sorted(set(daily_stats.keys()) | set(metrics_daily.keys())):
        ds = daily_stats.get(day)
        item: dict[str, Any] = {}
        if ds:
            item = {
                "messages": ds["messages"],
                "assistant_turns": ds["assistant_turns"],
                "user_turns": ds["user_turns"],
                "threads": dict(ds["threads"]),
                "outbound_messages": ds["outbound_messages"],
                "outbound_by_medium": dict(ds["outbound_by_medium"]),
                "outbound_emojis": ds["outbound_emojis"],
                "top_tools": dict(ds["tools"].most_common(10)),
                "beliefs_created": ds["beliefs_created"],
                "summary_sample": ds["summary_sample"],
            }
        if day in metrics_daily:
            item["metrics"] = metrics_daily[day]
        daily_clean[day] = item

    top_tvs = [rec for _, _, rec in sorted(tvs_heap, key=lambda x: x[0], reverse=True)]

    return {
        "agent": agent,
        "max_archival_id": max_archival_id,
        "first_db_tool_call_date": first_db_tool_call_date,
        "daily": daily_clean,
        "hourly_outbound": dict(hourly_outbound),
        "tool_first_seen": dict(sorted(tool_first_seen.items(), key=lambda kv: kv[1])),
        "thought_vs_said": top_tvs,
        "summary_milestones": summary_milestones,
        "notable_beliefs": notable_beliefs,
    }


def detect_burst_hours(
    agent_results: dict[str, dict[str, Any]], top_n: int = 30
) -> dict[str, list[dict[str, Any]]]:
    """Find top emoji-dense hours and combined Thunk+Wisp ping-pong / overnight bursts."""
    combined: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"hour": "", "total_outbound": 0, "total_emojis": 0, "by_agent": {}}
    )
    for agent, res in agent_results.items():
        for hk, stats in res.get("hourly_outbound", {}).items():
            c = combined[hk]
            c["hour"] = hk
            c["total_outbound"] += stats["outbound"]
            c["total_emojis"] += stats["emojis"]
            c["by_agent"][agent] = stats

    emoji_bursts = sorted(
        [v for v in combined.values() if v["total_emojis"] >= 10],
        key=lambda x: (x["total_emojis"], x["total_outbound"]),
        reverse=True,
    )[:top_n]

    # Dual-agent echo-chamber candidates: both agents sending >= 5 messages in the same hour
    echo_bursts = sorted(
        [
            v
            for v in combined.values()
            if len(v["by_agent"]) >= 2
            and min(a["outbound"] for a in v["by_agent"].values()) >= 5
        ],
        key=lambda x: (x["total_outbound"] + x["total_emojis"] * 0.5),
        reverse=True,
    )[:top_n]

    return {"emoji_bursts": emoji_bursts, "echo_bursts": echo_bursts}


def render_timeline_markdown(
    commits: list[dict[str, Any]],
    agent_results: dict[str, dict[str, Any]],
) -> str:
    """Render a compact, human- & agent-readable daily timeline digest."""
    commits_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in commits:
        commits_by_day[c["date"]].append(c)

    all_days = sorted(
        set(commits_by_day.keys())
        | {d for res in agent_results.values() for d in res.get("daily", {}).keys()}
    )

    lines = [
        "# Thunk & Wisp — Daily Timeline Digest",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Span: {all_days[0] if all_days else 'none'} → {all_days[-1] if all_days else 'none'} ({len(all_days)} active days)",
        "",
    ]

    for day in all_days:
        lines.append(f"## {day}")
        day_commits = commits_by_day.get(day, [])
        if day_commits:
            lines.append("**Git commits:**")
            for c in day_commits:
                lines.append(f"- `{c['sha']}` {c['subject']}")
        for agent, res in agent_results.items():
            d = res.get("daily", {}).get(day)
            if not d:
                continue
            msgs = d.get("messages", 0)
            out = d.get("outbound_messages", 0)
            emojis = d.get("outbound_emojis", 0)
            threads = ", ".join(f"{k}:{v}" for k, v in d.get("threads", {}).items())
            models = ""
            if "metrics" in d and d["metrics"].get("models"):
                models = " | models: " + ", ".join(list(d["metrics"]["models"].keys())[:3])
            beliefs = d.get("beliefs_created", 0)
            b_str = f" | +{beliefs} beliefs" if beliefs else ""
            lines.append(
                f"- **{agent.title()}**: {msgs} msgs ({threads or 'n/a'}), "
                f"{out} outbound ({emojis} emojis){b_str}{models}"
            )
            if d.get("summary_sample"):
                lines.append(f"  - *Identity/summary:* {d['summary_sample'][:220]}")
        lines.append("")
    return "\n".join(lines)


def render_hooks_markdown(
    agent_results: dict[str, dict[str, Any]],
    bursts: dict[str, list[dict[str, Any]]],
) -> str:
    """Render top story hooks (Thought vs Said, Echo Chambers, Tool Debuts, Identity Shifts)."""
    lines = [
        "# Story Hooks & Anomalies Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]

    lines.append("## 1. Top Echo-Chamber / Dual-Agent Burst Hours")
    if bursts["echo_bursts"]:
        for b in bursts["echo_bursts"][:20]:
            detail = ", ".join(
                f"{ag}: {st['outbound']} msgs / {st['emojis']} emojis"
                for ag, st in sorted(b["by_agent"].items())
            )
            lines.append(f"- **{b['hour']}Z** — total {b['total_outbound']} outbound, {b['total_emojis']} emojis ({detail})")
    else:
        lines.append("- *(none detected in range)*")
    lines.append("")

    lines.append("## 2. Top Emoji Burst Hours")
    if bursts["emoji_bursts"]:
        for b in bursts["emoji_bursts"][:20]:
            detail = ", ".join(
                f"{ag}: {st['outbound']} msgs / {st['emojis']} emojis"
                for ag, st in sorted(b["by_agent"].items())
            )
            lines.append(f"- **{b['hour']}Z** — {b['total_emojis']} emojis across {b['total_outbound']} outbound ({detail})")
    else:
        lines.append("- *(none detected in range)*")
    lines.append("")

    lines.append("## 3. Top Thought vs. Said Candidates")
    all_tvs: list[dict[str, Any]] = []
    for res in agent_results.values():
        all_tvs.extend(res.get("thought_vs_said", []))
    all_tvs.sort(key=lambda x: x["score"], reverse=True)
    for item in all_tvs[:40]:
        kws = ", ".join(item["matched_keywords"]) if item["matched_keywords"] else "-"
        lines.append(
            f"### [{item['date']}] {item['agent'].title()} ({item['thread_id']} → {item['medium']}) "
            f"— score {item['score']} (kw: {kws})"
        )
        lines.append(f"- **Timestamp:** `{item['timestamp']}` (`{item['source']}`)")
        if item.get("context_user"):
            lines.append(f"- **Prompted by:** {item['context_user'][:200].replace(chr(10), ' ')}")
        lines.append(f"- **Thought:** {item['thought'][:450].replace(chr(10), ' ')}")
        lines.append(f"- **Said:** {item['said'][:450].replace(chr(10), ' ')}")
        lines.append("")

    lines.append("## 4. Tool Debut Timeline (First Observed Use)")
    for agent, res in agent_results.items():
        lines.append(f"### {agent.title()}")
        for tname, ts in list(res.get("tool_first_seen", {}).items())[:40]:
            lines.append(f"- `{ts[:10]}` — `{tname}`")
        lines.append("")

    return "\n".join(lines)


def run_mine(
    paths: ChroniclePaths,
    agents: list[str],
    since: Optional[str] = None,
    until: Optional[str] = None,
    include_all_logs: bool = False,
) -> dict[str, Any]:
    """Run full or incremental mining and write results atomically to work/."""
    commits = mine_git_commits(paths.repo_root, since=since, until=until)
    agent_results: dict[str, dict[str, Any]] = {}
    for agent in agents:
        adir = paths.data_dir / agent
        if adir.exists():
            agent_results[agent] = mine_agent(
                agent, adir, since=since, until=until, include_all_logs=include_all_logs
            )

    bursts = detect_burst_hours(agent_results)

    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "since": since,
        "until": until,
        "commits": commits,
        "agents": agent_results,
        "bursts": bursts,
    }

    paths.work_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.work_dir / "timeline_daily.json", summary)
    atomic_write_text(
        paths.work_dir / "timeline_daily.md",
        render_timeline_markdown(commits, agent_results),
    )
    atomic_write_json(
        paths.work_dir / "hooks.json",
        {
            "generated_at": summary["generated_at"],
            "bursts": bursts,
            "thought_vs_said": {
                ag: res["thought_vs_said"] for ag, res in agent_results.items()
            },
            "tool_first_seen": {
                ag: res["tool_first_seen"] for ag, res in agent_results.items()
            },
            "summary_milestones": {
                ag: res["summary_milestones"] for ag, res in agent_results.items()
            },
        },
    )
    atomic_write_text(
        paths.work_dir / "hooks.md",
        render_hooks_markdown(agent_results, bursts),
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine Thunk & Wisp archives (read-only).")
    parser.add_argument("--since", help="Start date YYYY-MM-DD (inclusive)")
    parser.add_argument("--until", help="End date YYYY-MM-DD (inclusive)")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Start from last_date in state/watermark.json",
    )
    parser.add_argument(
        "--agents",
        default="thunk,wisp",
        help="Comma-separated agent directory names under data/",
    )
    parser.add_argument(
        "--all-logs",
        action="store_true",
        help="Also scan session JSONL logs after memory.db started storing tool_calls",
    )
    args = parser.parse_args()

    paths = ChroniclePaths.default()
    since = args.since
    if args.incremental and not since:
        wm = load_watermark(paths.watermark_path)
        since = wm.get("last_date")

    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    res = run_mine(
        paths,
        agents=agents,
        since=since,
        until=args.until,
        include_all_logs=args.all_logs,
    )
    print(
        f"Mined {len(res['commits'])} commits across {len(res['agents'])} agent(s). "
        f"Outputs written to {paths.work_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
