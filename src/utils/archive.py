from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple


_TZ_ABBREV_OFFSETS = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "PST": -8,
    "PDT": -7,
    "MST": -7,
    "MDT": -6,
    "CST": -6,
    "CDT": -5,
    "EST": -5,
    "EDT": -4,
}


def get_active_archival_log_id(agent: Any) -> Optional[int]:
    """
    Returns the most recent persisted `archival_log.id` (`msg['_db_id']`) from `agent.messages`
    (falling back to `TieredMemoryComponent._last_user_db_id` if available).
    """
    if agent is None:
        return None

    messages = getattr(agent, "messages", None)
    if isinstance(messages, list):
        for msg in reversed(messages):
            if not isinstance(msg, dict):
                continue
            raw_id = msg.get("_db_id")
            if raw_id is not None:
                try:
                    val = int(raw_id)
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    continue

    for comp in getattr(agent, "components", []) or []:
        last_uid = getattr(comp, "_last_user_db_id", None)
        if last_uid is not None:
            try:
                val = int(last_uid)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                continue
    return None


def parse_log_id_arg(raw_id: Any) -> Optional[int]:
    """Parses an integer log_id from ints or strings like '212015', '#212015', or 'log #212015'."""
    if raw_id is None or isinstance(raw_id, bool):
        return None
    if isinstance(raw_id, (int, float)):
        val = int(raw_id)
        return val if val > 0 else None
    s = str(raw_id).strip()
    if not s:
        return None
    m = re.search(r"(\d+)", s)
    if not m:
        return None
    val = int(m.group(1))
    return val if val > 0 else None


def parse_timestamp_to_utc_sql(raw_ts: str) -> Tuple[Optional[str], bool]:
    """
    Parses an ISO-8601, 'YYYY-MM-DD HH:MM[:SS]', 'YYYY-MM-DD', or Unix epoch timestamp string
    into SQLite's UTC format ('YYYY-MM-DD HH:MM:SS').
    Returns `(utc_sql_str, had_explicit_tz)`.
    """
    s = (raw_ts or "").strip()
    if not s:
        return None, False

    # 1. Unix epoch seconds or milliseconds
    if re.fullmatch(r"\d{10}(?:\.\d+)?", s):
        dt = datetime.fromtimestamp(float(s), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S"), True
    if re.fullmatch(r"\d{13}", s):
        dt = datetime.fromtimestamp(int(s) / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S"), True

    # 2. Trailing timezone abbreviation (e.g. '2026-12-28 14:22:14 PST' or '... UTC')
    had_tz = False
    tz_info: Optional[timezone] = None
    m_abbr = re.match(r"^(.*?)\s+([A-Za-z]{1,4})$", s)
    if m_abbr and m_abbr.group(2).upper() in _TZ_ABBREV_OFFSETS:
        offset_hours = _TZ_ABBREV_OFFSETS[m_abbr.group(2).upper()]
        tz_info = timezone(timedelta(hours=offset_hours))
        s = m_abbr.group(1).strip()
        had_tz = True

    # 3. Bare date 'YYYY-MM-DD'
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        if tz_info is not None:
            dt_local = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=tz_info)
            return dt_local.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), True
        return f"{s} 00:00:00", False

    # 4. ISO-8601 (with or without Z / +HH:MM / -HH:MM)
    iso_candidate = s.replace("Z", "+00:00") if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), True
        if tz_info is not None:
            dt = dt.replace(tzinfo=tz_info).astimezone(timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M:%S"), True
        return dt.strftime("%Y-%m-%d %H:%M:%S"), had_tz
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(s, fmt)
            if tz_info is not None:
                dt = dt.replace(tzinfo=tz_info).astimezone(timezone.utc)
                return dt.strftime("%Y-%m-%d %H:%M:%S"), True
            return dt.strftime("%Y-%m-%d %H:%M:%S"), had_tz
        except ValueError:
            continue

    return None, False


def _head_tail_trim(text: str, max_chars: int = 900, label: str = "output") -> str:
    raw = (text or "").strip()
    if len(raw) <= max_chars:
        return raw
    head_len = int(max_chars * 0.70)
    tail_len = max_chars - head_len
    omitted = len(raw) - (head_len + tail_len)
    return (
        f"{raw[:head_len].rstrip()}...\n"
        f"[{label} truncated ({omitted} chars)]\n"
        f"...{raw[-tail_len:].lstrip()}"
    )


def format_archive_entry(
    row_id: int,
    thread_id: str,
    role: str,
    content: Optional[str],
    timestamp: Optional[str],
    raw_tool_calls: Optional[str] = None,
    tool_name: Optional[str] = None,
) -> Optional[str]:
    """Formats a single archival_log row with unpacked tool_calls and bounded tool outputs."""
    raw_text = str(content or "").strip()
    if raw_text.startswith("[System Clock]"):
        return None

    role_str = str(role or "user").strip()
    tid_str = str(thread_id or "main").strip() or "main"
    ts_str = str(timestamp or "unknown").strip()

    # Strip legacy inline subconscious prefix if present on ancient rows
    if role_str == "user" and raw_text.startswith("[Subconscious Recall Triggered"):
        parts = raw_text.split("--- End Recall ---\n\n", 1)
        if len(parts) == 2:
            raw_text = parts[1].strip()

    tc_summary = ""
    if raw_tool_calls:
        try:
            tcs = json.loads(raw_tool_calls)
            if isinstance(tcs, list) and tcs:
                tc_parts = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    fn_name = str(tc.get("name") or fn_obj.get("name") or "tool")
                    raw_args = tc.get("arguments") if "arguments" in tc else fn_obj.get("arguments")
                    args_str = (
                        json.dumps(raw_args, ensure_ascii=False)
                        if isinstance(raw_args, (dict, list))
                        else str(raw_args or "{}")
                    ).strip()
                    args_str = _head_tail_trim(args_str, max_chars=500, label="tool args")
                    tc_parts.append(f"{fn_name}({args_str})")
                if tc_parts:
                    tc_summary = "[Calls: " + "; ".join(tc_parts) + "]"
        except Exception:
            pass

    if role_str == "tool":
        role_label = f"tool:{tool_name}" if tool_name else "tool"
        body = _head_tail_trim(raw_text, max_chars=900, label="tool output")
    else:
        role_label = role_str
        base = "" if (raw_text == "[Tool Calls Requested]" and tc_summary) else raw_text
        base = _head_tail_trim(base, max_chars=1800, label="message")
        body = f"{base}\n{tc_summary}".strip() if (base and tc_summary) else (base or tc_summary)

    if not body:
        body = "(empty)"
    return f"[#{row_id} | {ts_str} UTC | {tid_str} | {role_label}]\n{body}"


class ArchiveLogReader:
    """
    Read-only `archival_log` window seeker and directional pager maintaining
    per-thread (or per-request) `head_id` (oldest boundary) and `tail_id` (newest boundary) cursors.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.head_id: Optional[int] = None
        self.tail_id: Optional[int] = None
        self.thread_filter: str = ""

    def _connect_ro(self) -> sqlite3.Connection:
        abs_path = os.path.abspath(self.db_path)
        uri = f"{Path(abs_path).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @staticmethod
    def _normalize_thread_filter(thread: str) -> str:
        t = (thread or "").strip()
        if t.lower() in ("", "all", "*", "any", "both"):
            return ""
        return t

    @staticmethod
    def _select_columns(conn: sqlite3.Connection) -> Tuple[str, Dict[str, bool]]:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(archival_log)").fetchall()}
        if not cols:
            return "", {}
        flags = {
            "thread_id": "thread_id" in cols,
            "tool_calls": "tool_calls" in cols,
            "name": "name" in cols,
        }
        sel = ", ".join(
            [
                "id",
                "thread_id" if flags["thread_id"] else "'main' AS thread_id",
                "role",
                "content",
                "timestamp",
                "tool_calls" if flags["tool_calls"] else "NULL AS tool_calls",
                "name" if flags["name"] else "NULL AS name",
            ]
        )
        return sel, flags

    @staticmethod
    def _thread_clause(thread_filter: str, has_thread_col: bool) -> Tuple[str, List[Any]]:
        if not thread_filter:
            return " AND (content IS NULL OR content NOT LIKE '[System Clock]%')", []
        if not has_thread_col:
            if thread_filter == "main":
                return " AND (content IS NULL OR content NOT LIKE '[System Clock]%')", []
            return " AND 1=0", []
        return " AND thread_id = ? AND (content IS NULL OR content NOT LIKE '[System Clock]%')", [thread_filter]

    def read_archive(
        self,
        log_id: Any = None,
        timestamp: str = "",
        before: int = 10,
        after: int = 10,
        thread: str = "",
        search: str = "",
    ) -> str:
        if not self.db_path or not os.path.exists(self.db_path):
            return "Error: Archival log database not found."

        try:
            before_n = max(0, min(50, int(before)))
        except (TypeError, ValueError):
            before_n = 10
        try:
            after_n = max(0, min(50, int(after)))
        except (TypeError, ValueError):
            after_n = 10

        parsed_id = parse_log_id_arg(log_id)
        clean_ts = (timestamp or "").strip()
        clean_search = (search or "").strip()
        t_filter = self._normalize_thread_filter(thread)

        if parsed_id is None and not clean_ts and not clean_search:
            return (
                "Error: Provide at least one anchor parameter: `log_id` (e.g. 212015), "
                "`timestamp` (e.g. '2026-12-28 22:22:00Z' or '2026-12-28 14:22:00 PST'), "
                "or `search` (e.g. 'CUDA')."
            )

        conn = self._connect_ro()
        try:
            sel_sql, flags = self._select_columns(conn)
            if not sel_sql:
                return "(No archival_log table found yet.)"

            t_sql, t_params = self._thread_clause(t_filter, flags["thread_id"])
            anchor_note = ""
            extra_hits_note = ""
            anchor_row: Optional[Tuple[Any, ...]] = None

            # 1. Resolve anchor row
            if parsed_id is not None:
                anchor_row = conn.execute(
                    f"SELECT {sel_sql} FROM archival_log WHERE id = ?{t_sql} LIMIT 1",
                    (parsed_id, *t_params),
                ).fetchone()
                if anchor_row is None:
                    # Fallback to closest row <= parsed_id (or >= parsed_id if before start) matching thread filter
                    anchor_row = conn.execute(
                        f"SELECT {sel_sql} FROM archival_log WHERE id <= ?{t_sql} ORDER BY id DESC LIMIT 1",
                        (parsed_id, *t_params),
                    ).fetchone()
                if anchor_row is None:
                    anchor_row = conn.execute(
                        f"SELECT {sel_sql} FROM archival_log WHERE id >= ?{t_sql} ORDER BY id ASC LIMIT 1",
                        (parsed_id, *t_params),
                    ).fetchone()
                if anchor_row is None:
                    scope_msg = f" on thread '{t_filter}'" if t_filter else ""
                    return f"No archival_log entries found near log_id={parsed_id}{scope_msg}."
                anchor_note = f"Anchored on log #{anchor_row[0]}" + (
                    f" (requested #{parsed_id})" if int(anchor_row[0]) != parsed_id else ""
                )

            elif clean_ts:
                utc_sql, had_tz = parse_timestamp_to_utc_sql(clean_ts)
                if not utc_sql:
                    return (
                        f"Error: Could not parse timestamp '{clean_ts}'. "
                        "Use ISO-8601 ('2026-12-28T22:22:00Z' or '2026-12-28T14:22:00-08:00') or 'YYYY-MM-DD HH:MM:SS'."
                    )
                anchor_row = conn.execute(
                    f"""
                    SELECT {sel_sql} FROM archival_log
                    WHERE timestamp IS NOT NULL
                      AND REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') >= ?{t_sql}
                    ORDER BY id ASC LIMIT 1
                    """,
                    (utc_sql, *t_params),
                ).fetchone()
                if anchor_row is None:
                    anchor_row = conn.execute(
                        f"""
                        SELECT {sel_sql} FROM archival_log
                        WHERE timestamp IS NOT NULL{t_sql}
                        ORDER BY id DESC LIMIT 1
                        """,
                        tuple(t_params),
                    ).fetchone()
                if anchor_row is None:
                    return f"No archival_log entries found near timestamp '{clean_ts}'."
                tz_hint = "" if had_tz else " (interpreted as UTC)"
                anchor_note = f"Anchored at #{anchor_row[0]} near {utc_sql} UTC{tz_hint}"

            else:
                # Search mode
                tokens = [tok.lower() for tok in re.findall(r"\S+", clean_search) if tok.strip()]
                search_clauses: List[str] = []
                s_params: List[Any] = []
                for tok in tokens[:6]:
                    pat = f"%{tok}%"
                    sub = ["LOWER(COALESCE(content, '')) LIKE ?"]
                    s_params.append(pat)
                    if flags["tool_calls"]:
                        sub.append("LOWER(COALESCE(tool_calls, '')) LIKE ?")
                        s_params.append(pat)
                    if flags["name"]:
                        sub.append("LOWER(COALESCE(name, '')) LIKE ?")
                        s_params.append(pat)
                    search_clauses.append("(" + " OR ".join(sub) + ")")

                where_search = " AND ".join(search_clauses) if search_clauses else "1=1"
                ts_bound_sql = ""
                if clean_ts:
                    utc_sql, _ = parse_timestamp_to_utc_sql(clean_ts)
                    if utc_sql:
                        ts_bound_sql = " AND REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') <= ?"
                        s_params.append(utc_sql)

                matches = conn.execute(
                    f"""
                    SELECT id, timestamp, {"thread_id" if flags["thread_id"] else "'main'"}
                    FROM archival_log
                    WHERE {where_search}{ts_bound_sql}{t_sql}
                    ORDER BY id DESC
                    LIMIT 8
                    """,
                    (*s_params, *t_params),
                ).fetchall()
                if not matches:
                    scope_msg = f" on thread '{t_filter}'" if t_filter else ""
                    return f"No archival_log entries found matching '{clean_search}'{scope_msg}."

                best_id = int(matches[0][0])
                anchor_row = conn.execute(
                    f"SELECT {sel_sql} FROM archival_log WHERE id = ? LIMIT 1",
                    (best_id,),
                ).fetchone()
                anchor_note = f"Anchored on most recent match #{best_id} for '{clean_search}'"
                if len(matches) > 1:
                    older_list = ", ".join(f"#{m[0]} ({m[1]} UTC, {m[2]})" for m in matches[1:6])
                    extra_hits_note = f"\nOlder matching log IDs: {older_list}"

            assert anchor_row is not None
            anchor_id = int(anchor_row[0])

            before_rows: List[Tuple[Any, ...]] = []
            if before_n > 0:
                before_rows = conn.execute(
                    f"""
                    SELECT {sel_sql} FROM archival_log
                    WHERE id < ?{t_sql}
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (anchor_id, *t_params, before_n),
                ).fetchall()
                before_rows.reverse()

            after_rows: List[Tuple[Any, ...]] = []
            if after_n > 0:
                after_rows = conn.execute(
                    f"""
                    SELECT {sel_sql} FROM archival_log
                    WHERE id > ?{t_sql}
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (anchor_id, *t_params, after_n),
                ).fetchall()

            window_rows = list(before_rows) + [anchor_row] + list(after_rows)
        finally:
            conn.close()

        formatted_blocks: List[str] = []
        kept_ids: List[int] = []
        for r in window_rows:
            entry = format_archive_entry(int(r[0]), r[1], r[2], r[3], r[4], r[5], r[6])
            if entry is not None:
                formatted_blocks.append(entry)
                kept_ids.append(int(r[0]))

        if not kept_ids:
            return f"No substantive archival_log entries found around #{anchor_id}."

        self.head_id = kept_ids[0]
        self.tail_id = kept_ids[-1]
        self.thread_filter = t_filter

        scope_label = f"thread='{t_filter}'" if t_filter else "all threads"
        header = (
            f"=== Archival Log Window ({scope_label} | {anchor_note} | "
            f"showing {len(kept_ids)} entries | head=#{self.head_id}, tail=#{self.tail_id}) ==="
            f"{extra_hits_note}"
        )
        footer = (
            f"=== Archive Cursor: head=#{self.head_id} (oldest), tail=#{self.tail_id} (newest) — "
            "use `scroll_archive(direction='older'|'newer', count=15)` to page further ==="
        )
        return header + "\n\n" + "\n\n".join(formatted_blocks) + "\n\n" + footer

    def scroll_archive(self, direction: str = "older", count: int = 15) -> str:
        if not self.db_path or not os.path.exists(self.db_path):
            return "Error: Archival log database not found."
        if self.head_id is None or self.tail_id is None:
            return (
                "Error: No active archive cursor on this thread yet. "
                "Call `read_archive(log_id=..., timestamp=..., or search=...)` first to open a window."
            )

        dir_norm = (direction or "older").strip().lower()
        older_aliases = {"older", "back", "backward", "backwards", "prev", "previous", "earlier", "before", "up"}
        newer_aliases = {"newer", "forward", "forwards", "next", "later", "after", "down"}

        if dir_norm in older_aliases:
            going_older = True
        elif dir_norm in newer_aliases:
            going_older = False
        else:
            return (
                f"Error: Invalid direction '{direction}'. Use 'older' (backward in time from head=#{self.head_id}) "
                f"or 'newer' (forward in time from tail=#{self.tail_id})."
            )

        try:
            capped_count = max(1, min(50, int(count)))
        except (TypeError, ValueError):
            capped_count = 15

        conn = self._connect_ro()
        try:
            sel_sql, flags = self._select_columns(conn)
            if not sel_sql:
                return "(No archival_log table found yet.)"
            t_sql, t_params = self._thread_clause(self.thread_filter, flags["thread_id"])

            if going_older:
                rows = conn.execute(
                    f"""
                    SELECT {sel_sql} FROM archival_log
                    WHERE id < ?{t_sql}
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (self.head_id, *t_params, capped_count),
                ).fetchall()
                rows = list(reversed(rows))
            else:
                rows = conn.execute(
                    f"""
                    SELECT {sel_sql} FROM archival_log
                    WHERE id > ?{t_sql}
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (self.tail_id, *t_params, capped_count),
                ).fetchall()
        finally:
            conn.close()

        formatted_blocks: List[str] = []
        page_ids: List[int] = []
        for r in rows:
            entry = format_archive_entry(int(r[0]), r[1], r[2], r[3], r[4], r[5], r[6])
            if entry is not None:
                formatted_blocks.append(entry)
                page_ids.append(int(r[0]))

        scope_label = f"thread='{self.thread_filter}'" if self.thread_filter else "all threads"
        if not page_ids:
            bound_name = f"beginning before head=#{self.head_id}" if going_older else f"end after tail=#{self.tail_id}"
            return (
                f"Reached {bound_name} of archival_log ({scope_label}). "
                f"Cursor unchanged: head=#{self.head_id}, tail=#{self.tail_id}."
            )

        if going_older:
            prev_head = self.head_id
            self.head_id = page_ids[0]
            step_desc = f"paged OLDER before #{prev_head} -> #{page_ids[0]}..#{page_ids[-1]}"
        else:
            prev_tail = self.tail_id
            self.tail_id = page_ids[-1]
            step_desc = f"paged NEWER after #{prev_tail} -> #{page_ids[0]}..#{page_ids[-1]}"

        header = (
            f"=== Archival Log Page ({scope_label} | {step_desc} | "
            f"showing {len(page_ids)} entries | span head=#{self.head_id}, tail=#{self.tail_id}) ==="
        )
        footer = (
            f"=== Archive Cursor: head=#{self.head_id} (oldest), tail=#{self.tail_id} (newest) ==="
        )
        return header + "\n\n" + "\n\n".join(formatted_blocks) + "\n\n" + footer
