import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid

from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)

from src.components.base import BaseComponent
from src.components.notes import DEFAULT_SELF_ORACLE_PROMPT, StructuredNotesComponent
from src.components.skills import SkillComponent
from src.components.tasks import TaskQueueComponent
from src.components.vector_memory import VectorMemoryComponent
from src.components.workspace import WorkspaceComponent
from src.core.agent import AgentCore
from src.core.llm import (
    LLMResult,
    accumulate_llm_stream,
    apply_result_to_span,
    build_llm_client,
    complete_stateless,
)
from src.utils.archive import (
    ArchiveLogReader,
    format_archive_entry,
    parse_log_id_arg,
    parse_timestamp_to_utc_sql,
)
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens
from src.utils.schema import function_to_schema


_TOOL_ARG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "log_id": ("archival_log_id", "db_id", "near_db", "near_id", "entry_id", "id"),
    "timestamp": ("ts", "time", "at", "near_time"),
    "direction": ("dir",),
    "path": ("filepath", "file_path", "filename", "subdir"),
    "subdir": ("path", "filepath", "file_path"),
    "query": ("q", "search", "keywords"),
    "key": ("note_key", "path"),
}


@dataclass
class SelfOracleResult:
    request_id: str
    question: str
    answer: str
    model: str
    provider: str
    turns_used: int
    tool_calls_count: int
    folds_performed: int
    duration_ms: float
    total_usage: Dict[str, int] = field(default_factory=dict)
    preloaded_archive: str = ""
    trace: List[Dict[str, Any]] = field(default_factory=list)


class SelfOracleToolkit:
    """
    Isolated, per-request read-only toolkit for a single `self_oracle` Librarian run.
    Holds its own `ArchiveLogReader` `(head_id, tail_id)` cursors and opens SQLite databases
    with `?mode=ro` so multiple parallel Librarian runs share zero mutable state and cannot
    mutate agent memory, bookmarks, or Hebbian belief weights.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        *,
        memory_db_path: Optional[str] = None,
        notes_db_path: Optional[str] = None,
        tasks_db_path: Optional[str] = None,
        skills_dir: Optional[str] = None,
        workspace_dir: Optional[str] = None,
        vector_comp: Optional[Any] = None,
    ):
        self.config = config
        self.memory_db_path = memory_db_path or (config.get("memory") or {}).get("db_path") or ""
        self.notes_db_path = notes_db_path or (config.get("notes") or {}).get("db_path") or ""
        self.tasks_db_path = tasks_db_path or (config.get("tasks") or {}).get("db_path") or ""
        self.skills_dir = skills_dir or (config.get("skills") or {}).get("skills_dir") or ""
        self.workspace_dir = workspace_dir or (config.get("workspace") or {}).get("workspace_dir") or ""

        self.archive_reader = ArchiveLogReader(self.memory_db_path)
        self._notes_comp: Optional[StructuredNotesComponent] = (
            StructuredNotesComponent(db_path=self.notes_db_path)
            if self.notes_db_path and os.path.exists(self.notes_db_path)
            else None
        )
        self._tasks_comp: Optional[TaskQueueComponent] = (
            TaskQueueComponent(db_path=self.tasks_db_path)
            if self.tasks_db_path and os.path.exists(self.tasks_db_path)
            else None
        )
        self._skills_comp: Optional[SkillComponent] = (
            SkillComponent(skills_dir=self.skills_dir)
            if self.skills_dir and os.path.isdir(self.skills_dir)
            else None
        )
        self._workspace_comp: Optional[WorkspaceComponent] = None
        if self.workspace_dir and os.path.isdir(self.workspace_dir):
            try:
                self._workspace_comp = WorkspaceComponent(
                    workspace_dir=self.workspace_dir,
                    live_db_path=self.memory_db_path or None,
                )
            except Exception:
                self._workspace_comp = None

        self._vector_comp = vector_comp
        if self._vector_comp is None and (config.get("vectordb") or {}).get("memory_collection"):
            try:
                self._vector_comp = VectorMemoryComponent(thread_id="librarian")
            except Exception:
                self._vector_comp = None

    def _connect_ro(self, db_path: str) -> sqlite3.Connection:
        uri = f"{Path(os.path.abspath(db_path)).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def get_tools(self) -> List[Callable[..., Any]]:
        tools: List[Callable[..., Any]] = [
            self.read_archive,
            self.scroll_archive,
            self.search_archive,
            self.search_beliefs,
            self.search_notes,
            self.list_note_keys,
            self.get_note,
        ]
        if self._vector_comp is not None:
            tools.append(self.search_memories)
        if self._tasks_comp is not None:
            tools.extend(self._tasks_comp.get_read_only_tools())
        if self._skills_comp is not None:
            tools.extend(self._skills_comp.get_read_only_tools())
        if self._workspace_comp is not None:
            tools.extend(self._workspace_comp.get_read_only_tools())
        return tools

    def read_archive(
        self,
        log_id: int = None,
        timestamp: str = "",
        before: int = 12,
        after: int = 12,
        thread: str = "",
        search: str = "",
    ) -> str:
        """
        Opens a chronological window in `archival_log` around `log_id`, `timestamp` (UTC or PST),
        or `search` keywords, setting this investigation's `head` (oldest) and `tail` (newest) cursors.
        """
        return self.archive_reader.read_archive(
            log_id=log_id,
            timestamp=timestamp,
            before=before,
            after=after,
            thread=thread,
            search=search,
        )

    def scroll_archive(self, direction: str = "older", count: int = 15) -> str:
        """
        Pages further backward in time (`direction='older'`) before `head` or forward in time
        (`direction='newer'`) after `tail` in `archival_log`.
        """
        return self.archive_reader.scroll_archive(direction=direction, count=count)

    def search_archive(
        self,
        query: str,
        since: str = "",
        until: str = "",
        thread: str = "",
        limit: int = 15,
    ) -> str:
        """
        Searches `archival_log` across history for rows matching all whitespace-separated keywords
        in `query` (across message content, tool_calls arguments, and tool names), optionally bounded
        by `since` / `until` timestamps and `thread` ('mind', 'social', or '' for all).
        Returns matching `log #<id>` entries so you can inspect any hit in context with `read_archive(log_id=...)`.
        """
        clean_q = (query or "").strip()
        if not clean_q:
            return "Error: `query` cannot be empty."
        if not self.memory_db_path or not os.path.exists(self.memory_db_path):
            return "Error: Archival log database not found."

        try:
            capped_limit = max(1, min(30, int(limit)))
        except (TypeError, ValueError):
            capped_limit = 15

        tokens = [t.lower() for t in re.findall(r"\S+", clean_q) if t.strip()][:8]
        if not tokens:
            return "Error: `query` must contain at least one keyword."

        conn = self._connect_ro(self.memory_db_path)
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(archival_log)").fetchall()}
            if not cols:
                return "(No archival_log table found.)"

            has_tid = "thread_id" in cols
            has_tc = "tool_calls" in cols
            has_name = "name" in cols

            clauses: List[str] = ["(content IS NULL OR content NOT LIKE '[System Clock]%')"]
            params: List[Any] = []

            for tok in tokens:
                pat = f"%{tok}%"
                or_parts = ["LOWER(COALESCE(content, '')) LIKE ?"]
                params.append(pat)
                if has_tc:
                    or_parts.append("LOWER(COALESCE(tool_calls, '')) LIKE ?")
                    params.append(pat)
                if has_name:
                    or_parts.append("LOWER(COALESCE(name, '')) LIKE ?")
                    params.append(pat)
                clauses.append("(" + " OR ".join(or_parts) + ")")

            t_clean = (thread or "").strip()
            if t_clean and t_clean.lower() not in ("all", "*", "both"):
                if has_tid:
                    clauses.append("thread_id = ?")
                    params.append(t_clean)
                elif t_clean != "main":
                    return f"No archival_log matches found on thread '{t_clean}'."

            if since and since.strip():
                since_utc, _ = parse_timestamp_to_utc_sql(since)
                if since_utc:
                    clauses.append("REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') >= ?")
                    params.append(since_utc)

            if until and until.strip():
                until_utc, _ = parse_timestamp_to_utc_sql(until)
                if until_utc:
                    # If user passed a bare YYYY-MM-DD for `until`, include the whole day
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", until.strip()):
                        until_utc = f"{until.strip()} 23:59:59"
                    clauses.append("REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') <= ?")
                    params.append(until_utc)

            where_sql = " AND ".join(clauses)
            sel_sql = ", ".join(
                [
                    "id",
                    "thread_id" if has_tid else "'main'",
                    "role",
                    "content",
                    "timestamp",
                    "tool_calls" if has_tc else "NULL",
                    "name" if has_name else "NULL",
                ]
            )
            total_matches = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM archival_log WHERE {where_sql}",
                    tuple(params),
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"SELECT {sel_sql} FROM archival_log WHERE {where_sql} ORDER BY id DESC LIMIT ?",
                (*params, capped_limit),
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            return f"No archival_log entries matched '{clean_q}'."

        lines = [
            f"=== Archive Search Hits for '{clean_q}' (showing {len(rows)} newest of {total_matches} total matches) ==="
        ]
        for r in reversed(rows):
            entry = format_archive_entry(int(r[0]), r[1], r[2], r[3], r[4], r[5], r[6])
            if entry:
                if len(entry) > 550:
                    entry = entry[:520].rstrip() + " ...[use read_archive(log_id=" + str(r[0]) + ") for full window]"
                lines.append(entry)
        return "\n\n".join(lines)

    def search_beliefs(
        self,
        query: str,
        include_retracted: bool = True,
        limit: int = 12,
    ) -> str:
        """
        Searches the epistemic belief graph (`beliefs` + `beliefs_fts`) in read-only mode
        (without bumping activation counts or Hebbian weights), returning active stances,
        retracted/superseded tombstones, revision notes, and `log #<id>` evidence_refs.
        """
        clean_q = (query or "").strip()
        if not clean_q:
            return "Error: `query` cannot be empty."
        if not self.memory_db_path or not os.path.exists(self.memory_db_path):
            return "No belief database found."

        try:
            capped_limit = max(1, min(30, int(limit)))
        except (TypeError, ValueError):
            capped_limit = 12

        conn = self._connect_ro(self.memory_db_path)
        try:
            has_beliefs = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='beliefs'"
                ).fetchone()
                is not None
            )
            if not has_beliefs:
                return "(No beliefs table initialized in memory.db.)"

            tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{2,}", clean_q)][:12]
            status_filter = "" if include_retracted else " AND b.status NOT IN ('refuted', 'superseded')"

            rows: List[Tuple[Any, ...]] = []
            if tokens:
                fts_expr = " OR ".join(f'"{t}"*' for t in tokens)
                try:
                    rows = conn.execute(
                        f"""
                        SELECT b.id, b.status, b.epistemic_bucket, b.confidence, b.claim,
                               b.revision_note, b.evidence_refs, b.updated_at
                        FROM beliefs_fts f
                        JOIN beliefs b ON b.id = f.rowid
                        WHERE beliefs_fts MATCH ?{status_filter}
                        ORDER BY bm25(beliefs_fts) ASC, b.id DESC
                        LIMIT ?
                        """,
                        (fts_expr, capped_limit),
                    ).fetchall()
                except Exception:
                    rows = []

            if not rows:
                like_pat = f"%{clean_q.lower()}%"
                rows = conn.execute(
                    f"""
                    SELECT b.id, b.status, b.epistemic_bucket, b.confidence, b.claim,
                           b.revision_note, b.evidence_refs, b.updated_at
                    FROM beliefs b
                    WHERE (LOWER(b.claim) LIKE ? OR LOWER(COALESCE(b.revision_note, '')) LIKE ?){status_filter}
                    ORDER BY b.id DESC
                    LIMIT ?
                    """,
                    (like_pat, like_pat, capped_limit),
                ).fetchall()
        finally:
            conn.close()

        if not rows:
            return f"No beliefs matched '{clean_q}'."

        out = [f"=== Belief Graph Matches for '{clean_q}' ({len(rows)} results) ==="]
        for bid, st, bkt, conf, claim, rev, ev_raw, uts in rows:
            refs_str = ""
            if ev_raw:
                try:
                    ev_list = json.loads(str(ev_raw))
                    int_refs = [f"#{int(x)}" for x in ev_list if str(x).isdigit()]
                    if int_refs:
                        refs_str = f" | evidence_logs: {', '.join(int_refs[:5])}"
                except Exception:
                    pass
            rev_str = f"\n  Revision/Retraction Note: {rev}" if rev else ""
            out.append(
                f"- [belief #{bid} | status={st} | bucket={bkt} | conf={float(conf or 0.0):.2f} | updated={uts}{refs_str}]\n"
                f"  Claim: {claim}{rev_str}"
            )
        return "\n".join(out)

    def search_notes(self, query: str, prefix: str = "", limit: int = 8) -> str:
        """
        Searches all structured notes in `notes.db` (including general notes, `assistant/*` dossiers,
        and `dreams/*` dream journals) using FTS5 + keyword ranking.
        """
        clean_q = (query or "").strip()
        if not clean_q:
            return "Error: `query` cannot be empty."
        if self._notes_comp is None:
            return "No notes database configured."

        try:
            capped_limit = max(1, min(20, int(limit)))
        except (TypeError, ValueError):
            capped_limit = 8

        hits = self._notes_comp.search_notes_structured(
            clean_q,
            limit=capped_limit * 2 if prefix else capped_limit,
            exclude_prefixes=("prompts/",),
        )
        clean_pref = (prefix or "").strip().lstrip("/").lower()
        if clean_pref:
            hits = [h for h in hits if h["key"].lower().startswith(clean_pref)]
        hits = hits[:capped_limit]

        if not hits:
            return f"No structured notes matched '{clean_q}'" + (f" under prefix '{prefix}'." if prefix else ".")

        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{2,}", clean_q)]
        blocks = [f"=== Structured Note Matches for '{clean_q}' ({len(hits)} results) ==="]
        for h in hits:
            ulid = h.get("updated_log_id")
            log_part = f", log #{ulid}" if ulid is not None else ""
            snippet = self._notes_comp._extract_snippet(h.get("content") or "", tokens, max_chars=700)
            blocks.append(f"--- Note '{h['key']}' (Summary: {h.get('summary') or ''}{log_part}) ---\n{snippet}")
        return "\n\n".join(blocks)

    def list_note_keys(self, path: str = "") -> str:
        """Lists note keys and pseudo-directories under `path` (leave empty for root, or pass e.g. 'assistant', 'dreams')."""
        if self._notes_comp is None:
            return "No notes database configured."
        return json.dumps(self._notes_comp.list_note_keys(path=path), indent=2)

    def get_note(self, key: str, offset_chars: int = 0, max_chars: int = 8000) -> str:
        """
        Reads the content of note `key` from `notes.db`. Large notes (> `max_chars`) can be paged
        with `offset_chars` so massive book-walk notes don't flood context in one call.
        """
        if self._notes_comp is None:
            return "No notes database configured."
        raw = self._notes_comp.get_note(key)
        if raw.startswith("Error: Note with key "):
            return raw

        try:
            off = max(0, int(offset_chars))
        except (TypeError, ValueError):
            off = 0
        try:
            cap = max(500, min(25000, int(max_chars)))
        except (TypeError, ValueError):
            cap = 8000

        total = len(raw)
        if off == 0 and total <= cap:
            return raw
        sliced = raw[off : off + cap]
        next_off = off + len(sliced)
        more_msg = (
            f"\n\n...[Note '{key}' slice {off}..{next_off} of {total} chars; "
            f"call get_note(key='{key}', offset_chars={next_off}) for next section]..."
            if next_off < total
            else f"\n\n...[End of note '{key}' ({total} chars total)]..."
        )
        return sliced + more_msg

    def search_memories(self, query: str, limit: int = 6) -> str:
        """Searches Qdrant semantic vector memory (`agent_memory`) for saved insights and episodes."""
        if self._vector_comp is None:
            return "Semantic vector memory is not configured."
        try:
            capped = max(1, min(15, int(limit)))
        except (TypeError, ValueError):
            capped = 6
        return self._vector_comp.search_semantic_memory(query, num_results=capped)


class SelfOracleRunner:
    """
    Parallel-safe (`asyncio.Semaphore`), stateless per-request Librarian engine.
    Executes multi-turn read-only investigations using `prompts/self_oracle` without
    polluting `mind`/`social` working memory or `archival_log`.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        provider: Optional[str] = None,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_concurrent: Optional[int] = None,
        max_turns: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        fold_token_watermark: Optional[int] = None,
        preload_before: Optional[int] = None,
        preload_after: Optional[int] = None,
        client: Optional[Any] = None,
        memory_db_path: Optional[str] = None,
        notes_db_path: Optional[str] = None,
        tasks_db_path: Optional[str] = None,
        skills_dir: Optional[str] = None,
        workspace_dir: Optional[str] = None,
        vector_comp: Optional[Any] = None,
        log_file: Optional[str] = None,
    ):
        self.config = config if config is not None else load_config()
        self.agent_name = (self.config.get("agent") or {}).get("name", "Thunk")
        so_cfg = self.config.get("self_oracle") or {}
        llm_cfg = self.config.get("llm") or {}

        raw_api_url = str(
            api_url if api_url is not None else (so_cfg.get("api_url") or "")
        ).strip()
        raw_provider = str(
            provider if provider is not None else (so_cfg.get("provider") or "")
        ).strip().lower()
        if not raw_provider:
            raw_provider = "openai" if raw_api_url else str(llm_cfg.get("provider") or "openai").strip().lower()
        self.provider = raw_provider

        self.api_url = raw_api_url or str(llm_cfg.get("api_url") or "http://localhost:11434/v1")
        self.api_key = str(
            api_key if api_key is not None else (so_cfg.get("api_key") or llm_cfg.get("api_key") or "ollama")
        )
        self.gemini_api_key = (
            gemini_api_key
            or so_cfg.get("gemini_api_key")
            or (self.config.get("oracle") or {}).get("gemini_api_key")
            or llm_cfg.get("gemini_api_key")
        )
        self.model = str(
            model
            if model is not None
            else (so_cfg.get("model") or so_cfg.get("model_name") or llm_cfg.get("model_name") or "gemma4:31b")
        ).strip()

        self.max_concurrent = max(
            1,
            int(max_concurrent if max_concurrent is not None else so_cfg.get("max_concurrent", 4)),
        )
        self.max_turns = max(
            1,
            int(max_turns if max_turns is not None else so_cfg.get("max_turns", 12)),
        )
        self.max_output_tokens = int(
            max_output_tokens
            if max_output_tokens is not None
            else so_cfg.get("max_output_tokens", 8192)
        )
        self.fold_token_watermark = int(
            fold_token_watermark
            if fold_token_watermark is not None
            else so_cfg.get("fold_token_watermark", 40_000)
        )
        self.preload_before = int(
            preload_before if preload_before is not None else so_cfg.get("preload_before", 12)
        )
        self.preload_after = int(
            preload_after if preload_after is not None else so_cfg.get("preload_after", 12)
        )

        self.memory_db_path = memory_db_path or (self.config.get("memory") or {}).get("db_path") or ""
        self.notes_db_path = notes_db_path or (self.config.get("notes") or {}).get("db_path") or ""
        self.tasks_db_path = tasks_db_path or (self.config.get("tasks") or {}).get("db_path") or ""
        self.skills_dir = skills_dir or (self.config.get("skills") or {}).get("skills_dir") or ""
        self.workspace_dir = workspace_dir or (self.config.get("workspace") or {}).get("workspace_dir") or ""
        self.vector_comp = vector_comp
        self.log_file = log_file

        self._injected_client = client
        if client is not None:
            self.client = client
            self.exec_location = "cloud" if self.provider == "gemini" else "local"
        else:
            self.client, self.exec_location = build_llm_client(
                self.config,
                provider=self.provider,
                api_url=self.api_url,
                api_key=self.api_key,
                gemini_api_key=self.gemini_api_key,
                agent_id=f"{self.agent_name.lower()}-librarian",
                stateless=True,
            )

        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._req_counter = 0
        self._bg_tasks: Set[asyncio.Task] = set()

    def register_background_task(self, task: asyncio.Task) -> None:
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def shutdown(self) -> None:
        pending = [t for t in list(self._bg_tasks) if not t.done()]
        self._bg_tasks.clear()
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _emit_audit_event(self, payload: Dict[str, Any]) -> None:
        if not self.log_file:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_file)), exist_ok=True)
            entry = {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "thread_id": str(payload.get("caller_thread") or "librarian"),
                "event": "self_oracle_completed",
                "payload": payload,
            }
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"[SelfOracle] Warning writing audit log: {e}")

    def _next_request_id(self) -> str:
        self._req_counter += 1
        return f"req{self._req_counter}_{uuid.uuid4().hex[:6]}"

    def _resolve_system_prompt(self) -> str:
        if self.notes_db_path and os.path.exists(self.notes_db_path):
            try:
                nc = StructuredNotesComponent(db_path=self.notes_db_path)
                val = nc.assistant_get_note("prompts/self_oracle")
                if val and val.strip():
                    return val.strip()
                nc.ensure_seed_prompts()
                val = nc.assistant_get_note("prompts/self_oracle")
                if val and val.strip():
                    return val.strip()
            except Exception:
                pass
        return DEFAULT_SELF_ORACLE_PROMPT

    def _make_request_toolkit(self) -> SelfOracleToolkit:
        return SelfOracleToolkit(
            self.config,
            memory_db_path=self.memory_db_path,
            notes_db_path=self.notes_db_path,
            tasks_db_path=self.tasks_db_path,
            skills_dir=self.skills_dir,
            workspace_dir=self.workspace_dir,
            vector_comp=self.vector_comp,
        )

    @staticmethod
    def _build_tool_schemas(toolkit: SelfOracleToolkit) -> Tuple[List[Dict[str, Any]], Dict[str, Callable[..., Any]]]:
        schemas: List[Dict[str, Any]] = []
        tool_map: Dict[str, Callable[..., Any]] = {}
        for fn in toolkit.get_tools():
            schemas.append(function_to_schema(fn))
            tool_map[fn.__name__] = fn
        return schemas, tool_map

    async def _execute_readonly_tool(
        self,
        tool_map: Dict[str, Callable[..., Any]],
        name: str,
        args_str: str,
        req_id: str,
    ) -> str:
        with MetricSpan(
            operation="tool_call",
            agent=self.agent_name,
            thread=f"librarian-{req_id}",
            component="self_oracle",
            type=name,
        ) as span:
            span.inc("request_bytes", len((args_str or "").encode("utf-8")))
            if name not in tool_map:
                span.fail()
                err = f"Error: Read-only tool '{name}' not found. Available tools: {sorted(tool_map.keys())}"
                span.inc("response_bytes", len(err.encode("utf-8")))
                return err

            try:
                raw_args = json.loads(args_str) if args_str else {}
                if not isinstance(raw_args, dict):
                    raw_args = {}
            except Exception as e:
                span.fail()
                err = f"Error parsing JSON arguments for '{name}': {e}"
                span.inc("response_bytes", len(err.encode("utf-8")))
                return err

            func = tool_map[name]
            sig = inspect.signature(func)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            valid_params = [
                p.name
                for p in sig.parameters.values()
                if p.name != "self"
                and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ]

            norm_args = dict(raw_args)
            for canonical, aliases in _TOOL_ARG_ALIASES.items():
                if canonical in valid_params and canonical not in norm_args:
                    for al in aliases:
                        if al in norm_args:
                            norm_args[canonical] = norm_args.pop(al)
                            break

            safe_args = (
                norm_args
                if accepts_var_kw
                else {k: v for k, v in norm_args.items() if k in valid_params}
            )

            try:
                if inspect.iscoroutinefunction(func):
                    out = await func(**safe_args)
                else:
                    out = await asyncio.to_thread(func, **safe_args)
                res_str = str(out)
                span.inc("response_bytes", len(res_str.encode("utf-8")))
                return res_str
            except Exception as e:
                span.fail()
                err = f"Error executing '{name}': {e}"
                span.inc("response_bytes", len(err.encode("utf-8")))
                return err

    async def _maybe_fold_scratchpad(
        self,
        messages: List[Dict[str, Any]],
        req_id: str,
        trace_cb: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        In-memory per-request scratchpad fold: if an unusually deep multi-hop investigation
        exceeds `self.fold_token_watermark`, summarizes middle tool turns into a single
        `[Investigation Clues Gathered So Far]` block so context stays bounded without any
        persistent SQLite state.
        """
        if self.fold_token_watermark <= 0 or len(messages) < 6:
            return messages, False

        est_tokens = count_tokens(messages)
        if est_tokens <= self.fold_token_watermark:
            return messages, False

        # Keep system prompt [0], initial user question [1], and the latest assistant+tool group at the tail
        tail_keep = 2
        while tail_keep < len(messages) - 2 and messages[-tail_keep].get("role") == "tool":
            tail_keep += 1

        middle = messages[2:-tail_keep]
        if len(middle) < 2:
            return messages, False

        transcript_parts: List[str] = []
        for m in middle:
            r = str(m.get("role") or "user").upper()
            c = str(m.get("content") or "")
            if m.get("tool_calls"):
                tc_desc = ", ".join(
                    f"{tc.function.name}({tc.function.arguments[:160]})"
                    for tc in m["tool_calls"]
                    if hasattr(tc, "function")
                )
                c = f"{c}\n[Called: {tc_desc}]".strip()
            if len(c) > 1500:
                c = c[:1500] + "...[trimmed]"
            transcript_parts.append(f"[{r}]: {c}")

        fold_prompt = (
            "Condense the following intermediate Librarian search steps into a dense factual scratchpad.\n"
            "Preserve ALL specific `log #<id>` numbers, timestamps, note keys, `belief #<id>` numbers, "
            "and verified findings or dead ends so they do not need to be re-queried.\n\n"
            + "\n\n".join(transcript_parts)
        )

        with MetricSpan(
            operation="llm_call",
            agent=self.agent_name,
            thread=f"librarian-{req_id}",
            component="self_oracle",
            type="scratchpad_fold",
            model=self.model,
            exec_location=self.exec_location,
        ) as span:
            fold_res = await complete_stateless(
                self.client,
                model=self.model,
                messages=[{"role": "user", "content": fold_prompt}],
                max_tokens=8192,
                temperature=0.2,
                agent_id=f"{self.agent_name.lower()}-librarian-{req_id}",
                span=span,
            )

        folded_block = f"[Investigation Clues Gathered So Far]\n{fold_res.text.strip()}"
        new_messages = [
            messages[0],
            messages[1],
            {"role": "user", "content": folded_block},
            *messages[-tail_keep:],
        ]
        if trace_cb is not None:
            trace_cb(
                "scratchpad_folded",
                {
                    "before_tokens": est_tokens,
                    "after_tokens": count_tokens(new_messages),
                    "summary": fold_res.text.strip(),
                },
            )
        return new_messages, True

    async def _call_turn_llm(
        self,
        request_client: Any,
        wire_messages: List[Dict[str, Any]],
        tools_schema: Optional[List[Dict[str, Any]]],
        req_id: str,
    ) -> LLMResult:
        headers = {
            "X-Agent-ID": f"{self.agent_name.lower()}-librarian-{req_id}",
            "X-Cache-Scope": "stateless",
        }
        with MetricSpan(
            operation="llm_call",
            agent=self.agent_name,
            thread=f"librarian-{req_id}",
            component="self_oracle",
            type="librarian_turn",
            model=self.model,
            exec_location=self.exec_location,
        ) as span:
            req_bytes = len(json.dumps(wire_messages, default=str).encode("utf-8"))
            span.inc("request_messages", len(wire_messages))
            span.inc("request_bytes", req_bytes)

            create_kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": wire_messages,
                "max_tokens": self.max_output_tokens,
                "temperature": 0.2,
                "stream": True,
                "stream_options": {"include_usage": True},
                "extra_headers": headers,
            }
            if tools_schema:
                create_kwargs["tools"] = tools_schema
                create_kwargs["tool_choice"] = "auto"

            # Filter optional kwargs if a unit-test mock doesn't accept **kwargs
            from src.core.llm import _filter_callable_kwargs

            filtered = _filter_callable_kwargs(request_client.chat.completions.create, create_kwargs)

            with span.subtimer("llm_call_ms"):
                call_res = request_client.chat.completions.create(**filtered)
                raw_stream = await call_res if inspect.isawaitable(call_res) else call_res
                res = await accumulate_llm_stream(
                    raw_stream,
                    debug_stream=False,
                    strip_all_think_blocks=False,
                )

            apply_result_to_span(
                span,
                res,
                fallback_prompt_text=json.dumps(wire_messages, default=str),
            )
            span.inc("tool_calls", len(res.tool_calls))
            return res

    async def run_query(
        self,
        question: str,
        *,
        near_log_id: Any = None,
        near_time: str = "",
        thread: str = "",
        request_id: Optional[str] = None,
        caller_thread: str = "",
        wait_mode: bool = True,
        trace_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> SelfOracleResult:
        """
        Executes a standalone, fresh-context multi-turn Librarian investigation gated by
        `self._semaphore` (`max_concurrent`), returning `SelfOracleResult`.
        """
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("`question` must not be empty.")

        req_id = request_id or self._next_request_id()
        t0 = time.perf_counter()

        async with self._semaphore:
            toolkit = self._make_request_toolkit()
            tools_schema, tool_map = self._build_tool_schemas(toolkit)
            system_prompt = self._resolve_system_prompt()

            # Build a per-request client when using GeminiOpenAIClientAdapter so its internal
            # `_gemini_part_cache` (thought_signature map) is completely isolated across parallel runs!
            if self._injected_client is not None:
                request_client = self._injected_client
            elif self.provider == "gemini":
                request_client, _ = build_llm_client(
                    self.config,
                    provider="gemini",
                    gemini_api_key=self.gemini_api_key,
                    api_key=self.api_key,
                    agent_id=f"{self.agent_name.lower()}-librarian-{req_id}",
                    stateless=True,
                )
            else:
                request_client = self.client

            parsed_near_id = parse_log_id_arg(near_log_id)
            clean_near_time = (near_time or "").strip()
            preloaded_archive = ""
            if parsed_near_id is not None or clean_near_time:
                preloaded_archive = await asyncio.to_thread(
                    toolkit.read_archive,
                    parsed_near_id,
                    clean_near_time,
                    self.preload_before,
                    self.preload_after,
                    thread,
                    "",
                )

            user_parts = [f"### Question\n{clean_question}"]
            if thread and thread.strip():
                user_parts.append(f"Requested thread focus: `{thread.strip()}`")
            if preloaded_archive:
                user_parts.append(
                    "### Pre-Loaded Archival Log Window (from request parameters; `scroll_archive` cursors are already primed to this window)\n"
                    f"{preloaded_archive}"
                )
            initial_user_msg = "\n\n".join(user_parts)

            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": initial_user_msg},
            ]

            trace: List[Dict[str, Any]] = []
            if trace_callback is not None:
                trace_callback(
                    "session_started",
                    {
                        "request_id": req_id,
                        "agent": self.agent_name,
                        "model": self.model,
                        "provider": self.provider,
                        "question": clean_question,
                        "near_log_id": parsed_near_id,
                        "near_time": clean_near_time,
                        "preloaded_archive": preloaded_archive,
                        "tools": sorted(tool_map.keys()),
                    },
                )

            total_usage: Dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "thinking_tokens": 0,
            }
            turns_used = 0
            tool_calls_count = 0
            folds_performed = 0
            final_answer = ""
            nudged_for_lookup = False

            for turn_idx in range(1, self.max_turns + 1):
                turns_used = turn_idx
                messages, did_fold = await self._maybe_fold_scratchpad(
                    messages,
                    req_id=req_id,
                    trace_cb=trace_callback,
                )
                if did_fold:
                    folds_performed += 1

                wire_messages = AgentCore.normalize_wire_messages(messages)
                turn_t0 = time.perf_counter()
                llm_res = await self._call_turn_llm(
                    request_client,
                    wire_messages,
                    tools_schema=tools_schema,
                    req_id=req_id,
                )
                turn_ms = (time.perf_counter() - turn_t0) * 1000.0

                for uk in total_usage:
                    total_usage[uk] += int(llm_res.usage.get(uk, 0) or 0)

                # Recover text-formatted `[Called tool fn({...})]` if a local model emitted literal text calls
                if not llm_res.tool_calls and llm_res.text and "[Called tool " in llm_res.text:
                    dummy_core = SimpleNamespace(tool_map=tool_map)
                    cleaned_txt, recovered = AgentCore._recover_text_tool_calls(dummy_core, llm_res.text)
                    if recovered:
                        llm_res.text = cleaned_txt
                        llm_res.tool_calls = recovered

                turn_record: Dict[str, Any] = {
                    "turn": turn_idx,
                    "duration_ms": round(turn_ms, 1),
                    "usage": dict(llm_res.usage),
                    "finish_reason": llm_res.finish_reason,
                    "reasoning": llm_res.reasoning,
                    "content": llm_res.text,
                    "has_tool_calls": bool(llm_res.tool_calls),
                    "tool_calls": [],
                }

                assistant_msg: Dict[str, Any] = {"role": "assistant"}
                if llm_res.text:
                    assistant_msg["content"] = llm_res.text
                if llm_res.tool_calls:
                    assistant_msg["tool_calls"] = llm_res.tool_calls
                if "content" not in assistant_msg and "tool_calls" not in assistant_msg:
                    assistant_msg["content"] = ""
                messages.append(assistant_msg)

                if trace_callback is not None:
                    trace_callback("turn_llm_completed", dict(turn_record))

                if not llm_res.tool_calls:
                    visible_txt = (llm_res.text or "").strip()
                    # Guard against local models announcing a plan ("I'll check archival_log...") on Turn 1
                    # without actually attaching a read-only tool call (or hitting length mid-thought on Turn 1)
                    if (
                        not nudged_for_lookup
                        and turn_idx < self.max_turns
                        and (
                            (not visible_txt and llm_res.finish_reason == "length")
                            or (tool_calls_count == 0 and not preloaded_archive)
                        )
                    ):
                        nudged_for_lookup = True
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[System Notice] You have not executed any read-only database lookups yet. "
                                    "Call `search_archive`, `search_notes`, `search_beliefs`, `search_memories`, "
                                    "or `read_archive` now to verify the facts before answering."
                                ),
                            }
                        )
                        trace.append(turn_record)
                        continue

                    final_answer = visible_txt
                    trace.append(turn_record)
                    break

                for tc in llm_res.tool_calls:
                    tool_calls_count += 1
                    fn_name = tc.function.name
                    fn_args = tc.function.arguments
                    if trace_callback is not None:
                        trace_callback(
                            "tool_call_started",
                            {"turn": turn_idx, "name": fn_name, "arguments": fn_args},
                        )

                    tool_out = await self._execute_readonly_tool(
                        tool_map,
                        name=fn_name,
                        args_str=fn_args,
                        req_id=req_id,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": fn_name,
                            "content": tool_out,
                        }
                    )
                    tc_entry = {
                        "name": fn_name,
                        "arguments": fn_args,
                        "output": tool_out,
                    }
                    turn_record["tool_calls"].append(tc_entry)
                    if trace_callback is not None:
                        trace_callback(
                            "tool_call_completed",
                            {"turn": turn_idx, **tc_entry},
                        )

                trace.append(turn_record)

            # Safety valve: if `max_turns` was reached while still calling tools, do 1 final tool-free synthesis turn
            if not final_answer:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[System Notice] You have reached the maximum tool-investigation step budget. "
                            "Do not call any more tools; synthesize a concise, accurate final answer to the "
                            "original question with exact citations (`log #<id>`, note keys, `belief #<id>`) "
                            "based on all evidence gathered above."
                        ),
                    }
                )
                wire_messages = AgentCore.normalize_wire_messages(messages)
                synth_t0 = time.perf_counter()
                synth_res = await self._call_turn_llm(
                    request_client,
                    wire_messages,
                    tools_schema=None,
                    req_id=req_id,
                )
                synth_ms = (time.perf_counter() - synth_t0) * 1000.0
                turns_used += 1
                for uk in total_usage:
                    total_usage[uk] += int(synth_res.usage.get(uk, 0) or 0)
                final_answer = (synth_res.text or "").strip() or "(No answer produced.)"
                synth_record = {
                    "turn": turns_used,
                    "duration_ms": round(synth_ms, 1),
                    "usage": dict(synth_res.usage),
                    "finish_reason": synth_res.finish_reason,
                    "reasoning": synth_res.reasoning,
                    "content": final_answer,
                    "has_tool_calls": False,
                    "tool_calls": [],
                }
                trace.append(synth_record)
                if trace_callback is not None:
                    trace_callback("turn_llm_completed", synth_record)

            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            result = SelfOracleResult(
                request_id=req_id,
                question=clean_question,
                answer=final_answer,
                model=self.model,
                provider=self.provider,
                turns_used=turns_used,
                tool_calls_count=tool_calls_count,
                folds_performed=folds_performed,
                duration_ms=total_ms,
                total_usage=total_usage,
                preloaded_archive=preloaded_archive,
                trace=trace,
            )
            if trace_callback is not None:
                trace_callback(
                    "session_completed",
                    {
                        "request_id": req_id,
                        "turns_used": turns_used,
                        "tool_calls_count": tool_calls_count,
                        "folds_performed": folds_performed,
                        "duration_ms": total_ms,
                        "total_usage": total_usage,
                        "answer": final_answer,
                    },
                )
            self._emit_audit_event(
                {
                    "request_id": req_id,
                    "caller_thread": caller_thread or "cli",
                    "question": clean_question,
                    "near_log_id": parsed_near_id,
                    "near_time": clean_near_time,
                    "wait": bool(wait_mode),
                    "model": self.model,
                    "provider": self.provider,
                    "turns_used": turns_used,
                    "tool_calls_count": tool_calls_count,
                    "folds_performed": folds_performed,
                    "duration_ms": total_ms,
                    "total_usage": total_usage,
                    "answer_preview": final_answer[:300],
                }
            )
            return result


class SelfOracleComponent(BaseComponent):
    """
    Exposes `self_oracle(...)` (the parallel-safe, read-only Librarian) to `mind` and `social` threads.
    Supports both synchronous inline waiting (`wait=True`, default, with automatic background detach
    if `wait_timeout_sec` is exceeded) and non-blocking parallel background fan-out (`wait=False`,
    delivering `[Self-Oracle Librarian Report]` into the calling thread's turn-boundary inbox).
    """

    def __init__(
        self,
        thread_id: str = "main",
        enabled: Optional[bool] = None,
        runner: Optional[SelfOracleRunner] = None,
        wait_timeout_sec: Optional[float] = None,
        log_file: Optional[str] = None,
    ):
        super().__init__()
        self.config = load_config()
        self.thread_id = (thread_id or "main").strip() or "main"
        so_cfg = self.config.get("self_oracle") or {}
        self.enabled = bool(enabled if enabled is not None else so_cfg.get("enabled", False))
        self.wait_timeout_sec = float(
            wait_timeout_sec
            if wait_timeout_sec is not None
            else so_cfg.get("wait_timeout_sec", 180.0)
        )
        self.runner = runner or (
            SelfOracleRunner(self.config, log_file=log_file) if self.enabled else None
        )

    def get_system_prompt_addition(self) -> str:
        if not self.enabled or self.runner is None:
            return ""
        return (
            "--- SELF-ORACLE (INTERNAL LIBRARIAN) ---\n"
            "Use `self_oracle(query, near_log_id=None, near_time='', thread='', wait=True)` whenever you need to "
            "investigate a specific question about your own past (`archival_log`, notes, dossiers, dreams, beliefs, "
            "or semantic memories) without flooding your active context window with raw search logs.\n"
            "- Pass `near_log_id` (e.g. from a `log #212015` citation) or `near_time` when you have an approximate anchor.\n"
            "- Set `wait=True` (default) to receive the cited report right in this turn, or `wait=False` to fan out "
            "parallel background investigations that will deliver `[Self-Oracle Librarian Report]` to your inbox when ready.\n"
            "- You can inspect or tune your Librarian's investigation instructions via `'prompts/self_oracle'`."
        )

    def get_tools(self) -> List[Callable[..., Any]]:
        if not self.enabled or self.runner is None:
            return []
        return [self.self_oracle]

    @staticmethod
    def _format_report_block(result: SelfOracleResult) -> str:
        return (
            f"[Self-Oracle Librarian Report ({result.request_id} | "
            f"{result.turns_used} turn(s), {result.tool_calls_count} lookup(s), "
            f"{result.duration_ms / 1000.0:.1f}s)]\n"
            f"Question: {result.question}\n\n"
            f"{result.answer}"
        )

    def _spawn_inbox_delivery_watcher(
        self,
        task: "asyncio.Task[SelfOracleResult]",
        req_id: str,
        clean_query: str,
    ) -> None:
        caller_core = getattr(self, "agent", None)

        async def _deliver_when_done() -> None:
            try:
                res = await task
                msg = self._format_report_block(res)
            except asyncio.CancelledError:
                return
            except Exception as e:
                msg = (
                    f"[Self-Oracle Librarian Error ({req_id})]\n"
                    f"Question: {clean_query}\n"
                    f"Error during investigation: {e}"
                )

            if caller_core is not None and hasattr(caller_core, "resume"):
                await caller_core.resume(msg)
            elif caller_core is not None and hasattr(caller_core, "inbox"):
                await caller_core.inbox.put(msg)
                if hasattr(caller_core, "suspended"):
                    caller_core.suspended.set()

        watcher = asyncio.create_task(_deliver_when_done())
        if self.runner is not None:
            self.runner.register_background_task(watcher)

    async def self_oracle(
        self,
        query: str,
        near_log_id: int = None,
        near_time: str = "",
        thread: str = "",
        wait: bool = True,
    ) -> str:
        """
        Dispatches a standalone, read-only internal Librarian investigation across your own `archival_log`,
        structured notes (`notes.db`, including `assistant/*` and `dreams/*`), belief graph (including
        retracted tombstones), semantic memories, skills, and workspace files without cluttering your context.

        Args:
            query: Specific autobiographical or historical question to investigate.
            near_log_id: Optional `archival_log` ID anchor (e.g. 212015 from a `log #212015` citation) to pre-load.
            near_time: Optional timestamp anchor (e.g. '2026-12-28 22:20:00Z' or '2026-12-28 14:20:00 PST') to pre-load.
            thread: Optional thread focus ('mind', 'social', or '' to search across all threads).
            wait: If True (default), blocks until the Librarian finishes and returns the answer inline.
                If False, queues the investigation asynchronously in the background (allowing multiple parallel
                queries) and delivers `[Self-Oracle Librarian Report]` to your inbox when ready.
        """
        if not self.enabled or self.runner is None:
            return "Error: Self-Oracle Librarian is not enabled."

        clean_query = (query or "").strip()
        if not clean_query:
            return "Error: `query` must not be empty."

        caller_tid = getattr(getattr(self, "agent", None), "thread_id", None) or self.thread_id
        req_id = self.runner._next_request_id()

        query_task: "asyncio.Task[SelfOracleResult]" = asyncio.create_task(
            self.runner.run_query(
                clean_query,
                near_log_id=near_log_id,
                near_time=near_time,
                thread=thread,
                request_id=req_id,
                caller_thread=str(caller_tid),
                wait_mode=bool(wait),
            )
        )
        self.runner.register_background_task(query_task)

        if not bool(wait):
            self._spawn_inbox_delivery_watcher(query_task, req_id=req_id, clean_query=clean_query)
            preview = clean_query[:120] + ("..." if len(clean_query) > 120 else "")
            return (
                f"Queued Self-Oracle investigation `{req_id}` for: \"{preview}\". "
                "The Librarian is researching in the background and will deliver "
                f"`[Self-Oracle Librarian Report ({req_id})]` to your inbox when complete. "
                "If you need this answer before replying, call `suspend_until_next_event()` now (or queue "
                "additional parallel queries / continue independent work)."
            )

        try:
            if self.wait_timeout_sec > 0:
                res = await asyncio.wait_for(
                    asyncio.shield(query_task),
                    timeout=self.wait_timeout_sec,
                )
            else:
                res = await query_task
            return self._format_report_block(res)
        except asyncio.TimeoutError:
            self._spawn_inbox_delivery_watcher(query_task, req_id=req_id, clean_query=clean_query)
            return (
                f"Self-Oracle investigation `{req_id}` is still digging after {self.wait_timeout_sec:g}s "
                "and is continuing in the background. Call `suspend_until_next_event()` if you want to wait "
                f"before replying; `[Self-Oracle Librarian Report ({req_id})]` will arrive in your inbox shortly."
            )
        except Exception as e:
            return f"Error during Self-Oracle investigation `{req_id}`: {e}"
