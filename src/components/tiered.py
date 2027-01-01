import asyncio
import fcntl
import inspect
import os
import re
import sqlite3
import sys
import time
import json
from typing import List, Dict, Callable, Any
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
from transformers import AutoTokenizer
from src.components.base import BaseComponent, read_only_tool
from src.core.llm import complete_stateless
from src.utils.archive import ArchiveLogReader
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens, infer_exec_location, set_shared_tokenizer

class TieredMemoryComponent(BaseComponent):
    """
    Manages the agent's memory tiers:
    1. Archival Memory (Logs all messages to SQLite, scoped by thread_id)
    2. Core Summary (Compresses old messages into a sliding summary based on token count, scoped by thread_id)
    """
    def __init__(self, db_path: str = None, thread_id: str = "main", tokenizer: Any = None):
        self.config = load_config()
        self.thread_id = (thread_id or "main").strip() or "main"
        if db_path is None:
            memory_cfg = self.config.get("memory", {})
            if "db_path" not in memory_cfg or not memory_cfg["db_path"]:
                raise ValueError("TieredMemoryComponent requires 'db_path' to be explicitly defined in config under [memory].db_path")
            self.db_path = memory_cfg["db_path"]
        else:
            self.db_path = db_path

        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._acquire_lock()
        
        tokenizer_model = self.config.get("tokenizer", {}).get("model_name", "unsloth/gemma-7b")
        mem_cfg = self.config.get("memory", {})
        self.high_watermark = mem_cfg.get("high_watermark", 16000)
        self.low_watermark = mem_cfg.get("low_watermark", 8000)
        default_prompt_watermark = max(24000, int(round(self.high_watermark * 1.5)))
        self.prompt_token_watermark = int(
            mem_cfg.get("prompt_token_watermark", default_prompt_watermark)
        )
        self.max_summarize_tokens = mem_cfg.get("max_summarize_tokens", 6000)
        self.max_summary_tokens = mem_cfg.get("max_summary_tokens", 8192)
        self.max_retries = 5
        self.retry_base_delay = 2.0
        
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            try:
                # We set a large model_max_length to prevent warnings when counting tokens 
                # for sequences larger than the tokenizer's default limit (e.g. 8192 for Gemma 7B)
                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_model, 
                    model_max_length=100000
                )
            except Exception as e:
                print(f"[Memory Warning] Could not load tokenizer '{tokenizer_model}': {e}")
                print("[Memory Warning] Falling back to 'gpt2' tokenizer for approximate token counting.")
                self.tokenizer = AutoTokenizer.from_pretrained("gpt2", model_max_length=100000)

        set_shared_tokenizer(self.tokenizer)
        self._last_user_db_id: int | None = None
        self._init_db()
        self.archive_reader = ArchiveLogReader(self.db_path)

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _settings_key(self, base_key: str) -> str:
        return base_key if self.thread_id == "main" else f"{self.thread_id}:{base_key}"

    def _acquire_lock(self):
        """Acquires an exclusive non-blocking OS file lock per (db_path, thread_id)."""
        lock_path = (
            f"{self.db_path}.lock"
            if self.thread_id == "main"
            else f"{self.db_path}.{self.thread_id}.lock"
        )
        self._lock_path = lock_path
        self._lock_file = open(lock_path, "w")
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_file.close()
            raise RuntimeError(
                f"Database '{self.db_path}' (thread '{self.thread_id}') is already locked by another running process (lockfile: '{lock_path}')."
            )

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
        cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _init_db(self):
        conn = self._connect_db()
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS archival_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, 
                        role TEXT, 
                        content TEXT, 
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        thread_id TEXT NOT NULL DEFAULT 'main',
                        tool_calls TEXT,
                        tool_call_id TEXT,
                        name TEXT,
                        reasoning TEXT,
                        model TEXT
                    )
                """)
                self._ensure_column(conn, "archival_log", "thread_id", "TEXT NOT NULL DEFAULT 'main'")
                self._ensure_column(conn, "archival_log", "tool_calls", "TEXT")
                self._ensure_column(conn, "archival_log", "tool_call_id", "TEXT")
                self._ensure_column(conn, "archival_log", "name", "TEXT")
                self._ensure_column(conn, "archival_log", "reasoning", "TEXT")
                self._ensure_column(conn, "archival_log", "model", "TEXT")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_archival_log_thread_id ON archival_log(thread_id, id)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS core_summary (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, 
                        summary TEXT,
                        thread_id TEXT NOT NULL DEFAULT 'main'
                    )
                """)
                self._ensure_column(conn, "core_summary", "thread_id", "TEXT NOT NULL DEFAULT 'main'")
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_core_summary_thread_id ON core_summary(thread_id)")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS core_summary_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        summary TEXT,
                        compacted_up_to_id INTEGER,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        thread_id TEXT NOT NULL DEFAULT 'main'
                    )
                """)
                self._ensure_column(conn, "core_summary_history", "thread_id", "TEXT NOT NULL DEFAULT 'main'")

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS memory_settings (
                        key TEXT PRIMARY KEY, 
                        value TEXT
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS context_injections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        thread_id TEXT NOT NULL DEFAULT 'main',
                        archival_log_id INTEGER,
                        kind TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata TEXT
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_context_injections_thread_id ON context_injections(thread_id, id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_context_injections_archival_id ON context_injections(archival_log_id)"
                )
                if self.thread_id == "main":
                    conn.execute(
                        "INSERT OR IGNORE INTO core_summary (id, summary, thread_id) VALUES (1, 'No summary yet.', 'main')"
                    )
                else:
                    conn.execute(
                        "INSERT OR IGNORE INTO core_summary (summary, thread_id) VALUES ('No summary yet.', ?)",
                        (self.thread_id,),
                    )
                conn.execute(
                    "INSERT OR IGNORE INTO memory_settings (key, value) VALUES (?, '0')",
                    (self._settings_key("last_compacted_id"),),
                )

        finally:
            conn.close()

    def _get_core_summary(self) -> str:
        conn = self._connect_db()
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT summary FROM core_summary WHERE thread_id = ?",
                    (self.thread_id,),
                )
                row = cursor.fetchone()
                return row[0] if row else "No summary yet."

        finally:
            conn.close()

    def _get_last_compacted_id(self) -> int:
        conn = self._connect_db()
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT value FROM memory_settings WHERE key = ?",
                    (self._settings_key("last_compacted_id"),),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0
        finally:
            conn.close()

    def _set_last_compacted_id(self, last_id: int):
        conn = self._connect_db()
        try:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO memory_settings (key, value) VALUES (?, ?)",
                    (self._settings_key("last_compacted_id"), str(last_id))
                )
        finally:
            conn.close()

    def get_boost_state(self) -> Dict[str, Any] | None:
        conn = self._connect_db()
        try:
            with conn:
                row = conn.execute(
                    "SELECT value FROM memory_settings WHERE key = ?",
                    (self._settings_key("boost_state"),),
                ).fetchone()
                if not row or not row[0]:
                    return None
                parsed = json.loads(row[0])
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
        finally:
            conn.close()

    def save_boost_state(self, state: Dict[str, Any] | None) -> None:
        conn = self._connect_db()
        try:
            with conn:
                key = self._settings_key("boost_state")
                if not state or not state.get("active"):
                    conn.execute("DELETE FROM memory_settings WHERE key = ?", (key,))
                else:
                    conn.execute(
                        "INSERT OR REPLACE INTO memory_settings (key, value) VALUES (?, ?)",
                        (key, json.dumps(state)),
                    )
        finally:
            conn.close()

    def _update_core_summary(self, new_summary: str, max_evicted_id: int = 0):
        if not new_summary or not new_summary.strip():
            raise ValueError("Refusing to overwrite core_summary with an empty summary.")

        # Hard limit to prevent LLM hallucinations from exploding the system prompt
        tokens = self.tokenizer.encode(new_summary)
        if len(tokens) > self.max_summary_tokens:
            print(f"[Memory Warning] Summary exceeded {self.max_summary_tokens} tokens. Truncating.")
            # Decode only the tokens up to the limit
            truncated_tokens = tokens[:self.max_summary_tokens]
            new_summary = self.tokenizer.decode(truncated_tokens) + "... [TRUNCATED]"
            
        for attempt in range(self.max_retries):
            conn = None
            try:
                conn = self._connect_db()
                with conn:
                    conn.execute(
                        "UPDATE core_summary SET summary = ? WHERE thread_id = ?",
                        (new_summary, self.thread_id),
                    )
                    conn.execute(
                        "INSERT INTO core_summary_history (summary, compacted_up_to_id, thread_id) VALUES (?, ?, ?)",
                        (new_summary, max_evicted_id, self.thread_id)
                    )
                    if max_evicted_id > 0:
                        conn.execute(
                            "INSERT OR REPLACE INTO memory_settings (key, value) VALUES (?, ?)",
                            (self._settings_key("last_compacted_id"), str(max_evicted_id))
                        )
                return
            except Exception as e:
                print(
                    f"[Memory ERROR] Core summary SQLite write attempt {attempt + 1}/{self.max_retries} failed: {e}",
                    flush=True,
                )
                if attempt + 1 < self.max_retries:
                    delay = self.retry_base_delay * (2 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
            finally:
                if conn is not None:
                    conn.close()

        print(
            f"[Memory FATAL] Failed to update core_summary in SQLite after {self.max_retries} attempts. Exiting process.",
            flush=True,
        )
        sys.exit(1)

    def get_system_prompt_addition(self) -> str:
        summary = self._get_core_summary()
        return (
            "--- CURRENT CORE SUMMARY ---\n"
            f"{summary}\n"
            "----------------------------\n"
            "Use this summary to remember past interactions and your current overarching goals.\n"
            "When a recalled memory, belief, or note cites an archival log entry (e.g. `log #212015` or a timestamp), "
            "you can inspect the original episode directly using `read_archive` and page earlier/later with `scroll_archive`."
        )

    def get_tools(self) -> List[Callable]:
        return [self.read_archive, self.scroll_archive]

    @read_only_tool
    def read_archive(
        self,
        log_id: int = None,
        timestamp: str = "",
        before: int = 10,
        after: int = 10,
        thread: str = "",
        search: str = "",
    ) -> str:
        """
        Reads a chronological window of past entries from your immutable `archival_log` (`before` entries earlier
        and `after` entries later) and sets your thread's `head` (oldest) and `tail` (newest) archive cursors.

        Args:
            log_id: Optional `archival_log` database ID (e.g. 212015 from a `log #212015` citation).
            timestamp: Optional target timestamp (e.g. '2026-12-28 22:22:00Z' or '2026-12-28 14:22:00 PST').
            before: Number of entries earlier in time to include before the anchor (0-50, default 10).
            after: Number of entries later in time to include after the anchor (0-50, default 10).
            thread: Optional thread filter ('mind', 'social', or '' for all threads interleaved).
            search: Optional keyword/phrase search when you don't yet know the exact `log_id` or `timestamp`.
        """
        return self.archive_reader.read_archive(
            log_id=log_id,
            timestamp=timestamp,
            before=before,
            after=after,
            thread=thread,
            search=search,
        )

    @read_only_tool
    def scroll_archive(self, direction: str = "older", count: int = 15) -> str:
        """
        Pages further through `archival_log` from your active `read_archive` window:
        - `direction='older'` (or 'back'): fetches `count` entries strictly earlier than `head` and moves `head` back.
        - `direction='newer'` (or 'forward'): fetches `count` entries strictly later than `tail` and moves `tail` forward.
        """
        return self.archive_reader.scroll_archive(direction=direction, count=count)

    def _count_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Helper to roughly approximate the token count of a list of messages."""
        content = ""
        for msg in messages:
            content += f"Role: {msg.get('role', 'unknown')}\n"
            text = msg.get("content") or ""
            content += f"{text}\n"
            if "tool_calls" in msg and msg["tool_calls"]:
                # Approximation of tool calls JSON string
                content += str(msg["tool_calls"]) + "\n"
                
        return len(self.tokenizer.encode(content))

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if event_name == "agent_started":
            agent = payload["agent"]
            self._restore_working_memory(agent)
            if hasattr(agent, "restore_boost_state"):
                saved_boost = self.get_boost_state()
                if saved_boost and saved_boost.get("active"):
                    agent.restore_boost_state(saved_boost)
            
        elif event_name == "message_added":
            msg = payload["message"]
            role = msg.get("role", "unknown")
            content = msg.get("content") or ""

            tool_calls_json = None
            raw_tcs = msg.get("tool_calls")
            if raw_tcs:
                serialized_tcs = []
                for tc in raw_tcs:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        tc_entry = {
                            "id": str(tc.get("id") or ""),
                            "name": str(fn.get("name") or tc.get("name") or ""),
                            "arguments": str(fn.get("arguments") if "function" in tc else tc.get("arguments") or "{}"),
                        }
                        sig = tc.get("thought_signature") or tc.get("_thought_signature")
                        if sig:
                            tc_entry["thought_signature"] = str(sig)
                        serialized_tcs.append(tc_entry)
                    else:
                        fn = getattr(tc, "function", None)
                        tc_entry = {
                            "id": str(getattr(tc, "id", "") or ""),
                            "name": str(getattr(fn, "name", "") if fn else ""),
                            "arguments": str(getattr(fn, "arguments", "{}") if fn else "{}"),
                        }
                        sig = getattr(tc, "_thought_signature", None) or getattr(tc, "thought_signature", None)
                        if sig:
                            tc_entry["thought_signature"] = str(sig)
                        serialized_tcs.append(tc_entry)
                tool_calls_json = json.dumps(serialized_tcs)
                if not content:
                    content = "[Tool Calls Requested]"

            tool_call_id = str(msg.get("tool_call_id")) if msg.get("tool_call_id") else None
            tool_name = str(msg.get("name")) if msg.get("name") else None
            reasoning = str(msg.get("reasoning")) if msg.get("reasoning") else None
            model_name = str(msg.get("model")) if msg.get("model") else None
                
            saved = False
            for attempt in range(self.max_retries):
                conn = None
                try:
                    conn = self._connect_db()
                    with conn:
                        cursor = conn.execute(
                            "INSERT INTO archival_log (role, content, thread_id, tool_calls, tool_call_id, name, reasoning, model) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", 
                            (role, str(content), self.thread_id, tool_calls_json, tool_call_id, tool_name, reasoning, model_name)
                        )
                        msg["_db_id"] = cursor.lastrowid
                        if role == "user" and not str(content).startswith("[System Clock]"):
                            self._last_user_db_id = msg["_db_id"]
                    saved = True
                    break
                except Exception as e:
                    print(
                        f"[Memory ERROR] Archival log write attempt {attempt + 1}/{self.max_retries} failed: {e}",
                        flush=True,
                    )
                    if attempt + 1 < self.max_retries:
                        delay = self.retry_base_delay * (2 ** attempt)
                        if delay > 0:
                            await asyncio.sleep(delay)
                finally:
                    if conn is not None:
                        conn.close()

            if not saved:
                print(
                    f"[Memory FATAL] Failed to write message to archival_log after {self.max_retries} attempts. Exiting process.",
                    flush=True,
                )
                sys.exit(1)
        elif event_name == "context_window_check":
            agent = payload["agent"]
            
            total_tokens = self._count_tokens(agent.messages)
            last_tokens = total_tokens
            last_prompt_tokens = int(
                getattr(agent, "last_agent_turn_prompt_tokens", 0)
                or (getattr(agent, "last_usage", None) or {}).get("prompt_tokens")
                or 0
            )
            
            swept_chunks = 0
            while (
                total_tokens > self.high_watermark
                or (last_prompt_tokens > self.prompt_token_watermark and len(agent.messages) > 6)
            ) and len(agent.messages) > 1:
                print(
                    f"[Memory:{self.thread_id}] Context window exceeded "
                    f"(messages={total_tokens}/{self.high_watermark}, prompt_tokens={last_prompt_tokens}/{self.prompt_token_watermark}). Compressing..."
                )
                before_msg_count = len(agent.messages)
                await self._compress_memory(agent, last_prompt_tokens=last_prompt_tokens)
                if len(agent.messages) < before_msg_count:
                    swept_chunks += 1
                total_tokens = self._count_tokens(agent.messages)
                removed = max(0, last_tokens - total_tokens)
                if last_prompt_tokens > 0:
                    last_prompt_tokens = max(0, last_prompt_tokens - removed)
                    if total_tokens <= self.high_watermark:
                        last_prompt_tokens = 0
                    if hasattr(agent, "last_agent_turn_prompt_tokens"):
                        agent.last_agent_turn_prompt_tokens = last_prompt_tokens
                    if isinstance(getattr(agent, "last_usage", None), dict) and "prompt_tokens" in agent.last_usage:
                        agent.last_usage["prompt_tokens"] = last_prompt_tokens
                
                if total_tokens == last_tokens:
                    print(f"[Memory CRITICAL:{self.thread_id}] Compression did not reduce token count. Breaking to prevent infinite loop.")
                    break
                last_tokens = total_tokens
                
            if total_tokens > self.high_watermark:
                print(f"[Memory WARNING:{self.thread_id}] Context window is {total_tokens} tokens, exceeding {self.high_watermark}, but no further messages can be compressed.")

            if swept_chunks > 0:
                await agent.event_bus.publish(
                    "memory_compaction_sweep_completed",
                    {
                        "agent": agent,
                        "thread_id": self.thread_id,
                        "chunks_compressed": swept_chunks,
                        "remaining_tokens": total_tokens,
                        "model": getattr(agent, "model", None),
                    },
                )

        elif event_name == "subconscious_recall_injected":
            if payload.get("thread_id") and payload.get("thread_id") != self.thread_id:
                return
            self._record_context_injection(
                kind="subconscious_recall",
                content=str(payload.get("recall") or ""),
                archival_log_id=payload.get("archival_log_id"),
            )

        elif event_name == "worldview_injected":
            if payload.get("thread_id") and payload.get("thread_id") != self.thread_id:
                return
            meta = {"belief_ids": payload["belief_ids"]} if "belief_ids" in payload else None
            self._record_context_injection(
                kind="worldview",
                content=str(payload.get("worldview") or ""),
                archival_log_id=payload.get("archival_log_id"),
                metadata=meta,
            )

        elif event_name == "assistant_briefing_injected":
            if payload.get("thread_id") and payload.get("thread_id") != self.thread_id:
                return
            meta = {"candidate_keys": payload["candidate_keys"]} if "candidate_keys" in payload else None
            self._record_context_injection(
                kind="assistant_briefing",
                content=str(payload.get("briefing") or ""),
                archival_log_id=payload.get("archival_log_id"),
                metadata=meta,
            )

    @staticmethod
    def _is_transient_message(msg: Any) -> bool:
        if not isinstance(msg, dict):
            return False
        return bool(
            msg.get("_transient_presence")
            or msg.get("_transient_recall")
            or msg.get("_transient_briefing")
            or msg.get("_transient_worldview")
            or msg.get("_transient_nudge")
        )

    def _record_context_injection(
        self,
        kind: str,
        content: str,
        archival_log_id: Any = None,
        metadata: Dict[str, Any] | None = None,
    ) -> None:
        clean_content = str(content or "").strip()
        if not clean_content:
            return
        resolved_arch_id = archival_log_id if archival_log_id is not None else self._last_user_db_id
        try:
            resolved_arch_id = int(resolved_arch_id) if resolved_arch_id is not None else None
        except (TypeError, ValueError):
            resolved_arch_id = None
        meta_json = json.dumps(metadata) if metadata else None
        conn = None
        try:
            conn = self._connect_db()
            with conn:
                conn.execute(
                    """
                    INSERT INTO context_injections (thread_id, archival_log_id, kind, content, metadata)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (self.thread_id, resolved_arch_id, kind, clean_content, meta_json),
                )
        except Exception as e:
            print(
                f"[Memory Warning:{self.thread_id}] Failed to archive '{kind}' context injection: {e}",
                flush=True,
            )
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def _row_to_restored_message(
        row_id: int,
        role: str,
        content: str,
        tool_calls_json: Any = None,
        tool_call_id: Any = None,
        tool_name: Any = None,
    ) -> Dict[str, Any]:
        if content == "[Tool Calls Requested]" and not tool_calls_json:
            return {}
        if not content and not tool_calls_json:
            return {}

        msg: Dict[str, Any] = {"role": role, "_db_id": row_id}
        if content and content != "[Tool Calls Requested]":
            msg["content"] = content
        elif role != "assistant":
            msg["content"] = content or ""

        if tool_calls_json and role == "assistant":
            try:
                parsed_tcs = json.loads(tool_calls_json)
                reconstructed = []
                for idx, tc in enumerate(parsed_tcs):
                    tc_obj = ChatCompletionMessageToolCall(
                        id=str(tc.get("id") or f"restored_tc_{row_id}_{idx}"),
                        type="function",
                        function=Function(
                            name=str(tc.get("name") or "tool"),
                            arguments=str(tc.get("arguments") or "{}"),
                        ),
                    )
                    if tc.get("thought_signature"):
                        tc_obj._thought_signature = str(tc["thought_signature"])
                    reconstructed.append(tc_obj)
                if reconstructed:
                    msg["tool_calls"] = reconstructed
            except Exception:
                if "content" not in msg:
                    return {}

        if role == "tool":
            if tool_call_id:
                msg["tool_call_id"] = str(tool_call_id)
            if tool_name:
                msg["name"] = str(tool_name)

        if "content" not in msg and "tool_calls" not in msg:
            return {}
        return msg

    def _restore_working_memory(self, agent: Any):
        """
        On startup, re-populates the agent's short-term context window (Tier 1 memory)
        from the archival log so it can seamlessly resume its previous thought process.
        """
        print(f"[Memory:{self.thread_id}] Restoring agent's working memory from previous session...")
        
        last_compacted_id = self._get_last_compacted_id()
        
        conn = self._connect_db()
        try:
            with conn:
                if last_compacted_id == 0:
                    # Legacy fallback: fetch a chunk of recent messages for this thread
                    cursor = conn.execute(
                        "SELECT id, role, content, tool_calls, tool_call_id, name "
                        "FROM archival_log WHERE thread_id = ? ORDER BY id DESC LIMIT 500",
                        (self.thread_id,),
                    )
                    rows = cursor.fetchall()
                else:
                    # Modern restore: load everything for this thread since the last successful compaction
                    cursor = conn.execute(
                        "SELECT id, role, content, tool_calls, tool_call_id, name "
                        "FROM archival_log WHERE thread_id = ? AND id > ? ORDER BY id ASC",
                        (self.thread_id, last_compacted_id)
                    )
                    rows = cursor.fetchall()
        finally:
            conn.close()
            
        if not rows:
            return
            
        messages_to_restore = []
        # Current tokens is just the system prompt at this point
        current_tokens = self._count_tokens(agent.messages)
        
        if last_compacted_id == 0:
            # Legacy fallback: restore backwards until low_watermark
            for row_id, role, content, tc_json, tc_id, t_name in rows:
                msg = self._row_to_restored_message(row_id, role, content, tc_json, tc_id, t_name)
                if not msg:
                    continue
                msg_tokens = self._count_tokens([msg])
                
                if current_tokens + msg_tokens > self.low_watermark:
                    break
                    
                messages_to_restore.append(msg)
                current_tokens += msg_tokens
                
            messages_to_restore.reverse()
            
            # Now set the last_compacted_id so next time it works perfectly
            if messages_to_restore:
                first_restored_id = messages_to_restore[0]["_db_id"]
                self._set_last_compacted_id(first_restored_id - 1)
        else:
            for row_id, role, content, tc_json, tc_id, t_name in rows:
                msg = self._row_to_restored_message(row_id, role, content, tc_json, tc_id, t_name)
                if not msg:
                    continue
                messages_to_restore.append(msg)
                current_tokens += self._count_tokens([msg])
                
        agent.messages.extend(messages_to_restore)
        print(f"[Memory:{self.thread_id}] Restored {len(messages_to_restore)} messages ({current_tokens} tokens).")
            
    async def _compress_memory(self, agent: Any, last_prompt_tokens: int = 0):
        """Extracts older messages, asks the LLM to summarize them, and evicts them."""
        # Index 0 is System Prompt. 
        # We want to evict messages starting from index 1 until we drop below low_watermark.
        current_tokens = self._count_tokens(agent.messages)
        target_tokens_to_evict = current_tokens - self.low_watermark
        if target_tokens_to_evict <= 0 and last_prompt_tokens > self.prompt_token_watermark:
            target_tokens_to_evict = max(
                last_prompt_tokens - self.prompt_token_watermark,
                max(1, current_tokens // 3),
            )
        
        if target_tokens_to_evict <= 0:
            return
            
        messages_to_compress = []
        accumulated_tokens = 0
        num_to_evict = 0
        max_evicted_id = 0
        
        for i, msg in enumerate(agent.messages[1:]):
            if self._is_transient_message(msg):
                break
            msg_tokens = self._count_tokens([msg])
            messages_to_compress.append(msg)
            accumulated_tokens += msg_tokens
            num_to_evict += 1
            
            if "_db_id" in msg:
                max_evicted_id = max(max_evicted_id, msg["_db_id"])
            
            # Stop if we have gathered enough tokens to hit our low watermark target
            if accumulated_tokens >= target_tokens_to_evict:
                break
                
            # Stop if we hit the safe chunk limit for the summarizer
            if accumulated_tokens >= self.max_summarize_tokens:
                break

        # Align eviction boundary so we don't slice mid-tool-turn or leave an assistant tool_call
        # at the very top of working memory when a subsequent user turn exists.
        remaining_slice = agent.messages[1 + num_to_evict :]
        if any(m.get("role") == "user" and not self._is_transient_message(m) for m in remaining_slice):
            while (1 + num_to_evict) < len(agent.messages):
                next_msg = agent.messages[1 + num_to_evict]
                if next_msg.get("role") == "user" or self._is_transient_message(next_msg):
                    break
                msg_tokens = self._count_tokens([next_msg])
                messages_to_compress.append(next_msg)
                accumulated_tokens += msg_tokens
                num_to_evict += 1
                if "_db_id" in next_msg:
                    max_evicted_id = max(max_evicted_id, next_msg["_db_id"])
                
        if num_to_evict == 0:
            return
            
        # Build a transcript
        transcript = ""
        for msg in messages_to_compress:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if not content and msg.get("tool_calls"):
                content = "Called tools."
                
            # Strip transient subconscious recall blocks from transcript
            if role == "user" and content.startswith("[Subconscious Recall Triggered"):
                parts = content.split("--- End Recall ---\n\n", 1)
                if len(parts) == 2:
                    content = parts[1]

            if role == "tool" and len(content) > 600:
                content = content[:600] + "\n...[truncated]..."
                    
            transcript += f"[{role.upper()}]: {content}\n"

        current_summary = self._get_core_summary()
        
        prompt = (
            "You are a background memory compression process for an AI agent.\n"
            "Here is the agent's current Core Summary:\n"
            f"<current_summary>\n{current_summary}\n</current_summary>\n\n"
            "Here is a transcript of the oldest recent interactions that are being evicted from the active context window:\n"
            f"<transcript>\n{transcript}\n</transcript>\n\n"
            "Please rewrite and update the Core Summary to incorporate the new facts, lore, or goal updates from the transcript.\n"
            "CRITICAL INSTRUCTIONS:\n"
            "- Aggressively condense or completely discard older, stale information (e.g., books you have already finished, resolved quests, or old context) to make room for current priorities.\n"
            "- Prioritize recent events, current state, and active goals over past history.\n"
            "- Remember that evicted raw turns and historical summaries are safely archived in SQLite history, so it is safe to drop stale details from this active summary.\n"
            "- Keep the summary highly condensed and written from the perspective of the agent (e.g., 'I am currently reading...').\n"
            "Return ONLY the raw text of the new summary. Do not include introductory text."
        )

        new_summary = None
        agent_name = getattr(agent, "name", None) or self.config.get("agent", {}).get("name", "Thunk")
        thread_id = getattr(agent, "thread_id", None) or self.thread_id or "main"
        exec_loc = getattr(agent, "exec_location", None) or (
            "cloud"
            if self.config.get("llm", {}).get("provider", "").strip().lower() == "gemini"
            else infer_exec_location(self.config.get("llm", {}).get("api_url"))
        )

        with MetricSpan(
            operation="llm_call",
            agent=agent_name,
            thread=thread_id,
            component="tiered_memory",
            type="memory_compaction",
            model=getattr(agent, "model", None),
            exec_location=exec_loc,
        ) as span:
            span.inc("evicted_messages", num_to_evict)
            span.inc("evicted_tokens", accumulated_tokens)
            for attempt in range(self.max_retries):
                try:
                    res = await complete_stateless(
                        agent.client,
                        model=agent.model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=self.max_summary_tokens,
                        agent_id=f"{agent_name}-{thread_id}-memory",
                        retries=1,
                        span=span,
                        agent=agent,
                        tokenizer=self.tokenizer,
                    )
                    candidate_summary = res.text.strip()
                    if not candidate_summary:
                        raise ValueError("Refusing to overwrite core_summary with an empty summary.")
                    new_summary = candidate_summary
                    break
                except Exception as e:
                    print(
                        f"[Memory ERROR] Compression attempt {attempt + 1}/{self.max_retries} failed: {e}",
                        flush=True,
                    )
                    if attempt + 1 < self.max_retries:
                        span.inc("retries", 1)
                        delay = self.retry_base_delay * (2 ** attempt)
                        if delay > 0:
                            await asyncio.sleep(delay)

            if not new_summary:
                span.fail()
                span.finish()
                print(
                    f"[Memory FATAL] All {self.max_retries} compression attempts failed. Refusing to evict memory without summary. Exiting process.",
                    flush=True,
                )
                sys.exit(1)

            # Atomically save the new summary, append to history, and advance last_compacted_id
            with span.subtimer("db_save_ms"):
                self._update_core_summary(new_summary, max_evicted_id=max_evicted_id)
            span.inc("db_save", 1)
            span.inc("db_save_records", 1)
            print(f"[Memory:{self.thread_id}] New Core Summary Generated: {new_summary[:50]}...")

            # Evict compacted messages after SQLite commit has succeeded
            del agent.messages[1 : 1 + num_to_evict]
            agent.rebuild_system_prompt()

            try:
                await agent.event_bus.publish(
                    "messages_evicted",
                    {
                        "agent": agent,
                        "thread_id": self.thread_id,
                        "messages": messages_to_compress,
                        "new_summary": new_summary,
                    },
                )
            except Exception as e:
                print(
                    f"[Memory Warning:{self.thread_id}] Subscriber error during messages_evicted: {e}",
                    flush=True,
                )
