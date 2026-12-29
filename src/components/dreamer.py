import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
import random
import re
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from src.components.base import BaseComponent
from src.components.notes import DEFAULT_DREAMER_PROMPT, StructuredNotesComponent
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens


_PLACEHOLDER_API_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
}

_VOICE_AND_STANCE_TOOLS = {
    "send_message",
    "ping_thread",
    "record_belief",
    "speak_aloud",
    "react_to_message",
}

_VALID_THINKING_LEVELS = {"LOW", "MEDIUM", "HIGH"}


@dataclass
class _FormattedLogRow:
    row_id: int
    thread_id: str
    role: str
    timestamp: str
    raw_content: str
    raw_tool_calls: Optional[str]
    tool_name: Optional[str]
    line: str
    tokens: int
    needs_pass2_squeeze: bool


def head_tail_truncate(text: str, max_chars: int, label: str = "tool output") -> str:
    """Truncates text exceeding max_chars keeping 70% from the head and 30% from the tail."""
    raw = text or ""
    if max_chars <= 0 or len(raw) <= max_chars:
        return raw
    head_len = max(1, int(max_chars * 0.70))
    tail_len = max(1, max_chars - head_len)
    omitted = max(0, len(raw) - (head_len + tail_len))
    return (
        f"{raw[:head_len].rstrip()}...\n"
        f"[{label} truncated ({omitted} chars)]\n"
        f"...{raw[-tail_len:].lstrip()}"
    )


def parse_dream_sections(raw_text: str, note_key: str = "dreams/latest") -> Dict[str, str]:
    """
    Extracts <shared_reflection>, <mind_housekeeping>, and <social_residue> XML blocks.
    Falls back gracefully if the model omitted one or all XML tags.
    """
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:xml|markdown|md)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    def _extract(tag: str) -> Optional[str]:
        m = re.search(
            rf"<{tag}\b[^>]*>(.*?)</{tag}>",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )
        return m.group(1).strip() if m else None

    shared = _extract("shared_reflection")
    housekeeping = _extract("mind_housekeeping")
    residue = _extract("social_residue")

    used_fallback = False
    if not shared and not housekeeping and not residue:
        used_fallback = True
        shared = cleaned or "(Empty dream reflection.)"
        housekeeping = (
            f"### Advisory Consolidation Checklist (for `mind`)\n"
            f"- Structured `<mind_housekeeping>` tags were omitted; review `{note_key}` via `get_note` "
            "if you wish to check whether any note, belief, or skill updates are warranted."
        )
        residue = (
            f"A new autobiographical dream was recorded in `{note_key}` "
            "(inspectable via `get_note` if curious). Carry its perspective into today's conversations."
        )
    else:
        if not shared:
            shared = "(No shared dream block emitted.)"
        if not housekeeping:
            housekeeping = (
                "### Advisory Consolidation Checklist (for `mind`)\n"
                "No structural edits needed tonight."
            )
        if not residue:
            residue = (
                f"Waking afterimage from `{note_key}`: stay grounded and attentive in today's chats."
            )

    return {
        "shared_reflection": shared,
        "mind_housekeeping": housekeeping,
        "social_residue": residue,
        "used_fallback": "true" if used_fallback else "false",
    }


class DreamerComponent(BaseComponent):
    """
    Daily 2:00 AM cloud-backed offline autobiographical consolidation & stereoscopic reflection
    daemon ('The Dreamer').
    - Scheduler instance (`mind`, or `main` in single-thread mode): runs the 2:00 AM background timer,
      compares Snapshot B (last 36h across all threads) against Snapshot A (log-uniform power-law
      sampled historical 24h day) + `[Current Mind Inventory]`, saves protected `dreams/YYYY-MM-DD`,
      hands off advisory housekeeping to `mind` via turn-boundary inbox, and stages passive residue
      for `social` in SQLite without waking `social`.
    - Passive receiver instance (`social`): spawns no timer; drains and injects
      `dreamer_pending_social_residue` once on `social`'s next real waking turn.
    """

    def __init__(
        self,
        thread_id: str = "mind",
        enabled: Optional[bool] = None,
        db_path: Optional[str] = None,
        notes_comp: Optional[StructuredNotesComponent] = None,
        belief_comp: Optional[Any] = None,
        skills_comp: Optional[Any] = None,
        registry: Optional[Any] = None,
        log_file: Optional[str] = None,
        genai_client: Optional[Any] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        rng: Optional[random.Random] = None,
        token_counter: Optional[Callable[[Any], int]] = None,
        retry_delay_sec: float = 2.0,
    ):
        super().__init__()
        self.config = load_config()
        self.agent_name = self.config.get("agent", {}).get("name", "Thunk")
        self.thread_id = (thread_id or "mind").strip() or "mind"

        dream_cfg = self.config.get("dreamer", {})
        oracle_cfg = self.config.get("oracle", {})
        llm_cfg = self.config.get("llm", {})
        mem_cfg = self.config.get("memory", {})

        self.enabled = bool(
            enabled if enabled is not None else dream_cfg.get("enabled", False)
        )
        self.db_path = (
            db_path
            or dream_cfg.get("db_path")
            or mem_cfg.get("db_path")
        )
        if not self.db_path:
            raise ValueError(
                "DreamerComponent requires 'db_path' under [memory].db_path or [dreamer].db_path"
            )

        self.model = str(dream_cfg.get("model") or "gemini-4-neon").strip()

        raw_key = str(dream_cfg.get("gemini_api_key") or "").strip()
        if raw_key.lower() in _PLACEHOLDER_API_KEYS:
            raw_key = str(oracle_cfg.get("gemini_api_key") or "").strip()
        if raw_key.lower() in _PLACEHOLDER_API_KEYS:
            raw_key = str(llm_cfg.get("gemini_api_key") or "").strip()
        if raw_key.lower() in _PLACEHOLDER_API_KEYS:
            raw_key = str(os.environ.get("GEMINI_API_KEY") or "").strip()
        if raw_key.lower() in _PLACEHOLDER_API_KEYS:
            raw_key = ""
        self.api_key = raw_key

        self.run_time = str(dream_cfg.get("run_time") or "02:00").strip()
        self.run_hour, self.run_minute = self._parse_run_time(self.run_time)
        self.scheduler_thread = str(dream_cfg.get("scheduler_thread") or "mind").strip() or "mind"
        self.recent_hours = float(dream_cfg.get("recent_hours", 36))
        self.min_new_rows = int(dream_cfg.get("min_new_rows", 20))
        self.min_historical_day_rows = int(dream_cfg.get("min_historical_day_rows", 25))
        self.max_input_tokens = int(dream_cfg.get("max_input_tokens", 900_000))
        self.max_output_tokens = int(dream_cfg.get("max_output_tokens", 32768))
        self.temperature = float(dream_cfg.get("temperature", 0.7))

        raw_thinking = (
            dream_cfg.get("thinking_level", "HIGH")
            if "thinking_level" in dream_cfg
            else "HIGH"
        )
        norm_thinking = str(raw_thinking or "").strip().upper()
        self.thinking_level = norm_thinking if norm_thinking in _VALID_THINKING_LEVELS else ""

        self.notes_comp = notes_comp
        self.belief_comp = belief_comp
        self.skills_comp = skills_comp
        self.registry = registry
        self.log_file = log_file
        self._now_fn = now_fn
        self._rng = rng if rng is not None else random.Random()
        self._token_counter = token_counter
        self.retry_delay_sec = float(retry_delay_sec)

        if genai_client is not None:
            self.client = genai_client
        elif self.api_key:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            if self.enabled and self.thread_id in (self.scheduler_thread, "main"):
                print(
                    "[Dreamer] Warning: [dreamer].enabled is true, but no gemini_api_key was found. "
                    "Cloud dream cycles will fail until configured."
                )

        self._scheduler_task: Optional[asyncio.Task] = None
        self._cycle_lock = asyncio.Lock()
        self._cooldown_failed_date: Optional[str] = None

        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    @staticmethod
    def _parse_run_time(run_time_str: str) -> Tuple[int, int]:
        m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", run_time_str or "")
        if not m:
            return 2, 0
        hh = int(m.group(1))
        mm = int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return hh, mm
        return 2, 0

    def _now_local(self) -> datetime:
        if self._now_fn is not None:
            dt = self._now_fn()
            if dt.tzinfo is not None:
                return dt.astimezone()
            return dt
        return datetime.now().astimezone()

    def _now_utc(self) -> datetime:
        if self._now_fn is not None:
            dt = self._now_fn()
            if dt.tzinfo is not None:
                return dt.astimezone(timezone.utc)
            # Treat naive test datetimes as UTC so SQLite UTC timestamps align deterministically in tests
            return dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc)

    def _count_tok(self, text: str) -> int:
        if self._token_counter is not None:
            return int(self._token_counter(text))
        return int(count_tokens(text, agent=getattr(self, "agent", None)))

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect_db()
        try:
            with conn:
                conn.execute(
                    """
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
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_settings (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                    """
                )
        finally:
            conn.close()

    def get_tools(self) -> List[Callable]:
        return []

    def get_system_prompt_addition(self) -> str:
        if not self.enabled:
            return ""
        return (
            "You have a nightly offline autobiographical Dreamer that compares your recent 36 hours across threads "
            "against a sampled day from your past, saving read-only dream journal entries under 'dreams/YYYY-MM-DD' "
            "(inspectable via `get_note` or `global_search`). You can inspect or tune your Dreamer's reflection prompt "
            "anytime via 'prompts/dreamer'."
        )

    def _resolve_registry(self) -> Optional[Any]:
        if self.registry is not None:
            return self.registry
        agent_obj = getattr(self, "agent", None)
        reg = getattr(agent_obj, "thread_registry", None) if agent_obj is not None else None
        if reg is not None:
            self.registry = reg
            return reg
        for comp in getattr(agent_obj, "components", []) if agent_obj is not None else []:
            comp_reg = getattr(comp, "registry", None)
            if comp_reg is not None and hasattr(comp_reg, "cores"):
                self.registry = comp_reg
                return comp_reg
        return None

    def is_scheduler_instance(self) -> bool:
        if not self.enabled:
            return False
        reg = self._resolve_registry()
        if reg is not None and getattr(reg, "statuses", None):
            known_threads = list(reg.statuses.keys())
            if self.scheduler_thread in known_threads:
                return self.thread_id == self.scheduler_thread
            return bool(known_threads and self.thread_id == known_threads[0])
        return self.thread_id in (self.scheduler_thread, "main")

    def _discover_components(self) -> None:
        reg = self._resolve_registry()
        cores: List[Any] = []
        if getattr(self, "agent", None) is not None:
            cores.append(self.agent)
        if reg is not None and getattr(reg, "cores", None):
            for c in reg.cores.values():
                if c not in cores:
                    cores.append(c)

        for core in cores:
            for comp in getattr(core, "components", []) or []:
                cname = comp.__class__.__name__
                if cname == "StructuredNotesComponent" and self.notes_comp is None:
                    self.notes_comp = comp
                elif cname == "BeliefGraphComponent" and self.belief_comp is None:
                    self.belief_comp = comp
                elif cname == "SkillComponent" and self.skills_comp is None:
                    self.skills_comp = comp

        if self.notes_comp is None:
            notes_db = (self.config.get("notes") or {}).get("db_path")
            if notes_db:
                try:
                    self.notes_comp = StructuredNotesComponent(db_path=notes_db)
                except Exception:
                    pass
        else:
            try:
                self.notes_comp.ensure_seed_prompts()
            except Exception:
                pass

        if self.skills_comp is None:
            skills_dir = (self.config.get("skills") or {}).get("skills_dir")
            if skills_dir and os.path.isdir(skills_dir):
                try:
                    from src.components.skills import SkillComponent

                    self.skills_comp = SkillComponent(skills_dir=skills_dir)
                except Exception:
                    pass

        if self.belief_comp is None and bool((self.config.get("belief_graph") or {}).get("enabled", False)):
            try:
                from src.components.belief_graph import BeliefGraphComponent

                self.belief_comp = BeliefGraphComponent(
                    db_path=self.db_path,
                    thread_id="dreamer",
                )
            except Exception:
                pass

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        if event_name == "agent_started":
            self._discover_components()
            if self.is_scheduler_instance() and (
                self._scheduler_task is None or self._scheduler_task.done()
            ):
                self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        elif event_name == "agent_stopped":
            await self.stop()
        elif event_name == "before_llm_call":
            if not self.is_scheduler_instance():
                await self._maybe_inject_social_residue(payload)

    async def stop(self) -> None:
        task = self._scheduler_task
        self._scheduler_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _seconds_until_next_run(self, now_local: datetime) -> float:
        target = now_local.replace(
            hour=self.run_hour,
            minute=self.run_minute,
            second=0,
            microsecond=0,
        )
        if now_local >= target:
            target = target + timedelta(days=1)
        return max(1.0, (target - now_local).total_seconds())

    async def _scheduler_loop(self) -> None:
        print(
            f"[Dreamer:{self.thread_id}] Scheduler active (daily at {self.run_hour:02d}:{self.run_minute:02d} "
            f"local time, model={self.model}, recent_hours={self.recent_hours:g}h)."
        )
        try:
            while True:
                now_local = self._now_local()
                delay_sec = self._seconds_until_next_run(now_local)
                await asyncio.sleep(delay_sec)

                wake_local = self._now_local()
                today_str = wake_local.strftime("%Y-%m-%d")
                if self._cooldown_failed_date == today_str:
                    continue
                try:
                    await self.run_dream_cycle(force=False)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    print(f"[Dreamer:{self.thread_id}] Unexpected error in scheduled dream cycle: {e}")
                    self._cooldown_failed_date = today_str
        except asyncio.CancelledError:
            return

    def _get_setting(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute(
            "SELECT value FROM memory_settings WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None or row[0] is None:
            return default
        return str(row[0])

    @staticmethod
    def _set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO memory_settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def _resolve_dreamer_prompt(self) -> str:
        if self.notes_comp is not None:
            try:
                val = self.notes_comp.assistant_get_note("prompts/dreamer")
                if val and val.strip():
                    return val.strip()
                self.notes_comp.ensure_seed_prompts()
                val = self.notes_comp.assistant_get_note("prompts/dreamer")
                if val and val.strip():
                    return val.strip()
            except Exception:
                pass
        return DEFAULT_DREAMER_PROMPT

    def _build_mind_inventory(self, max_tokens: int = 40_000) -> str:
        sections: List[str] = ["[Current Mind Inventory]"]
        used_tokens = self._count_tok(sections[0]) + 4

        def _append_bounded(header: str, lines: List[str]) -> None:
            nonlocal used_tokens
            hdr_tok = self._count_tok(header) + 2
            if used_tokens + hdr_tok >= max_tokens:
                return
            kept: List[str] = [header]
            used_tokens += hdr_tok
            omitted = 0
            for idx, ln in enumerate(lines):
                ltok = self._count_tok(ln) + 1
                if used_tokens + ltok + 25 > max_tokens:
                    omitted = len(lines) - idx
                    break
                kept.append(ln)
                used_tokens += ltok
            if omitted > 0:
                kept.append(f"  ... ({omitted} more inventory entries omitted to stay within 40k token cap)")
            sections.append("\n".join(kept))

        # 1. Structured Notes Directory
        if self.notes_comp is not None:
            try:
                all_notes = self.notes_comp.get_all_notes()
            except Exception:
                all_notes = []

            boss_lines: List[str] = []
            dream_lines: List[str] = []
            asst_lines: List[str] = []
            prompt_lines: List[str] = []

            for n in all_notes:
                k = str(n.get("key") or "")
                s = str(n.get("summary") or "").strip()
                c_len = len(str(n.get("content") or ""))
                entry = f"- {k}: {s} ({c_len} chars)" if s else f"- {k} ({c_len} chars)"
                kl = k.lower()
                if kl.startswith("dreams/"):
                    dream_lines.append(entry)
                elif kl.startswith("assistant/"):
                    asst_lines.append(entry)
                elif kl.startswith("prompts/"):
                    prompt_lines.append(entry)
                else:
                    boss_lines.append(entry)

            _append_bounded(
                f"### Agent-Editable Notes ({len(boss_lines)})",
                boss_lines or ["- (none)"],
            )
            _append_bounded(
                f"### Protected Dream Journal Entries (`dreams/*`, {len(dream_lines)})",
                dream_lines[-15:] if len(dream_lines) > 15 else (dream_lines or ["- (none yet)"]),
            )
            _append_bounded(
                f"### Executive Assistant Reference Dossiers (`assistant/*`, read-only to Boss, {len(asst_lines)})",
                asst_lines or ["- (none)"],
            )
            _append_bounded(
                f"### Customizable Subconscious Prompts (`prompts/*`, {len(prompt_lines)})",
                prompt_lines or ["- (none)"],
            )

        # 2. Procedural Skills
        if self.skills_comp is not None and hasattr(self.skills_comp, "list_skills"):
            try:
                raw_skills = self.skills_comp.list_skills() or []
            except Exception:
                raw_skills = []
            skill_lines = [
                f"- {sk.get('name')}: {sk.get('summary')}"
                for sk in raw_skills
                if isinstance(sk, dict) and sk.get("name")
            ]
            _append_bounded(
                f"### Procedural Skills (`skills/`, {len(skill_lines)}/10)",
                skill_lines or ["- (no skills currently saved)"],
            )

        # 3. Epistemic Belief Graph Snapshot
        conn = self._connect_db()
        try:
            has_beliefs = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='beliefs'"
                ).fetchone()
                is not None
            )
            if has_beliefs:
                active_rows = conn.execute(
                    """
                    SELECT id, status, epistemic_bucket, confidence, claim
                    FROM beliefs
                    WHERE status IN ('active', 'tentative', 'needs_review')
                    ORDER BY CASE status WHEN 'needs_review' THEN 0 WHEN 'active' THEN 1 ELSE 2 END,
                             updated_at DESC, id DESC
                    LIMIT 60
                    """
                ).fetchall()
                tombstone_rows = conn.execute(
                    """
                    SELECT id, status, epistemic_bucket, revision_note, claim
                    FROM beliefs
                    WHERE status IN ('refuted', 'superseded')
                    ORDER BY updated_at DESC, id DESC
                    LIMIT 20
                    """
                ).fetchall()
                b_lines = [
                    f"- [belief_id={r[0]} | {r[1]} | {r[2]} | conf={float(r[3] or 0.0):.2f}] {r[4]}"
                    for r in active_rows
                ]
                if tombstone_rows:
                    b_lines.append("Recent Retracted Tombstones:")
                    for r in tombstone_rows:
                        rev = f" (Reason: {r[3]})" if r[3] else ""
                        b_lines.append(f"- [belief_id={r[0]} | {str(r[1]).upper()} | {r[2]}] {r[4]}{rev}")
                if b_lines:
                    _append_bounded("### Epistemic Belief Graph Snapshot", b_lines)
        except Exception:
            pass
        finally:
            conn.close()

        return "\n\n".join(sections)

    @staticmethod
    def _format_tool_calls_summary(raw_tcs: Optional[str], pass_num: int) -> Tuple[str, bool]:
        """
        Formats `archival_log.tool_calls` JSON into readable calls so `send_message`, `record_belief`,
        `put_note`, etc. remain visible when `content` is `[Tool Calls Requested]`.
        Returns `(formatted_calls, exceeded_pass2_cap)`.
        """
        if not raw_tcs:
            return "", False
        try:
            tcs = json.loads(raw_tcs)
        except Exception:
            return "", False
        if not isinstance(tcs, list) or not tcs:
            return "", False

        parts: List[str] = []
        needs_p2 = False
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            fn_name = str(tc.get("name") or fn_obj.get("name") or "tool")
            raw_args = (
                tc.get("arguments")
                if "arguments" in tc
                else fn_obj.get("arguments")
            )
            args_str = (
                json.dumps(raw_args, ensure_ascii=False)
                if isinstance(raw_args, (dict, list))
                else str(raw_args or "{}")
            ).strip()

            if len(args_str) > 240:
                needs_p2 = True

            if pass_num == 1:
                cap = 2000 if fn_name in _VOICE_AND_STANCE_TOOLS else 600
            else:
                cap = 400 if fn_name in _VOICE_AND_STANCE_TOOLS else 200

            if len(args_str) > cap:
                args_str = head_tail_truncate(args_str, cap, label="tool args")
            parts.append(f"{fn_name}({args_str})")

        if not parts:
            return "", False
        return "[Calls: " + "; ".join(parts) + "]", needs_p2

    def _format_row_pass1(
        self,
        row_id: int,
        thread_id: str,
        role: str,
        content: str,
        timestamp: str,
        raw_tcs: Optional[str],
        tool_name: Optional[str],
    ) -> Optional[_FormattedLogRow]:
        role_clean = str(role or "user").strip()
        tid_clean = str(thread_id or "main").strip() or "main"
        ts_clean = str(timestamp or "unknown").strip()
        raw_text = str(content or "")

        if raw_text.startswith("[System Clock]"):
            return None

        if role_clean == "tool":
            role_label = f"tool:{tool_name}" if tool_name else "tool"
            body = head_tail_truncate(raw_text, 1200, label="tool output")
            needs_p2 = len(raw_text) > 240
        else:
            role_label = role_clean
            tc_summary, tc_needs_p2 = self._format_tool_calls_summary(raw_tcs, pass_num=1)
            base_text = "" if (raw_text.strip() == "[Tool Calls Requested]" and tc_summary) else raw_text
            if base_text and tc_summary:
                body = f"{base_text}\n{tc_summary}"
            else:
                body = base_text or tc_summary
            needs_p2 = (len(raw_text) > 4000) or tc_needs_p2

        line = f"[{ts_clean} | {tid_clean} | {role_label}] {body}"
        tok = self._count_tok(line) + 1
        return _FormattedLogRow(
            row_id=row_id,
            thread_id=tid_clean,
            role=role_clean,
            timestamp=ts_clean,
            raw_content=raw_text,
            raw_tool_calls=raw_tcs,
            tool_name=tool_name,
            line=line,
            tokens=tok,
            needs_pass2_squeeze=needs_p2,
        )

    def _squeeze_row_pass2(self, item: _FormattedLogRow) -> _FormattedLogRow:
        """
        Pass 2 tight squeeze: ONLY re-formats and recounts rows flagged with `needs_pass2_squeeze`
        (`role == 'tool'` > 240 chars, `len(content) > 4000`, or oversized tool_calls).
        Untouched rows reuse Pass 1 line and token count verbatim.
        """
        if not item.needs_pass2_squeeze:
            return item

        if item.role == "tool":
            role_label = f"tool:{item.tool_name}" if item.tool_name else "tool"
            body = head_tail_truncate(item.raw_content, 240, label="tool output")
        else:
            role_label = item.role
            tc_summary, _ = self._format_tool_calls_summary(item.raw_tool_calls, pass_num=2)
            trimmed_text = head_tail_truncate(item.raw_content, 4000, label="message")
            base_text = (
                ""
                if (trimmed_text.strip() == "[Tool Calls Requested]" and tc_summary)
                else trimmed_text
            )
            if base_text and tc_summary:
                body = f"{base_text}\n{tc_summary}"
            else:
                body = base_text or tc_summary

        new_line = f"[{item.timestamp} | {item.thread_id} | {role_label}] {body}"
        new_tok = self._count_tok(new_line) + 1
        return _FormattedLogRow(
            row_id=item.row_id,
            thread_id=item.thread_id,
            role=item.role,
            timestamp=item.timestamp,
            raw_content=item.raw_content,
            raw_tool_calls=item.raw_tool_calls,
            tool_name=item.tool_name,
            line=new_line,
            tokens=new_tok,
            needs_pass2_squeeze=False,
        )

    def _middle_out_elide(
        self,
        rows: List[_FormattedLogRow],
        budget_tokens: int,
    ) -> Tuple[List[str], int, int]:
        """
        Elides middle rows using cached per-row token counts so kept rows + elision marker
        stay <= budget_tokens (~1/3 head for onset context, ~2/3 tail for latest state).
        Returns `(lines, total_tokens, elided_count)`.
        """
        if not rows:
            return [], 0, 0

        total_tok = sum(r.tokens for r in rows)
        if total_tok <= budget_tokens:
            return [r.line for r in rows], total_tok, 0

        sample_marker = f"[... {len(rows)} middle archival_log entries elided to fit token budget ...]"
        marker_reserve = self._count_tok(sample_marker) + 4
        usable = max(0, budget_tokens - marker_reserve)

        head_budget = usable // 3
        tail_budget = usable - head_budget

        head_end = 0
        head_sum = 0
        while head_end < len(rows) and (head_sum + rows[head_end].tokens) <= head_budget:
            head_sum += rows[head_end].tokens
            head_end += 1

        # Give any unused head budget to the tail so we maximize retained rows
        tail_budget += max(0, head_budget - head_sum)

        tail_start = len(rows)
        tail_sum = 0
        while tail_start > head_end and (tail_sum + rows[tail_start - 1].tokens) <= tail_budget:
            tail_sum += rows[tail_start - 1].tokens
            tail_start -= 1

        elided = max(0, tail_start - head_end)
        if elided == 0:
            return [r.line for r in rows], total_tok, 0

        marker = f"[... {elided} middle archival_log entries elided to fit token budget ...]"
        marker_tok = self._count_tok(marker) + 1

        # Final safety trim if marker_tok slightly exceeded marker_reserve
        while (head_sum + tail_sum + marker_tok) > budget_tokens and tail_start < len(rows):
            tail_sum -= rows[tail_start].tokens
            tail_start += 1
            elided = tail_start - head_end
            marker = f"[... {elided} middle archival_log entries elided to fit token budget ...]"
            marker_tok = self._count_tok(marker) + 1

        while (head_sum + tail_sum + marker_tok) > budget_tokens and head_end > 0:
            head_end -= 1
            head_sum -= rows[head_end].tokens
            elided = tail_start - head_end
            marker = f"[... {elided} middle archival_log entries elided to fit token budget ...]"
            marker_tok = self._count_tok(marker) + 1

        lines = (
            [r.line for r in rows[:head_end]]
            + [marker]
            + [r.line for r in rows[tail_start:]]
        )
        final_tok = head_sum + marker_tok + tail_sum
        return lines, final_tok, elided

    def sample_historical_day(
        self,
        conn: sqlite3.Connection,
        recent_cutoff_sql: str,
        now_utc: datetime,
    ) -> Optional[Dict[str, Any]]:
        """
        Partitions archival_log rows strictly older than `recent_cutoff_sql` into 24h UTC date buckets,
        filters to buckets with >= `min_historical_day_rows`, and samples one bucket using a heavy-tailed
        log-uniform power-law curve (`d_target = 2.0 * ((max(2.0, D_max) / 2.0) ** u)`).
        """
        bucket_rows = conn.execute(
            """
            SELECT SUBSTR(timestamp, 1, 10) AS day_bucket, COUNT(*) AS cnt
            FROM archival_log
            WHERE timestamp IS NOT NULL
              AND REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') < ?
            GROUP BY day_bucket
            HAVING cnt >= ?
            ORDER BY day_bucket ASC
            """,
            (recent_cutoff_sql, int(self.min_historical_day_rows)),
        ).fetchall()

        eligible: List[Dict[str, Any]] = []
        for day_str, cnt in bucket_rows:
            if not day_str or len(str(day_str)) < 10:
                continue
            try:
                bucket_dt = datetime.strptime(str(day_str)[:10], "%Y-%m-%d").replace(
                    hour=12, minute=0, second=0, tzinfo=timezone.utc
                )
            except ValueError:
                continue
            raw_age = (now_utc - bucket_dt).total_seconds() / 86400.0
            age_days = max(2.0, raw_age)
            eligible.append(
                {
                    "date": str(day_str)[:10],
                    "row_count": int(cnt),
                    "age_days": age_days,
                }
            )

        if not eligible:
            return None

        d_max = max(item["age_days"] for item in eligible)
        u = self._rng.random()
        d_target = 2.0 * ((max(2.0, d_max) / 2.0) ** u)
        chosen = min(eligible, key=lambda item: (abs(item["age_days"] - d_target), item["age_days"]))
        chosen = dict(chosen)
        chosen["d_target"] = d_target
        chosen["d_max"] = d_max
        return chosen

    def _prepare_dream_payload_sync(
        self,
        force: bool,
        dry_run: bool,
        today_str: str,
        now_utc: datetime,
    ) -> Dict[str, Any]:
        """
        Runs synchronously inside `asyncio.to_thread(...)`:
        checks daily idempotency & activity gate, extracts Snapshot B + power-law Snapshot A,
        builds `[Current Mind Inventory]`, and executes the 3-pass progressive 900k token squeeze.
        """
        conn = self._connect_db()
        try:
            last_run_date = self._get_setting(conn, "dreamer_last_run_date", "")
            raw_last_max = self._get_setting(conn, "dreamer_last_max_log_id", "0")
            try:
                last_max_log_id = int(raw_last_max or 0)
            except ValueError:
                last_max_log_id = 0

            if not force and last_run_date == today_str:
                return {
                    "status": "skipped_already_ran_today",
                    "date": today_str,
                    "last_max_log_id": last_max_log_id,
                }

            new_count, current_max_log_id = conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM archival_log WHERE id > ?",
                (last_max_log_id,),
            ).fetchone()
            new_count = int(new_count or 0)
            current_max_log_id = int(current_max_log_id or 0)
            if current_max_log_id == 0:
                overall_max = conn.execute("SELECT COALESCE(MAX(id), 0) FROM archival_log").fetchone()[0]
                current_max_log_id = int(overall_max or 0)

            if not force and new_count < self.min_new_rows:
                print(
                    f"[Dreamer] Skipping nightly dream: only {new_count} new archival_log rows "
                    f"(< {self.min_new_rows})"
                )
                if not dry_run:
                    with conn:
                        self._set_setting(conn, "dreamer_last_run_date", today_str)
                return {
                    "status": "skipped_low_activity",
                    "date": today_str,
                    "new_rows": new_count,
                    "min_new_rows": self.min_new_rows,
                    "last_max_log_id": last_max_log_id,
                }

            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(archival_log)").fetchall()
            }
            tc_expr = "tool_calls" if "tool_calls" in cols else "NULL AS tool_calls"
            name_expr = "name" if "name" in cols else "NULL AS name"
            tid_expr = "thread_id" if "thread_id" in cols else "'main' AS thread_id"

            recent_cutoff_dt = now_utc - timedelta(hours=self.recent_hours)
            recent_cutoff_sql = recent_cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")

            snap_b_raw = conn.execute(
                f"""
                SELECT id, {tid_expr}, role, content, timestamp, {tc_expr}, {name_expr}
                FROM archival_log
                WHERE timestamp IS NULL
                   OR REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') >= ?
                ORDER BY id ASC
                """,
                (recent_cutoff_sql,),
            ).fetchall()

            sampled_hist = self.sample_historical_day(conn, recent_cutoff_sql, now_utc)
            snap_a_raw: List[Tuple[Any, ...]] = []
            if sampled_hist is not None:
                snap_a_raw = conn.execute(
                    f"""
                    SELECT id, {tid_expr}, role, content, timestamp, {tc_expr}, {name_expr}
                    FROM archival_log
                    WHERE SUBSTR(timestamp, 1, 10) = ?
                      AND REPLACE(SUBSTR(timestamp, 1, 19), 'T', ' ') < ?
                    ORDER BY id ASC
                    """,
                    (sampled_hist["date"], recent_cutoff_sql),
                ).fetchall()
        finally:
            conn.close()

        system_prompt = self._resolve_dreamer_prompt()
        inventory_block = self._build_mind_inventory(max_tokens=40_000)

        fixed_tokens = self._count_tok(system_prompt) + self._count_tok(inventory_block) + 512
        log_pool = max(1_000, self.max_input_tokens - fixed_tokens)
        if self.max_input_tokens > fixed_tokens + 10_000:
            log_pool = max(10_000, self.max_input_tokens - fixed_tokens)

        # Pass 1: Standard Tool Trim (1,200 chars)
        rows_a: List[_FormattedLogRow] = []
        for r in snap_a_raw:
            fmt = self._format_row_pass1(int(r[0]), r[1], r[2], r[3], r[4], r[5], r[6])
            if fmt is not None:
                rows_a.append(fmt)

        rows_b: List[_FormattedLogRow] = []
        for r in snap_b_raw:
            fmt = self._format_row_pass1(int(r[0]), r[1], r[2], r[3], r[4], r[5], r[6])
            if fmt is not None:
                rows_b.append(fmt)

        tokens_a = sum(r.tokens for r in rows_a)
        tokens_b = sum(r.tokens for r in rows_b)
        squeeze_pass = 1
        elided_a = 0
        elided_b = 0

        if (tokens_a + tokens_b) <= log_pool:
            lines_a = [r.line for r in rows_a]
            lines_b = [r.line for r in rows_b]
        else:
            # Pass 2: Squeeze only tool rows (>240c) and large pastes (>4000c), reusing cached Pass 1 counts
            squeeze_pass = 2
            rows_a = [self._squeeze_row_pass2(r) for r in rows_a]
            rows_b = [self._squeeze_row_pass2(r) for r in rows_b]
            tokens_a = sum(r.tokens for r in rows_a)
            tokens_b = sum(r.tokens for r in rows_b)

            if (tokens_a + tokens_b) <= log_pool:
                lines_a = [r.line for r in rows_a]
                lines_b = [r.line for r in rows_b]
            else:
                # Pass 3: Slack-sharing middle-out turn elision
                squeeze_pass = 3
                if not rows_a:
                    budget_a = 0
                    budget_b = log_pool
                else:
                    base_b = int(log_pool * 0.60)
                    base_a = log_pool - base_b
                    if tokens_a <= base_a:
                        budget_a = tokens_a
                        budget_b = log_pool - tokens_a
                    elif tokens_b <= base_b:
                        budget_b = tokens_b
                        budget_a = log_pool - tokens_b
                    else:
                        budget_a = base_a
                        budget_b = base_b

                lines_a, tokens_a, elided_a = self._middle_out_elide(rows_a, budget_a)
                lines_b, tokens_b, elided_b = self._middle_out_elide(rows_b, budget_b)

        if sampled_hist is not None and lines_a:
            snap_a_header = (
                f"=== SNAPSHOT A: Historical Baseline Day ({sampled_hist['date']}, "
                f"~{sampled_hist['age_days']:.1f} days ago, {len(rows_a)} entries) ==="
            )
            snap_a_block = snap_a_header + "\n" + "\n".join(lines_a)
        else:
            snap_a_block = (
                "=== SNAPSHOT A: Historical Baseline Day ===\n"
                "(No eligible historical baseline day older than the recent 36-hour window is available yet; "
                "perform a single-window reflection on Snapshot B and Current Mind Inventory.)"
            )

        snap_b_header = (
            f"=== SNAPSHOT B: Recent Unified Activity (Last {self.recent_hours:g} Hours across all threads, "
            f"since {recent_cutoff_sql} UTC, {len(rows_b)} entries) ==="
        )
        snap_b_block = (
            snap_b_header + "\n" + ("\n".join(lines_b) if lines_b else "(No entries in recent window.)")
        )

        user_prompt = f"{inventory_block}\n\n{snap_a_block}\n\n{snap_b_block}\n"
        estimated_total_tokens = fixed_tokens + tokens_a + tokens_b

        return {
            "status": "ready",
            "date": today_str,
            "recent_cutoff_utc": recent_cutoff_sql,
            "current_max_log_id": current_max_log_id,
            "new_rows": new_count,
            "historical": sampled_hist,
            "historical_rows": len(rows_a),
            "recent_rows": len(rows_b),
            "elided_a": elided_a,
            "elided_b": elided_b,
            "tokens_a": tokens_a,
            "tokens_b": tokens_b,
            "fixed_tokens": fixed_tokens,
            "log_pool": log_pool,
            "estimated_input_tokens": estimated_total_tokens,
            "squeeze_pass": squeeze_pass,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }

    def _choose_dream_note_key(self, today_str: str, force: bool) -> str:
        base_key = f"dreams/{today_str}"
        if self.notes_comp is None or not force:
            return base_key
        existing = self.notes_comp.assistant_get_note(base_key)
        if existing is None:
            return base_key
        idx = 2
        while self.notes_comp.assistant_get_note(f"{base_key}-{idx}") is not None:
            idx += 1
        return f"{base_key}-{idx}"

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        txt = getattr(response, "text", None)
        if isinstance(txt, str) and txt.strip():
            return txt.strip()
        candidates = getattr(response, "candidates", None) or []
        parts_out: List[str] = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                if getattr(part, "thought", False):
                    continue
                ptxt = getattr(part, "text", None)
                if ptxt:
                    parts_out.append(str(ptxt))
        return "".join(parts_out).strip()

    @staticmethod
    def _extract_finish_reason(response: Any) -> Optional[str]:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None
        fr = getattr(candidates[0], "finish_reason", None)
        if fr is None:
            return None
        name = getattr(fr, "name", None)
        return str(name or fr).strip() or None

    def _emit_audit_event(self, payload: Dict[str, Any]) -> None:
        log_path = self.log_file
        if not log_path:
            agent_obj = getattr(self, "agent", None)
            for comp in getattr(agent_obj, "components", []) if agent_obj is not None else []:
                if comp.__class__.__name__ == "AuditLogComponent" and getattr(comp, "log_file", None):
                    log_path = str(comp.log_file)
                    break
        if not log_path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            entry = {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "thread_id": self.thread_id,
                "event": "dream_cycle_completed",
                "payload": payload,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"[Dreamer] Warning writing audit log: {e}")

    def _resolve_mind_core(self) -> Optional[Any]:
        reg = self._resolve_registry()
        if reg is not None and getattr(reg, "cores", None):
            if self.scheduler_thread in reg.cores:
                return reg.cores[self.scheduler_thread]
            if "mind" in reg.cores:
                return reg.cores["mind"]
            if "main" in reg.cores:
                return reg.cores["main"]
        agent_obj = getattr(self, "agent", None)
        if agent_obj is not None and getattr(agent_obj, "thread_id", None) in (
            self.scheduler_thread,
            "mind",
            "main",
        ):
            return agent_obj
        return None

    async def run_dream_cycle(
        self,
        force: bool = False,
        dry_run: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Executes a full offline dream consolidation cycle (or returns early if gated/dry-run).
        Safe to trigger manually out-of-schedule with `force=True`.
        """
        async with self._cycle_lock:
            self._discover_components()
            now_local = self._now_local()
            now_utc = self._now_utc()
            today_str = now_local.strftime("%Y-%m-%d")

            prep = await asyncio.to_thread(
                self._prepare_dream_payload_sync,
                force,
                dry_run,
                today_str,
                now_utc,
            )
            if prep.get("status") != "ready":
                return prep

            if dry_run:
                return {
                    k: v
                    for k, v in prep.items()
                    if k not in ("system_prompt", "user_prompt")
                }

            agent_obj = getattr(self, "agent", None)
            agent_name = getattr(agent_obj, "name", None) or self.agent_name

            with MetricSpan(
                operation="dream_cycle",
                agent=agent_name,
                thread=self.thread_id,
                component="dreamer",
                type="dream",
                model=self.model,
                exec_location="cloud",
            ) as span:
                user_prompt = prep["user_prompt"]
                system_prompt = prep["system_prompt"]
                span.inc("request_bytes", len((system_prompt + "\n" + user_prompt).encode("utf-8")))
                span.set_field("squeeze_pass", prep["squeeze_pass"])
                span.inc("recent_rows", prep["recent_rows"])
                span.inc("historical_rows", prep["historical_rows"])

                if self.client is None:
                    span.fail()
                    self._cooldown_failed_date = today_str
                    err_msg = "No Gemini client configured for DreamerComponent (missing gemini_api_key)."
                    print(f"[Dreamer] Warning: {err_msg}")
                    return {"status": "error", "error": err_msg, "date": today_str}

                gen_cfg_kwargs: Dict[str, Any] = {
                    "system_instruction": system_prompt,
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_output_tokens,
                    "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
                }
                if self.thinking_level in _VALID_THINKING_LEVELS:
                    # Gemini 4 SDK rule: pass thinking_level ONLY, never thinking_budget
                    gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_level=self.thinking_level
                    )

                response = None
                last_err: Optional[Exception] = None
                for attempt in range(2):
                    try:
                        with span.subtimer("llm_call_ms"):
                            response = await self.client.aio.models.generate_content(
                                model=self.model,
                                contents=user_prompt,
                                config=types.GenerateContentConfig(**gen_cfg_kwargs),
                            )
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        last_err = e
                        print(f"[Dreamer] Cloud call attempt {attempt + 1}/2 failed: {e}")
                        if attempt == 0:
                            span.inc("retries", 1)
                            if self.retry_delay_sec > 0:
                                await asyncio.sleep(self.retry_delay_sec)

                if response is None:
                    span.fail()
                    self._cooldown_failed_date = today_str
                    err_str = str(last_err) if last_err else "Unknown Gemini error"
                    print(
                        f"[Dreamer] Warning: Dream cycle aborted after 2 failed attempts "
                        f"(cursors and notes left untouched): {err_str}"
                    )
                    return {"status": "error", "error": err_str, "date": today_str}

                raw_text = self._extract_response_text(response)
                finish_reason = self._extract_finish_reason(response)
                if finish_reason:
                    span.set_field("finish_reason", finish_reason)
                    if "MAX_TOKENS" in finish_reason.upper() or "LENGTH" in finish_reason.upper():
                        print(
                            f"[Dreamer] Warning: Gemini dream response hit max_output_tokens={self.max_output_tokens} "
                            f"(finish_reason={finish_reason})."
                        )

                usage_meta = getattr(response, "usage_metadata", None)
                req_tok = getattr(usage_meta, "prompt_token_count", None) if usage_meta else None
                resp_tok = getattr(usage_meta, "candidates_token_count", None) if usage_meta else None
                cached_tok = getattr(usage_meta, "cached_content_token_count", None) if usage_meta else None
                thought_tok = getattr(usage_meta, "thoughts_token_count", None) if usage_meta else None

                if req_tok is None:
                    req_tok = int(prep["estimated_input_tokens"])
                if resp_tok is None:
                    resp_tok = self._count_tok(raw_text)

                span.inc("request_tokens", int(req_tok))
                span.inc("response_tokens", int(resp_tok))
                if cached_tok is not None:
                    span.inc("cached_tokens", int(cached_tok))
                if thought_tok is not None:
                    span.inc("thinking_tokens", int(thought_tok))
                span.inc("response_bytes", len(raw_text.encode("utf-8")))

                note_key = self._choose_dream_note_key(today_str, force=force)
                sections = parse_dream_sections(raw_text, note_key=note_key)
                span.set_field("used_xml_fallback", sections["used_fallback"] == "true")

            hist = prep["historical"]
            if hist is not None:
                hist_desc = (
                    f"{hist['date']} (~{hist['age_days']:.1f} days ago, {prep['historical_rows']} rows)"
                )
                hist_date_val: Optional[str] = hist["date"]
                hist_age_val: Optional[float] = round(float(hist["age_days"]), 2)
            else:
                hist_desc = "None (cold-archive single-window reflection)"
                hist_date_val = None
                hist_age_val = None

            journal_md = (
                f"# Dream Journal — {today_str}\n"
                f"- **Historical Baseline (Snapshot A):** {hist_desc}\n"
                f"- **Recent Window (Snapshot B):** last {self.recent_hours:g}h ({prep['recent_rows']} rows)\n"
                f"- **Token Squeeze Pass:** Pass {prep['squeeze_pass']} "
                f"(~{prep['estimated_input_tokens']:,} input tokens) | **Model:** `{self.model}`\n\n"
                f"{sections['shared_reflection']}\n\n"
                f"{sections['mind_housekeeping']}\n\n"
                f"{sections['social_residue']}\n"
            )
            journal_summary = (
                f"Dream ({today_str} vs {hist_date_val or 'recent-only'}, Pass {prep['squeeze_pass']})"
            )

            if self.notes_comp is not None:
                note_key = self.notes_comp.dreamer_put_note(
                    note_key,
                    summary=journal_summary,
                    content=journal_md,
                )

            # Channel 2 (Passive SQLite staging for `social` — NEVER wake `social` at night!)
            residue_payload = {
                "date": today_str,
                "note_key": note_key,
                "historical_date": hist_date_val,
                "shared_reflection": sections["shared_reflection"],
                "social_residue": sections["social_residue"],
            }

            conn = self._connect_db()
            try:
                with conn:
                    self._set_setting(
                        conn,
                        "dreamer_pending_social_residue",
                        json.dumps(residue_payload, ensure_ascii=False),
                    )
                    self._set_setting(conn, "dreamer_last_run_date", today_str)
                    self._set_setting(
                        conn,
                        "dreamer_last_max_log_id",
                        str(prep["current_max_log_id"]),
                    )
            finally:
                conn.close()

            self._cooldown_failed_date = None

            # Channel 1 (Active turn-boundary handoff to `mind` ONLY)
            mind_report = (
                f"[Waking Dream Report — {today_str} | saved to `{note_key}`]\n"
                f"Baseline compared: {hist_desc} vs. last {self.recent_hours:g}h ({prep['recent_rows']} rows).\n"
                "NOTE: The recommendations below are strictly advisory. Evaluate them with your own judgment "
                "(using `put_note`, `delete_note`, `record_belief`, or `save_skill` only where you agree), "
                "and call `suspend_until_next_event()` when finished.\n\n"
                f"{sections['shared_reflection']}\n\n"
                f"{sections['mind_housekeeping']}"
            )
            mind_core = self._resolve_mind_core()
            mind_delivered = False
            if mind_core is not None and hasattr(mind_core, "resume"):
                await mind_core.resume(mind_report)
                mind_delivered = True

            result_summary = {
                "status": "completed",
                "date": today_str,
                "note_key": note_key,
                "historical_date": hist_date_val,
                "historical_age_days": hist_age_val,
                "historical_rows": prep["historical_rows"],
                "recent_rows": prep["recent_rows"],
                "squeeze_pass": prep["squeeze_pass"],
                "elided_a": prep["elided_a"],
                "elided_b": prep["elided_b"],
                "fixed_tokens": prep["fixed_tokens"],
                "estimated_input_tokens": prep["estimated_input_tokens"],
                "last_max_log_id": prep["current_max_log_id"],
                "mind_delivered": mind_delivered,
                "social_staged": True,
                "finish_reason": finish_reason,
                "used_xml_fallback": sections["used_fallback"] == "true",
            }
            self._emit_audit_event(result_summary)
            print(
                f"[Dreamer] Completed dream cycle -> saved '{note_key}' "
                f"(baseline={hist_date_val or 'cold-start'}, pass={prep['squeeze_pass']}, "
                f"mind_delivered={mind_delivered}, social_staged=True)."
            )
            return result_summary

    @staticmethod
    def _is_real_waking_turn(messages: List[Dict[str, Any]]) -> bool:
        """
        Returns True if `messages` represents a real waking turn on `social`
        (ignoring synthetic `[System Startup]` boot turns and `[System Clock]` ticks so a process
        restart doesn't consume pending waking residue before an actual conversation happens).
        """
        non_transient = [
            m
            for m in messages
            if isinstance(m, dict)
            and not m.get("_transient_presence")
            and not m.get("_transient_recall")
            and not m.get("_transient_briefing")
            and not m.get("_transient_worldview")
            and not m.get("_transient_nudge")
        ]
        user_msgs = [m for m in non_transient if m.get("role") == "user"]
        if not user_msgs:
            return False
        latest_user_text = str(user_msgs[-1].get("content") or "").strip()
        if not latest_user_text:
            return False
        if latest_user_text.startswith("[System Startup]") or latest_user_text.startswith("[System Clock]"):
            return False
        return True

    def _pop_pending_social_residue_atomic(self) -> Optional[Dict[str, Any]]:
        conn = self._connect_db()
        try:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT value FROM memory_settings WHERE key = 'dreamer_pending_social_residue'"
                ).fetchone()
                raw = str(row[0] or "").strip() if row and row[0] else ""
                if not raw:
                    conn.execute("COMMIT")
                    return None
                conn.execute(
                    "UPDATE memory_settings SET value = '' WHERE key = 'dreamer_pending_social_residue'"
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"social_residue": raw}
        except Exception:
            return {"social_residue": raw}

    async def _maybe_inject_social_residue(self, payload: Dict[str, Any]) -> None:
        agent = payload.get("agent") or getattr(self, "agent", None)
        if agent is None:
            return
        messages = payload.get("messages")
        if messages is None:
            messages = getattr(agent, "messages", None)
        if not isinstance(messages, list) or not self._is_real_waking_turn(messages):
            return

        residue_data = self._pop_pending_social_residue_atomic()
        if not residue_data:
            return

        note_key = str(residue_data.get("note_key") or f"dreams/{residue_data.get('date') or 'latest'}")
        hist_date = residue_data.get("historical_date")
        hist_tag = f" (compared against {hist_date})" if hist_date else ""
        residue_body = str(residue_data.get("social_residue") or "").strip()
        if not residue_body:
            return

        formatted = (
            f"[Waking Dream Residue — from `{note_key}`{hist_tag}]\n"
            f"(Lingering waking afterimage from last night's dream cycle; full entry is readable via `get_note('{note_key}')`.)\n\n"
            f"{residue_body}"
        )
        await agent.add_message("system", formatted)
        print(f"[Dreamer:{self.thread_id}] Injected waking dream residue from '{note_key}'.")
