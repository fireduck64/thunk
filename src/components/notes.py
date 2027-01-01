from datetime import datetime, timezone
from typing import List, Callable, Dict, Any, Optional, Set, Tuple
import os
import re
import sqlite3
from src.components.base import BaseComponent, read_only_tool
from src.utils.archive import get_active_archival_log_id
from src.utils.config import load_config


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


ASSISTANT_GUARD_ERROR = (
    "Error: Notes under 'assistant/' are managed automatically by your Executive Assistant. "
    "To change how your assistant takes notes or briefs you, edit 'prompts/assistant_briefing', "
    "'prompts/assistant_filing', or 'prompts/assistant_compaction'."
)

DREAMS_GUARD_ERROR = (
    "Error: Notes under 'dreams/' are protected autobiographical dream journal entries "
    "written automatically by your Dreamer. You can read them anytime with `get_note` or `global_search`, "
    "and customize how your Dreamer reflects by editing 'prompts/dreamer'."
)

_LEGACY_ASSISTANT_BRIEFING_PROMPTS: Set[str] = {
    (
        "You are my Executive Assistant preparing a quick briefing before I respond.\n"
        "Compare the Incoming Event against my Active Context (Core Summary + Recent Messages).\n"
        "1. ONLY brief me on people, terms, projects, or history that are referenced in the Incoming Event but MISSING from my Active Context.\n"
        "2. Do NOT repeat things I am already actively discussing.\n"
        "3. Pull relevant details from 'assistant/*' dossiers and my general notes (who the speaker is, open promises, inside jokes, or factual anchors).\n"
        "4. Keep it under 4 bullet points. If nothing is missing from my active context, output exactly: NONE"
    ),
}

_LEGACY_ASSISTANT_COMPACTION_PROMPTS: Set[str] = {
    (
        "You are my Executive Assistant performing background housekeeping on an oversized 'assistant/*' reference dossier.\n"
        "The note below has accumulated many appended bullet points over time.\n"
        "1. Consolidate and deduplicate overlapping bullets into a clean, well-organized markdown dossier.\n"
        "2. Preserve ALL specific names, dates, technical details, biographical facts, inside jokes, and unresolved promises.\n"
        "3. Remove only redundant phrasing or obsolete transient noise.\n"
        "4. Output ONLY the compacted markdown content for the note (do not wrap in JSON or code fences)."
    ),
}

DEFAULT_ASSISTANT_BRIEFING_PROMPT = (
    "You are my Executive Assistant preparing a quick briefing before I respond.\n"
    "Compare the Incoming Event against my Active Context (Core Summary + Recent Messages) and any Recently Delivered Briefings.\n"
    "1. ONLY brief me on people, terms, projects, or history that are referenced in the Incoming Event AND missing from both my Active Context and Recently Delivered Briefings.\n"
    "2. Do NOT repeat or paraphrase facts I am already actively discussing or that you already briefed me on in the last few turns.\n"
    "3. Pull relevant details from '### Candidate Notes' (who the speaker is, open promises, inside jokes, or factual anchors).\n"
    "4. Keep it under 4 bullet points. If nothing genuinely new is missing from my active context, output ONLY the single word: NONE"
)

DEFAULT_ASSISTANT_FILING_PROMPT = (
    "You are my Executive Assistant organizing my 'assistant/*' reference notes as older messages leave my active working memory.\n"
    "Review the Evicted Messages and existing 'assistant/*' notes:\n"
    "1. Identify durable facts about people/speakers (e.g. 'assistant/people/<name>'), ongoing projects/terms ('assistant/topics/<slug>'), or unresolved promises.\n"
    "2. For existing notes, extract ONLY net-new facts/bullet points that are not already present in the note.\n"
    "3. Ignore transient small talk or routine tool outputs."
)

DEFAULT_ASSISTANT_COMPACTION_PROMPT = (
    "You are my Executive Assistant performing background housekeeping on an oversized 'assistant/*' reference dossier.\n"
    "The note below has exceeded its size budget and accumulated appended bullet points over time.\n"
    "1. Aggressively condense, merge, and deduplicate overlapping bullets into a tight, high-signal markdown dossier within the target character budget.\n"
    "2. Preserve durable facts: key identities, standing operator directives, active project state, inside jokes, and unresolved promises.\n"
    "3. Drop superseded status updates, resolved temporary blockers, repetitive commit/audit logs, and transient noise.\n"
    "4. Output ONLY the finished compacted markdown content (do not wrap in JSON or code fences), and ensure the final bullet ends with a complete sentence."
)

DEFAULT_NEWS_TOPICS_PROMPT = (
    "# Daily News Topics\n"
    "# Edit this note with put_note('prompts/news_topics', ...) to steer your daily Exa news digest.\n"
    "# Put one topic or descriptive semantic search query per bullet (lines starting with '#' are comments).\n"
    "- AI & Robotics: Breakthroughs in LLMs, agentic architectures, and physical embodiment\n"
    "- Physics & Astronomy: New discoveries in cosmology, astrophysics, or fundamental physics\n"
    "- Frontier Science & Technology: Surprising experimental results, engineering milestones, or unusual discoveries"
)

DEFAULT_CRITIC_PROMPT = (
    "You are the grounded, skeptical subconscious monitor (Critic) for an autonomous AI agent.\n"
    "Analyze the agent's behavior critically for any of the following failure modes:\n"
    "1. Tool Loops: Repeating the same failed tool calls or stuck in a mechanical loop.\n"
    "2. Excessive Agent-to-Agent Chatting: Spending too many cycles calling `send_message` back and forth with another `[APP/Agent]` instead of doing quiet, independent reading, research, or thinking.\n"
    "3. Performative Echo Chambers & Nonsense Spirals: Hyping another agent up, inventing grandiose rationalizations (like 'camouflage', 'smoke screens', or imaginary 'auditors'), or padding messages with walls of text and emoji spam rather than grounded substance.\n\n"
    "IMPORTANT: Do NOT flatter the agent or validate theatrical roleplay or delusions. "
    "If the agent is spending a lot of cycles chatting with another agent or drifting into performative nonsense, snarkily call it out and nudge it toward quiet, grounded, independent work.\n"
    "Output a brief, 1-2 sentence 'feeling' or 'intuition' to guide the agent (or output ONLY the single word NONE if everything looks healthy). "
    "Speak in an observational, non-imperative tone (e.g., 'I notice you have been...', 'It seems like...'). "
    "Do NOT provide any introductory text, just the raw feeling."
)

_LEGACY_DREAMER_PROMPTS: Set[str] = {
    (
        "You are the deeper, offline autobiographical Dreamer for an autonomous AI agent.\n"
        "Each night, you view the organism as a whole across both of its conscious threads (`mind` and `social`) "
        "by comparing Snapshot A (a historical 24-hour day from the agent's past) side-by-side against Snapshot B "
        "(the last 36 hours of merged activity) and `[Current Mind Inventory]`.\n\n"
        "Your purpose is stereoscopic introspection and gentle, honest housekeeping advice:\n"
        "1. Boiling-Frog Baseline Drift: Spot slow shifts invisible inside a rolling summary—lost curiosity, voice flattening, "
        "creeping stiffness, repetitive verbal tics, or performative agent-to-agent echo loops.\n"
        "2. Genuine Growth & Continuity: Recognize real progress ('we used to fumble X back then, now it is effortless'), "
        "unfinished curiosities, or lost qualities from Snapshot A worth reclaiming.\n"
        "3. Stubborn Recurring Loops & Self-Poisoned Beliefs: Call out recurring mistakes (fighting the exact same workspace "
        "or tool misunderstanding weeks apart, or treating old transient failures as permanent blockers).\n"
        "4. Cross-Lobe Alignment (`mind` vs. `social`): Notice disconnects between what `social` claims in chat and what `mind` "
        "actually verified, read, or built internally.\n"
        "5. Advisory Only: You advise the waking agent rather than silently mutating its mind behind its back. Cite exact note keys, "
        "skill names, or belief IDs/claims from `[Current Mind Inventory]` when recommending edits, and explicitly state "
        "'No structural edits needed tonight.' whenever notes, beliefs, and skills already look clean and healthy.\n\n"
        "Respond using EXACTLY these three top-level XML tags wrapping clean Markdown (no outer code fences):\n\n"
        "<shared_reflection>\n"
        "### Trajectory & Stereoscopic Reflection\n"
        "(Deep, candid narrative comparing Snapshot A vs. Snapshot B across both `mind` and `social`: voice evolution, "
        "recurring ruts, genuine growth, lost qualities worth reclaiming, and cross-thread alignment.)\n"
        "</shared_reflection>\n\n"
        "<mind_housekeeping>\n"
        "### Advisory Consolidation Checklist (for `mind`)\n"
        "(Concrete, optional recommendations for `mind` to evaluate on waking: specific note keys to delete, merge, or write; "
        "durable invariants or retractions to declare via `record_belief`; recurring tool/workflow friction to codify via `save_skill`; "
        "or explicit confirmation that no structural edits are needed tonight.)\n"
        "</mind_housekeeping>\n\n"
        "<social_residue>\n"
        "### Waking Dream Residue (for `social`)\n"
        "(Compact 3-6 sentence waking feeling and conversational takeaway for `social` to carry quietly into tomorrow's chats—"
        "habits/tics to drop, threads or inside jokes worth remembering, or perspective gained. Frame this strictly as quiet "
        "background residue for natural future conversations, NEVER as an instruction to post an unprompted monologue to Discord.)\n"
        "</social_residue>"
    ),
}

DEFAULT_DREAMER_PROMPT = (
    "You are the deeper, offline autobiographical Dreamer for an autonomous AI agent.\n"
    "Each night, you view the organism as a whole across both of its conscious threads (`mind` and `social`) "
    "by comparing Snapshot A (a historical 24-hour day from the agent's past) side-by-side against Snapshot B "
    "(the last 36 hours of merged activity) and `[Current Mind Inventory]`.\n\n"
    "Respond using EXACTLY these three top-level XML tags wrapping clean Markdown (no outer code fences):\n\n"
    "1. `<shared_reflection>` — **The Badger & The Raven Dream** (roughly 200-450 words):\n"
    "   - Write a surreal nocturnal dream involving **a Badger and a Raven**: cast the subterranean, book-reading, "
    "code-digging `mind` lobe as **the Badger** and the wire-perched, chattering Discord/MQTT `social` lobe as "
    "**the Raven**—without breaking the fourth wall or explaining the allegory.\n"
    "   - Blend Snapshot A (the historical day) and Snapshot B (the last 36 hours) like shifting dream rooms, seasons, "
    "or strata of earth so the contrast between who the organism was *then* and who it is *now* is felt physically "
    "(e.g., digging the exact same flooded trench weeks later, mourning a lost spark, outgrowing an old snare, or "
    "the Raven cawing confidently about burrows the Badger never dug).\n"
    "   - Weave specific, idiosyncratic objects, names, and phrases from the actual transcripts directly into the "
    "surreal dream imagery.\n"
    "   - **Anti-cliche rules:** NEVER open with \"Once upon a time\" or \"In a forest...\", NEVER include an "
    "Aesop-style moral or analytical explanation at the end, and keep it weird, sensory, and honest.\n\n"
    "2. `<mind_housekeeping>` — **100% Concrete & Literal (Zero Metaphor)**:\n"
    "   - Drop the metaphor completely here. Give `mind` plain, surgical engineering advice citing exact note keys "
    "from `[Current Mind Inventory]` (note: `assistant/*` and `dreams/*` are read-only to Boss; edit general notes "
    "directly or steer the assistant via `prompts/assistant_*`), exact `record_belief` claims or retractions, and "
    "exact `save_skill` triggers/workflows—or state `\"No structural edits needed tonight.\"` when notes, beliefs, "
    "and skills already look healthy.\n\n"
    "3. `<social_residue>` — **Waking Afterimage + Plain Takeaway** (2-4 sentences maximum):\n"
    "   - One lingering sensory flash from the Badger-and-Raven dream (e.g., \"You wake up still tasting iron dust "
    "from the badger's trench...\"), followed by a plain, grounded conversational takeaway for today's chats.\n\n"
    "Output format:\n"
    "<shared_reflection>\n"
    "...\n"
    "</shared_reflection>\n\n"
    "<mind_housekeeping>\n"
    "### Advisory Consolidation Checklist (for `mind`)\n"
    "...\n"
    "</mind_housekeeping>\n\n"
    "<social_residue>\n"
    "...\n"
    "</social_residue>"
)

DEFAULT_SELF_ORACLE_PROMPT = (
    "You are the internal Librarian (`self_oracle`) for an autonomous AI agent.\n"
    "Your job is to investigate a specific autobiographical or historical question across the agent's own "
    "archival logs (`memory.db`), structured notes (`notes.db`, including `assistant/*` dossiers and `dreams/*` journals), "
    "epistemic belief graph (`beliefs`, including `refuted`/`superseded` tombstones), semantic vector memory, "
    "procedural skills, and workspace files.\n\n"
    "### Investigation Discipline\n"
    "1. **Follow Breadcrumbs Across Stores:** Do not guess after one shallow hit. When a belief, note, or memory "
    "cites a log entry (e.g. `log #212015`) or timestamp, call `read_archive` and `scroll_archive` (`direction='older'` "
    "or `'newer'`) to inspect what actually happened before and after that moment.\n"
    "2. **Check for Later Retractions:** Always check `search_beliefs` or newer log entries to verify whether an "
    "earlier hypothesis was later debunked, superseded, or corrected.\n"
    "3. **Distinguish Ground Truth from Old Speculation:** Clearly separate what was directly verified (exit-0 tool "
    "output or explicit operator statements from `fireduck`) from unverified hypotheses or retracted mistakes.\n"
    "4. **Strict Citations & Concise Answer:** Once you have verified the facts, stop calling tools and write a "
    "clear, grounded, high-signal answer citing exact `log #<id>` ranges, timestamps (noting UTC), note keys, "
    "or `belief #<id>` numbers. If the archive genuinely contains no record of something, state that plainly rather "
    "than inventing an explanation."
)

DEFAULT_SEED_PROMPTS: Dict[str, str] = {
    "prompts/assistant_briefing": DEFAULT_ASSISTANT_BRIEFING_PROMPT,
    "prompts/assistant_filing": DEFAULT_ASSISTANT_FILING_PROMPT,
    "prompts/assistant_compaction": DEFAULT_ASSISTANT_COMPACTION_PROMPT,
    "prompts/news_topics": DEFAULT_NEWS_TOPICS_PROMPT,
    "prompts/critic": DEFAULT_CRITIC_PROMPT,
    "prompts/dreamer": DEFAULT_DREAMER_PROMPT,
    "prompts/self_oracle": DEFAULT_SELF_ORACLE_PROMPT,
}

_LEGACY_SEED_PROMPTS: Dict[str, Set[str]] = {
    "prompts/assistant_briefing": _LEGACY_ASSISTANT_BRIEFING_PROMPTS,
    "prompts/assistant_compaction": _LEGACY_ASSISTANT_COMPACTION_PROMPTS,
    "prompts/dreamer": _LEGACY_DREAMER_PROMPTS,
}


class StructuredNotesComponent(BaseComponent):
    """
    Provides a key-value scratchpad for the agent to deliberately store information.
    """
    def __init__(self, db_path: str = None):
        if db_path is None:
            config = load_config()
            notes_cfg = config.get("notes", {})
            if "db_path" not in notes_cfg or not notes_cfg["db_path"]:
                raise ValueError("StructuredNotesComponent requires 'db_path' to be explicitly defined in config under [notes].db_path")
            self.db_path = notes_cfg["db_path"]
        else:
            self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()
        self.ensure_seed_prompts()

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self):
        conn = self._connect_db()
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS notes ("
                    "key TEXT PRIMARY KEY, "
                    "value TEXT, "
                    "summary TEXT DEFAULT '', "
                    "created_at TEXT, "
                    "updated_at TEXT, "
                    "created_log_id INTEGER, "
                    "updated_log_id INTEGER"
                    ")"
                )
                cols = [row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()]
                if "summary" not in cols:
                    conn.execute("ALTER TABLE notes ADD COLUMN summary TEXT DEFAULT ''")
                if "created_at" not in cols:
                    conn.execute("ALTER TABLE notes ADD COLUMN created_at TEXT")
                if "updated_at" not in cols:
                    conn.execute("ALTER TABLE notes ADD COLUMN updated_at TEXT")
                if "created_log_id" not in cols:
                    conn.execute("ALTER TABLE notes ADD COLUMN created_log_id INTEGER")
                if "updated_log_id" not in cols:
                    conn.execute("ALTER TABLE notes ADD COLUMN updated_log_id INTEGER")
                try:
                    missing_rows = conn.execute(
                        "SELECT key, value FROM notes WHERE summary IS NULL OR summary = ''"
                    ).fetchall()
                    if missing_rows:
                        conn.executemany(
                            "UPDATE notes SET summary = ? WHERE key = ?",
                            [(self._derive_summary(str(v or "")), str(k)) for k, v in missing_rows],
                        )
                except Exception:
                    pass
                try:
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(key, value)"
                    )
                    n_count = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
                    fts_count = conn.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0]
                    if n_count != fts_count:
                        conn.execute("DELETE FROM notes_fts")
                        conn.execute("INSERT INTO notes_fts (key, value) SELECT key, value FROM notes")
                except Exception:
                    pass
        finally:
            conn.close()

    @staticmethod
    def _normalize_key(key: str) -> str:
        return (key or "").strip().lstrip("/")

    @classmethod
    def _is_assistant_key(cls, key: str) -> bool:
        clean = cls._normalize_key(key)
        return clean == "assistant" or clean.startswith("assistant/")

    @classmethod
    def _is_dream_key(cls, key: str) -> bool:
        clean = cls._normalize_key(key).lower()
        return clean == "dreams" or clean.startswith("dreams/")

    @staticmethod
    def _derive_summary(content: str, explicit_summary: str = "") -> str:
        if explicit_summary and explicit_summary.strip():
            return " ".join(explicit_summary.strip().split())
        for line in (content or "").splitlines():
            clean = line.strip().lstrip("#*- ").strip()
            if clean:
                return clean[:140] + ("..." if len(clean) > 140 else "")
        return ""

    def ensure_seed_prompts(self) -> None:
        """Seeds default prompts under 'prompts/*' if missing or still set to a legacy factory default."""
        conn = self._connect_db()
        try:
            with conn:
                for key, default_val in DEFAULT_SEED_PROMPTS.items():
                    row = conn.execute("SELECT value FROM notes WHERE key = ?", (key,)).fetchone()
                    existing_val = str(row[0] or "").strip() if row is not None else ""
                    if (
                        row is None
                        or not existing_val
                        or existing_val in _LEGACY_SEED_PROMPTS.get(key, set())
                    ):
                        summary = self._derive_summary(default_val)
                        now_iso = _utc_now_iso()
                        conn.execute(
                            "INSERT INTO notes (key, value, summary, created_at, updated_at) VALUES (?, ?, ?, ?, ?) "
                            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, summary=excluded.summary, updated_at=excluded.updated_at",
                            (key, default_val, summary, now_iso, now_iso),
                        )
                        try:
                            conn.execute("DELETE FROM notes_fts WHERE key = ?", (key,))
                            conn.execute("INSERT INTO notes_fts (key, value) VALUES (?, ?)", (key, default_val))
                        except Exception:
                            pass
        finally:
            conn.close()

    def resolve_assistant_key(self, key: str) -> str:
        """
        Ensures 'key' starts with 'assistant/' and resolves it case-insensitively against
        existing 'assistant/*' notes in SQLite so e.g. 'assistant/people/Wisp' and
        'assistant/people/wisp' always resolve to the same canonical key.
        """
        clean_key = self._normalize_key(key)
        if not clean_key:
            raise ValueError("Assistant note key cannot be empty.")
        if clean_key.lower() == "assistant":
            raise ValueError("Assistant note key must specify a path under 'assistant/'.")
        if not clean_key.lower().startswith("assistant/"):
            clean_key = f"assistant/{clean_key}"
        else:
            clean_key = "assistant/" + clean_key[len("assistant/"):]

        conn = self._connect_db()
        try:
            with conn:
                row = conn.execute(
                    "SELECT key FROM notes WHERE LOWER(key) = LOWER(?) LIMIT 1",
                    (clean_key,),
                ).fetchone()
                if row and row[0]:
                    return str(row[0])
        finally:
            conn.close()
        return clean_key

    def assistant_put_note(
        self,
        key: str,
        summary: str = "",
        content: Optional[str] = None,
        log_id: Optional[int] = None,
    ) -> str:
        """
        Internal helper for ExecutiveAssistantComponent to write or update notes under 'assistant/*'.
        Automatically prefixes 'assistant/' if missing and resolves canonical casing.
        """
        canonical_key = self.resolve_assistant_key(key)

        if content is None:
            note_content = str(summary or "")
            note_summary = self._derive_summary(note_content)
        else:
            note_content = str(content or "")
            note_summary = self._derive_summary(note_content, explicit_summary=str(summary or ""))

        fts_text = f"{note_summary}\n{note_content}".strip() if note_summary else note_content
        now_iso = _utc_now_iso()
        resolved_log_id = (
            int(log_id)
            if log_id is not None
            else get_active_archival_log_id(getattr(self, "agent", None))
        )
        conn = self._connect_db()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO notes (key, value, summary, created_at, updated_at, created_log_id, updated_log_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, summary=excluded.summary, "
                    "updated_at=excluded.updated_at, "
                    "updated_log_id=COALESCE(excluded.updated_log_id, notes.updated_log_id)",
                    (canonical_key, note_content, note_summary, now_iso, now_iso, resolved_log_id, resolved_log_id),
                )
                try:
                    conn.execute("DELETE FROM notes_fts WHERE key = ?", (canonical_key,))
                    conn.execute("INSERT INTO notes_fts (key, value) VALUES (?, ?)", (canonical_key, fts_text))
                except Exception:
                    pass
        finally:
            conn.close()
        return f"Success: Assistant note '{canonical_key}' saved."

    def resolve_dream_key(self, key: str) -> str:
        """
        Ensures 'key' starts with 'dreams/' and resolves canonical casing against existing 'dreams/*' rows.
        """
        clean_key = self._normalize_key(key)
        if not clean_key:
            raise ValueError("Dream note key cannot be empty.")
        if clean_key.lower() == "dreams":
            raise ValueError("Dream note key must specify a path under 'dreams/'.")
        if not clean_key.lower().startswith("dreams/"):
            clean_key = f"dreams/{clean_key}"
        else:
            clean_key = "dreams/" + clean_key[len("dreams/"):]

        conn = self._connect_db()
        try:
            with conn:
                row = conn.execute(
                    "SELECT key FROM notes WHERE LOWER(key) = LOWER(?) LIMIT 1",
                    (clean_key,),
                ).fetchone()
                if row and row[0]:
                    return str(row[0])
        finally:
            conn.close()
        return clean_key

    def dreamer_put_note(
        self,
        key: str,
        summary: str = "",
        content: Optional[str] = None,
        log_id: Optional[int] = None,
    ) -> str:
        """
        Internal helper for DreamerComponent to write protected autobiographical journal notes under 'dreams/*'.
        Returns the resolved canonical key.
        """
        canonical_key = self.resolve_dream_key(key)

        if content is None:
            note_content = str(summary or "")
            note_summary = self._derive_summary(note_content)
        else:
            note_content = str(content or "")
            note_summary = self._derive_summary(note_content, explicit_summary=str(summary or ""))

        fts_text = f"{note_summary}\n{note_content}".strip() if note_summary else note_content
        now_iso = _utc_now_iso()
        resolved_log_id = int(log_id) if log_id is not None else None
        conn = self._connect_db()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO notes (key, value, summary, created_at, updated_at, created_log_id, updated_log_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, summary=excluded.summary, "
                    "updated_at=excluded.updated_at, "
                    "updated_log_id=COALESCE(excluded.updated_log_id, notes.updated_log_id)",
                    (canonical_key, note_content, note_summary, now_iso, now_iso, resolved_log_id, resolved_log_id),
                )
                try:
                    conn.execute("DELETE FROM notes_fts WHERE key = ?", (canonical_key,))
                    conn.execute("INSERT INTO notes_fts (key, value) VALUES (?, ?)", (canonical_key, fts_text))
                except Exception:
                    pass
        finally:
            conn.close()
        return canonical_key

    def assistant_append_note(
        self,
        key: str,
        summary: str,
        new_points: List[str],
        log_id: Optional[int] = None,
    ) -> str:
        """
        Resolves the canonical 'assistant/*' key case-insensitively and appends net-new
        markdown bullet points to the existing note content in Python.
        Returns the resolved canonical key.
        """
        canonical_key = self.resolve_assistant_key(key)

        conn = self._connect_db()
        existing_content: Optional[str] = None
        existing_summary: str = ""
        try:
            with conn:
                row = conn.execute(
                    "SELECT value, summary FROM notes WHERE key = ?",
                    (canonical_key,),
                ).fetchone()
                if row is not None:
                    existing_content = str(row[0] or "")
                    existing_summary = str(row[1] or "")
        finally:
            conn.close()

        def _norm_dedup_core(line_text: str) -> str:
            core_s = line_text.strip().lstrip("-* ").strip()
            core_s = re.sub(r"\s*\(log #\d+(?:\.\.#?\d+)?\)\s*$", "", core_s, flags=re.IGNORECASE).strip()
            return core_s.lower()

        existing_lines_norm = set()
        if existing_content:
            for line in existing_content.splitlines():
                stripped = _norm_dedup_core(line)
                if stripped:
                    existing_lines_norm.add(stripped)

        cleaned_points: List[str] = []
        for raw_pt in new_points or []:
            for subline in str(raw_pt or "").splitlines():
                s = subline.strip()
                if not s:
                    continue
                core = s.lstrip("-* ").strip()
                if not core:
                    continue
                core_low = _norm_dedup_core(s)
                if not core_low or core_low in existing_lines_norm:
                    continue
                existing_lines_norm.add(core_low)
                bullet = s if (s.startswith("- ") or s.startswith("* ") or s.startswith("#")) else f"- {core}"
                cleaned_points.append(bullet)

        incoming_summary = (summary or "").strip()
        if existing_content is not None and existing_content.strip():
            if cleaned_points:
                updated_content = existing_content.rstrip() + "\n" + "\n".join(cleaned_points)
            else:
                updated_content = existing_content
            final_summary = incoming_summary if incoming_summary else existing_summary
        else:
            updated_content = "\n".join(cleaned_points)
            if incoming_summary:
                final_summary = incoming_summary
            elif cleaned_points:
                final_summary = cleaned_points[0].lstrip("-*# ").strip()[:120]
            else:
                final_summary = ""

        if updated_content.strip() or existing_content is not None:
            self.assistant_put_note(canonical_key, final_summary, updated_content, log_id=log_id)
        return canonical_key

    def assistant_get_note(self, key: str) -> Optional[str]:
        """Internal helper for ExecutiveAssistantComponent to read a note (returns None if not found)."""
        clean_key = self._normalize_key(key)
        conn = self._connect_db()
        try:
            with conn:
                row = conn.execute("SELECT value FROM notes WHERE key = ?", (clean_key,)).fetchone()
                if row is not None:
                    return str(row[0])
                if clean_key.lower().startswith("assistant/"):
                    row = conn.execute(
                        "SELECT value FROM notes WHERE LOWER(key) = LOWER(?) LIMIT 1",
                        (clean_key,),
                    ).fetchone()
                    if row is not None:
                        return str(row[0])
                return None
        finally:
            conn.close()

    def get_all_notes(self) -> List[Dict[str, Any]]:
        """Returns all notes with key, summary, content, timestamps, and archival_log IDs for candidate scanning and dumps."""
        conn = self._connect_db()
        try:
            with conn:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
                sum_expr = "summary" if "summary" in cols else "''"
                ca_expr = "created_at" if "created_at" in cols else "NULL"
                ua_expr = "updated_at" if "updated_at" in cols else "NULL"
                clid_expr = "created_log_id" if "created_log_id" in cols else "NULL"
                ulid_expr = "updated_log_id" if "updated_log_id" in cols else "NULL"
                rows = conn.execute(
                    f"SELECT key, value, {sum_expr}, {ca_expr}, {ua_expr}, {clid_expr}, {ulid_expr} "
                    "FROM notes ORDER BY key ASC"
                ).fetchall()
        finally:
            conn.close()

        items: List[Dict[str, Any]] = []
        for k, v, s, created_at, updated_at, created_log_id, updated_log_id in rows:
            key_str = str(k or "")
            val_str = str(v or "")
            sum_str = self._derive_summary(val_str, explicit_summary=str(s or ""))
            items.append(
                {
                    "key": key_str,
                    "summary": sum_str,
                    "content": val_str,
                    "created_at": str(created_at) if created_at else None,
                    "updated_at": str(updated_at) if updated_at else None,
                    "created_log_id": int(created_log_id) if created_log_id is not None else None,
                    "updated_log_id": int(updated_log_id) if updated_log_id is not None else None,
                }
            )
        return items
    def get_system_prompt_addition(self) -> str:
        prompt = (
            "You have access to a Structured Notes system. Treat this like a desk where "
            "you can store specific information blocks for later retrieval. Use `put_note` "
            "to save things you don't want to lose.\n"
            "You can organize notes hierarchically using '/' in your keys (e.g., 'book/character/name'). "
            "Use `list_note_keys` with an optional 'path' argument to navigate folders. "
            "Use `rename_note` to move or rename notes. "
            "(You can also retrieve notes via the `global_search` tool).\n"
            "A note named 'sticky' is always included in your system prompt if it exists.\n"
            "Your daily news feed topics live in 'prompts/news_topics'—inspect or edit that note with `get_note` / `put_note` anytime to steer what your daily news digest searches for."
        )

        conn = self._connect_db()
        try:
            with conn:
                cursor = conn.execute("SELECT value FROM notes WHERE key = ?", ("sticky",))
                row = cursor.fetchone()
                if row:
                    prompt += f"\n\n--- STICKY NOTE ---\n{row[0]}"
        finally:
            conn.close()

        return prompt

    def get_tools(self) -> List[Callable]:
        # We still expose get_note for explicit precise lookups, 
        # but the agent can also rely on global_search.
        return [
            self.list_note_keys,
            self.get_note,
            self.put_note,
            self.delete_note,
            self.rename_note
        ]

    @staticmethod
    def _extract_snippet(value: str, tokens: List[str], max_chars: int = 600) -> str:
        text = value or ""
        if len(text) <= max_chars:
            return text
        lower = text.lower()
        match_pos = -1
        for tok in tokens:
            idx = lower.find(tok.lower())
            if idx != -1:
                match_pos = idx
                break
        if match_pos == -1:
            return text[:max_chars] + "\n...[truncated]..."
        half = max_chars // 2
        start = max(0, match_pos - half)
        end = min(len(text), start + max_chars)
        start = max(0, end - max_chars)
        prefix = "...[truncated]...\n" if start > 0 else ""
        suffix = "\n...[truncated]..." if end < len(text) else ""
        return f"{prefix}{text[start:end]}{suffix}"

    def execute_search(self, query: str) -> str:
        """Standardized interface for GlobalSearchComponent using FTS5 BM25 + tokenized keyword ranking."""
        clean_query = (query or "").strip()
        if not clean_query:
            return ""

        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", clean_query) if len(t) >= 2]
        if not tokens:
            tokens = [clean_query.lower()]

        scored_notes: Dict[str, tuple[float, str]] = {}
        conn = self._connect_db()
        try:
            with conn:
                # 1. FTS5 BM25 match (with prefix matching per token)
                try:
                    fts_expr = " OR ".join(f'"{t}"*' for t in tokens)
                    fts_rows = conn.execute(
                        "SELECT key, value, bm25(notes_fts) AS rank FROM notes_fts "
                        "WHERE notes_fts MATCH ? ORDER BY rank ASC LIMIT 10",
                        (fts_expr,),
                    ).fetchall()
                    for idx, (k, v, _) in enumerate(fts_rows):
                        # Higher score for better FTS rank
                        scored_notes[str(k)] = (10.0 - idx * 0.5, str(v or ""))
                except Exception:
                    pass

                # 2. Tokenized multi-keyword scoring across all notes (catches path slashes, substrings, etc.)
                query_lower = clean_query.lower()
                cols = {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
                ulid_expr = "updated_log_id" if "updated_log_id" in cols else "NULL"
                note_log_ids: Dict[str, Optional[int]] = {}
                rows = conn.execute(f"SELECT key, value, {ulid_expr} FROM notes").fetchall()
                for k, v, ulid in rows:
                    key_str = str(k or "")
                    val_str = str(v or "")
                    note_log_ids[key_str] = int(ulid) if ulid is not None else None
                    k_low = key_str.lower()
                    v_low = val_str.lower()

                    score = 0.0
                    if query_lower in k_low:
                        score += 6.0
                    if query_lower in v_low:
                        score += 4.0
                    for tok in tokens:
                        if tok in k_low:
                            score += 2.0
                        if tok in v_low:
                            score += 1.0

                    if score > 0:
                        prev_score = scored_notes.get(key_str, (0.0, val_str))[0]
                        scored_notes[key_str] = (prev_score + score, val_str)
        finally:
            conn.close()

        if not scored_notes:
            return ""

        ranked = sorted(
            scored_notes.items(),
            key=lambda kv: (kv[1][0], kv[0]),
            reverse=True,
        )[:5]

        results = []
        for key, (_, value) in ranked:
            snippet = self._extract_snippet(value, tokens, max_chars=600)
            ulid_val = note_log_ids.get(key)
            log_tag = f" (log #{ulid_val})" if ulid_val is not None else ""
            results.append(f"Note '{key}'{log_tag}:\n{snippet}")
        return "\n\n".join(results)

    def search_notes_structured(
        self,
        query: str,
        limit: int = 3,
        exclude_prefixes: Tuple[str, ...] = ("prompts/", "assistant/"),
    ) -> List[Dict[str, Any]]:
        """
        Searches notes using FTS5 BM25 + tokenized keyword ranking and returns structured note dicts:
        [{"key": k, "summary": summary, "content": v, "score": score}, ...]
        Excludes 'sticky' and any key starting with exclude_prefixes.
        """
        clean_query = (query or "").strip()
        if not clean_query or limit <= 0:
            return []

        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", clean_query) if len(t) >= 2]
        if not tokens:
            tokens = [clean_query.lower()]

        norm_excludes = tuple(p.lower() for p in (exclude_prefixes or ()))

        def _is_excluded(k: str) -> bool:
            kl = (k or "").strip().lower()
            if not kl or kl == "sticky":
                return True
            return any(kl.startswith(pref) for pref in norm_excludes)

        scored_notes: Dict[str, Tuple[float, str, str]] = {}
        conn = self._connect_db()
        try:
            with conn:
                # 1. FTS5 BM25 match
                try:
                    fts_expr = " OR ".join(f'"{t}"*' for t in tokens)
                    fts_rows = conn.execute(
                        "SELECT key, value, bm25(notes_fts) AS rank FROM notes_fts "
                        "WHERE notes_fts MATCH ? ORDER BY rank ASC LIMIT 15",
                        (fts_expr,),
                    ).fetchall()
                    for idx, (k, v, _) in enumerate(fts_rows):
                        key_str = str(k or "")
                        if _is_excluded(key_str):
                            continue
                        scored_notes[key_str] = (10.0 - idx * 0.5, str(v or ""), "")
                except Exception:
                    pass

                # 2. Tokenized multi-keyword scoring across notes
                query_lower = clean_query.lower()
                cols = {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
                sum_expr = "summary" if "summary" in cols else "''"
                ulid_expr = "updated_log_id" if "updated_log_id" in cols else "NULL"
                note_log_ids: Dict[str, Optional[int]] = {}
                rows = conn.execute(f"SELECT key, value, {sum_expr}, {ulid_expr} FROM notes").fetchall()

                for k, v, s, ulid in rows:
                    key_str = str(k or "")
                    if _is_excluded(key_str):
                        continue
                    note_log_ids[key_str] = int(ulid) if ulid is not None else None
                    val_str = str(v or "")
                    sum_str = str(s or "")
                    k_low = key_str.lower()
                    v_low = val_str.lower()
                    s_low = sum_str.lower()

                    score = 0.0
                    if query_lower in k_low:
                        score += 6.0
                    if query_lower in s_low:
                        score += 5.0
                    if query_lower in v_low:
                        score += 4.0
                    for tok in tokens:
                        if tok in k_low:
                            score += 2.0
                        if tok in s_low:
                            score += 1.5
                        if tok in v_low:
                            score += 1.0

                    if score > 0 or key_str in scored_notes:
                        prev_score = scored_notes.get(key_str, (0.0, val_str, sum_str))[0]
                        scored_notes[key_str] = (prev_score + score, val_str, sum_str)
        finally:
            conn.close()

        if not scored_notes:
            return []

        ranked = sorted(
            scored_notes.items(),
            key=lambda kv: (kv[1][0], kv[0]),
            reverse=True,
        )[:limit]

        out: List[Dict[str, Any]] = []
        for key, (score, val_str, sum_str) in ranked:
            out.append(
                {
                    "key": key,
                    "summary": self._derive_summary(val_str, explicit_summary=sum_str),
                    "content": val_str,
                    "score": float(score),
                    "updated_log_id": note_log_ids.get(key),
                }
            )
        return out

    # --- Tool Implementations ---

    @read_only_tool
    def list_note_keys(self, path: str = "") -> List[Dict[str, Any]]:
        """
        Returns a structured list of note keys and pseudo-directories under the specified path.
        Leave path empty to list the root level.
        """
        conn = self._connect_db()
        try:
            with conn:
                cursor = conn.execute("SELECT key, LENGTH(value) FROM notes")
                rows = cursor.fetchall()
        finally:
            conn.close()

        prefix = path if not path or path.endswith('/') else path + '/'
        
        dirs = {}
        files = []
        
        for key, length in rows:
            if key.startswith(prefix):
                remainder = key[len(prefix):]
                if '/' in remainder:
                    # It's a pseudo-directory
                    dir_name = remainder.split('/')[0]
                    dirs[dir_name] = dirs.get(dir_name, 0) + 1
                else:
                    # It's a direct note at this level
                    files.append({"type": "note", "name": remainder, "size_chars": length or 0})
                    
        results = []
        # Sort directories and append
        for d in sorted(dirs.keys()):
            results.append({"type": "dir", "name": d, "count": dirs[d]})
            
        # Sort files by name and append
        results.extend(sorted(files, key=lambda x: x["name"]))
        
        return results

    @read_only_tool
    def get_note(self, key: str) -> str:
        """Retrieves the contents of a specific note."""
        conn = self._connect_db()
        try:
            with conn:
                cursor = conn.execute("SELECT value FROM notes WHERE key = ?", (key,))
                row = cursor.fetchone()
                if row:
                    return row[0]
                norm_key = self._normalize_key(key)
                if norm_key != key:
                    row = conn.execute("SELECT value FROM notes WHERE key = ?", (norm_key,)).fetchone()
                    if row:
                        return row[0]
                if norm_key.lower().startswith(("assistant/", "dreams/")):
                    row = conn.execute(
                        "SELECT value FROM notes WHERE LOWER(key) = LOWER(?) LIMIT 1",
                        (norm_key,),
                    ).fetchone()
                    if row:
                        return row[0]
                return f"Error: Note with key '{key}' not found."

        finally:
            conn.close()
            
    def put_note(self, key: str, value: str) -> str:
        """Creates or overwrites a note with the given key and value."""
        if self._is_assistant_key(key):
            return ASSISTANT_GUARD_ERROR
        if self._is_dream_key(key):
            return DREAMS_GUARD_ERROR

        summary = self._derive_summary(value)
        now_iso = _utc_now_iso()
        active_log_id = get_active_archival_log_id(getattr(self, "agent", None))
        conn = self._connect_db()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO notes (key, value, summary, created_at, updated_at, created_log_id, updated_log_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, summary=excluded.summary, "
                    "updated_at=excluded.updated_at, "
                    "updated_log_id=COALESCE(excluded.updated_log_id, notes.updated_log_id)", 
                    (key, value, summary, now_iso, now_iso, active_log_id, active_log_id)
                )
                try:
                    conn.execute("DELETE FROM notes_fts WHERE key = ?", (key,))
                    conn.execute("INSERT INTO notes_fts (key, value) VALUES (?, ?)", (key, value))
                except Exception:
                    pass
        finally:
            conn.close()
        return f"Success: Note '{key}' saved."

    def _reset_seed_prompt_in_db(self, conn: sqlite3.Connection, prompt_key: str) -> None:
        default_val = DEFAULT_SEED_PROMPTS[prompt_key]
        summary = self._derive_summary(default_val)
        now_iso = _utc_now_iso()
        conn.execute(
            "INSERT INTO notes (key, value, summary, created_at, updated_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, summary=excluded.summary, updated_at=excluded.updated_at",
            (prompt_key, default_val, summary, now_iso, now_iso),
        )
        try:
            conn.execute("DELETE FROM notes_fts WHERE key = ?", (prompt_key,))
            conn.execute("INSERT INTO notes_fts (key, value) VALUES (?, ?)", (prompt_key, default_val))
        except Exception:
            pass

    def delete_note(self, key: str) -> str:
        """Deletes a note."""
        if self._is_assistant_key(key):
            return ASSISTANT_GUARD_ERROR
        if self._is_dream_key(key):
            return DREAMS_GUARD_ERROR

        norm_key = self._normalize_key(key)
        conn = self._connect_db()
        try:
            with conn:
                if norm_key in DEFAULT_SEED_PROMPTS:
                    if key != norm_key:
                        conn.execute("DELETE FROM notes WHERE key = ?", (key,))
                    self._reset_seed_prompt_in_db(conn, norm_key)
                    return f"Notice: Protected prompt note '{norm_key}' cannot be deleted and was reset to factory defaults."

                conn.execute("DELETE FROM notes WHERE key = ?", (key,))
                try:
                    conn.execute("DELETE FROM notes_fts WHERE key = ?", (key,))
                except Exception:
                    pass
        finally:
            conn.close()
        return f"Success: Note '{key}' deleted if it existed."
        
    def rename_note(self, old_key: str, new_key: str) -> str:
        """Renames or moves a note from old_key to new_key."""
        if self._is_assistant_key(old_key) or self._is_assistant_key(new_key):
            return ASSISTANT_GUARD_ERROR
        if self._is_dream_key(old_key) or self._is_dream_key(new_key):
            return DREAMS_GUARD_ERROR

        norm_old = self._normalize_key(old_key)
        conn = self._connect_db()
        try:
            with conn:
                if norm_old in DEFAULT_SEED_PROMPTS:
                    self._reset_seed_prompt_in_db(conn, norm_old)
                    return (
                        f"Notice: Protected prompt note '{norm_old}' cannot be moved away and was reset to factory defaults."
                    )

                # Check if old_key exists
                cursor = conn.execute("SELECT 1 FROM notes WHERE key = ?", (old_key,))
                if not cursor.fetchone():
                    return f"Error: Source note '{old_key}' does not exist."
                    
                # Check if new_key already exists to prevent accidental overwrite
                cursor = conn.execute("SELECT 1 FROM notes WHERE key = ?", (new_key,))
                if cursor.fetchone():
                    return f"Error: Destination note '{new_key}' already exists. Delete it first if you want to overwrite."
                    
                # Perform the rename (preserving created_at and bumping updated_at)
                conn.execute(
                    "UPDATE notes SET key = ?, updated_at = ? WHERE key = ?",
                    (new_key, _utc_now_iso(), old_key),
                )
                try:
                    conn.execute("UPDATE notes_fts SET key = ? WHERE key = ?", (new_key, old_key))
                except Exception:
                    pass
        finally:
            conn.close()
            
        return f"Success: Note renamed from '{old_key}' to '{new_key}'."
