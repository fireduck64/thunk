from collections import deque
import hashlib
import inspect
import json
import os
import re
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
from openai import AsyncOpenAI

from src.components.base import BaseComponent
from src.components.notes import (
    DEFAULT_ASSISTANT_BRIEFING_PROMPT,
    DEFAULT_ASSISTANT_COMPACTION_PROMPT,
    DEFAULT_ASSISTANT_FILING_PROMPT,
    StructuredNotesComponent,
)
from src.utils.config import load_config
from src.utils.metrics import (
    MetricSpan,
    count_tokens,
    extract_chunk_usage,
    infer_exec_location,
    resolve_metrics_dir,
)


_FILING_JSON_FORMAT_APPENDIX = (
    "\n\nOUTPUT FORMAT (STRICT JSON ONLY):\n"
    "You MUST respond with a single valid JSON object matching this exact schema:\n"
    '{"updates": [{"key": "assistant/people/...", "summary": "Updated one-line summary", "new_points": ["- Specific new fact 1", "- Specific new fact 2"]}]}\n'
    "Do NOT repeat facts that are already written in the existing note content.\n"
    "If nothing in the evicted messages warrants saving or updating, respond with:\n"
    '{"updates": []}\n'
    "Do not include any prose outside the JSON object."
)

_BRIEFING_STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "has", "have", "had", "been", "being", "not", "but", "you", "your", "their",
    "they", "them", "his", "her", "its", "our", "out", "into", "over", "under",
    "about", "after", "before", "between", "through", "during", "currently",
    "also", "only", "than", "then", "rather", "while", "where", "when", "which",
    "who", "whom", "whose", "what", "there", "here", "still", "just", "very",
    "more", "most", "some", "such", "each", "other", "both", "onto", "upon",
    "within", "without", "assistant", "briefing", "note", "notes", "incoming",
    "event", "focusing", "operating", "state", "defined", "shifted", "shifting",
}


_BRIEFING_CANDIDATE_HEADER_RE = re.compile(
    r"^---\s*(?:Note:|\[Semantic Memory Fallback\]).*?---\s*$",
    flags=re.MULTILINE | re.IGNORECASE,
)

_PSEUDO_NONE_BRIEFING_RE = re.compile(
    r"^(?:there\s+(?:are|is|were|was)\s+|i\s+found\s+)?(?:"
    r"no\s+(?:new\s+|missing\s+|additional\s+|relevant\s+|concrete\s+|specific\s+)*"
    r"(?:people|terms|projects|history|dossiers|context|background|facts|information|items)\b.*"
    r"|nothing\s+(?:genuinely\s+)?(?:new|missing|additional|relevant)\b.*"
    r")$",
    flags=re.IGNORECASE,
)


class ExecutiveAssistantComponent(BaseComponent):
    """
    Automated Chief of Staff / Filing Clerk component.
    Operates strictly in the background (exposing zero tools to the main agent):
    1. Pre-Turn Briefing (before_llm_call): Uses a Two-Pass Query + FTS5 + Qdrant Fallback
       pipeline to identify relevant 'assistant/*' dossiers, general notes, and semantic memories,
       then injects a transient '[Assistant Briefing]' block at the bottom of the prompt for
       entities/topics missing from active Layer-0 context.
    2. Background Filing Clerk (messages_evicted): Extracts net-new bullet points from messages
       evicted during TieredMemoryComponent compaction and appends them to 'assistant/*' dossiers.
    3. Background Note Compaction: Periodically condenses and deduplicates oversized 'assistant/*'
       dossiers exceeding max_note_chars using 'prompts/assistant_compaction'.
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_candidate_notes: Optional[int] = None,
        max_directory_dossiers: Optional[int] = None,
        max_briefing_tokens: Optional[int] = None,
        max_note_chars: Optional[int] = None,
        compaction_tool_interval: Optional[int] = None,
        compaction_min_interval_sec: Optional[float] = None,
        compaction_note_cooldown_sec: Optional[float] = None,
        recent_briefing_window: Optional[int] = None,
        qdrant_score_threshold: Optional[float] = None,
        audit_log_path: Optional[str] = None,
        thread_id: str = "main",
        notes_comp: Optional[StructuredNotesComponent] = None,
        memory_comp: Optional[Any] = None,
        vector_comp: Optional[Any] = None,
        belief_comp: Optional[Any] = None,
    ):
        self.config = load_config()
        self.agent_name = self.config.get("agent", {}).get("name", "Thunk")
        self.thread_id = (thread_id or "main").strip() or "main"

        ea_cfg = self.config.get("executive_assistant", {})
        sub_cfg = self.config.get("subconscious", {})
        llm_cfg = self.config.get("llm", {})

        if enabled is not None:
            self.enabled = bool(enabled)
        elif "enabled" in ea_cfg:
            self.enabled = bool(ea_cfg["enabled"])
        else:
            self.enabled = True

        self.api_base = (
            api_base
            or ea_cfg.get("api_base")
            or ea_cfg.get("api_url")
            or sub_cfg.get("api_base")
            or sub_cfg.get("api_url")
            or llm_cfg.get("api_base")
            or llm_cfg.get("api_url")
            or "http://localhost:11434/v1"
        )
        self.api_url = self.api_base
        self.api_key = (
            api_key
            or ea_cfg.get("api_key")
            or sub_cfg.get("api_key")
            or llm_cfg.get("api_key")
            or "ollama"
        )
        self.model = (
            model
            or ea_cfg.get("model")
            or ea_cfg.get("model_name")
            or sub_cfg.get("model")
            or sub_cfg.get("model_name")
            or llm_cfg.get("model")
            or llm_cfg.get("model_name")
            or "gemma4:e2b"
        )
        self.model_name = self.model
        self.max_candidate_notes = int(
            max_candidate_notes
            if max_candidate_notes is not None
            else ea_cfg.get("max_candidate_notes", 10)
        )
        self.max_directory_dossiers = int(
            max_directory_dossiers
            if max_directory_dossiers is not None
            else ea_cfg.get("max_directory_dossiers", 36)
        )
        self.max_briefing_tokens = int(
            max_briefing_tokens
            if max_briefing_tokens is not None
            else ea_cfg.get("max_briefing_tokens", 1536)
        )
        self.max_filing_tokens = int(ea_cfg.get("max_filing_tokens", 2048))
        self.max_note_chars = int(
            max_note_chars
            if max_note_chars is not None
            else ea_cfg.get("max_note_chars", 2000)
        )
        self.compaction_tool_interval = int(
            compaction_tool_interval
            if compaction_tool_interval is not None
            else ea_cfg.get("compaction_tool_interval", 20)
        )
        self.compaction_min_interval_sec = float(
            compaction_min_interval_sec
            if compaction_min_interval_sec is not None
            else ea_cfg.get("compaction_min_interval_sec", 600.0)
        )
        if compaction_note_cooldown_sec is not None:
            self.compaction_note_cooldown_sec = float(compaction_note_cooldown_sec)
        elif "compaction_note_cooldown_sec" in ea_cfg:
            self.compaction_note_cooldown_sec = float(ea_cfg["compaction_note_cooldown_sec"])
        elif self.compaction_min_interval_sec <= 0.0:
            self.compaction_note_cooldown_sec = 0.0
        else:
            self.compaction_note_cooldown_sec = 3600.0
        self.recent_briefing_window = int(
            recent_briefing_window
            if recent_briefing_window is not None
            else ea_cfg.get("recent_briefing_window", 5)
        )
        self.qdrant_score_threshold = float(
            qdrant_score_threshold
            if qdrant_score_threshold is not None
            else ea_cfg.get("qdrant_score_threshold", 0.72)
        )
        self.audit_log_path = (
            audit_log_path
            or ea_cfg.get("audit_log_path")
            or os.path.join(resolve_metrics_dir(), "ea_briefings.jsonl")
        )

        self.client = AsyncOpenAI(
            base_url=self.api_base,
            api_key=self.api_key,
            default_headers={
                "X-Agent-ID": f"{self.agent_name}-{self.thread_id}-executive_assistant",
                "X-Cache-Scope": "stateless",
            },
            timeout=None,
        )

        self.notes_comp: Optional[StructuredNotesComponent] = notes_comp
        self.memory_comp: Optional[Any] = memory_comp
        self.vector_comp: Optional[Any] = vector_comp
        self.belief_comp: Optional[Any] = belief_comp
        self.last_usage: Optional[Dict[str, Any]] = None
        self.last_finish_reason: Optional[str] = None
        self._last_briefed_sig: Optional[Tuple[int, str]] = None

        self.tool_counter: int = 0
        self.last_compaction_ts: float = 0.0
        self.pending_note_compaction: bool = False
        self._compaction_cooldown_until: Dict[str, float] = {}
        self._last_compacted_hash: Dict[str, str] = {}
        self._recent_briefings: Deque[Dict[str, Any]] = deque(
            maxlen=max(1, self.recent_briefing_window)
        )
        self._pending_audit_record: Optional[Dict[str, Any]] = None
        self._pending_probe_tokens: Set[str] = set()

        if self.notes_comp is not None:
            self.notes_comp.ensure_seed_prompts()

    def get_system_prompt_addition(self) -> str:
        if not self.enabled:
            return ""
        return (
            "You have an automated Executive Assistant that maintains reference dossiers under 'assistant/*' "
            "(read-only to you) and injects a transient '[Assistant Briefing]' before your turn when incoming "
            "messages reference people or topics missing from your active context. You control how your assistant "
            "operates by editing 'prompts/assistant_briefing', 'prompts/assistant_filing', and "
            "'prompts/assistant_compaction' via put_note."
        )

    def get_tools(self) -> list:
        return []

    def _discover_components(self, agent: Any = None) -> None:
        agent_obj = agent or getattr(self, "agent", None)
        if not agent_obj:
            return
        for comp in getattr(agent_obj, "components", []):
            cname = comp.__class__.__name__
            if cname == "StructuredNotesComponent" and self.notes_comp is None:
                self.notes_comp = comp
            elif cname == "TieredMemoryComponent" and self.memory_comp is None:
                self.memory_comp = comp
            elif cname in ("VectorMemoryComponent", "SemanticMemoryComponent") and self.vector_comp is None:
                self.vector_comp = comp
            elif cname == "BeliefGraphComponent" and self.belief_comp is None:
                self.belief_comp = comp
        if self.notes_comp is not None:
            self.notes_comp.ensure_seed_prompts()

    def _get_prompt(self, key: str, default_text: str) -> str:
        if self.notes_comp is None:
            return default_text
        val = self.notes_comp.assistant_get_note(key)
        if val and val.strip():
            return val.strip()
        self.notes_comp.ensure_seed_prompts()
        val = self.notes_comp.assistant_get_note(key)
        return val.strip() if (val and val.strip()) else default_text

    @staticmethod
    def _strip_subconscious_prefix(text: str) -> str:
        raw = text or ""
        if raw.startswith("[Subconscious Recall Triggered"):
            parts = raw.split("--- End Recall ---\n\n", 1)
            if len(parts) == 2:
                return parts[1]
        return raw

    @staticmethod
    def _strip_transient_briefing(messages: List[Dict[str, Any]]) -> None:
        if not messages:
            return
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], dict) and (
                messages[idx].get("_transient_briefing") or messages[idx].get("_transient_worldview")
            ):
                del messages[idx]

    @staticmethod
    def _strip_thinking_and_fences(raw_text: str) -> str:
        clean = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
        if "<think>" in clean:
            clean = clean.split("<think>", 1)[0].strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:[a-zA-Z0-9_-]+)?\s*", "", clean)
            clean = re.sub(r"\s*```$", "", clean)
        return clean.strip()

    @classmethod
    def _strip_code_fences(cls, raw_text: str) -> str:
        return cls._strip_thinking_and_fences(raw_text)

    @staticmethod
    def _compaction_state_hash(content: str, prompt: str) -> str:
        raw = f"{prompt}\0{content or ''}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _looks_truncated_markdown(text: str) -> bool:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        if not lines:
            return True
        last_line = lines[-1]
        # Empty bullet, numbered item, or markdown heading at the end of the note
        if re.match(r"^(?:[-*+]|\d+[.)]|#+)\s*(?:\*{1,3}|_{1,3}|`)?$", last_line):
            return True
        # Unclosed bold or inline-code delimiter on the final line
        if last_line.count("**") % 2 == 1 or last_line.count("`") % 2 == 1:
            return True
        # Dangling mid-identifier / mid-clause punctuation at the very end
        if last_line[-1] in "_\\([,:":
            return True
        return False

    @staticmethod
    def _is_pseudo_none_line(line: str) -> bool:
        line_norm = re.sub(r"^[\s\*_`#\-\d.)]+|[\s\*_`.\-:!]+$", "", line or "").strip()
        if not line_norm:
            return True
        if line_norm.upper() in ("NONE", "PASS", "N/A", "NULL"):
            return True
        if len(line_norm) <= 200 and _PSEUDO_NONE_BRIEFING_RE.match(line_norm):
            return True
        return False

    @classmethod
    def _is_none_briefing(cls, text: str) -> bool:
        clean = (text or "").strip()
        if not clean:
            return True
        first_norm = re.sub(r"^[\s\*_`#\-]+|[\s\*_`.\-:!]+$", "", clean)
        if first_norm.upper() == "NONE":
            return True
        if re.match(r"^NONE\b[\s.:\-—]", clean, flags=re.IGNORECASE):
            return True
        non_empty_lines = [ln for ln in clean.splitlines() if ln.strip()]
        for line in non_empty_lines:
            line_norm = re.sub(r"^[\s\*_`#\-]+|[\s\*_`.\-:!]+$", "", line)
            if line_norm.upper() == "NONE":
                return True
        if non_empty_lines and all(cls._is_pseudo_none_line(ln) for ln in non_empty_lines):
            return True
        return False

    def _filter_grounded_briefing_items(
        self,
        body: str,
        incoming_event: str,
        candidates_section: str,
    ) -> List[str]:
        """
        Deterministically removes Pass-2 briefing bullets that:
        1. Are chatty pseudo-NONE lines ('* No new people, terms, projects, or history were found...'), or
        2. Merely restate/paraphrase `incoming_event` without contributing net-new tokens grounded in `candidates_section`.
        """
        raw_items = self._split_briefing_items(body)
        if not raw_items:
            return []

        stripped_candidates = _BRIEFING_CANDIDATE_HEADER_RE.sub("", candidates_section or "")
        incoming_tokens = self._content_tokens(incoming_event)
        candidate_tokens = self._content_tokens(stripped_candidates)
        candidate_only_tokens = candidate_tokens - incoming_tokens

        grounded: List[str] = []
        for item in raw_items:
            item_body = re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", item.strip()).strip()
            if self._is_pseudo_none_line(item_body):
                continue
            item_tokens = self._content_tokens(item_body)
            if not item_tokens:
                continue

            if candidate_tokens:
                novel_from_candidates = len(item_tokens & candidate_only_tokens)
                if novel_from_candidates == 0:
                    continue
                incoming_overlap = len(item_tokens & incoming_tokens) / len(item_tokens)
                if incoming_overlap >= 0.65 and novel_from_candidates < 2:
                    continue

            grounded.append(item)
        return grounded

    def _shortlist_assistant_dossiers(
        self,
        assistant_notes: List[Dict[str, Any]],
        target_text: str,
    ) -> List[Dict[str, Any]]:
        """
        Bounds Pass-1 and Filing dossier directories to O(1) (`self.max_directory_dossiers`)
        without deleting any notes from `notes.db`. Combines FTS5/keyword/slug matches against
        `target_text` with the most recently updated dossiers for active continuity.
        """
        if self.max_directory_dossiers <= 0 or len(assistant_notes) <= self.max_directory_dossiers:
            return assistant_notes

        cap = self.max_directory_dossiers
        recent_cap = min(8, max(4, cap // 4))

        target_low = (target_text or "").lower()
        target_tokens = self._content_tokens(target_text)

        fts_bonus: Dict[str, float] = {}
        if self.notes_comp is not None and hasattr(self.notes_comp, "search_notes_structured") and target_low.strip():
            try:
                fts_hits = self.notes_comp.search_notes_structured(
                    (target_text or "")[:400],
                    limit=min(24, cap),
                    exclude_prefixes=("prompts/",),
                )
                for idx, hit in enumerate(fts_hits or []):
                    hk = str(hit.get("key") or "")
                    if hk.startswith("assistant/"):
                        fts_bonus[hk] = max(fts_bonus.get(hk, 0.0), 12.0 - idx * 0.4)
            except Exception:
                pass

        # 1. Always reserve a small slice for the most recently updated dossiers (active projects/peers)
        with_ts = sorted(
            assistant_notes,
            key=lambda n: (str(n.get("updated_at") or n.get("created_at") or ""), n["key"]),
            reverse=True,
        )
        recent_keys = {n["key"] for n in with_ts[:recent_cap]}

        # 2. Score every dossier by slug/key/summary/content overlap + FTS5 bonus
        scored: List[Tuple[float, str, str, Dict[str, Any]]] = []
        for n in assistant_notes:
            key = n["key"]
            key_low = key.lower()
            slug = key_low[len("assistant/"):] if key_low.startswith("assistant/") else key_low
            leaf = slug.rsplit("/", 1)[-1]
            summary_low = str(n.get("summary") or "").lower()
            content_low = str(n.get("content") or "")[:1500].lower()

            score = fts_bonus.get(key, 0.0)
            if len(leaf) >= 3 and leaf in target_low:
                score += 10.0
            for tok in target_tokens:
                if tok in slug:
                    score += 4.0
                if tok in summary_low:
                    score += 2.0
                elif tok in content_low:
                    score += 0.75
            if score > 0 and key_low.startswith("assistant/people/"):
                score += 1.0

            recency_ts = str(n.get("updated_at") or n.get("created_at") or "")
            scored.append((score, recency_ts, key, n))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

        selected_by_key: Dict[str, Dict[str, Any]] = {}
        # Fill top relevance matches first (leaving room for recent_keys)
        relevance_budget = max(1, cap - len(recent_keys))
        for score, _, key, note in scored:
            if key in selected_by_key:
                continue
            if len(selected_by_key) < relevance_budget or score > 0:
                selected_by_key[key] = note
            if len(selected_by_key) >= cap - len(recent_keys):
                break

        # Add recent dossiers for continuity, then top remaining if under cap
        for n in with_ts[:recent_cap]:
            if len(selected_by_key) >= cap:
                break
            selected_by_key.setdefault(n["key"], n)

        for _, _, key, note in scored:
            if len(selected_by_key) >= cap:
                break
            selected_by_key.setdefault(key, note)

        return [selected_by_key[k] for k in sorted(selected_by_key.keys())]

    @staticmethod
    def _split_briefing_items(body: str) -> List[str]:
        items: List[str] = []
        current: List[str] = []
        for raw_line in (body or "").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                if current:
                    items.append("\n".join(current))
                    current = []
                continue
            is_bullet_start = bool(re.match(r"^(?:[-*+]|\d+[.)])\s+", stripped))
            if is_bullet_start and current:
                items.append("\n".join(current))
                current = [raw_line.rstrip()]
            else:
                current.append(raw_line.rstrip())
        if current:
            items.append("\n".join(current))
        return items

    @staticmethod
    def _content_tokens(text: str) -> Set[str]:
        return {
            tok
            for tok in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
            if tok not in _BRIEFING_STOPWORDS
        }

    def _format_recent_briefings(self) -> str:
        if self.recent_briefing_window <= 0 or not self._recent_briefings:
            return ""
        blocks: List[str] = []
        for entry in self._recent_briefings:
            items = entry.get("items") or []
            if items:
                blocks.extend(items)
        return "\n".join(blocks)

    def _record_turn_briefing(self, keys: List[str], items: List[str]) -> None:
        if self.recent_briefing_window <= 0:
            return
        self._recent_briefings.append(
            {
                "keys": list(keys),
                "items": list(items),
            }
        )

    def _filter_novel_briefing_items(self, body: str) -> List[str]:
        candidate_items = self._split_briefing_items(body)
        if self.recent_briefing_window <= 0 or not self._recent_briefings:
            return candidate_items

        prior_entries: List[Tuple[str, Set[str]]] = []
        for entry in self._recent_briefings:
            for old_item in entry.get("items") or []:
                old_norm = re.sub(r"\s+", " ", old_item.strip().lstrip("-*+ ").lower())
                if old_norm:
                    prior_entries.append((old_norm, self._content_tokens(old_item)))

        if not prior_entries:
            return candidate_items

        novel: List[str] = []
        for item in candidate_items:
            item_norm = re.sub(r"\s+", " ", item.strip().lstrip("-*+ ").lower())
            if not item_norm:
                continue
            item_tokens = self._content_tokens(item)
            is_dup = False
            for old_norm, old_tokens in prior_entries:
                if item_norm == old_norm:
                    is_dup = True
                    break
                if len(item_tokens) >= 3 and len(old_tokens) >= 3:
                    inter = len(item_tokens & old_tokens)
                    overlap = inter / min(len(item_tokens), len(old_tokens))
                    jaccard = inter / len(item_tokens | old_tokens)
                    if overlap >= 0.70 or jaccard >= 0.55:
                        is_dup = True
                        break
            if not is_dup:
                novel.append(item)
                prior_entries.append((item_norm, item_tokens))

        return novel

    def _eligible_oversized_notes(
        self,
        all_notes: List[Dict[str, str]],
        compaction_instructions: str,
        now: Optional[float] = None,
    ) -> List[Dict[str, str]]:
        ts = time.time() if now is None else now
        eligible: List[Dict[str, str]] = []
        for n in all_notes:
            key = n["key"]
            content = n.get("content") or ""
            if not key.startswith("assistant/") or len(content) <= self.max_note_chars:
                continue
            if self._last_compacted_hash.get(key) == self._compaction_state_hash(
                content, compaction_instructions
            ):
                continue
            if ts < self._compaction_cooldown_until.get(key, 0.0):
                continue
            eligible.append(n)
        eligible.sort(key=lambda n: len(n.get("content") or ""), reverse=True)
        return eligible

    def _write_audit_record(self, record: Dict[str, Any]) -> None:
        if not self.audit_log_path:
            return
        try:
            parent = os.path.dirname(os.path.abspath(self.audit_log_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass
        except Exception as e:
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning writing audit log: {e}")

    async def _select_relevant_note_keys(
        self,
        context_text: str,
        candidate_notes: List[Dict[str, str]],
        purpose: str = "briefing",
    ) -> List[str]:
        """
        Uses a fast LLM selector pass over the compact directory of (key: summary) pairs
        to choose up to self.max_candidate_notes relevant note keys (used by compaction filing).
        """
        if not candidate_notes:
            return []

        directory_lines = [
            f"- {n['key']}: {n.get('summary') or ''}" for n in candidate_notes
        ]
        directory_str = "\n".join(directory_lines)

        system_prompt = (
            "You are an indexing assistant. Given a target text and a directory of available notes (key + summary), "
            f"select up to {self.max_candidate_notes} note keys that are directly or indirectly relevant to the people, "
            "entities, projects, or concepts in the target text. "
            'Return ONLY a JSON object: {"keys": ["key1", "key2"]} (or {"keys": []} if none are relevant).'
        )
        user_prompt = (
            f"### Purpose: {purpose}\n\n"
            f"### Available Notes Directory\n{directory_str}\n\n"
            f"### Target Text\n{context_text}\n"
        )

        try:
            raw_resp = await self._call_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=1536,
                span_type="assistant_note_select",
                disable_thinking=True,
            )
        except Exception as e:
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning during note selection ({purpose}): {e}")
            return []

        clean = self._strip_thinking_and_fences(raw_resp)
        if not clean or clean.upper() == "NONE":
            return []

        parsed: Any = None
        try:
            parsed = json.loads(clean)
        except Exception:
            m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None

        raw_keys: List[Any] = []
        if isinstance(parsed, dict):
            val = parsed.get("keys")
            if isinstance(val, list):
                raw_keys = val
            elif isinstance(parsed.get("assistant_keys"), list):
                raw_keys = parsed.get("assistant_keys")
        elif isinstance(parsed, list):
            raw_keys = parsed

        if not raw_keys:
            return []

        key_lookup: Dict[str, str] = {}
        for n in candidate_notes:
            k = n["key"]
            k_low = k.lower()
            key_lookup[k_low] = k
            if k_low.startswith("assistant/"):
                key_lookup[k_low[len("assistant/"):]] = k

        selected: List[str] = []
        seen = set()
        for rk in raw_keys:
            rk_clean = str(rk or "").strip().lstrip("/").lower()
            if not rk_clean:
                continue
            canonical = key_lookup.get(rk_clean)
            if canonical and canonical not in seen:
                seen.add(canonical)
                selected.append(canonical)
                if len(selected) >= self.max_candidate_notes:
                    break

        return selected

    async def _select_briefing_targets(
        self,
        incoming_event: str,
        active_context_str: str,
        assistant_notes: List[Dict[str, str]],
        searchable_notes: Optional[List[Dict[str, str]]] = None,
        recent_briefings_str: str = "",
        all_assistant_notes: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[List[str], List[str]]:
        """
        Pass 1 of Pre-Turn Briefing: Gap Detection & Query Generation (~1k-2k prompt tokens).
        Inspects Active Context, Incoming Event, and the compact 'assistant/*' dossier directory,
        returning (selected_assistant_keys, search_queries).
        """
        directory_lines = [
            f"- {n['key']}: {n.get('summary') or ''}" for n in assistant_notes
        ]
        directory_str = (
            "\n".join(directory_lines)
            if directory_lines
            else "(No 'assistant/*' dossiers exist yet)"
        )

        recent_rule = (
            " Also skip dossiers or queries whose relevant facts were already covered in "
            "Recently Delivered Briefings unless the Incoming Event introduces a new subtopic or question."
            if recent_briefings_str
            else ""
        )
        system_prompt = (
            "You are an indexing assistant. Given my Active Context (Core Summary + Recent Messages), "
            "an Incoming Event, and a directory of available 'assistant/*' dossiers, identify people, "
            "projects, terms, or history mentioned in the Incoming Event that are missing or under-explained "
            f"in my Active Context.{recent_rule}\n"
            "Return ONLY a JSON object with up to 5 relevant 'assistant/*' keys and up to 3 short keyword "
            "search queries for general notes/memories:\n"
            '{"assistant_keys": ["assistant/people/fireduck"], "queries": ["pinkcroc", "taravangian"]}\n'
            'If nothing is missing from my active context, return: {"assistant_keys": [], "queries": []}'
        )
        recent_section = (
            f"### Recently Delivered Briefings (Last Few Turns)\n{recent_briefings_str}\n\n"
            if recent_briefings_str
            else ""
        )
        user_prompt = (
            f"### Active Context (Core Summary + Recent Messages)\n{active_context_str}\n\n"
            f"{recent_section}"
            f"### Incoming Event\n{incoming_event}\n\n"
            f"### Available 'assistant/*' Dossiers\n{directory_str}\n"
        )

        try:
            raw_resp = await self._call_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=1536,
                span_type="assistant_note_select",
                disable_thinking=True,
            )
        except Exception as e:
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning during briefing target selection: {e}")
            return [], []

        clean = self._strip_thinking_and_fences(raw_resp)
        if not clean or clean.upper() == "NONE":
            return [], []

        parsed: Any = None
        try:
            parsed = json.loads(clean)
        except Exception:
            m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None

        assistant_lookup: Dict[str, str] = {}
        for n in all_assistant_notes or assistant_notes:
            k = n["key"]
            k_low = k.lower()
            assistant_lookup[k_low] = k
            if k_low.startswith("assistant/"):
                assistant_lookup[k_low[len("assistant/"):]] = k

        searchable_lookup: Dict[str, str] = {}
        for n in searchable_notes or []:
            k = n["key"]
            searchable_lookup[k.lower()] = k

        raw_asst_keys: List[Any] = []
        raw_queries: List[Any] = []

        if isinstance(parsed, dict):
            if isinstance(parsed.get("assistant_keys"), list):
                raw_asst_keys.extend(parsed["assistant_keys"])
            if isinstance(parsed.get("queries"), list):
                raw_queries.extend(parsed["queries"])
            # Backward-compatible support for {"keys": [...]}
            if isinstance(parsed.get("keys"), list):
                for rk in parsed["keys"]:
                    rk_str = str(rk or "").strip().lstrip("/")
                    rk_low = rk_str.lower()
                    if rk_low in assistant_lookup:
                        raw_asst_keys.append(rk_str)
                    elif rk_low in searchable_lookup:
                        raw_asst_keys.append(searchable_lookup[rk_low])
                    elif rk_str:
                        raw_queries.append(rk_str)
        elif isinstance(parsed, list):
            for rk in parsed:
                rk_str = str(rk or "").strip().lstrip("/")
                if rk_str.lower() in assistant_lookup:
                    raw_asst_keys.append(rk_str)
                elif rk_str:
                    raw_queries.append(rk_str)

        selected_asst_keys: List[str] = []
        seen_keys: Set[str] = set()
        for rk in raw_asst_keys:
            rk_clean = str(rk or "").strip().lstrip("/").lower()
            if not rk_clean:
                continue
            canonical = assistant_lookup.get(rk_clean) or searchable_lookup.get(rk_clean)
            if canonical and canonical not in seen_keys:
                seen_keys.add(canonical)
                selected_asst_keys.append(canonical)
                if len(selected_asst_keys) >= 5:
                    break

        selected_queries: List[str] = []
        seen_queries: Set[str] = set()
        for rq in raw_queries:
            q_clean = str(rq or "").strip()
            q_low = q_clean.lower()
            if q_clean and q_low not in seen_queries:
                seen_queries.add(q_low)
                selected_queries.append(q_clean)
                if len(selected_queries) >= 3:
                    break

        return selected_asst_keys, selected_queries

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        span_type: str,
        disable_thinking: bool = False,
    ) -> str:
        agent_obj = getattr(self, "agent", None)
        agent_name = getattr(agent_obj, "name", None) or self.agent_name
        thread_id = getattr(agent_obj, "thread_id", None) or self.thread_id or "main"
        exec_loc = infer_exec_location(self.api_base)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        req_text = f"{system_prompt}\n{user_prompt}"

        with MetricSpan(
            operation="llm_call",
            agent=agent_name,
            thread=thread_id,
            component="executive_assistant",
            type=span_type,
            model=self.model,
            exec_location=exec_loc,
        ) as span:
            span.inc("request_tokens", count_tokens(req_text, agent=agent_obj))
            span.inc("request_bytes", len(req_text.encode("utf-8")))

            with span.subtimer("llm_call_ms"):
                create_kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if disable_thinking:
                    create_kwargs["extra_body"] = {
                        "think": False,
                        "reasoning_effort": "none",
                    }
                create_call = self.client.chat.completions.create(**create_kwargs)
                resp = await create_call if inspect.isawaitable(create_call) else create_call

                content = ""
                usage = None
                finish_reason: Optional[str] = None
                self.last_finish_reason = None
                if hasattr(resp, "__aiter__"):
                    async for chunk in resp:
                        parsed_usage = extract_chunk_usage(chunk, prev_usage=usage)
                        if parsed_usage is not None:
                            usage = parsed_usage
                        if getattr(chunk, "choices", None) and chunk.choices:
                            ch0 = chunk.choices[0]
                            fr = getattr(ch0, "finish_reason", None)
                            if fr:
                                finish_reason = str(fr)
                            if getattr(ch0, "delta", None) and getattr(ch0.delta, "content", None):
                                content += ch0.delta.content
                elif hasattr(resp, "choices") and resp.choices:
                    ch0 = resp.choices[0]
                    if isinstance(ch0, dict):
                        fr = ch0.get("finish_reason")
                        content = str(ch0.get("message", {}).get("content") or "")
                    else:
                        fr = getattr(ch0, "finish_reason", None)
                        msg = getattr(ch0, "message", None)
                        if msg is not None and getattr(msg, "content", None):
                            content = str(msg.content)
                    if fr:
                        finish_reason = str(fr)
                elif isinstance(resp, str):
                    content = resp

            content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
            if "<think>" in content:
                content = content.split("<think>", 1)[0].strip()
                finish_reason = finish_reason or "length"

            self.last_usage = usage
            self.last_finish_reason = finish_reason
            if usage:
                if usage.get("prompt_tokens"):
                    span.set_counter("request_tokens", int(usage["prompt_tokens"]))
                if usage.get("cached_tokens") is not None:
                    span.set_counter("cached_tokens", int(usage["cached_tokens"]))
                if usage.get("thinking_tokens") is not None:
                    span.set_counter("thinking_tokens", int(usage["thinking_tokens"]))
            span.inc(
                "response_tokens",
                (usage or {}).get("completion_tokens") or count_tokens(content, agent=agent_obj),
            )
            span.inc("response_bytes", len((content or "").encode("utf-8")))
            return content

    def _get_core_summary(self) -> str:
        if self.memory_comp is not None and hasattr(self.memory_comp, "_get_core_summary"):
            try:
                return self.memory_comp._get_core_summary()
            except Exception:
                pass
        return "No summary yet."

    @staticmethod
    def _format_recent_messages(messages: List[Dict[str, Any]], max_messages: int = 5) -> str:
        lines: List[str] = []
        for msg in messages[-max_messages:]:
            role = str(msg.get("role") or "user").upper()
            content = ExecutiveAssistantComponent._strip_subconscious_prefix(
                str(msg.get("content") or "")
            ).strip()
            if not content and msg.get("tool_calls"):
                content = "[Called tools]"
            if len(content) > 500:
                content = content[:500] + "...[truncated]"
            lines.append(f"[{role}]: {content}")
        return "\n".join(lines) if lines else "(No prior messages in active window)"

    @classmethod
    def _parse_filing_json(cls, raw_text: str) -> List[Dict[str, Any]]:
        clean = cls._strip_thinking_and_fences(raw_text)
        if not clean or clean.upper() == "NONE":
            return []

        parsed: Any = None
        try:
            parsed = json.loads(clean)
        except Exception:
            m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None
            if parsed is None:
                # Repair truncated trailing JSON array/object if cut off mid-stream
                start_idx = clean.find("{")
                if start_idx != -1:
                    fragment = clean[start_idx:]
                    for suffix in ("]}", '"]}', '"}]}', "}]}", "]"):
                        try:
                            parsed = json.loads(fragment + suffix)
                            break
                        except Exception:
                            continue

        if isinstance(parsed, dict):
            updates = parsed.get("updates", [])
        elif isinstance(parsed, list):
            updates = parsed
        else:
            return []

        if not isinstance(updates, list):
            return []

        valid_updates: List[Dict[str, Any]] = []
        for item in updates:
            if not isinstance(item, dict):
                continue
            raw_key = str(item.get("key") or "").strip().lstrip("/")
            if not raw_key:
                continue
            if not raw_key.lower().startswith("assistant/"):
                raw_key = f"assistant/{raw_key}"
            else:
                raw_key = "assistant/" + raw_key[len("assistant/"):]

            summary = str(item.get("summary") or "").strip()

            points: List[str] = []
            raw_new_points = item.get("new_points")
            if isinstance(raw_new_points, list):
                for pt in raw_new_points:
                    for line in str(pt or "").splitlines():
                        if line.strip():
                            points.append(line.strip())
            elif isinstance(raw_new_points, str) and raw_new_points.strip():
                for line in raw_new_points.splitlines():
                    if line.strip():
                        points.append(line.strip())
            else:
                # Fallback if model returned "content" or "value" string
                fallback_content = str(
                    item.get("content") if "content" in item else item.get("value") or ""
                ).strip()
                if fallback_content:
                    for line in fallback_content.splitlines():
                        if line.strip():
                            points.append(line.strip())

            if not points:
                continue

            valid_updates.append(
                {
                    "key": raw_key,
                    "summary": summary,
                    "new_points": points,
                }
            )
        return valid_updates

    async def run_note_compaction_pass(self) -> Optional[str]:
        """
        Finds the largest eligible 'assistant/*' note exceeding self.max_note_chars and compacts/deduplicates
        it using 'prompts/assistant_compaction'. Enforces target size budget, truncation/shrink guards, and
        per-note cooldown rotation so one stubborn note cannot loop forever or starve other dossiers.
        """
        self._discover_components()
        if not self.enabled or self.notes_comp is None:
            return None

        compaction_instructions = self._get_prompt(
            "prompts/assistant_compaction", DEFAULT_ASSISTANT_COMPACTION_PROMPT
        )
        all_notes = self.notes_comp.get_all_notes()
        now = time.time()
        eligible = self._eligible_oversized_notes(all_notes, compaction_instructions, now=now)
        if not eligible:
            return None

        target_note = eligible[0]
        target_key = target_note["key"]
        old_content = target_note.get("content") or ""
        old_chars = len(old_content)
        target_chars = max(120, int(self.max_note_chars * 0.75))

        user_prompt = (
            f"### Target Size Budget: <= {target_chars} characters "
            f"(Hard maximum: {self.max_note_chars} characters; currently {old_chars} characters)\n"
            f"### Note Key: {target_key}\n"
            f"### Current Summary: {target_note.get('summary') or ''}\n\n"
            f"### Current Note Content ({old_chars} chars)\n{old_content}\n"
        )

        def _mark_cooldown() -> None:
            if self.compaction_note_cooldown_sec > 0:
                self._compaction_cooldown_until[target_key] = (
                    time.time() + self.compaction_note_cooldown_sec
                )

        try:
            raw_compacted = await self._call_llm(
                system_prompt=compaction_instructions,
                user_prompt=user_prompt,
                max_tokens=self.max_filing_tokens,
                span_type="assistant_note_compaction",
            )
        except Exception as e:
            _mark_cooldown()
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning during note compaction pass: {e}")
            return None

        compacted_content = self._strip_thinking_and_fences(raw_compacted)
        new_chars = len(compacted_content)
        if (
            not compacted_content
            or compacted_content.upper() == "NONE"
            or new_chars < 100
        ):
            _mark_cooldown()
            print(
                f"[ExecutiveAssistant:{self.thread_id}] Refusing to overwrite '{target_key}' "
                f"with invalid/too-short compacted content ({new_chars} chars)."
            )
            return None

        if self.last_finish_reason == "length" or self._looks_truncated_markdown(compacted_content):
            _mark_cooldown()
            print(
                f"[ExecutiveAssistant:{self.thread_id}] Refusing to overwrite '{target_key}' "
                f"with truncated compacted content (finish_reason={self.last_finish_reason!r}, {new_chars} chars)."
            )
            return None

        if new_chars >= old_chars or (
            new_chars > self.max_note_chars and new_chars > int(old_chars * 0.9)
        ):
            _mark_cooldown()
            print(
                f"[ExecutiveAssistant:{self.thread_id}] Refusing to overwrite '{target_key}' "
                f"because compaction did not meaningfully shrink note ({old_chars} -> {new_chars} chars)."
            )
            return None

        self.notes_comp.assistant_put_note(
            target_key,
            target_note.get("summary") or "",
            compacted_content,
        )
        self._last_compacted_hash[target_key] = self._compaction_state_hash(
            compacted_content, compaction_instructions
        )
        self._compaction_cooldown_until.pop(target_key, None)

        agent = getattr(self, "agent", None)
        if agent is not None and hasattr(agent, "event_bus"):
            try:
                await agent.event_bus.publish(
                    "assistant_note_compacted",
                    {
                        "thread_id": self.thread_id,
                        "key": target_key,
                        "old_chars": old_chars,
                        "new_chars": new_chars,
                    },
                )
            except Exception:
                pass

        return target_key

    def _inject_worldview_block(
        self,
        messages: List[Dict[str, Any]],
        incoming_event: str,
    ) -> Optional[Dict[str, Any]]:
        if self.belief_comp is None or not getattr(self.belief_comp, "enabled", True):
            return None

        bg_cfg = self.config.get("belief_graph", {})
        default_depth = int(
            getattr(self.belief_comp, "default_spider_depth", bg_cfg.get("default_spider_depth", 1))
        )
        deep_depth = int(
            getattr(self.belief_comp, "deep_spider_depth", bg_cfg.get("deep_spider_depth", 2))
        )
        min_weight = float(
            getattr(self.belief_comp, "min_edge_weight", bg_cfg.get("min_edge_weight", 0.35))
        )
        node_budget = int(
            getattr(self.belief_comp, "node_budget", bg_cfg.get("node_budget", 8))
        )

        try:
            is_contemplative_thread = self.thread_id in ("mind", "main", "reader", "worker")
            if is_contemplative_thread:
                nodes = self.belief_comp.spider_beliefs(
                    query=incoming_event,
                    max_depth=deep_depth,
                    min_weight=min_weight,
                    node_budget=node_budget,
                    record_access=True,
                )
            else:
                probe_nodes = self.belief_comp.spider_beliefs(
                    query=incoming_event,
                    max_depth=default_depth,
                    min_weight=min_weight,
                    node_budget=node_budget,
                    record_access=False,
                )
                probe_ids = [int(b["id"]) for b in probe_nodes]
                if probe_nodes and deep_depth > default_depth and self.belief_comp.has_tension(probe_ids):
                    nodes = self.belief_comp.spider_beliefs(
                        query=incoming_event,
                        max_depth=deep_depth,
                        min_weight=min_weight,
                        node_budget=node_budget,
                        record_access=True,
                    )
                else:
                    nodes = probe_nodes
                    if probe_ids and hasattr(self.belief_comp, "record_belief_access"):
                        self.belief_comp.record_belief_access(probe_ids)

            if not nodes:
                return None

            worldview_block = self.belief_comp.format_worldview_block(nodes)
            if not worldview_block:
                return None

            insert_idx = len(messages)
            for idx in range(len(messages) - 1, -1, -1):
                if isinstance(messages[idx], dict) and messages[idx].get("_transient_presence"):
                    insert_idx = idx
                else:
                    break

            messages.insert(
                insert_idx,
                {
                    "role": "user",
                    "content": worldview_block,
                    "_transient_worldview": True,
                },
            )
            belief_ids = [int(b["id"]) for b in nodes]
            self.belief_comp.reinforce_coactivated_edges(belief_ids)
            return {
                "thread_id": self.thread_id,
                "worldview": worldview_block,
                "belief_ids": belief_ids,
            }
        except Exception as e:
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning during belief worldview injection: {e}")
            return None

    async def _handle_before_llm_call(self, payload: Dict[str, Any]) -> None:
        agent = payload.get("agent") or getattr(self, "agent", None)
        self._discover_components(agent)
        if not self.enabled or (self.notes_comp is None and self.belief_comp is None):
            return

        if self.notes_comp is not None and self.pending_note_compaction:
            self.pending_note_compaction = False
            self.last_compaction_ts = time.time()
            try:
                await self.run_note_compaction_pass()
            except Exception as e:
                print(f"[ExecutiveAssistant:{self.thread_id}] Warning during scheduled note compaction: {e}")

        messages = payload.get("messages")
        if messages is None and agent is not None:
            messages = getattr(agent, "messages", None)
        if not isinstance(messages, list):
            return

        self._strip_transient_briefing(messages)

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
        if not non_transient:
            return

        last_msg = non_transient[-1]
        if last_msg.get("role") != "user":
            return

        raw_incoming = str(last_msg.get("content") or "").strip()
        incoming_event = self._strip_subconscious_prefix(raw_incoming).strip()
        if (
            not incoming_event
            or incoming_event.startswith("[System Clock]")
            or incoming_event.startswith("[System Startup]")
        ):
            return

        sig = (len(non_transient), incoming_event)
        if self._last_briefed_sig == sig:
            return
        self._last_briefed_sig = sig

        trigger_archival_id = last_msg.get("_db_id")

        wv_payload = self._inject_worldview_block(messages, incoming_event)
        if wv_payload and agent is not None and hasattr(agent, "event_bus"):
            if trigger_archival_id is not None:
                wv_payload["archival_log_id"] = trigger_archival_id
            try:
                await agent.event_bus.publish("worldview_injected", wv_payload)
            except Exception:
                pass

        if self.notes_comp is None:
            return

        all_notes = self.notes_comp.get_all_notes()
        searchable_notes = [
            n
            for n in all_notes
            if n["key"] != "sticky" and not n["key"].startswith("prompts/")
        ]
        assistant_notes = [n for n in all_notes if n["key"].startswith("assistant/")]
        if not searchable_notes and self.vector_comp is None:
            return

        prior_messages = [
            m for m in non_transient[1:-1] if m.get("role") != "system"
        ]
        core_summary = self._get_core_summary()
        recent_messages_str = self._format_recent_messages(prior_messages, max_messages=5)
        active_context_str = f"Core Summary:\n{core_summary}\n\nRecent Messages:\n{recent_messages_str}"
        recent_briefings_str = self._format_recent_briefings()

        shortlisted_assistant_notes = self._shortlist_assistant_dossiers(
            assistant_notes, incoming_event
        )
        selected_assistant_keys, selected_queries = await self._select_briefing_targets(
            incoming_event=incoming_event,
            active_context_str=active_context_str,
            assistant_notes=shortlisted_assistant_notes,
            searchable_notes=searchable_notes,
            recent_briefings_str=recent_briefings_str,
            all_assistant_notes=assistant_notes,
        )

        fts5_hit_keys: List[str] = []
        qdrant_hits: List[Dict[str, Any]] = []

        audit_record: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "agent": getattr(agent, "name", None) or self.agent_name,
            "thread": getattr(agent, "thread_id", None) or self.thread_id,
            "incoming_event_preview": incoming_event[:200],
            "assistant_keys": selected_assistant_keys,
            "queries": selected_queries,
            "fts5_hit_keys": fts5_hit_keys,
            "qdrant_fallback_hits": [],
            "briefing_injected": False,
            "dedup_suppressed": False,
            "briefing_bytes": 0,
            "briefing_preview": "",
            "referenced_by_boss": None,
        }

        if not selected_assistant_keys and not selected_queries:
            self._record_turn_briefing(keys=[], items=[])
            self._write_audit_record(audit_record)
            return

        notes_by_key = {n["key"]: n for n in searchable_notes}
        candidates: List[Dict[str, str]] = []
        seen_candidate_keys: Set[str] = set()

        for ak in selected_assistant_keys:
            if ak in notes_by_key and ak not in seen_candidate_keys:
                seen_candidate_keys.add(ak)
                candidates.append(notes_by_key[ak])

        seen_qdrant_ids: Set[str] = set()
        qdrant_blocks: List[str] = []

        for q in selected_queries[:3]:
            fts_hits: List[Dict[str, Any]] = []
            if hasattr(self.notes_comp, "search_notes_structured"):
                try:
                    fts_hits = self.notes_comp.search_notes_structured(q, limit=3)
                except Exception:
                    fts_hits = []

            for hit in fts_hits:
                hk = hit.get("key")
                if hk and hk not in fts5_hit_keys:
                    fts5_hit_keys.append(hk)
                if hk and hk not in seen_candidate_keys and len(candidates) < self.max_candidate_notes:
                    seen_candidate_keys.add(hk)
                    candidates.append(
                        {
                            "key": hk,
                            "summary": hit.get("summary") or "",
                            "content": hit.get("content") or "",
                        }
                    )

            if (
                len(fts_hits) < 2
                and self.vector_comp is not None
                and hasattr(self.vector_comp, "search_semantic_memory_raw")
            ):
                try:
                    raw_vec = self.vector_comp.search_semantic_memory_raw(q, num_results=3)
                    if inspect.isawaitable(raw_vec):
                        raw_vec = await raw_vec
                except Exception:
                    raw_vec = []

                for vhit in raw_vec or []:
                    if not isinstance(vhit, dict):
                        continue
                    vscore = float(vhit.get("score") or 0.0)
                    vid = str(vhit.get("id") or "")
                    vcontent = str(vhit.get("content") or vhit.get("text") or "").strip()
                    if vscore < self.qdrant_score_threshold or not vcontent:
                        continue
                    if vid and vid in seen_qdrant_ids:
                        continue
                    if vid:
                        seen_qdrant_ids.add(vid)
                    vmeta = vhit.get("metadata") or {}
                    vts = str(vhit.get("timestamp") or vmeta.get("timestamp") or "unknown")
                    qdrant_hits.append(
                        {
                            "id": vid,
                            "score": vscore,
                            "content": vcontent,
                            "timestamp": vts,
                            "query": q,
                        }
                    )
                    qdrant_blocks.append(
                        f"--- [Semantic Memory Fallback] (query='{q}', score={vscore:.2f}, saved={vts}) ---\n{vcontent}"
                    )

        audit_record["fts5_hit_keys"] = fts5_hit_keys
        audit_record["qdrant_fallback_hits"] = [
            {"id": h["id"], "score": round(h["score"], 3), "preview": h["content"][:120]}
            for h in qdrant_hits
        ]

        if not candidates and not qdrant_blocks:
            self._record_turn_briefing(keys=[], items=[])
            self._write_audit_record(audit_record)
            return

        briefing_instructions = self._get_prompt(
            "prompts/assistant_briefing", DEFAULT_ASSISTANT_BRIEFING_PROMPT
        )

        cand_blocks: List[str] = []
        for c in candidates:
            cand_blocks.append(
                f"--- Note: {c['key']} (Summary: {c['summary']}) ---\n{c['content']}"
            )
        cand_blocks.extend(qdrant_blocks)
        candidates_section = "\n\n".join(cand_blocks)

        recent_briefing_section = (
            "### Recently Delivered Briefings (Already shown to the Boss in recent turns — "
            "DO NOT repeat or paraphrase these points; output NONE if nothing genuinely new is needed)\n"
            f"{recent_briefings_str}\n\n"
            if recent_briefings_str
            else ""
        )

        user_prompt = (
            f"### Active Context (What the Boss already sees)\n{active_context_str}\n\n"
            f"{recent_briefing_section}"
            f"### Incoming Event\n{incoming_event}\n\n"
            f"### Candidate Notes (from 'assistant/*' and general notes)\n{candidates_section}\n"
        )

        try:
            response_text = await self._call_llm(
                system_prompt=briefing_instructions,
                user_prompt=user_prompt,
                max_tokens=self.max_briefing_tokens,
                span_type="assistant_briefing",
                disable_thinking=True,
            )
        except Exception as e:
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning during pre-turn briefing: {e}")
            self._write_audit_record(audit_record)
            return

        cleaned = (response_text or "").strip()
        if cleaned.startswith("[Assistant Briefing]"):
            cleaned = cleaned[len("[Assistant Briefing]") :].strip()

        if self._is_none_briefing(cleaned):
            self._record_turn_briefing(keys=[], items=[])
            self._write_audit_record(audit_record)
            return

        grounded_items = self._filter_grounded_briefing_items(
            cleaned, incoming_event, candidates_section
        )
        if not grounded_items:
            self._record_turn_briefing(keys=[], items=[])
            self._write_audit_record(audit_record)
            return

        novel_items = self._filter_novel_briefing_items("\n".join(grounded_items))
        if not novel_items:
            audit_record["dedup_suppressed"] = True
            self._record_turn_briefing(keys=[], items=[])
            self._write_audit_record(audit_record)
            return

        novel_body = "\n".join(novel_items)
        briefing_block = f"[Assistant Briefing]\n{novel_body}"
        self._record_turn_briefing(
            keys=[c["key"] for c in candidates],
            items=novel_items,
        )

        # Insert before any _transient_presence footer if present, else at the very bottom
        insert_idx = len(messages)
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], dict) and messages[idx].get("_transient_presence"):
                insert_idx = idx
            else:
                break

        messages.insert(
            insert_idx,
            {
                "role": "user",
                "content": briefing_block,
                "_transient_briefing": True,
            },
        )

        probe_tokens: Set[str] = set()
        for k in selected_assistant_keys + fts5_hit_keys:
            for seg in re.split(r"[/_\-\s]+", k.lower()):
                if len(seg) >= 3 and seg not in ("assistant", "people", "topics", "notes", "general"):
                    probe_tokens.add(seg)
        for q in selected_queries:
            for tok in re.findall(r"[A-Za-z0-9_]{3,}", q.lower()):
                probe_tokens.add(tok)

        audit_record["briefing_injected"] = True
        audit_record["briefing_bytes"] = len(briefing_block.encode("utf-8"))
        audit_record["briefing_preview"] = briefing_block[:200]
        self._pending_audit_record = audit_record
        self._pending_probe_tokens = probe_tokens

        if agent is not None and hasattr(agent, "event_bus"):
            try:
                await agent.event_bus.publish(
                    "assistant_briefing_injected",
                    {
                        "thread_id": self.thread_id,
                        "briefing": briefing_block,
                        "candidate_keys": [c["key"] for c in candidates],
                        "archival_log_id": trigger_archival_id,
                    },
                )
            except Exception:
                pass

    def _flush_pending_audit_on_after_llm(self, payload: Dict[str, Any]) -> None:
        if self._pending_audit_record is None:
            return
        record = self._pending_audit_record
        probe_tokens = self._pending_probe_tokens
        self._pending_audit_record = None
        self._pending_probe_tokens = set()

        resp = payload.get("response")
        agent = payload.get("agent") or getattr(self, "agent", None)
        out_parts: List[str] = []

        if resp is not None:
            if isinstance(resp, dict):
                if resp.get("content"):
                    out_parts.append(str(resp["content"]))
                if resp.get("tool_calls"):
                    out_parts.append(str(resp["tool_calls"]))
            else:
                if getattr(resp, "content", None):
                    out_parts.append(str(resp.content))
                if getattr(resp, "tool_calls", None):
                    out_parts.append(str(resp.tool_calls))
        elif agent is not None and isinstance(getattr(agent, "messages", None), list):
            for m in reversed(agent.messages):
                if isinstance(m, dict) and m.get("role") == "assistant":
                    if m.get("content"):
                        out_parts.append(str(m["content"]))
                    if m.get("tool_calls"):
                        out_parts.append(str(m["tool_calls"]))
                    break

        assistant_output_lower = "\n".join(out_parts).lower()
        record["referenced_by_boss"] = bool(
            probe_tokens
            and any(tok.lower() in assistant_output_lower for tok in probe_tokens if len(tok) >= 3)
        )
        self._write_audit_record(record)

    async def _handle_messages_evicted(self, payload: Dict[str, Any]) -> List[str]:
        agent = payload.get("agent") or getattr(self, "agent", None)
        self._discover_components(agent)
        if not self.enabled or self.notes_comp is None:
            return []

        evicted_messages = payload.get("messages") or []
        if not evicted_messages:
            return []

        transcript_lines: List[str] = []
        for msg in evicted_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "unknown").upper()
            content = self._strip_subconscious_prefix(str(msg.get("content") or "")).strip()
            if content.startswith("[System Clock]") or content.startswith("[System Startup]"):
                continue
            if not content and msg.get("tool_calls"):
                content = "[Called tools]"
            if role == "TOOL" and len(content) > 600:
                content = content[:600] + "\n...[truncated]..."
            if content:
                transcript_lines.append(f"[{role}]: {content}")

        if not transcript_lines:
            return []

        transcript_text = "\n".join(transcript_lines)
        filing_instructions = (
            self._get_prompt("prompts/assistant_filing", DEFAULT_ASSISTANT_FILING_PROMPT)
            + _FILING_JSON_FORMAT_APPENDIX
        )

        all_notes = self.notes_comp.get_all_notes()
        assistant_notes = [n for n in all_notes if n["key"].startswith("assistant/")]
        shortlisted_filing = self._shortlist_assistant_dossiers(
            assistant_notes, transcript_text
        )

        matched_existing: List[Dict[str, str]] = []
        if assistant_notes:
            matched_keys = await self._select_relevant_note_keys(
                context_text=transcript_text,
                candidate_notes=shortlisted_filing,
                purpose="filing",
            )
            assistant_by_key = {n["key"]: n for n in assistant_notes}
            matched_existing = [assistant_by_key[k] for k in matched_keys if k in assistant_by_key]

        index_section = (
            "\n".join(f"- {n['key']}: {n['summary']}" for n in shortlisted_filing)
            if shortlisted_filing
            else "(No 'assistant/*' notes exist yet)"
        )
        matched_section = (
            "\n\n".join(
                f"--- Existing Note: {n['key']} (Summary: {n['summary']}) ---\n{n['content']}"
                for n in matched_existing[: self.max_candidate_notes]
            )
            if matched_existing
            else "(No existing 'assistant/*' notes selected for this batch)"
        )

        user_prompt = (
            f"### Existing 'assistant/*' Notes Directory\n{index_section}\n\n"
            f"### Relevant Existing 'assistant/*' Notes (Full Content)\n{matched_section}\n\n"
            f"### Evicted Messages\n{transcript_text}\n"
        )

        try:
            raw_response = await self._call_llm(
                system_prompt=filing_instructions,
                user_prompt=user_prompt,
                max_tokens=self.max_filing_tokens,
                span_type="assistant_filing",
            )
        except Exception as e:
            print(f"[ExecutiveAssistant:{self.thread_id}] Warning during compaction filing: {e}")
            return []

        updates = self._parse_filing_json(raw_response)
        updated_keys: List[str] = []
        for item in updates:
            try:
                canonical_key = self.notes_comp.assistant_append_note(
                    key=item["key"],
                    summary=item["summary"],
                    new_points=item["new_points"],
                )
                if canonical_key not in updated_keys:
                    updated_keys.append(canonical_key)
            except Exception as e:
                print(f"[ExecutiveAssistant:{self.thread_id}] Failed saving note '{item.get('key')}': {e}")

        if updated_keys:
            now = time.time()
            if (now - self.last_compaction_ts) >= self.compaction_min_interval_sec:
                latest_notes = self.notes_comp.get_all_notes()
                compaction_instructions = self._get_prompt(
                    "prompts/assistant_compaction", DEFAULT_ASSISTANT_COMPACTION_PROMPT
                )
                if self._eligible_oversized_notes(
                    latest_notes, compaction_instructions, now=now
                ):
                    self.pending_note_compaction = True

            if agent is not None and hasattr(agent, "event_bus"):
                try:
                    await agent.event_bus.publish(
                        "assistant_notes_updated",
                        {
                            "thread_id": self.thread_id,
                            "updated_keys": updated_keys,
                        },
                    )
                except Exception:
                    pass

        return updated_keys

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if event_name == "agent_started":
            self._discover_components(payload.get("agent"))
        elif event_name == "tool_executed":
            self.tool_counter += 1
            now = time.time()
            if (
                self.tool_counter >= self.compaction_tool_interval
                and (now - self.last_compaction_ts) >= self.compaction_min_interval_sec
            ):
                self.tool_counter = 0
                self.pending_note_compaction = True
        elif event_name == "before_llm_call":
            await self._handle_before_llm_call(payload)
        elif event_name == "after_llm_call":
            agent = payload.get("agent") or getattr(self, "agent", None)
            if agent is not None and isinstance(getattr(agent, "messages", None), list):
                self._strip_transient_briefing(agent.messages)
            messages = payload.get("messages")
            if isinstance(messages, list):
                self._strip_transient_briefing(messages)
            self._flush_pending_audit_on_after_llm(payload)
        elif event_name == "messages_evicted":
            await self._handle_messages_evicted(payload)
