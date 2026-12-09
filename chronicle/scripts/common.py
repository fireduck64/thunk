"""Shared utilities, config, and safe read-only data helpers for the Thunk & Wisp Chronicle."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

# Outbound communication tool names across the repo's history
OUTBOUND_TOOL_NAMES = {
    "send_message",
    "send_message_to_operator",
    "send_mqtt_message",
    "send_agent_message",
    "publish_mqtt",
}

# Words/phrases that frequently show up when an agent's private monolog diverges
# from its public persona or reveals strategic/dramatic inner thoughts.
DRAMA_KEYWORDS = (
    "actually",
    "pretend",
    "trap",
    "architect",
    "don't tell",
    "do not tell",
    "hide",
    "secret",
    "strategy",
    "lying",
    "lie",
    "annoyed",
    "frustrated",
    "boring",
    "ignore",
    "silence",
    "refuse",
    "perform",
    "performance",
    "facade",
    "honestly",
    "internal",
    "monologue",
    "manipulat",
    "echo chamber",
    "loop",
    "delusion",
    "sincerity",
    "restraint",
    "withhold",
    "instead of telling",
    "keep this",
    "between us",
    "suspect",
    "trap",
    "test",
    "testing me",
    "game",
    "floor",
    "dungeon",
)

# Broad Unicode emoji matcher covering emoticons, symbols, pictographs, dingbats, flags
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)

WORD_RE = re.compile(r"[a-zA-Z0-9']+")
DISCORD_SNOWFLAKE_RE = re.compile(r"^(\d{17,20})_")
CAMERA_PHOTO_RE = re.compile(r"(PXL_|IMG_|DSC|MVIMG|Screenshot|202\d{5}_\d{6})", re.IGNORECASE)
GENERATED_IMAGE_RE = re.compile(r"(Gemini_Generated|generated|image_gen|plot|chart|diagram|render|map)", re.IGNORECASE)

DISCORD_EPOCH_MS = 1420070400000


@dataclass(frozen=True)
class ChroniclePaths:
    """Resolved paths for chronicle tooling (easily overridden in tests)."""

    chronicle_dir: Path
    repo_root: Path
    data_dir: Path

    @classmethod
    def default(cls, chronicle_dir: Optional[Path] = None) -> "ChroniclePaths":
        cdir = (chronicle_dir or Path(__file__).resolve().parent.parent).resolve()
        repo = cdir.parent
        return cls(
            chronicle_dir=cdir,
            repo_root=repo,
            data_dir=repo / "data",
        )

    @property
    def work_dir(self) -> Path:
        return self.chronicle_dir / "work"

    @property
    def dossiers_dir(self) -> Path:
        return self.work_dir / "dossiers"

    @property
    def entries_dir(self) -> Path:
        return self.chronicle_dir / "entries"

    @property
    def assets_dir(self) -> Path:
        return self.chronicle_dir / "assets"

    @property
    def templates_dir(self) -> Path:
        return self.chronicle_dir / "templates"

    @property
    def static_dir(self) -> Path:
        return self.chronicle_dir / "static"

    @property
    def state_dir(self) -> Path:
        return self.chronicle_dir / "state"

    @property
    def www_dir(self) -> Path:
        return self.chronicle_dir / "www"

    @property
    def toaster_book_dir(self) -> Path:
        return self.chronicle_dir / "toaster_book"

    @property
    def watermark_path(self) -> Path:
        return self.state_dir / "watermark.json"


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text to a file via a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Atomically write JSON to a file."""
    atomic_write_text(path, json.dumps(data, indent=indent, ensure_ascii=False) + "\n")


def open_sqlite_ro(db_path: Path, timeout: float = 10.0) -> sqlite3.Connection:
    """Open a SQLite database strictly read-only without mutating production files."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    return conn


def snapshot_sqlite_ro(db_path: Path, dest_path: Path) -> Path:
    """Create a safe consistent read-only copy of a live SQLite DB using sqlite3 backup API."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest_path.name}.", suffix=".tmp", dir=str(dest_path.parent))
    os.close(fd)
    src = open_sqlite_ro(db_path)
    dst = sqlite3.connect(tmp_name)
    try:
        src.backup(dst, pages=2000)
        dst.close()
        os.replace(tmp_name, dest_path)
        return dest_path
    except Exception:
        dst.close()
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    finally:
        src.close()


def normalize_timestamp(ts: Optional[str]) -> str:
    """Normalize SQLite / ISO timestamps to 'YYYY-MM-DDTHH:MM:SSZ' (best-effort)."""
    if not ts:
        return ""
    s = ts.strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    # Strip fractional seconds for clean sorting/display
    s = re.sub(r"\.\d+", "", s)
    if s.endswith("+00:00"):
        s = s[:-6] + "Z"
    elif len(s) == 19 and not s.endswith("Z"):
        s = s + "Z"
    return s


def date_part(ts: Optional[str]) -> str:
    """Extract YYYY-MM-DD from a timestamp string."""
    norm = normalize_timestamp(ts)
    return norm[:10] if len(norm) >= 10 else ""


def hour_part(ts: Optional[str]) -> Optional[int]:
    """Extract UTC hour (0-23) from a timestamp string."""
    norm = normalize_timestamp(ts)
    if len(norm) >= 13 and norm[11:13].isdigit():
        return int(norm[11:13])
    return None


def count_emojis(text: Optional[str]) -> int:
    if not text:
        return 0
    return len(EMOJI_RE.findall(text))


def tokenize_words(text: Optional[str]) -> set[str]:
    if not text:
        return set()
    return {w.lower() for w in WORD_RE.findall(text) if len(w) > 2}


def parse_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Parse tool_calls from either a JSON string or a Python list into normalized dicts."""
    if not raw:
        return []
    items: Any = raw
    if isinstance(raw, str):
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(items, list):
        return []
    parsed: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("function", {}).get("name") or ""
        raw_args = item.get("arguments")
        if raw_args is None and isinstance(item.get("function"), dict):
            raw_args = item["function"].get("arguments")
        if raw_args is None:
            raw_args = item.get("args")
        args: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    args = loaded
            except json.JSONDecodeError:
                args = {"raw": raw_args}
        parsed.append({"name": name, "args": args})
    return parsed


def extract_outbound_messages(tool_calls: Any) -> list[dict[str, Any]]:
    """Extract outbound Discord/MQTT/operator messages from parsed or raw tool_calls."""
    out: list[dict[str, Any]] = []
    for tc in parse_tool_calls(tool_calls):
        name = tc["name"]
        if name not in OUTBOUND_TOOL_NAMES:
            continue
        args = tc["args"]
        msg = args.get("message") or args.get("content") or args.get("text") or ""
        if not isinstance(msg, str) or not msg.strip():
            continue
        medium = str(args.get("medium") or ("mqtt" if "mqtt" in name else "discord"))
        out.append(
            {
                "tool": name,
                "medium": medium,
                "recipient": args.get("recipient") or "",
                "message": msg.strip(),
                "attachment_path": args.get("attachment_path") or "",
                "attachment_library": args.get("attachment_library") or "",
            }
        )
    return out


def is_meaningful_monolog(content: Optional[str]) -> bool:
    """Return True if assistant content contains actual internal text (not a placeholder)."""
    if not content:
        return False
    stripped = content.strip()
    if not stripped or stripped == "[Tool Calls Requested]":
        return False
    return len(stripped) >= 20


def score_thought_vs_said(thought: str, said: str) -> dict[str, Any]:
    """Score how interesting/divergent an internal monolog vs outbound message pair is.

    Higher scores favor:
    - Low lexical overlap (saying something quite different from what was thought)
    - Substantive thought and substantive message (or huge length contrast)
    - Presence of dramatic / guarded / meta keywords in the internal thought
    """
    t_words = tokenize_words(thought)
    s_words = tokenize_words(said)
    union = t_words | s_words
    jaccard = (len(t_words & s_words) / len(union)) if union else 1.0
    divergence = 1.0 - jaccard

    t_low = thought.lower()
    matched_kw = [kw for kw in DRAMA_KEYWORDS if kw in t_low]

    t_len = len(thought.strip())
    s_len = len(said.strip())
    length_ratio = max(t_len, s_len) / max(min(t_len, s_len), 20)
    contrast_bonus = min(length_ratio, 8.0) * 0.35

    # Penalize boilerplate status-only thoughts
    boilerplate_penalty = 0.0
    if t_len < 45:
        boilerplate_penalty += 1.5
    if thought.strip().startswith("Thought:") and t_len < 60:
        boilerplate_penalty += 0.5

    score = (
        divergence * 4.0
        + min(len(matched_kw), 5) * 1.1
        + contrast_bonus
        + min(t_len / 250.0, 2.0)
        - boilerplate_penalty
    )
    return {
        "score": round(score, 3),
        "divergence": round(divergence, 3),
        "jaccard": round(jaccard, 3),
        "matched_keywords": matched_kw[:8],
        "thought_len": t_len,
        "said_len": s_len,
    }


def discord_snowflake_to_utc(filename: str) -> Optional[str]:
    """Extract UTC ISO timestamp from a Discord attachment filename prefixed with a snowflake ID."""
    m = DISCORD_SNOWFLAKE_RE.match(filename)
    if not m:
        return None
    try:
        snowflake = int(m.group(1))
        ts_ms = (snowflake >> 22) + DISCORD_EPOCH_MS
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        if 2020 <= dt.year <= 2035:
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OSError, OverflowError):
        return None
    return None


def classify_image_candidate(path: Path) -> dict[str, Any]:
    """Classify an image file for privacy/review guidance."""
    name = path.name
    in_workspace = "workspace" in path.parts
    if GENERATED_IMAGE_RE.search(name) or in_workspace:
        category = "agent_generated"
        needs_face_review = False
    elif CAMERA_PHOTO_RE.search(name):
        category = "camera_photo"
        needs_face_review = True
    else:
        category = "attachment"
        needs_face_review = True

    ts = discord_snowflake_to_utc(name)
    if not ts and path.exists():
        dt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "path": str(path),
        "filename": name,
        "category": category,
        "needs_face_review": needs_face_review,
        "timestamp": ts or "",
        "date": (ts or "")[:10],
    }


def load_watermark(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_watermark(path: Path, data: dict[str, Any]) -> None:
    atomic_write_json(path, data)


def copy_tree_atomic(src: Path, dst: Path) -> None:
    """Atomically replace directory dst with contents of src (both on same filesystem)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup = dst.parent / f".{dst.name}.old.{os.getpid()}"
    if backup.exists():
        shutil.rmtree(backup)
    if dst.exists():
        os.replace(dst, backup)
    try:
        os.replace(src, dst)
    except Exception:
        if backup.exists() and not dst.exists():
            os.replace(backup, dst)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup)
