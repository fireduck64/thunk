from datetime import datetime, timedelta, timezone
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urldefrag

import httpx

from src.components.notes import DEFAULT_NEWS_TOPICS_PROMPT

NEWS_TOPICS_PROMPT_KEY = "prompts/news_topics"
DEFAULT_EXA_API_URL = "https://api.exa.ai/search"

_BULLET_RE = re.compile(r"^(?:[-*•]+|\d+[.)])\s+(.*)$")
_HR_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")


def _split_label_and_query(item_text: str) -> Dict[str, str]:
    clean = " ".join((item_text or "").strip().split())
    if ":" in clean:
        head, tail = clean.split(":", 1)
        head_clean = head.strip().strip("*_`")
        tail_clean = tail.strip()
        if (
            1 <= len(head_clean) <= 64
            and tail_clean
            and head_clean.lower() not in ("http", "https", "site", "query", "topic")
        ):
            return {
                "label": head_clean,
                "query": f"{head_clean}: {tail_clean}",
            }
    label = clean[:60].rstrip() + ("..." if len(clean) > 60 else "")
    return {"label": label, "query": clean}


def parse_news_topics(
    raw_text: Optional[str],
    max_topics: int = 5,
) -> Tuple[List[Dict[str, str]], int]:
    """
    Parses the agent-editable `prompts/news_topics` note into semantic Exa queries.
    Supports Markdown bullet/numbered lists or blank-line-separated prose paragraphs,
    ignoring `#` comment/header lines.

    Returns `(topics, total_found)` where `len(topics) <= max_topics` and each item is
    `{"label": str, "query": str}`.
    """
    cap = max(1, int(max_topics))
    text = (raw_text or "").strip()
    if not text:
        text = DEFAULT_NEWS_TOPICS_PROMPT

    raw_lines = text.splitlines()
    has_bullets = any(_BULLET_RE.match(line.strip()) for line in raw_lines if not line.strip().startswith("#"))

    extracted_items: List[str] = []
    if has_bullets:
        current_bullet: List[str] = []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped or _HR_RE.match(stripped):
                if current_bullet:
                    extracted_items.append(" ".join(current_bullet))
                    current_bullet = []
                continue
            if stripped.startswith("#"):
                continue
            m = _BULLET_RE.match(stripped)
            if m:
                if current_bullet:
                    extracted_items.append(" ".join(current_bullet))
                body = m.group(1).strip()
                current_bullet = [body] if body else []
            elif current_bullet:
                current_bullet.append(stripped)
        if current_bullet:
            extracted_items.append(" ".join(current_bullet))
    else:
        paragraphs: List[str] = []
        current_para: List[str] = []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped or _HR_RE.match(stripped):
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    current_para = []
                continue
            if stripped.startswith("#"):
                continue
            current_para.append(stripped)
        if current_para:
            paragraphs.append(" ".join(current_para))

        # Merge a standalone short title paragraph with the following descriptive paragraph
        idx = 0
        while idx < len(paragraphs):
            p = paragraphs[idx]
            if (
                idx + 1 < len(paragraphs)
                and len(p) <= 64
                and ":" not in p
                and not p.endswith((".", "!", "?"))
            ):
                extracted_items.append(f"{p}: {paragraphs[idx + 1]}")
                idx += 2
            else:
                extracted_items.append(p)
                idx += 1

    if not extracted_items and text != DEFAULT_NEWS_TOPICS_PROMPT:
        return parse_news_topics(DEFAULT_NEWS_TOPICS_PROMPT, max_topics=cap)

    deduped: List[Dict[str, str]] = []
    seen_queries = set()
    for item in extracted_items:
        clean_item = " ".join(item.split()).strip()
        if not clean_item:
            continue
        parsed = _split_label_and_query(clean_item)
        q_key = parsed["query"].lower()
        if q_key in seen_queries:
            continue
        seen_queries.add(q_key)
        deduped.append(parsed)

    total_found = len(deduped)
    return deduped[:cap], total_found


def read_news_topics_from_db(
    db_path: Optional[str],
    prompt_key: str = NEWS_TOPICS_PROMPT_KEY,
) -> str:
    """
    Reads `prompts/news_topics` from SQLite `notes.db` in read-only mode so cron scripts
    never contend for write locks with a running agent. Falls back to factory defaults if
    the DB or key does not exist yet.
    """
    if not db_path:
        return DEFAULT_NEWS_TOPICS_PROMPT
    abs_path = os.path.abspath(db_path)
    if not os.path.exists(abs_path):
        return DEFAULT_NEWS_TOPICS_PROMPT

    uri = f"file:{abs_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        row = conn.execute("SELECT value FROM notes WHERE key = ?", (prompt_key,)).fetchone()
        if row and str(row[0] or "").strip():
            return str(row[0])
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return DEFAULT_NEWS_TOPICS_PROMPT


def build_exa_search_payload(
    query: str,
    *,
    num_results: int = 4,
    search_type: str = "auto",
    category: str = "",
    start_published_date: Optional[str] = None,
    highlight_max_chars: Optional[int] = None,
    include_domains: Optional[Sequence[str]] = None,
    exclude_domains: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Builds a `POST https://api.exa.ai/search` JSON payload following Exa's current API contract
    (highlights nested under `contents`, `category` omitted when blank, no legacy parameters).
    """
    highlights_cfg: Any = (
        {"maxCharacters": int(highlight_max_chars)}
        if highlight_max_chars and int(highlight_max_chars) > 0
        else True
    )
    payload: Dict[str, Any] = {
        "query": query,
        "type": (search_type or "auto").strip() or "auto",
        "numResults": max(1, min(100, int(num_results))),
        "contents": {
            "highlights": highlights_cfg,
        },
    }
    clean_cat = (category or "").strip()
    if clean_cat:
        payload["category"] = clean_cat
    if start_published_date:
        payload["startPublishedDate"] = start_published_date
    if include_domains:
        domains_in = [str(d).strip() for d in include_domains if str(d).strip()]
        if domains_in:
            payload["includeDomains"] = domains_in
    if exclude_domains:
        domains_ex = [str(d).strip() for d in exclude_domains if str(d).strip()]
        if domains_ex:
            payload["excludeDomains"] = domains_ex
    return payload


def _normalize_url_for_dedup(url: str) -> str:
    clean = urldefrag((url or "").strip())[0]
    return clean.rstrip("/").lower()


def _format_published_date(raw_date: Any) -> str:
    if not raw_date:
        return ""
    s = str(raw_date).strip()
    if len(s) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return s[:10]
    return s


def _extract_result_excerpt(result: Dict[str, Any], max_chars: int = 500) -> str:
    highlights = result.get("highlights")
    pieces: List[str] = []
    if isinstance(highlights, list):
        for h in highlights:
            clean_h = " ".join(str(h or "").split()).strip()
            if clean_h:
                pieces.append(clean_h)
    elif isinstance(highlights, str) and highlights.strip():
        pieces.append(" ".join(highlights.split()).strip())

    if not pieces:
        fallback = result.get("summary") or result.get("text") or ""
        clean_fb = " ".join(str(fallback).split()).strip()
        if clean_fb:
            pieces.append(clean_fb)

    combined = " … ".join(pieces)
    if max_chars > 0 and len(combined) > max_chars:
        combined = combined[: max_chars - 1].rstrip() + "…"
    return combined


def fetch_exa_news_digest(
    config: Dict[str, Any],
    *,
    topics_override: Optional[Sequence[str]] = None,
    lookback_hours_override: Optional[float] = None,
    results_per_topic_override: Optional[int] = None,
    now_utc: Optional[datetime] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> str:
    """
    Reads the agent's `prompts/news_topics` note, queries Exa Search (`POST /search`)
    for each topic, deduplicates URLs across topics, and formats the daily Markdown digest.
    """
    news_cfg = config.get("news", {}) or {}
    notes_cfg = config.get("notes", {}) or {}

    api_key = (
        str(news_cfg.get("exa_api_key") or "").strip()
        or os.environ.get("EXA_API_KEY", "").strip()
    )
    if not api_key or api_key == "YOUR_EXA_API_KEY_HERE":
        raise ValueError(
            "Missing Exa API key: set [news].exa_api_key in config.toml or EXA_API_KEY in the environment."
        )

    api_url = str(news_cfg.get("api_url") or DEFAULT_EXA_API_URL).strip() or DEFAULT_EXA_API_URL
    search_type = str(news_cfg.get("search_type") or "auto").strip() or "auto"
    category = str(news_cfg.get("category") or "").strip()
    lookback_hours = (
        float(lookback_hours_override)
        if lookback_hours_override is not None
        else float(news_cfg.get("lookback_hours", 48))
    )
    results_per_topic = max(
        1,
        int(
            results_per_topic_override
            if results_per_topic_override is not None
            else news_cfg.get("results_per_topic", 4)
        ),
    )
    max_topics = max(1, int(news_cfg.get("max_topics", 5)))
    max_excerpt_chars = max(80, int(news_cfg.get("max_excerpt_chars", 500)))
    highlight_max_chars = news_cfg.get("highlight_max_chars")
    include_domains = news_cfg.get("include_domains") or None
    exclude_domains = news_cfg.get("exclude_domains") or None
    timeout_sec = float(news_cfg.get("timeout_sec", 30.0))

    ref_now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    start_published_date: Optional[str] = None
    if lookback_hours > 0:
        cutoff = ref_now - timedelta(hours=lookback_hours)
        start_published_date = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")

    if topics_override:
        raw_topics_text = "\n".join(f"- {t}" for t in topics_override if str(t).strip())
    else:
        raw_topics_text = read_news_topics_from_db(
            notes_cfg.get("db_path"),
            prompt_key=NEWS_TOPICS_PROMPT_KEY,
        )

    topics, total_found = parse_news_topics(raw_topics_text, max_topics=max_topics)
    if not topics:
        raise ValueError("No news topics found to query.")

    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    # Fetch slightly more than results_per_topic so cross-topic URL dedup still fills each section
    fetch_count = min(100, results_per_topic + 2)
    seen_urls = set()
    sections: List[str] = []
    successful_topics = 0
    errors: List[str] = []

    client_kwargs: Dict[str, Any] = {"timeout": timeout_sec}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for topic in topics:
            label = topic["label"]
            query = topic["query"]
            payload = build_exa_search_payload(
                query,
                num_results=fetch_count,
                search_type=search_type,
                category=category,
                start_published_date=start_published_date,
                highlight_max_chars=highlight_max_chars,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
            )
            try:
                resp = client.post(api_url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                err_msg = f"{label}: {exc}"
                errors.append(err_msg)
                sections.append(f"### {label}\n_(Search error: {exc})_")
                continue

            successful_topics += 1
            raw_results = data.get("results") if isinstance(data, dict) else []
            if not isinstance(raw_results, list):
                raw_results = []

            kept: List[Dict[str, Any]] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                if not url:
                    continue
                norm_url = _normalize_url_for_dedup(url)
                if norm_url in seen_urls:
                    continue
                seen_urls.add(norm_url)
                kept.append(item)
                if len(kept) >= results_per_topic:
                    break

            if not kept:
                window_note = (
                    f" in the last {int(lookback_hours)}h"
                    if lookback_hours > 0
                    else ""
                )
                sections.append(f"### {label}\n_(No fresh unique results found{window_note}.)_")
                continue

            lines = [f"### {label}"]
            for idx, item in enumerate(kept, start=1):
                url = str(item.get("url") or "").strip()
                title = " ".join(str(item.get("title") or "").split()).strip() or url
                # Escape brackets in titles so markdown link syntax stays clean
                safe_title = title.replace("[", "(").replace("]", ")")
                pub_date = _format_published_date(item.get("publishedDate"))
                date_suffix = f" ({pub_date})" if pub_date else ""
                lines.append(f"{idx}. **[{safe_title}]({url})**{date_suffix}")
                excerpt = _extract_result_excerpt(item, max_chars=max_excerpt_chars)
                if excerpt:
                    lines.append(f"   > {excerpt}")
            sections.append("\n".join(lines))

    if successful_topics == 0:
        joined_errors = "; ".join(errors) if errors else "unknown error"
        raise RuntimeError(f"All Exa news searches failed: {joined_errors}")

    report_date = ref_now.astimezone().strftime("%Y-%m-%d")
    out_parts = [
        f"daily news report ({report_date})",
        "",
        "\n\n".join(sections),
        "",
    ]
    if total_found > len(topics):
        out_parts.append(
            f"_(Queried first {len(topics)} of {total_found} topics from '{NEWS_TOPICS_PROMPT_KEY}'.)_"
        )
    if not topics_override:
        out_parts.append(
            f"_(Topics read from note '{NEWS_TOPICS_PROMPT_KEY}' — use get_note / put_note to inspect or update tomorrow's feed.)_"
        )
    return "\n".join(out_parts).strip()
