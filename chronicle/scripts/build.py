#!/usr/bin/env python3
"""Static site generator for the Thunk & Wisp Chronicle (entries/ + assets/ -> www/)."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shlex
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import markdown as md_lib
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ChroniclePaths, copy_tree_atomic  # noqa: E402

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
BLOCK_RE = re.compile(
    r"^:::(thought-vs-said|quote|tech-note|figure)([^\n]*)\n(.*?)^:::[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
HREF_SRC_RE = re.compile(r'(?:href|src)="([^"]+)"')


def parse_block_attrs(attr_str: str) -> dict[str, str]:
    """Parse key="value" attributes on a custom :::block header line."""
    attrs: dict[str, str] = {}
    if not attr_str.strip():
        return attrs
    try:
        tokens = shlex.split(attr_str)
    except ValueError:
        tokens = attr_str.split()
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            attrs[k.strip()] = v.strip()
    return attrs


def render_markdown_fragment(text: str) -> str:
    return md_lib.markdown(
        text.strip(),
        extensions=["fenced_code", "tables", "smarty", "sane_lists"],
    )


def speaker_slug(name: str) -> str:
    low = (name or "other").strip().lower()
    if "thunk" in low:
        return "thunk"
    if "wisp" in low:
        return "wisp"
    if "fireduck" in low or "operator" in low:
        return "fireduck"
    return "other"


def speaker_avatar_html(slug_cls: str, name: str, asset_prefix: str) -> str:
    """Return an <img> avatar tag for Thunk or Wisp if available."""
    if slug_cls == "thunk":
        return (
            f'<img class="speaker-avatar" src="{asset_prefix}static/img/thunk-icon.jpg" '
            f'alt="{html.escape(name)}" width="26" height="26">'
        )
    if slug_cls == "wisp":
        return (
            f'<img class="speaker-avatar" src="{asset_prefix}static/img/wisp-icon.jpg" '
            f'alt="{html.escape(name)}" width="26" height="26">'
        )
    return ""


def render_entry_body(
    raw_body: str,
    entry_meta: dict[str, Any],
    asset_prefix: str = "../",
) -> tuple[str, list[dict[str, Any]]]:
    """Convert custom :::blocks + standard Markdown into HTML and collect TVS moments."""
    placeholders: dict[str, str] = {}
    tvs_collected: list[dict[str, Any]] = []
    idx = 0

    def replace_block(match: re.Match[str]) -> str:
        nonlocal idx
        idx += 1
        token = f"CHRONICLEBLOCKPLACEHOLDER{idx}END"
        btype = match.group(1)
        attrs = parse_block_attrs(match.group(2))
        body = match.group(3).strip()

        if btype == "thought-vs-said":
            agent = attrs.get("agent", "Thunk")
            ts = attrs.get("timestamp", "")
            medium = attrs.get("medium", "Discord")
            context = attrs.get("context", "")

            thought_raw = body
            said_raw = ""
            if "---said---" in body:
                parts = body.split("---said---", 1)
                thought_raw = parts[0].replace("---thought---", "").strip()
                said_raw = parts[1].strip()
            else:
                thought_raw = body.replace("---thought---", "").strip()

            thought_html = render_markdown_fragment(thought_raw)
            said_html = render_markdown_fragment(said_raw)
            slug_cls = speaker_slug(agent)

            ctx_html = (
                f'<div class="tvs-context">Context: {html.escape(context)}</div>'
                if context
                else ""
            )
            ts_html = f'<span class="meta-pill">{html.escape(ts)}</span>' if ts else ""
            avatar_html = speaker_avatar_html(slug_cls, agent, asset_prefix)
            block_html = (
                f'<section class="tvs-card speaker-{slug_cls}">\n'
                f'  <header class="tvs-header">\n'
                f'    {avatar_html}\n'
                f'    <span class="badge badge-{slug_cls}">{html.escape(agent)}</span>\n'
                f'    <span class="tvs-title">Thought vs. Said</span>\n'
                f'    <div class="tvs-meta">{ts_html}<span class="meta-pill">→ {html.escape(medium)}</span></div>\n'
                f'  </header>\n'
                f'  {ctx_html}\n'
                f'  <div class="tvs-grid">\n'
                f'    <div class="tvs-pane tvs-thought">\n'
                f'      <div class="tvs-pane-label">Internal Monolog</div>\n'
                f'      <div class="tvs-pane-body">{thought_html}</div>\n'
                f'    </div>\n'
                f'    <div class="tvs-pane tvs-said">\n'
                f'      <div class="tvs-pane-label">Sent to {html.escape(medium)}</div>\n'
                f'      <div class="tvs-pane-body">{said_html}</div>\n'
                f'    </div>\n'
                f'  </div>\n'
                f'</section>'
            )
            tvs_collected.append(
                {
                    "agent": agent,
                    "speaker_class": slug_cls,
                    "timestamp": ts,
                    "medium": medium,
                    "context": context,
                    "thought_html": thought_html,
                    "said_html": said_html,
                    "entry_slug": entry_meta["slug"],
                    "entry_title": entry_meta["title"],
                    "entry_phase": entry_meta.get("phase"),
                }
            )
            placeholders[token] = block_html

        elif btype == "quote":
            speaker = attrs.get("speaker", "Unknown")
            ts = attrs.get("timestamp", "")
            channel = attrs.get("channel", "")
            slug_cls = speaker_slug(speaker)
            inner_html = render_markdown_fragment(body)
            avatar_html = speaker_avatar_html(slug_cls, speaker, asset_prefix)
            meta_bits = []
            if channel:
                meta_bits.append(f'<span class="meta-pill">{html.escape(channel)}</span>')
            if ts:
                meta_bits.append(f'<span class="meta-pill">{html.escape(ts)}</span>')
            block_html = (
                f'<blockquote class="story-quote speaker-{slug_cls}">\n'
                f'  <header class="quote-header">\n'
                f'    <div class="quote-speaker">{avatar_html}<span class="badge badge-{slug_cls}">{html.escape(speaker)}</span></div>\n'
                f'    <div class="quote-meta">{"".join(meta_bits)}</div>\n'
                f'  </header>\n'
                f'  <div class="quote-body">{inner_html}</div>\n'
                f'</blockquote>'
            )
            placeholders[token] = block_html

        elif btype == "tech-note":
            title = attrs.get("title", "Under the Hood")
            commits = [c.strip() for c in attrs.get("commits", "").split(",") if c.strip()]
            collapsed = attrs.get("collapsed", "false").lower() == "true"
            open_attr = "" if collapsed else " open"
            commit_pills = "".join(
                f'<code class="commit-pill">{html.escape(c)}</code>' for c in commits
            )
            inner_html = render_markdown_fragment(body)
            block_html = (
                f'<details class="tech-note"{open_attr}>\n'
                f'  <summary><span class="tech-label">Under the Hood</span> '
                f'<span class="tech-title">{html.escape(title)}</span>'
                f'<span class="tech-commits">{commit_pills}</span></summary>\n'
                f'  <div class="tech-body">{inner_html}</div>\n'
                f'</details>'
            )
            placeholders[token] = block_html

        elif btype == "figure":
            src = attrs.get("src", "").lstrip("/")
            alt = attrs.get("alt", "")
            caption = attrs.get("caption", "") or body
            credit = attrs.get("credit", "")
            rel_src = f"{asset_prefix}{src}" if not src.startswith(("http://", "https://", "../")) else src
            credit_html = (
                f' <span class="figure-credit">({html.escape(credit)})</span>' if credit else ""
            )
            cap_html = (
                f"<figcaption>{html.escape(caption)}{credit_html}</figcaption>"
                if (caption or credit)
                else ""
            )
            block_html = (
                f'<figure class="story-figure">\n'
                f'  <a href="{html.escape(rel_src)}" class="lightbox-trigger" data-caption="{html.escape(caption)}">\n'
                f'    <img src="{html.escape(rel_src)}" alt="{html.escape(alt or caption)}" loading="lazy">\n'
                f'  </a>\n'
                f'  {cap_html}\n'
                f'</figure>'
            )
            placeholders[token] = block_html

        return f"\n\n{token}\n\n"

    preprocessed = BLOCK_RE.sub(replace_block, raw_body)
    rendered = render_markdown_fragment(preprocessed)
    for token, snippet in placeholders.items():
        rendered = rendered.replace(f"<p>{token}</p>", snippet)
        rendered = rendered.replace(token, snippet)
    return rendered, tvs_collected


def parse_entry_file(path: Path) -> dict[str, Any]:
    """Parse a Markdown entry file with YAML frontmatter."""
    raw = path.read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(raw)
    if not m:
        raise ValueError(f"Entry {path} is missing YAML frontmatter (--- ... ---)")
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2).strip()

    slug = str(meta.get("slug") or path.stem)
    phase = int(meta.get("phase", 0))
    word_count = len(re.findall(r"\S+", body))
    reading_min = max(1, round(word_count / 220))

    entry = {
        "slug": slug,
        "phase": phase,
        "title": str(meta.get("title") or slug),
        "subtitle": str(meta.get("subtitle") or ""),
        "date_start": str(meta.get("date_start") or ""),
        "date_end": str(meta.get("date_end") or ""),
        "date_label": str(
            meta.get("date_label")
            or (
                f"{meta.get('date_start', '')} – {meta.get('date_end', '')}"
                if meta.get("date_end") and meta.get("date_end") != meta.get("date_start")
                else str(meta.get("date_start") or "")
            )
        ),
        "agents": list(meta.get("agents") or ["Thunk"]),
        "summary": str(meta.get("summary") or ""),
        "tags": list(meta.get("tags") or []),
        "hero_image": str(meta.get("hero_image") or "").lstrip("/"),
        "hero_alt": str(meta.get("hero_alt") or ""),
        "key_commits": list(meta.get("key_commits") or []),
        "word_count": word_count,
        "reading_minutes": reading_min,
        "raw_body": body,
        "source_file": path.name,
    }
    html_body, tvs = render_entry_body(body, entry, asset_prefix="../")
    entry["html_body"] = html_body
    entry["tvs_items"] = tvs
    entry["tvs_count"] = len(tvs)
    return entry


def verify_relative_links(site_root: Path) -> list[str]:
    """Verify every relative href/src in generated HTML points to an existing file."""
    broken: list[str] = []
    for html_file in sorted(site_root.rglob("*.html")):
        text = html_file.read_text(encoding="utf-8")
        for target in HREF_SRC_RE.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#", "data:", "javascript:")):
                continue
            clean_target = target.split("#", 1)[0].split("?", 1)[0]
            if not clean_target:
                continue
            if clean_target.startswith("/"):
                broken.append(f"{html_file.relative_to(site_root)}: non-relative URL '{target}'")
                continue
            resolved = (html_file.parent / clean_target).resolve()
            if not resolved.exists():
                broken.append(
                    f"{html_file.relative_to(site_root)}: broken link '{target}'"
                )
    return broken


def load_toaster_book(book_dir: Path) -> list[dict[str, Any]]:
    """Load toaster_book_manifest.json and match each page to its image file."""
    manifest_path = book_dir / "toaster_book_manifest.json"
    if not manifest_path.exists():
        return []
    raw_pages = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = []
    for item in sorted(raw_pages, key=lambda x: int(x.get("page", 0))):
        num = int(item["page"])
        img_name = f"page_{num:02d}.jpg"
        if not (book_dir / img_name).exists():
            continue
        entropy = float(item.get("entropy", 0.0))
        pages.append(
            {
                "page": num,
                "page_label": f"{num:02d}",
                "image": f"toaster_book/{img_name}",
                "text": str(item.get("text", "")),
                "visual_prompt": str(item.get("visual_prompt", "")),
                "entropy": entropy,
                "entropy_pct": int(round(max(0.0, min(1.0, entropy)) * 100)),
            }
        )
    return pages


def build_site(paths: ChroniclePaths) -> dict[str, Any]:
    """Compile entries/ + assets/ + templates/ + static/ into www/ atomically."""
    paths.entries_dir.mkdir(parents=True, exist_ok=True)
    entry_files = sorted(
        p for p in paths.entries_dir.glob("*.md") if not p.name.startswith("_")
    )
    entries = [parse_entry_file(p) for p in entry_files]
    entries.sort(key=lambda e: (e["phase"], e["date_start"], e["slug"]))

    # Attach prev/next links in chronological reading order
    for i, entry in enumerate(entries):
        entry["prev_entry"] = entries[i - 1] if i > 0 else None
        entry["next_entry"] = entries[i + 1] if i + 1 < len(entries) else None

    all_tvs: list[dict[str, Any]] = []
    for e in entries:
        all_tvs.extend(e["tvs_items"])

    toaster_pages = load_toaster_book(paths.toaster_book_dir)

    env = Environment(
        loader=FileSystemLoader(str(paths.templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )

    staging = paths.chronicle_dir / f".www.staging.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "entries").mkdir(parents=True, exist_ok=True)

    try:
        # Copy static assets
        if paths.static_dir.exists():
            shutil.copytree(paths.static_dir, staging / "static")

        # Copy curated media assets (skip manifest.json from public output)
        if paths.assets_dir.exists():
            dst_assets = staging / "assets"
            dst_assets.mkdir(parents=True, exist_ok=True)
            for item in paths.assets_dir.iterdir():
                if item.is_file() and item.name != "manifest.json" and not item.name.startswith("."):
                    shutil.copy2(item, dst_assets / item.name)

        # Copy Toaster Book pages if present
        if toaster_pages:
            dst_book = staging / "toaster_book"
            dst_book.mkdir(parents=True, exist_ok=True)
            for pg in toaster_pages:
                src_img = paths.chronicle_dir / pg["image"]
                dst_img = staging / pg["image"]
                shutil.copy2(src_img, dst_img)
                os.chmod(dst_img, 0o644)

        built_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        common_ctx = {
            "built_at": built_at,
            "total_entries": len(entries),
            "total_tvs": len(all_tvs),
            "has_toaster_book": bool(toaster_pages),
            "toaster_page_count": len(toaster_pages),
            "first_entry": entries[0] if entries else None,
            "latest_entries": list(reversed(entries))[:3],
        }

        # Render index.html
        idx_tmpl = env.get_template("index.html")
        (staging / "index.html").write_text(
            idx_tmpl.render(
                **common_ctx,
                entries=entries,
                root_prefix="",
                page_title="The Thunk & Wisp Chronicle",
                active_nav="home",
            ),
            encoding="utf-8",
        )

        # Render thought-vs-said.html
        tvs_tmpl = env.get_template("thought_vs_said.html")
        (staging / "thought-vs-said.html").write_text(
            tvs_tmpl.render(
                **common_ctx,
                tvs_items=all_tvs,
                root_prefix="",
                page_title="Thought vs. Said — The Thunk & Wisp Chronicle",
                active_nav="tvs",
            ),
            encoding="utf-8",
        )

        # Render toaster-book.html when toaster_book/ is present
        if toaster_pages:
            book_tmpl = env.get_template("toaster_book.html")
            (staging / "toaster-book.html").write_text(
                book_tmpl.render(
                    **common_ctx,
                    pages=toaster_pages,
                    root_prefix="",
                    page_title="The Toaster Book — The Thunk & Wisp Chronicle",
                    active_nav="toaster",
                ),
                encoding="utf-8",
            )

        # Render individual chapter pages
        entry_tmpl = env.get_template("entry.html")
        for entry in entries:
            (staging / "entries" / f"{entry['slug']}.html").write_text(
                entry_tmpl.render(
                    **common_ctx,
                    entry=entry,
                    root_prefix="../",
                    page_title=f"{entry['title']} — The Thunk & Wisp Chronicle",
                    active_nav="chapter",
                ),
                encoding="utf-8",
            )

        broken = verify_relative_links(staging)
        if broken:
            raise RuntimeError("Broken links in generated site:\n  " + "\n  ".join(broken))

        copy_tree_atomic(staging, paths.www_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    return {
        "entries_built": len(entries),
        "tvs_count": len(all_tvs),
        "toaster_pages": len(toaster_pages),
        "www_dir": str(paths.www_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build static HTML chronicle into www/.")
    parser.parse_args()
    paths = ChroniclePaths.default()
    res = build_site(paths)
    print(
        f"Built {res['entries_built']} chapter(s) and {res['tvs_count']} Thought-vs-Said "
        f"highlight(s) -> {res['www_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
