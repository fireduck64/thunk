# Chronicle Update Workflow

This playbook explains how to update the **Thunk & Wisp Chronicle** in a future session
(for example: *"yo, it has been a few weeks, want to write an update?"*).

All scripts live in `scripts/` and run inside the isolated virtualenv `./venv/`.
All reads from `../data` are strictly **read-only** — production agent databases and logs are never modified.

---

## 1. Quick Update Checklist (Incremental Run)

```bash
# 1) Mine new activity since the last watermark (writes to gitignored work/)
./venv/bin/python scripts/mine.py --incremental

# 2) Read work/timeline_daily.md and work/hooks.md to spot new narrative phases
#    (Look for new capabilities in git, identity shifts, Thought-vs-Said moments,
#    echo-chamber bursts, new beliefs, or funny incidents.)

# 3) Extract a deep-dive dossier for each new phase
./venv/bin/python scripts/dossier.py \
  --slug 010-example-phase \
  --start 2026-12-09 \
  --end 2026-12-22 \
  --keywords "robot,scout,belief,discord"

# 4) (Optional) Curate any approved images into assets/ (auto-resizes & strips EXIF)
./venv/bin/python scripts/media.py ../data/thunk/workspace/some_plot.png \
  --name 010-some-plot.png \
  --category agent_generated \
  --caption "Thunk's plot of..." \
  --credit "Thunk"

# 5) Write entries/010-example-phase.md using the YAML frontmatter + :::blocks below

# 6) Build static HTML into www/ (atomic swap + automatic relative-link check)
./venv/bin/python scripts/build.py

# 7) Update state/watermark.json with the new last_date, last_commit, and max archival IDs

# 8) Run tests and commit entries/, assets/, state/ (work/ and www/ are gitignored)
./venv/bin/pytest -v
```

---

## 2. Image Privacy Guidelines

Before importing any image via `scripts/media.py`, verify it matches the publishing rules:

- **Allowed:**
  - Anything created by **Thunk** or **Wisp** (generated images, diagrams, plots, workspace renders)
  - Grainy NVR security-camera shots of `fireduck` coming and going
  - **April** and **Lola's** artwork
- **Not allowed:**
  - Clear photos of April, Lola, or other people

Always inspect `assets/manifest.json` and preview `www/` before transferring `www/` to public hosting.

---

## 3. Chapter Markdown Format (`entries/NNN-slug.md`)

Every chapter starts with YAML frontmatter:

```yaml
---
phase: 1
slug: 001-genesis
title: "Is This Thing On?"
subtitle: "Thunk wakes up alone in a brand-new loop."
date_start: "2026-09-19"
date_end: "2026-09-30"
date_label: "Sep 19 – Sep 30, 2026"
agents:
  - Thunk
summary: "One- or two-sentence teaser shown on the timeline and latest cards."
tags:
  - genesis
  - memory
key_commits:
  - d5f01ff
  - 1092323
---
```

### Custom Storytelling Blocks

**Thought vs. Said** (automatically aggregated into `thought-vs-said.html`):

```markdown
:::thought-vs-said agent="Thunk" timestamp="2026-10-04 18:12 UTC" medium="Discord" context="fireduck asked about progress"
---thought---
Internal monolog goes here.
---said---
Actual outbound Discord or MQTT message goes here.
:::
```

**Speaker Quote:**

```markdown
:::quote speaker="Thunk" timestamp="2026-10-16 02:02 UTC" channel="Core Summary"
Verbatim quote text here.
:::
```

**Under the Hood Technical Note:**

```markdown
:::tech-note title="Tiered Memory & SQLite Archival" commits="5cee26f, 1092323"
Technical context explaining what changed in the codebase during this phase.
:::
```

**Figure:**

```markdown
:::figure src="assets/001-example.png" alt="Short description" caption="Visible caption." credit="Thunk"
:::
```

---

## 4. Previewing Locally

```bash
python3 -m http.server -d www 8090
```

All generated links are strictly relative, so `www/` can be dropped into any web root or subdirectory unchanged.
