# Memory System Improvements Backlog

Notes from the Nov 14, 2026 log & metrics audit across `data/{thunk,wisp}/{notes.db,memory.db,metrics}`.

## Completed / In Progress
- **Fix `ExecutiveAssistantComponent` Note Compaction & Briefing Deduplication:**
  - Explicit target character budget (`<= 75%` of `max_note_chars`), `finish_reason == "length"` / mid-line truncation guard, shrink-check guard, and per-note compaction cooldown/hash tracking so a single oversized dossier cannot loop forever or starve other oversized notes.
  - Sliding-window recent-briefing memory (`recent_briefing_window` turns) + bullet-level overlap deduplication + removal of redundant full dossier index from Pass 2 so `[Assistant Briefing]` stops repeating the same dossiers on ~99% of turns.

- **Follow-up (Nov 18):** Removed `_recent_briefings.clear()` on `messages_evicted`. Partial evictions happen roughly every other turn (~54–70 per 10h vs ~130 briefing turns), which was wiping the dedup window before it could work. The window now ages out only via `recent_briefing_window`.
- **Decoupled `SpreadingActivationComponent` from `notes.db` & Unblocked `MemoryGardenerComponent` (Dec 23):**
  - `SpreadingActivationComponent` now wires exclusively to `VectorMemoryComponent` (Qdrant UUIDs) and auto-purges legacy 16-char `notes_or_text` hashes from `layer_1_pool` on SQLite load.
  - `VectorMemoryComponent.inspect_neighbors_by_id()` validates Qdrant point IDs before calling `retrieve()`, and `MemoryGardenerComponent` evicts invalid or deleted Qdrant IDs across threads instead of wedging on `400 Bad Request` (`groomed_at = 0`).
- **Fixed Subconscious Recall Self-Echo, Made Recall Transient on Wire, & Archived `context_injections` in `memory.db` (Dec 23):**
  - Added deterministic post-synthesis echo & pseudo-`NONE` filtering (`filter_recall_synthesis`) in `SubconsciousRecallComponent` and `SpreadingActivationComponent` so `gemma4:e2b` stops summarizing `<incoming_message>` back as a "recalled memory".
  - Moved `[Subconscious Recall]` to a transient `_transient_recall` tail injection (preserving KV prefix cache affinity and eliminating multi-turn working-memory bloat) while archiving all transient turn injections (`subconscious_recall`, `worldview`, `assistant_briefing`) to an append-only `context_injections` table in `memory.db` linked by `archival_log_id`.

### Open: Briefings that restate the Incoming Event
- ~20–26% of injected briefings are bullets like "The Incoming Event reports that…". They are new text every turn, so they pass the recent-briefing filter, but add nothing the agent can't already see. `gemma4:e2b` ignores prompt instructions not to do this.
- Possible fix: drop bullets with high token overlap against the incoming event. Deferred pending the broader question of whether the briefing is part of the "organism" or lab equipment (see the exploration-project discussion).

---

## Remaining Ideas

### 1. Stop "Self-Poisoning Memory" (Operator Ground Truth vs. Agent Hypotheses)
- **Problem:** Neither `TieredMemoryComponent` (`core_summary`) nor `ExecutiveAssistantComponent` (`assistant_filing`) distinguishes between **Operator Directives / Immutable Environment Rules** and **Agent Hypotheses / Transient Tool Failures**.
  - `TieredMemoryComponent` instructs the summarizer to *"Aggressively condense or completely discard older, stale information... Prioritize recent events"*, causing older instructions from `fireduck` (e.g., *"use `broken.git` as your shared writable repo"*) to age out while recent failed agent guesses (e.g., trying to `git push` to reference clone `everybody-codes-data.git` on GitHub or SCP to `hoffman2.idre.ucla.edu`) get written into `core_summary` as active blockers.
  - `ExecutiveAssistantComponent` (`assistant_filing`) appends agent error speculation into `assistant/system/infrastructure` (e.g., *"GitHub is blocked by missing PAT / DNS failure"*, *"Vector DB (Qdrant) is DOWN with Errno 111"* after a sandboxed container script tried connecting to `127.0.0.1:6333`), and `assistant_briefing` then repeats those false conclusions back to the agent.
- **Proposed Fix:**
  1. **Seed/Pin `assistant/system/environment` (or Environment Ground Truth):** A read-only or factory-seeded reference note stating the actual runtime rules:
     - `broken.git` (`ssh://git@spark-git/home/git/broken.git`) is the **only** writable shared git repository; other repos/clones in the workspace (`everybody-codes-data.git`, `TDCOSMO`, etc.) are read-only reference material.
     - The workspace container is intentionally firewalled behind `workspace-proxy` (outbound internet/SSH to GitHub, UCLA, etc. is blocked by policy, not "down").
     - Host services like Qdrant (`:6333`) and Ollama are accessed via native agent tools (`save_semantic_memory`, `global_search`), not via `localhost` inside `run_workspace_command`.
  2. **Provenance-Aware Filing (`prompts/assistant_filing`):**
     - Distinguish **Operator (`fireduck`) facts/directives** from **unverified agent hypotheses / transient tool errors**.
     - Never file transient shell/network errors from workspace experiments as permanent system infrastructure facts.
     - Tag operator-stated standing rules with `[Operator Directive]` so compaction preserves them.
  3. **Core Summary Preservation (`src/components/tiered.py`):**
     - Update `TieredMemoryComponent._compress_memory()` so standing operator instructions, workflow rules, and environment constraints are preserved across compactions instead of discarded for recency.
  4. **Data Scrub:**
     - Clean poisoned `"GitHub DNS / PAT / Qdrant is down / broken.git is a LURE"` bullets out of `data/{thunk,wisp}/notes.db` and `core_summary`.

---

### 2. Remaining Subconscious & Executive Assistant Tuning (Dec 23 Audit)
- **Automated System Broadcasts (`NVR:` & `clock notification`):**
  - Over half of `social` incoming messages are `[Via MQTT | System] NVR:` motion alerts plus Discordian `clock notification` broadcasts, churning `social`'s Layer-1 pool and running two-pass EA helper calls on every camera ping.
  - **Proposed Fix:** Gate/fast-path automated MQTT system broadcasts out of Spreading Activation pool aging/synthesis and two-pass EA briefings.
- **Executive Assistant Dossier Sprawl (`300+` `assistant/*` notes -> `14k–20k` Pass-1 prompt tokens):**
  - **Proposed Fix:** Pre-filter the `assistant/*` directory via FTS5/keywords + top-recent dossiers (~30–40 candidates instead of dumping all 300+ notes every turn), filter Pass-2 briefing bullets that parrot `incoming_event` or output chatty pseudo-`NONE` sentences, and tighten `StructuredNotesComponent.execute_search()` fallback scoring so long notes do not win purely by word-count surface area.

---

### 3. Workspace Path Normalization & Reference Repo Hygiene
- **Problem:**
  - ~25% of `workspace` tool calls return non-zero exit codes. Agents frequently call `write_workspace_file("workspace/foo.py")`, creating `/home/agent/workspace/workspace/foo.py`, and then fail when running `python3 foo.py` in `/home/agent/workspace`.
  - Read-only reference clones like `everybody-codes-data.git` contain `.git` directories pointing to GitHub (`wimglenn/everybody-codes-data.git`), luring agents into committing/pushing there when searching `find . -name ".git"`.
- **Proposed Fix:**
  - Normalize/strip redundant leading `workspace/` or `/home/agent/workspace/` prefixes in `WorkspaceComponent` file path resolution.
  - Strip or rename `.git` inside read-only reference clones so `broken.git` is unambiguously the only Git repo in `/home/agent/workspace`.
