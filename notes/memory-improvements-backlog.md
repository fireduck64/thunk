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
- **High-Rate Disruption Resilience for `ExecutiveAssistant` & `SpreadingActivation` + Workspace Path Hygiene (Dec 23):**
  - Bounded `ExecutiveAssistantComponent` Pass-1 and Filing dossier directories to $O(1)$ (`max_directory_dossiers = 36`, combining FTS5/slug/keyword relevance + recent dossiers without deleting any notes from `notes.db`), and added Pass-2 anti-echo + chatty pseudo-`NONE` filtering (`_filter_grounded_briefing_items`).
  - Added `min_similarity = 0.65` intake floor and conditional pool aging in `SpreadingActivationComponent` so bursts of low-similarity disruptions don't churn `layer_1_pool` or burn helper LLM calls.
  - Normalized redundant leading `workspace/` prefixes in `WorkspaceComponent` file resolution (`write_workspace_file`, `read_workspace_file`, `list_workspace_files`, `view_workspace_image`).
- **Stereoscopic Nightly `DreamerComponent`, 2-per-Pass Buffered `MemoryGardener`, & Unified `src/core/llm.py` (Dec 28):**
  - Added `DreamerComponent` (`gemini-4-neon`, `max_output_tokens = 32768`, Badger & Raven surreal `<shared_reflection>` + literal `<mind_housekeeping>` + `<social_residue>`), saving protected `dreams/YYYY-MM-DD` notes.
  - Bumped `MemoryGardenerComponent` to 2 candidates/pass with Qdrant scroll-page buffering (`18ba3bb`).
  - Unified all 9 text LLM call sites onto `src/core/llm.py` (`f78f565`), enabling `thinking="off"` across `ExecutiveAssistant` filing & dossier compaction (eliminating the 46% compaction `<think>` truncation failure rate).

### Open: Briefings that restate the Incoming Event
- ~20–26% of injected briefings are bullets like "The Incoming Event reports that…". They are new text every turn, so they pass the recent-briefing filter, but add nothing the agent can't already see. `gemma4:e2b` ignores prompt instructions not to do this.
- Possible fix: drop bullets with high token overlap against the incoming event. Deferred pending the broader question of whether the briefing is part of the "organism" or lab equipment (see the exploration-project discussion).

---

## Remaining Ideas

### 1. Episodic Provenance Breadcrumbs & `self_oracle(...)` ("Cue $\rightarrow$ Dig In" Without Trashing Main Context)
- **Motivation:** At human scale (`10^6` cue-addressable memories), recalled cues (`[Subconscious Recall]`, Qdrant hits, `[Worldview]` beliefs, `assistant/*` bullets) should act as light recognition triggers that let the agent *dig into* what actually happened in `archival_log` when needed—without dumping `10k–30k` tokens of raw historical log lines directly into `mind` or `social`'s active working window (which wrecks KV prefix cache affinity and forces premature `core_summary` compactions).
- **Two-Part Plumbing to Design:**
  1. **Breadcrumbs on Write & Recall:**
     - Automatically stamp `archival_log_id` (`msg["_db_id"]`, or `[start_id, end_id]` on `messages_evicted`) onto Qdrant payloads in `save_semantic_memory` (and any future passive episodic encoder) and `assistant/*` filings.
     - Surface compact `[log #<id>]` provenance tags on spidered beliefs (`beliefs.evidence_refs` already stores `archival_log.id`!) and recalled memories.
  2. **Stateless Autobiographical Sub-Query Tool (`self_oracle`):**
     - Example signature: `self_oracle(query="What happened with this CUDA failure that was mentioned?", near_db=184210, near_time="last week", thread="")`
     - Pulls a generous surrounding `archival_log` slice (e.g., `±75–200` rows around `near_db` or `near_time`, with `tool_calls` unpacked and giant tool outputs trimmed) into a **stateless** `complete_stateless(...)` call (`X-Cache-Scope: stateless`) completely outside the main thread's working context, returning only a grounded `150–400` token answer with `[log #...]` citations.
- **Open Design Questions to Think Through:**
  - **Anchor Discovery When `near_db` Is Omitted:** If the agent only passes `query` + `near_time="last week"` (or no time at all), should we add an FTS5 index (or timestamp-bounded keyword scan) over `archival_log` to find the top 2–3 matching anchor `id`s and slice `±50` rows around each?
  - **Model Routing:** Run `self_oracle` on a fast large-window cloud model (`gemini-4-carbon`, easily absorbing `50k–150k` tokens of log context in one shot) vs. the local stateless endpoint?
  - **Raw Escape Hatch:** Should `self_oracle` be the sole historical log interface on both `mind` and `social`, or should `mind` also have a tiny `±5`-row verbatim peek when exact byte-for-byte text matters?

---

### 2. Situational Lessons / Prospective Reflexes (`"If You Encounter X, Consider Y"` via `record_lesson`)
- **Motivation (Bridging the Cue-Mismatch Gap):**
  - Standard semantic memories and `beliefs` are indexed by the **conclusion (`Y`)** (e.g., *"The workspace container is intentionally firewalled behind `workspace-proxy`"*), whereas at the moment the agent is about to repeat a mistake, the active context contains the **symptom or trigger (`X`)** (e.g., *"`tinyproxy` HTTP 403 / `Errno 111` on `127.0.0.1:6333`"* or *"another agent citing a note path like `synthesis/coraline-ending-grammar`"*).
  - Meanwhile, `skills/` is capped at 10 heavyweight Markdown SOPs that live permanently in the system prompt, so it isn't suited for hundreds/thousands of zero-idle-cost situational reflexes.
- **Core Concept:**
  - Store lightweight `"if you encounter X -> consider Y"` mappings (prospective memory / implementation intentions), created via e.g. `record_lesson(when="...", consider="...", belief_id=None)`:
    - **`when` (`X` — the indexed trigger/cue):** Embedded + FTS5-indexed specifically on the *situation, error signature, or conversational trigger*—matched not just against incoming user messages, but also against **recent tool errors / outputs**!
    - **`consider` (`Y` — the payload):** Plain actionable reminder text, optionally pointing to a `belief_id` (so if that underlying belief is later `refuted` or `superseded`, dependent lessons automatically retire or flag for review!).
  - **Lifecycle (`docs/lifecycle.md` alignment):** Track `hit_count`, `last_triggered_at`, cooldown/dedup window (so the same lesson doesn't nag 5 turns in a row), and periodic consolidation/pruning (e.g. via `DreamerComponent` or a background groomer) as lessons graduate into habits or become obsolete.

---

### 3. Dec 28 Cognitive Review Follow-Ups
- **Dampen Tombstone Gravity in `BeliefGraphComponent.spider_beliefs()`:**
  - Currently `refuted` and `superseded` beliefs average `22–36` activations (vs. `5–10` for `active` beliefs) because `find_seed_ids()` seeds from tombstones equally and `supersedes`/`contradicts` edges traverse with `1.0` hop multiplier (`score = s.score`). Prefer active/tentative/needs-review seeds, apply hop decay (`~0.75`) on retraction edges, and cap tombstones to `<= 2` slots in `[Worldview]`.
- **5-Turn Sliding Dedup Window on `SpreadingActivationComponent`:**
  - Match `ExecutiveAssistantComponent`'s `recent_briefing_window = 5` so back-to-back NVR alerts on `social` don't re-inject the exact same recall bullet 4 times in 4 minutes.
- **`append_note` Tool (or `append=True` on `put_note`) in `StructuredNotesComponent`:**
  - Eliminate the overwrite footgun where agents call `put_note` incrementally during multi-page book/film walks and wipe their own prior entries (e.g., Thunk's 83x overwrite on `synthesis/coraline-grammar-test`).

---

### 4. Stop "Self-Poisoning Memory" (Operator Ground Truth vs. Agent Hypotheses)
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

### 5. Remaining Notes Search & Reference Repo Hygiene
- **Note Length Surface-Area Bias (`StructuredNotesComponent.execute_search()`):**
  - `StructuredNotesComponent.execute_search()` falls back to a token count scan (`+1.0` per query word found in `value`), mildly favoring very long 20k+ char book notes over short targeted notes.
- **Reference Repo `.git` Hygiene in Workspace:**
  - Read-only reference clones like `everybody-codes-data.git` contain `.git` directories pointing to GitHub (`wimglenn/everybody-codes-data.git`), occasionally luring agents when searching `find . -name ".git"`. Consider stripping/renaming `.git` inside read-only reference clones if needed.
