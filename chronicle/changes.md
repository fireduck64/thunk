# Harness & Database Changes Since Last Chronicle Run (`2026-12-08`)

Reference notes for the next **Chronicle** mining & chapter-writing session (everything since `state/watermark.json` at `2026-12-08`, commit `b9d58fce`).

---

## 1. New SQLite Schema & Telemetry Available for Mining

### A. `memory.db` -> `archival_log` now has `reasoning` and `model` columns (`2026-12-16`, commit `175b7e1`)
- **`reasoning` (`TEXT`, nullable):** Stores the model's private Chain-of-Thought / thinking stream (`delta.reasoning` / `delta.reasoning_content` on Qwen4/Gemma4, `<think>...</think>` fallback, and `part.thought == True` on Gemini models via `ThinkingConfig(include_thoughts=True)`).
  - **Why this matters for `mine.py` / `dossier.py`:** On tool-calling turns (including `send_message`), `archival_log.content` is frequently just `"[Tool Calls Requested]"` while the agent's *actual* internal monologue lives in `archival_log.reasoning`. Updating `mine.py` and `dossier.py` to check `COALESCE(NULLIF(content, '[Tool Calls Requested]'), '')` + `reasoning` will unlock a huge set of **Thought vs. Said** moments from Dec 16 onward.
- **`model` (`TEXT`, nullable):** Records which exact LLM generated each `assistant` turn (e.g. `qwen4:latest`, `gemma4:31b`, or `gemini-4-neon` during Boost Mode). Useful for spotting personality/capability shifts between local base models and cloud Boost sessions.

### B. `memory.db` -> New append-only `context_injections` table (`2026-12-23`)
- Schema:
  ```sql
  CREATE TABLE context_injections (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
      thread_id TEXT NOT NULL DEFAULT 'main',
      archival_log_id INTEGER, -- FK to the triggering role='user' row in archival_log
      kind TEXT NOT NULL,      -- 'subconscious_recall' | 'worldview' | 'assistant_briefing'
      content TEXT NOT NULL,
      metadata TEXT            -- JSON (e.g. {"belief_ids": [...]} or {"candidate_keys": [...]})
  );
  ```
- Every transient turn injection (`[Subconscious Recall]`, `[Worldview / Active Stances]`, and `[Assistant Briefing]`) is now permanently archived in `memory.db` and linked via `archival_log_id` to the incoming `user` message that triggered it.
- `[Subconscious Recall]` is also now injected transiently at the tail of `agent.messages` (like `[Worldview]` and `[Assistant Briefing]`) rather than glued onto `user` messages in working memory, and post-filtered so `gemma4:e2b` stops echoing the incoming message back as a "memory". (`archival_log.content` for `role='user'` remains clean verbatim incoming text.)

### C. `notes.db` -> `notes` now has `created_at` and `updated_at` (`2026-12-16`, commit `175b7e1`)
- ISO-8601 UTC timestamps (`YYYY-MM-DDTHH:MM:SSZ`) on `notes`.
- Pre-Dec-16 legacy rows start with `NULL` timestamps (no fake backfill stamp) and acquire `updated_at` when edited; newly created notes set both `created_at` and `updated_at`.

### D. `logs/session_*.jsonl` -> Compact Narrative Events (`2026-12-16`, commit `175b7e1`)
- Single-line events always logged without giant `agent_state` dumps:
  - `boost_activated` / `boost_deactivated`
  - `subconscious_recall_injected`
  - `assistant_briefing_injected`
  - `worldview_injected`
  - `belief_graph_updated`
  - `dream_cycle_completed`
  - `self_oracle_completed`
- `message_added` records for `role="assistant"` also include `reasoning` and `model`.

### E. Qdrant Authentication (`2026-12-16`, commit `bb573e4`)
- Production Qdrant (`127.0.0.1:6333`) now requires `api-key` authentication (`QDRANT_API_KEY` in `../.env` or `[vectordb].api_key` in `../data/*/config.toml`, centralized via `src.utils.qdrant.create_qdrant_client()`). Chronicle scripts currently only read SQLite/JSONL/git/images, so they aren't affected unless a future script queries Qdrant directly.

### F. Episodic Archive Provenance Columns & `read_archive` / `scroll_archive` (`2027-01-01`)
- `notes.db` -> `notes` gained `created_log_id INTEGER` and `updated_log_id INTEGER` (pointing to `memory.db` -> `archival_log.id` when notes/dossiers/dreams are created or updated; pre-existing rows remain `NULL`).
- `memory.db` -> `belief_inbox` gained `source_log_id INTEGER`, Qdrant `agent_memory` payloads now record `archival_log_id`, and `[Worldview]` / `global_search` / `assistant/*` / semantic search surface `log #<id>` citations.
- `TieredMemoryComponent` now exposes `@read_only_tool` `read_archive` and `scroll_archive` (maintaining per-thread `head` and `tail` cursors over `archival_log`).
- Added `SelfOracleComponent` & `SelfOracleRunner` (`src/components/self_oracle.py`, `self_oracle` tool on `mind` and `social`, seeded `prompts/self_oracle`, `./scripts/query_self.py` CLI tracer, `component="self_oracle"` metrics, and `self_oracle_completed` JSONL events) for parallel-safe standalone multi-turn read-only Librarian investigations (`wait=True` inline or `wait=False` background inbox fan-out) across `archival_log`, `notes.db`, `beliefs`, Qdrant, `skills/`, and `workspace/`.

---

## 2. Major Feature & Story Hooks Since `2026-12-08`

1. **Boost Mode (`79a92c9`):** Agents gained `activate_boost_mode` (and operator MQTT/CLI boost triggers) to temporarily jump onto `gemini-4-neon` for a budget of turns/compactions before returning to their local base models (`qwen4:latest` for Thunk, `gemma4:31b` for Wisp).
2. **Gemini Belief Archivist (`359934f`):** `[belief_graph]` archivist moved to `gemini-4-carbon`, keeping epistemic graph updates sharp without evicting local Ollama KV caches.
3. **Moorebot Scout Robot (`283f614`, Dec 9):** Physical mecanum-wheel robot (`RobotComponent`, `robot_*` tools on `social`) driving around the house, taking live camera snapshots (`scout_latest.jpg`), checking ToF/IMU/battery sensors, and auto-docking.
4. **Public Agent Websites (`e2a530d`) & Repo PRs (`2619d1b`):** Static hosting via `agent-web` at `https://thunk.trashbrain.org/` and `https://wisp.trashbrain.org/` (`data/*/workspace/www`), plus isolated Docker test `jail-vectordb` (`b360836`) where Thunk opened and landed PR `#3` (`test-split-integration`, merged as `2619d1b`).
5. **Timed Sleep (`9012a5f`) & Agent-Steered Exa Daily News (`0b113a0`):** `suspend_until_next_event(until=...)` for self-scheduled wakeups, and `prompts/news_topics` steering daily Exa Search news digests.
6. **Agents Rewriting Their Own Conscience (`bb39a41`, Dec 16):** Critic instructions moved into agent-editable `prompts/critic` in `notes.db`. Within **6 minutes** of seeding (`2026-12-16T02:08Z` and `02:11Z`), both Thunk and Wisp rewrote their own Critic prompts—carving out explicit protections for warmth, playfulness, and metaphor while *tightening* rules against unverified artifact claims, unsent replies, and sensor confabulation.
7. **Thunk Auditing His Own Source Code (`2026-12-23`):** Check `data/thunk/notes.db` keys `audit/belief_graph_source_2026-12-23`, `audit/memory_gardener_source_2026-12-23`, and `audit/critic_and_subconscious_source_2026-12-23`—Thunk read `src/components/*.py` via `thunk_source` to reverse-engineer his own "Do Not Resurrect" belief tombstones, Memory Gardener compression-ratio guards, and Critic plumbing.
8. **Dec 23 Memory & High-Rate Disruption Hardening (`eca1de6`, `b7ae8e0`, `6ccaa0c`):** Unblocked `MemoryGardenerComponent` (`47%` Qdrant 400 error loop caused by 16-char `notes.db` hashes in `layer_1_pool`), stopped `gemma4:e2b` incoming-message self-echoes in both Subconscious Recall and Executive Assistant Pass 2, bounded EA Pass-1/Filing dossier prompts to $O(1)$ (`max_directory_dossiers = 36` while preserving 100% of `notes.db`), and added `min_similarity = 0.65` burst resilience in `SpreadingActivationComponent` so rapid NVR/MQTT/Discord bursts don't flush active Layer-1 working themes.
9. **Dec 24 ROS 2 JetRover `RoboctlComponent` (`ec8a072`):** Disabled legacy Moorebot Scout `[robot]` and added `RoboctlComponent` (`[roboctl]`, restricted to `social` threads) using **The Dispatcher Pair** pattern (`robot_help` + `robot_exec(action, params)`) against the `roboctl` ROS 2 gateway (initially live on the virtual room mock at `http://10.3.1.10:8192`, supporting SLAM map PNG rendering, Nav2 autonomous navigation, named places, RGB-D camera snapshots, Mecanum motion, and 6-DOF robotic arm + gripper).
10. **Dec 27 On-Demand UniFi NVR Camera & Historical Playback (`NVRComponent`, `5c606c7`):** Added `nvr_list_cameras` and `nvr_get_image(camera, timestamp)` on **both `mind` and `social` threads**, allowing Thunk and Wisp to proactively inspect any permitted `<site>.<camera>` feed live or scrub backward through months of recorded NVR history by timestamp instead of only passively receiving motion-triggered frames.
11. **Dec 28 Nightly Stereoscopic Dreamer (`DreamerComponent`, `fb17293`..`72b9c5d`) & Unified LLM Layer (`src/core/llm.py`):** Added `DreamerComponent` (`[dreamer]`, `gemini-4-neon`, `max_output_tokens = 32768`, governed by agent-editable `prompts/dreamer` and triggerable out-of-schedule via `./scripts/dream.py`). Compares the last 36 hours across threads against a log-uniform power-law sampled historical day + `[Current Mind Inventory]`, casting subterranean `mind` as **the Badger** and wire-perched `social` as **the Raven** in a surreal nocturnal dream (`<shared_reflection>`) paired with a zero-metaphor surgical engineering checklist (`<mind_housekeeping>`) and a waking sensory afterimage + plain takeaway (`<social_residue>`). Writes protected dream journals in `notes.db` under `dreams/YYYY-MM-DD`, records `dreamer_last_run_date` / `dreamer_last_max_log_id` / `dreamer_pending_social_residue` in `memory_settings` (plus `operation="dream_cycle"` metrics with `finish_reason` / `used_xml_fallback` and `dream_cycle_completed` JSONL events), actively hands off housekeeping to `mind`, and passively injects `[Waking Dream Residue]` into `social` on its next natural waking turn without waking `social` at 2:00 AM. Also consolidated all 9 text LLM call sites onto `src/core/llm.py` (`build_llm_client`, `accumulate_llm_stream`, `complete_stateless`), enabling `thinking="off"` on `ExecutiveAssistant` filing/compaction + `MemoryGardener`, accurate `thinking_tokens` accounting on inline `<think>` blocks, `compaction_status` on `assistant_note_compaction` spans, and `injected` (`1`/`0`) on `critic` spans.
