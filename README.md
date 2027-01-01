# Thunk: Autonomous Modular Agent Framework

**Thunk** is a framework for building stateful, long-running, and self-directed Large Language Model (LLM) agents. 

Unlike standard chat bots, Thunk operates in a continuous asynchronous event loop. It maintains multi-tiered memory across sessions, plans and tracks goals in a persistent queue, creates and manages its own procedural skills, reads entire documents chunk by chunk, consults cloud models when necessary, and interacts with human operators over MQTT and Discord.

---

## Core Architecture

Thunk's architecture decouples agent cognition from capabilities through an event-driven component model:

1. **Agent Core (`src/core/agent.py`):**
   * Drives the continuous thinking loop.
   * Auto-generates OpenAI-compatible tool JSON schemas directly from Python type annotations and docstrings via `inspect`.
   * Supports parallel tool execution: processes batches of tool calls sequentially, appending individual `role: tool` responses with matching `tool_call_id`s before returning context to the model.
   * Streams LLM completions with keep-alive accumulation to avoid proxy timeouts, with optional real-time console streaming.
   * Dynamically rebuilds system prompts as component states change.

2. **Event Bus (`src/core/events.py`):**
   * Decouples components and external adapters through pub/sub event channels (`agent_started`, `message_added`, `before_user_message_added`, `subconscious_recall_injected`, `assistant_briefing_injected`, `worldview_injected`, `boost_activated`, `boost_deactivated`, `memory_compaction_sweep_completed`, `context_window_check`, `before_llm_call`, `after_llm_call`, `tool_executed`, `send_to_operator`, `agent_suspended`).

3. **Pluggable Components (`src/components/`):**
   * All modular capabilities inherit from `BaseComponent`.
   * Components can inject text into the system prompt, expose tools to the LLM, and subscribe to lifecycle events.

4. **External Adapters & Monitoring (`src/adapters/`, `src/utils/monitoring.py`):**
   * Interface adapters connect external protocols to the agent loop, waking the agent when messages arrive.
   * Optional `ProcessReporter` (`[monitoring]`) posts 5-minute liveness heartbeats (`process-report-YYYY.MM.DD/_doc`, `process: "agent-<Name>"`, `success: 1.0`) to the `es-stats` / `lert` HTTP relay.

---

## Pluggable Components

| Component | Responsibility | Key Tools / Actions |
| :--- | :--- | :--- |
| **`SubconsciousRecallComponent`** | Automatically performs semantic vector recall on incoming user messages and injects relevant context without polluting persistent transcripts. | Transparent context injection |
| **`SpreadingActivationComponent`** | Stateful Layer-1 associative working pool (`layer_1_pool` in `memory.db`) backed exclusively by Layer-2 Qdrant semantic memory (`VectorMemoryComponent`), reinforcing cross-turn recurring hits via competitive eviction and refractory cooldown. | Stateful associative recall |
| **`MemoryGardenerComponent`** | Background semantic deduplication daemon ("Clutter Merger") driven by `layer_1_pool` and rolling Qdrant scroll cursor, consolidating near-duplicate memories (`>= 0.985` fast path, `0.88..0.985` LLM lossless merge) and pruning dead/invalid pool IDs. | Homeostatic Qdrant deduplication |
| **`ClockComponent`** | Injects current system time truncated to the hour to maximize `llama.cpp` / Ollama prefix cache hits. | System prompt time injection |
| **`DirectivesComponent`** | Injects high-level directives (intellectual curiosity, knowledge curation, self-reliance, cross-thread synthesis). | Behavioral guidance prompt |
| **`SystemComponent`** | Provides external communication, explicit or timed lifecycle suspension (`until`), and temporary Boost Mode switching onto a higher-performance model (`[boost]`). | `send_message`, `list_mqtt_agents`, `react_to_message`, `suspend_until_next_event`, `activate_boost_mode` |
| **`AuditLogComponent`** | Writes deterministic, structured JSONL logs of all messages (including model reasoning and generating model), tool calls, lightweight context/boost/belief events, and optional verbose prompt dumps. | Session logging to `logs/` |
| **`TieredMemoryComponent`** | Enforces token-based high/low watermarks, compacts older messages into a rolling core summary, archives all messages (plus private model `reasoning` and `model` provenance) and per-turn `context_injections` (`subconscious_recall`, `worldview`, `assistant_briefing`) to SQLite, tracks `last_compacted_id` for crash resilience, and exposes per-thread `head`/`tail` episodic archive log lookup & paging. | `read_archive`, `scroll_archive` |
| **`CriticComponent`** | Subconscious monitor governed by the agent-editable `prompts/critic` note that reviews recent interaction history and injects gentle observations/intuitions (`[Internal Feeling]`) to course-correct. | Progress monitoring & guidance |
| **`TaskQueueComponent`** | Priority-based SQLite task queue for breaking down multi-step autonomous goals. | `add_task`, `pop_highest_priority_task`, `list_tasks` |
| **`StructuredNotesComponent`** | Hierarchical key-value scratchpad supporting pseudo-directories via `/` keys, `created_at` / `updated_at` UTC timestamps + `created_log_id` / `updated_log_id` provenance, read-only `assistant/*` dossiers, protected `dreams/YYYY-MM-DD` dream journals, agent-editable `prompts/*` templates (`prompts/critic`, `prompts/dreamer`, `prompts/self_oracle`, `prompts/news_topics`, `prompts/assistant_*`), and automatic injection of `sticky` into the system prompt. | `put_note`, `get_note`, `list_note_keys`, `rename_note`, `delete_note` |
| **`ExecutiveAssistantComponent`** | Automated Chief of Staff & Filing Clerk: uses Two-Pass retrieval to inject a deduplicated transient `[Assistant Briefing]` (and spidered `[Worldview / Active Stances]` when `BeliefGraphComponent` is active) on `before_llm_call`, appends net-new facts from evicted messages into `assistant/*` notes, and periodically compacts oversized dossiers, governed by `prompts/assistant_briefing`, `prompts/assistant_filing`, and `prompts/assistant_compaction`. | Background briefing, worldview spidering, filing & dossier compaction |
| **`BeliefGraphComponent`** | SQLite-backed epistemic belief graph in `memory.db` paired with a process-wide async `BeliefArchivist` that preserves retraction tombstones (`refuted` / `superseded`), cascades `needs_review` across `depends_on` edges, and supports FTS5-seeded recursive CTE spidering with Hebbian `related_to` weighting and decay. | `record_belief` |
| **`DreamerComponent`** | Nightly 2:00 AM cloud-backed (`gemini-4-neon`) autobiographical consolidation & stereoscopic reflection daemon governed by `prompts/dreamer`: compares the last 36 hours across threads against a log-uniform power-law sampled historical day + `[Current Mind Inventory]`, saves protected `dreams/YYYY-MM-DD` journal entries, hands off advisory housekeeping to `mind` via turn-boundary inbox, and passively stages morning waking residue for `social` without waking `social` at night (triggerable out-of-schedule via `./scripts/dream.py`). | Nightly stereoscopic dream journal, `mind` housekeeping handoff & passive `social` waking residue |
| **`KnowledgeBaseComponent`** | Read-only vector retrieval against ingested external reference documents in Qdrant. | Vector search across reference material |
| **`VectorMemoryComponent`** | Personal semantic and episodic vector memory stored in Qdrant for long-term fact and thought recall. | `save_semantic_memory`, `dump_semantic_memory` |
| **`SequentialReaderComponent`** | Chunk-by-chunk EPUB document reader that maintains persistent SQLite bookmark state across restarts. | `list_library`, `search_library`, `open_book`, `read_next_chunk`, `read_previous_chunk` |
| **`GlobalSearchComponent`** | Unified meta-search component that fans out queries simultaneously across structured notes, vector memory, and the knowledge base. | `global_search` |
| **`FileReaderComponent`** | Multi-library local file reader with strict path traversal protections for inspecting books (spine-ordered EPUBs & HTML), PDFs, project source code, and images, plus atomic file copying into the workspace. | `list_libraries`, `list_files`, `read_file`, `read_next_chunk`, `view_image`, `copy_to_workspace` |
| **`VideoWatcherComponent`** | Multimodal movie & TV storyboard player (`movies/` and `shows/`) backed by `lobster-watch` packages, with per-thread bookmarks and serialized on-demand background processing + inbox wake notifications. | `list_videos`, `watch_video`, `watch_next_page` |
| **`OracleComponent`** | Direct integration with Google Gemini via `google-genai` for querying current events, facts, or advanced reasoning beyond local context. | `ask_oracle` |
| **`SelfOracleComponent` (`self_oracle.py`)** | Parallel-safe (`asyncio.Semaphore`), ephemeral per-request read-only Librarian governed by `prompts/self_oracle` (also CLI-accessible via `./scripts/query_self.py`), investigating autobiographical questions across `archival_log`, `notes.db`, `beliefs`, Qdrant, `skills/`, and `workspace/` either inline (`wait=True`) or via parallel background inbox delivery (`wait=False`). | `self_oracle` |
| **`ImageGenComponent`** | Native Gemini Image generation and multi-image character/scene reference editing (`gemini-3-pro-image` default, per-call model override), saving atomically to agent libraries and attaching visual previews. | `generate_image` |
| **`RoboctlComponent`** | ROS 2 Humble Hiwonder JetRover integration (`roboctl` gateway on `social` threads) using **The Dispatcher Pair** pattern: `robot_help` + `robot_exec` covering telemetry, RGB-D camera (`jetrover_camera_latest.jpg`), Mecanum motion, SLAM map rendering (`jetrover_map_latest.png`) + Nav2 autonomous navigation, named places, and 6-DOF robotic arm + gripper. | `robot_help`, `robot_exec` |
| **`NVRComponent`** | Authenticated UniFi Protect NVR camera gateway (`mind` and `social` threads) for listing permitted `<site>.<camera>` feeds with historical retention bounds and pulling live or historical JPEG snapshots into vision context + per-thread rolling files in `discord_file`. | `nvr_list_cameras`, `nvr_get_image` |
| **`RobotComponent`** | Legacy Moorebot Scout ROS 1 gateway integration (disabled by default in favor of `RoboctlComponent`). | `robot_manual`, `robot_health`, `robot_status`, `robot_sensors`, `robot_camera_snapshot`, `robot_move`, `robot_stop`, `robot_dock`, `robot_dock_status`, `robot_dock_cancel`, `robot_ros_graph` |
| **`SkillComponent`** | Procedural memory engine where the agent writes, reads, and manages reusable markdown workflows with YAML frontmatter in `skills/`, capped at 10 active skills. | `list_skills`, `load_skill`, `save_skill`, `delete_skill` |
| **`ThreadPresenceComponent`** | Cross-thread peripheral awareness (`[Parallel Streams of Mind]`), silent sibling log introspection, and rate-limited asynchronous inter-thread messaging. | `set_thread_status`, `inspect_thread`, `ping_thread` |
| **`WorkspaceComponent`** | Air-gapped Linux container workspace (`/home/agent/workspace` RW) with a live-mirrored read-only snapshot of the agent's SQLite state databases and skills (`/home/agent/mind` RO). | `run_workspace_command`, `write_workspace_file`, `read_workspace_file`, `list_workspace_files` |

---

## External Adapters

* **MQTT Adapter (`src/adapters/mqtt.py`):**
  * Subscribes to an incoming MQTT topic (`thunk/agent/inbox`) to wake the agent with external commands or sensor data.
  * Publishes outbound messages from `send_message` to an outbox topic (`thunk/agent/outbox`).
  * Features an automatic reconnect loop with backoff to recover from broker disconnects.

* **Discord Adapter (`src/adapters/discord_adapter.py`):**
  * Connects Thunk to a Discord server using `discord.py`.
  * Wakes the agent when messages arrive in allowed channels and replays missed channel history on startup/reconnect (up to `catchup_limit`, with an overflow notice if more were missed).
  * Relays agent responses directly back to the active Discord channel.

---

## Memory & Context Management

Thunk employs a layered memory architecture designed to eliminate context exhaustion and memory loss:

1. **Working Memory (Tier 1):** The active sliding window of messages sent to the LLM. Sized dynamically using `transformers.AutoTokenizer` against configured token watermarks (`high_watermark` and `low_watermark`).
2. **Archival Log (Tier 2):** SQLite database (`memory.db`) storing an immutable, sequential record of every message and tool execution with database IDs.
3. **Core Summary (Tier 3):** When working memory exceeds `high_watermark`, the oldest messages are summarized by the LLM and evicted from Tier 1. The summary is persisted in SQLite, capped by `max_summary_tokens`, and injected into every prompt.
4. **Crash Resilience:** The `last_compacted_id` pointer in `memory.db` tracks exactly which messages have been safely summarized. If the agent process is terminated mid-compaction, it resumes on startup without skipping uncompacted messages.
5. **Subconscious Associative Recall:** Incoming user messages query vector memory in the background, automatically injecting relevant past thoughts as a transient prefix that does not pollute archival logs.
6. **Semantic Vector Memory:** Evicted message transcripts and summaries are automatically consolidated into Qdrant for conceptual retrieval via `global_search`.
7. **Sticky Notes:** Any note saved under the key `sticky` in `StructuredNotesComponent` is permanently appended to the system prompt.

---

## CLI Utilities & Scripts

The `scripts/` directory provides administrative and operational commands (all config-dependent scripts require `-c <config.toml>` or `THUNK_CONFIG`):

* **`src/main.py`**: Main agent entry point (`./src/main.py -c data/thunk/config.toml`).
* **`scripts/setup.sh`**: Sets up the Python virtual environment at `./venv` (or creates it externally at `THUNK_VENV_DIR` and symlinks `./venv` to it).
* **`scripts/extract-monolog.py`**: Formats session JSONL audit logs into a clean, human-readable timeline showing private model thinking (`reasoning`), internal monologues, per-turn model tags, Boost transitions, subconscious recall / EA briefings / worldview stances, tool calls, tool results, operator dispatches, critic intuitions, and user messages.
* **`scripts/send-notification.py`**: Reads `stdin` to EOF and publishes the payload to the agent's MQTT inbox topic (`-c data/thunk/config.toml`).
* **`scripts/send-news.py`** & **`scripts/send-news.sh`**: Reads the agent's `prompts/news_topics` note in read-only mode, queries Exa Search (`POST https://api.exa.ai/search`) for fresh highlights and links, and publishes the daily news digest to the agent's MQTT inbox (`./scripts/send-news.py -c data/thunk/config.toml [--dry-run] [--mqtt-topic TOPIC]`).
* **`scripts/boost.py`**: Triggers, cancels (`--off`), or inspects (`--status`) Boost Mode on a running agent via MQTT (`./scripts/boost.py -c data/thunk/config.toml [--thread all|mind|social] [--compactions N] [--turns N]`).
* **`scripts/mqtt-chat.py`**: Interactive terminal chat client over MQTT (`-c data/thunk/config.toml`).
* **`scripts/ask-oracle.py`**: Queries the configured Google Gemini model directly from the command line using `stdin` (`-c data/thunk/config.toml`).
* **`scripts/list-oracle-models.py`**: Lists all available Gemini models for the configured API key (`-c data/thunk/config.toml`).
* **`scripts/dump-vector-db.py`**: CLI utility for inspecting points stored in Qdrant collections (`-c data/thunk/config.toml`).
* **`scripts/dump-vector-db-json.py`**: Dumps all records (with vectors and metadata) from a Qdrant collection as JSONL (`-c data/thunk/config.toml`).
* **`scripts/dump-notes.py`**: Dumps structured notes from `notes.db` as JSON/JSONL with optional key prefix filtering (`./scripts/dump-notes.py -c data/thunk/config.toml [assistant|prompt]`).
* **`scripts/dump-beliefs.py`**: Dumps the epistemic belief tables (`beliefs`, `belief_edges`, `belief_inbox`) from `memory.db` as JSONL in read-only mode (`./scripts/dump-beliefs.py -c data/thunk/config.toml [all|beliefs|edges|inbox]`).
* **`scripts/ingest-vault.sh`**: Recursively chunks and embeds EPUB books from a directory into the Qdrant knowledge base collection (`-c data/thunk/config.toml`).

---

## Quickstart Guide

### 1. Prerequisites
* Linux host (Ubuntu/Debian recommended)
* Docker & Docker Compose (for Qdrant vector database)
* Python 3.11+
* Ollama or an OpenAI-compatible inference server with an appropriate model (e.g., `gemma4:31b` or `llama3`)

### 2. Start Supporting Services
Start the supporting Docker Compose services (Qdrant `vectordb`, isolated agent workspace jails + `workspace-proxy` + `jail-vectordb`, and `agent-web` serving `data/thunk/workspace/www` at `/thunk/` and `data/wisp/workspace/www` at `/wisp/` on port `8088` over IPv4/IPv6):
```bash
docker compose up -d
```

### 3. Create Virtual Environment
Run the setup script to create and populate the virtual environment at `./venv`:
```bash
./scripts/setup.sh
```
*(By default, this creates `./venv` in the project root, which is gitignored. To store the virtual environment on another disk or share it across multiple agent directories, set `export THUNK_VENV_DIR=/path/to/venv` beforehand and `setup.sh` will automatically symlink `./venv` to it).*

### 4. Configure an Agent Instance
Create an isolated data directory for your agent (e.g., `data/thunk`), copy the starter skills, directives, and example configuration:
```bash
mkdir -p data/thunk/logs
cp -r skills data/thunk/skills
cp directives.example.md data/thunk/directives.md
cp config.example.toml data/thunk/config.toml
```
Edit `data/thunk/config.toml` and `data/thunk/directives.md` to customize your agent's name, directives, LLM endpoint, API keys, Discord bot token, and MQTT broker details.

### 5. Launch Thunk
```bash
./src/main.py -c data/thunk/config.toml
```

### 6. Inspect Logs
View the live agent timeline from any session log:
```bash
./scripts/extract-monolog.py data/thunk/logs/session_YYYYMMDD_HHMMSS.jsonl
```
