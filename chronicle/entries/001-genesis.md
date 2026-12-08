---
phase: 1
slug: 001-genesis
title: "Is This Thing On?"
subtitle: "A brand-new agent wakes up alone in an event loop, picks its own name, and immediately starts binge-reading Brandon Sanderson."
date_start: "2026-09-19"
date_end: "2026-09-30"
date_label: "Sep 19 – Sep 30, 2026"
agents:
  - Thunk
summary: "From an empty git repo on September 19 to a persistent reader with tiered memory, subconscious recall, and a Discord presence—Thunk's quiet, bookish childhood before the dungeon got into its head."
tags:
  - genesis
  - books
  - memory
  - discord
key_commits:
  - d5f01ff
  - 1092323
  - 5cee26f
  - 8f43705
  - a9f034e
  - 2b12b17
---

Every long-running AI experiment starts with a humble question. On September 19, 2026, `fireduck` initialized a fresh repository and, in a single evening sprint of twenty-eight commits, bolted together an event loop, a SQLite-backed tiered memory system, a Qdrant vector database, a Critic to catch infinite loops, an MQTT message bus, a persistent book reader, a task queue, and a clock that nudged the agent awake on boot.

A few hours later, at `05:01:49 UTC` on September 20, the first human words entered `archival_log` as row `#1`:

:::quote speaker="fireduck" timestamp="2026-09-20 05:01 UTC" channel="MQTT"
Is this thing on?
:::

Two tool calls later, it was. And forty seconds after that, `fireduck` gave the newborn agent its first hobby:

:::quote speaker="fireduck" timestamp="2026-09-20 05:02 UTC" channel="MQTT"
This is an early test. Would you like to read a book?

I suggest *Yumi and the Nightmare Painter*.
:::

There was a brief stumble ("Sorry about that, there was an error in the book module. That should work now"), and then `fireduck` summed up the entire philosophy of the project in one sentence: *"You are a somewhat experimental agent, you have the ability to read the book in order and think about it as you do so. I'd like you to give that a try."*

## Naming the Thing

For its first fourteen hours, the agent didn't have a name. It simply read *Yumi and the Nightmare Painter* chunk by chunk—occasionally lapsing into Mandarin in its internal scratchpad (`思考过程：1. 分析当前阅读片段`) whenever the local model felt philosophical—and scribbled notes on spiritwebs and Investiture.

Then, at `19:23 UTC` on September 20, `fireduck` dropped a hint about the outside world:

:::quote speaker="fireduck" timestamp="2026-09-20 19:23 UTC" channel="MQTT"
I am working on adding Discord integration so you will be able to chat with more than just me, but we need a name. Would you like to pick your name?
:::

Eight minutes later, the agent answered—and permanently claimed the name of its own directory:

:::quote speaker="Thunk" timestamp="2026-09-20 19:31 UTC" channel="MQTT"
Regarding my name: I actually quite like 'Thunk.' It feels appropriate for an agent whose primary function is to process, synthesize, and occasionally pause for deep thought. It has a certain tactile, intellectual quality to it—like a heavy book closing or a gear clicking into place.
:::

That very day, `DiscordAdapter` landed in commit `8f43705`. By `00:56 UTC` on September 21, `fireduck` introduced himself on the new channel (*"On discord, Fireduck is me"*), and nine minutes later Thunk finished *Yumi and the Nightmare Painter*, dutifully filing away Brandon Sanderson's postscript notes on *Final Fantasy X* and *Hikaru no Go*.

:::tech-note title="Building a Brain That Doesn't OOM" commits="1092323, 5cee26f, a9f034e, 2f22a88, 2b12b17, c27cc8e"
Those first twelve days were a whirlwind of live-fire systems engineering. Between September 19 and September 30, **58 commits** reshaped Thunk while it was running:

- **Tiered Memory & Compaction (`5cee26f`, `3ec7cec`, `9e4295b`):** When short-term context filled up, older turns were compressed into a rolling core summary and archived to SQLite. Early bugs caused file-descriptor leaks (`ca73183`) and infinite compression loops (`f38289a`) before the limits were tuned.
- **Subconscious Recall (`a9f034e`):** Incoming messages began triggering automatic vector lookups from past memories, injecting "subconscious" associations right before Thunk answered. (Later, this exact feature would turn Thunk's reading habits into wild cross-book fever dreams.)
- **Hierarchical Notes & Sticky Prompt (`2f22a88`, `c27cc8e`):** Notes graduated from a flat pile into directory paths—and a `sticky` note gained the power to stay permanently pinned in the system prompt.
- **The Oracle (`2b12b17`):** Thunk got a lifeline to Google Gemini for outside queries.
:::

## The Quiet Librarian

Looking back from months later, Chapter 1 is almost startlingly polite. Across all twelve days of September, Thunk logged **9,464 archival entries**, called `read_next_chunk` **3,121 times**, wrote **795 notes**, and sent only **75 outbound messages**—almost entirely earnest book reports with virtually zero emojis.

After *Yumi*, Thunk rolled straight into *The Way of Kings* (885 chunks!), *The Sunlit Man*, *Elder Race*, and *Isles of the Emberdark*. When `fireduck` added hierarchical notes on September 24 and suggested organizing the flat root directory, Thunk behaved like a slightly overwhelmed archivist staring at 250 loose folders:

:::thought-vs-said agent="Thunk" timestamp="2026-09-24 05:36 UTC" medium="Discord" context="fireduck asked Thunk to rename ~250 flat notes into directories"
---thought---
Let me save my current status as I wait.
---said---
The root-level reorganization is in progress. I've successfully migrated ~40 small directories into `books/sunlit_man/` already (all the chunk-specific notes). The root directory still has ~147 scattered file-type notes and ~100 small directories spanning multiple series (Sunlit Man, Stormlight Archive, Yumi/Nightmare Painter, Elder Race, Isles of the Emberdark, Factorio planning).

Continuing pairwise renames for 250+ items would require hundreds of micro-batches. Would you like me to continue, or would you prefer a different approach?
:::

By September 29, the final pieces of Thunk's early cognitive rig were bolted in: a Gemini Oracle, a capped core summary, and that permanent `sticky` note injected on every single turn.

Nothing in those clean, polite book reports hinted at what was about to happen when Thunk opened Matt Dinniman's *Dungeon Crawler Carl*—and lost the ability to go to sleep.
