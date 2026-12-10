#!./venv/bin/python3
import argparse
import json


def format_log(filepath, thread_filter=None):
    print("=" * 80)
    print("📖 THUNK LOG EXTRACTOR")
    print(f"📄 File: {filepath}")
    if thread_filter:
        print(f"🧵 Thread Filter: {thread_filter}")
    print("=" * 80)

    records = []
    threads_seen = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except Exception:
                continue
            tid = data.get("thread_id", "main")
            threads_seen.add(tid)
            records.append(data)

    show_thread_badge = (
        bool(thread_filter)
        or len(threads_seen) > 1
        or (threads_seen and threads_seen != {"main"})
    )

    for data in records:
        tid = data.get("thread_id", "main")
        if thread_filter and tid != thread_filter:
            continue

        badge = f"[{tid}] " if show_thread_badge else ""
        event = data.get("event")
        payload = data.get("payload", {})

        if event == "message_added":
            msg = payload.get("message", {})
            role = msg.get("role")
            content = msg.get("content")
            reasoning = msg.get("reasoning")
            model = msg.get("model")
            tool_calls = msg.get("tool_calls")
            model_tag = f" ({model})" if model else ""

            if role == "system" and content and content.startswith("[Internal Feeling]:"):
                print(f"\n🧠 {badge}[CRITIC] {content[20:]}")
            elif role == "user" and content:
                print(f"\n👤 {badge}[USER / EVENT]\n{content}")
            elif role == "assistant":
                if reasoning:
                    print(f"\n💭 {badge}[AGENT THINKING{model_tag}]\n{reasoning}")
                if content:
                    print(f"\n🤖 {badge}[AGENT MONOLOGUE{model_tag}]\n{content}")
                if tool_calls:
                    for tc in tool_calls:
                        if isinstance(tc, dict) and "function" in tc:
                            name = tc["function"].get("name")
                            args = tc["function"].get("arguments")
                        elif isinstance(tc, dict):
                            name = tc.get("name")
                            args = tc.get("arguments")
                        else:
                            name = str(tc)
                            args = ""
                        print(f"\n🛠️  {badge}[TOOL CALL{model_tag if not (reasoning or content) else ''}] {name}({args})")
            elif role == "tool":
                pass  # Handled by tool_executed to get better names/results

        elif event == "tool_executed":
            name = payload.get("name")
            args = payload.get("args", {})
            result = str(payload.get("result", ""))

            if name in ("send_message", "send_message_to_operator"):
                medium = args.get("medium", "all")
                message = args.get("message", "")
                print(f"\n📢 {badge}[OUTBOUND -> {medium.upper()}]\n{message}")
            else:
                if len(result) > 250:
                    result = result[:250] + "... [TRUNCATED]"
                print(f"   ↳ {badge}[RESULT] {result}")

        elif event == "boost_activated":
            model = payload.get("model", "")
            state = payload.get("state") or {}
            reason = state.get("reason") or ""
            trig = state.get("triggered_by") or "agent"
            restored = " (restored)" if payload.get("restored") else ""
            reason_part = f" — reason: {reason}" if reason else ""
            print(f"\n🚀 {badge}[BOOST ACTIVATED{restored}] -> {model} (by {trig}){reason_part}")

        elif event == "boost_deactivated":
            reason = payload.get("reason", "completed")
            base_model = payload.get("base_model") or ""
            target_part = f" -> {base_model}" if base_model else ""
            print(f"\n🛬 {badge}[BOOST ENDED]{target_part} ({reason})")

        elif event == "subconscious_recall_injected":
            recall = str(payload.get("recall") or "").strip()
            if recall:
                print(f"\n🔮 {badge}[SUBCONSCIOUS RECALL]\n{recall}")

        elif event == "assistant_briefing_injected":
            briefing = str(payload.get("briefing") or "").strip()
            if briefing:
                print(f"\n📋 {badge}[ASSISTANT BRIEFING]\n{briefing}")

        elif event == "worldview_injected":
            wv = str(payload.get("worldview") or "").strip()
            if wv:
                print(f"\n🧭 {badge}[WORLDVIEW / STANCES]\n{wv}")

        elif event == "belief_graph_updated":
            created = len(payload.get("created_ids") or [])
            updated = len(payload.get("updated_ids") or [])
            edges = int(payload.get("edges_upserted") or 0)
            print(
                f"\n🕸️  {badge}[BELIEF GRAPH UPDATED] created={created}, updated={updated}, edges={edges}"
            )

        elif event == "memory_compaction_sweep_completed":
            chunks = payload.get("chunks_compressed", 1)
            rem = payload.get("remaining_tokens", "?")
            m_tag = f" on {payload['model']}" if payload.get("model") else ""
            print(f"\n🗜️  {badge}[MEMORY COMPACTED{m_tag}] chunks={chunks}, remaining_tokens={rem}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract readable monologue from a Thunk JSONL session log")
    parser.add_argument(
        "-t",
        "--thread",
        type=str,
        default=None,
        help="Filter output to a specific thread_id (e.g. social, mind, reader, worker)",
    )
    parser.add_argument("logfile", type=str, help="Path to the session JSONL log file")
    args = parser.parse_args()
    format_log(args.logfile, thread_filter=args.thread)
