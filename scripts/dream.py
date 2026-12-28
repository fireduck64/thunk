#!./venv/bin/python3
import argparse
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict

# Ensure the script can import src modules when run from anywhere
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.components.dreamer import DreamerComponent
from src.main import _load_shared_tokenizer
from src.utils.config import load_config, set_config_path


def _read_dream_status(config: Dict[str, Any]) -> int:
    agent_name = config.get("agent", {}).get("name", "Agent")
    dream_cfg = config.get("dreamer", {})
    mem_db = config.get("memory", {}).get("db_path")
    notes_db = config.get("notes", {}).get("db_path")

    print(
        f"Agent: {agent_name} | [dreamer] enabled={bool(dream_cfg.get('enabled', False))} "
        f"model={dream_cfg.get('model', 'gemini-4-neon')} "
        f"run_time={dream_cfg.get('run_time', '02:00')} "
        f"thinking_level={dream_cfg.get('thinking_level', 'HIGH')}"
    )

    if mem_db and os.path.exists(mem_db):
        uri = f"{Path(mem_db).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            rows = dict(
                conn.execute(
                    """
                    SELECT key, value FROM memory_settings
                    WHERE key IN (
                        'dreamer_last_run_date',
                        'dreamer_last_max_log_id',
                        'dreamer_pending_social_residue'
                    )
                    """
                ).fetchall()
            )
            max_log = conn.execute("SELECT COALESCE(MAX(id), 0) FROM archival_log").fetchone()[0]
        finally:
            conn.close()

        last_date = rows.get("dreamer_last_run_date") or "(never)"
        last_id = int(rows.get("dreamer_last_max_log_id") or 0)
        pending_raw = (rows.get("dreamer_pending_social_residue") or "").strip()
        pending_desc = "none"
        if pending_raw:
            try:
                p = json.loads(pending_raw)
                pending_desc = f"staged from {p.get('note_key') or p.get('date')} ({len(pending_raw)} bytes)"
            except Exception:
                pending_desc = f"staged ({len(pending_raw)} bytes)"

        print(f"  last_run_date          : {last_date}")
        print(f"  last_max_log_id        : {last_id} (current archival_log MAX(id)={max_log})")
        print(f"  pending_social_residue : {pending_desc}")
    else:
        print(f"  Memory DB not found at '{mem_db}'.")

    if notes_db and os.path.exists(notes_db):
        uri = f"{Path(notes_db).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            dream_notes = conn.execute(
                """
                SELECT key, LENGTH(value), COALESCE(updated_at, '')
                FROM notes
                WHERE LOWER(key) LIKE 'dreams/%'
                ORDER BY key DESC
                LIMIT 10
                """
            ).fetchall()
        finally:
            conn.close()
        if dream_notes:
            print("  Recent dream journal entries (`dreams/*`):")
            for k, size_c, upd in dream_notes:
                ts_part = f" (updated {upd})" if upd else ""
                print(f"    - {k}: {size_c:,} chars{ts_part}")
        else:
            print("  Dream journal entries (`dreams/*`): none yet")
    return 0


async def publish_dream_command(config: Dict[str, Any], force: bool = True) -> None:
    try:
        import aiomqtt
    except ImportError:
        print(
            "Error: aiomqtt not found. Run this script using ./venv/bin/python3 or ./scripts/dream.py.",
            file=sys.stderr,
        )
        sys.exit(1)

    mqtt_cfg = config.get("mqtt", {})
    agent_slug = str(config.get("agent", {}).get("name", "thunk")).strip().lower()
    host = mqtt_cfg.get("host", "localhost")
    port = int(mqtt_cfg.get("port", 1883))
    topic = mqtt_cfg.get("inbox_topic", f"{agent_slug}/agent/inbox")

    payload = {"control": "dream", "force": bool(force)}
    encoded = json.dumps(payload).encode("utf-8")
    async with aiomqtt.Client(hostname=host, port=port) as client:
        await client.publish(topic, payload=encoded, qos=1, retain=False)
    print(f"Published out-of-schedule dream trigger to '{topic}' ({host}:{port}): {json.dumps(payload)}")


async def run_standalone_dream(
    config: Dict[str, Any],
    force: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    _load_shared_tokenizer(config)
    dreamer = DreamerComponent(thread_id="mind", enabled=True)
    res = await dreamer.run_dream_cycle(force=force, dry_run=dry_run)
    return res or {}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Trigger an out-of-schedule Dreamer cycle, dry-run token squeeze, or inspect dream status."
    )
    parser.add_argument("-c", "--config", type=str, help="Path to the agent's config.toml")
    parser.add_argument(
        "--status",
        action="store_true",
        help="Read-only check of Dreamer cursors, staged social residue, and saved dreams/* notes",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only preview of Snapshot A/B selection and 3-pass token squeeze without calling Gemini or writing DBs",
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Execute run_dream_cycle(force=True) directly in this CLI process instead of signaling the live agent via MQTT",
    )
    parser.add_argument(
        "--respect-gates",
        action="store_true",
        help="Run with force=False (honors same-day idempotency and min_new_rows gates)",
    )
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.config:
        set_config_path(args.config)

    config = load_config()
    if args.status:
        return _read_dream_status(config)

    force = not bool(args.respect_gates)
    if args.dry_run or args.standalone:
        res = asyncio.run(run_standalone_dream(config, force=force, dry_run=bool(args.dry_run)))
        print(json.dumps(res, indent=2, default=str))
        return 0 if res.get("status") != "error" else 1

    asyncio.run(publish_dream_command(config, force=force))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
