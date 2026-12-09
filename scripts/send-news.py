#!./venv/bin/python3
import argparse
import asyncio
import os
import sys

# Ensure the script can import src modules when run from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.config import load_config, set_config_path
from src.utils.news import fetch_exa_news_digest

try:
    import aiomqtt
except ImportError:
    aiomqtt = None


async def _publish_mqtt(
    config: dict,
    content: str,
    mqtt_topic_override: str | None = None,
) -> str:
    if aiomqtt is None:
        raise RuntimeError(
            "aiomqtt not found. Ensure you are running this script within ./venv."
        )
    mqtt_cfg = config.get("mqtt", {}) or {}
    host = mqtt_cfg.get("host", "localhost")
    port = int(mqtt_cfg.get("port", 1883))
    override = (mqtt_topic_override or "").strip()
    topic = override if override else mqtt_cfg.get("inbox_topic", "thunk/agent/inbox")
    async with aiomqtt.Client(hostname=host, port=port) as client:
        await client.publish(topic, payload=content.encode("utf-8"), qos=1, retain=False)
    return topic


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch daily news via Exa Search using the agent's 'prompts/news_topics' note "
            "and publish the digest to the agent's MQTT inbox."
        )
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Path to the agent's TOML configuration file (or set THUNK_CONFIG)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the formatted news digest to stdout without publishing to MQTT",
    )
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=None,
        help="Override [news].lookback_hours freshness window (0 = disable startPublishedDate)",
    )
    parser.add_argument(
        "--results-per-topic",
        type=int,
        default=None,
        help="Override [news].results_per_topic",
    )
    parser.add_argument(
        "--topic",
        action="append",
        default=None,
        help="Ad-hoc news topic query override (repeatable; bypasses notes.db)",
    )
    parser.add_argument(
        "--mqtt-topic",
        type=str,
        default=None,
        help="Override destination MQTT topic (defaults to [mqtt].inbox_topic)",
    )
    args = parser.parse_args()

    if args.config:
        set_config_path(args.config)

    try:
        config = load_config()
    except Exception as exc:
        print(f"Error loading configuration: {exc}", file=sys.stderr)
        return 1

    try:
        digest = fetch_exa_news_digest(
            config,
            topics_override=args.topic,
            lookback_hours_override=args.lookback_hours,
            results_per_topic_override=args.results_per_topic,
        )
    except Exception as exc:
        agent_name = (config.get("agent") or {}).get("name", "agent")
        print(f"Error generating Exa news digest for {agent_name}: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(digest)
        return 0

    try:
        topic = asyncio.run(
            _publish_mqtt(config, digest, mqtt_topic_override=args.mqtt_topic)
        )
        print(f"Successfully sent Exa daily news digest to '{topic}' via MQTT.")
    except Exception as exc:
        print(f"Failed to publish news digest via MQTT: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
