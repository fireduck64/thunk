import asyncio
from datetime import datetime, timedelta
import math
import re
from typing import List, Callable, Dict, Any, Optional, Tuple
from src.components.base import BaseComponent
from src.utils.config import load_config


_DURATION_TOKEN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(d|days?|h|hrs?|hours?|m|mins?|minutes?|s|secs?|seconds?)\b",
    re.IGNORECASE,
)
_TIME_OF_DAY_RE = re.compile(
    r"^(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)
_TOMORROW_TIME_RE = re.compile(
    r"^tomorrow(?:\s+at)?\s+(.+)$",
    re.IGNORECASE,
)
_EPOCH_RE = re.compile(r"^\d{10}(?:\.\d+)?$")

# Guard window for bare HH:MM inputs that recently passed today (protects against
# accidental ~24h sleeps when the agent sees ClockComponent's hour-truncated prompt time).
_RECENT_PAST_TIME_GUARD_SEC = 2 * 3600


def _parse_time_of_day(text: str) -> Optional[Tuple[int, int, int]]:
    m = _TIME_OF_DAY_RE.match(text.strip())
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    ss = int(m.group(3) or 0)
    ampm = (m.group(4) or "").lower()
    if mm > 59 or ss > 59:
        return None
    if ampm:
        if hh < 1 or hh > 12:
            return None
        if ampm == "am":
            hh = 0 if hh == 12 else hh
        else:
            hh = 12 if hh == 12 else hh + 12
    else:
        if hh > 23:
            return None
    return hh, mm, ss


def parse_suspend_until(
    until: Any,
    now: Optional[datetime] = None,
) -> Tuple[Optional[datetime], Optional[float], Optional[str]]:
    """
    Parses an optional `until` wake-up specification against local wall-clock `now`.

    Returns `(target_dt, delay_seconds, immediate_message)`:
    - `(None, None, None)` when `until` is empty (indefinite suspension until next event).
    - `(target_dt, delay_seconds, None)` when valid and in the future.
    - `(None, None, immediate_message)` when invalid or already in the past (caller should
      return `immediate_message` without suspending).
    """
    if until is None:
        return None, None, None
    raw = str(until).strip()
    if not raw or raw.lower() in ("none", "null"):
        return None, None, None

    now_dt = now if now is not None else datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    # 1. Relative durations: "+30m", "30m", "in 2 hours", "1h 30m", "90s", "1.5h from now"
    rel_candidate = raw
    if rel_candidate.startswith("+"):
        rel_candidate = rel_candidate[1:].strip()
    elif re.match(r"^in\s+", rel_candidate, flags=re.IGNORECASE):
        rel_candidate = re.sub(r"^in\s+", "", rel_candidate, count=1, flags=re.IGNORECASE).strip()
    rel_candidate = re.sub(r"\s+from\s+now$", "", rel_candidate, flags=re.IGNORECASE).strip()

    tokens = list(_DURATION_TOKEN_RE.finditer(rel_candidate))
    if tokens:
        # Ensure the entire string consists only of duration tokens + optional separators
        remainder = _DURATION_TOKEN_RE.sub("", rel_candidate)
        remainder = re.sub(r"[\s,]+|\band\b", "", remainder, flags=re.IGNORECASE)
        if remainder == "":
            total_sec = 0.0
            for tok in tokens:
                val = float(tok.group(1))
                unit = tok.group(2).lower()[0]
                if unit == "d":
                    total_sec += val * 86400.0
                elif unit == "h":
                    total_sec += val * 3600.0
                elif unit == "m":
                    total_sec += val * 60.0
                else:
                    total_sec += val
            if not math.isfinite(total_sec) or total_sec <= 0:
                return (
                    None,
                    None,
                    f"Requested wake-up duration '{raw}' must be greater than zero "
                    f"(current time is {now_str}); skipping suspension.",
                )
            target_dt = now_dt + timedelta(seconds=total_sec)
            return target_dt, total_sec, None

    # 2. "tomorrow HH:MM[:SS]"
    m_tom = _TOMORROW_TIME_RE.match(raw)
    if m_tom:
        tod = _parse_time_of_day(m_tom.group(1))
        if tod is not None:
            hh, mm, ss = tod
            target_dt = (now_dt + timedelta(days=1)).replace(
                hour=hh, minute=mm, second=ss, microsecond=0
            )
            delay_sec = (target_dt - now_dt).total_seconds()
            return target_dt, delay_sec, None

    # 3. Bare time-of-day: "17:30", "08:00:00", "5:30pm"
    if ":" in raw and "-" not in raw and "/" not in raw and "T" not in raw.upper():
        tod = _parse_time_of_day(raw)
        if tod is not None:
            hh, mm, ss = tod
            candidate = now_dt.replace(hour=hh, minute=mm, second=ss, microsecond=0)
            if candidate <= now_dt:
                elapsed_sec = (now_dt - candidate).total_seconds()
                if elapsed_sec <= _RECENT_PAST_TIME_GUARD_SEC:
                    tomorrow_str = (candidate + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
                    return (
                        None,
                        None,
                        f"Requested time '{raw}' ({candidate.strftime('%Y-%m-%d %H:%M:%S')}) has already passed today "
                        f"(current time is {now_str}); skipping suspension. Pass an explicit date ('{tomorrow_str}') "
                        f"if you meant tomorrow, or a relative duration like '+30m'.",
                    )
                candidate = candidate + timedelta(days=1)
            delay_sec = (candidate - now_dt).total_seconds()
            return candidate, delay_sec, None

    # 4. Unix epoch seconds (10+ digits)
    if _EPOCH_RE.match(raw):
        epoch_val = float(raw)
        if now_dt.tzinfo is not None:
            target_dt = datetime.fromtimestamp(epoch_val, tz=now_dt.tzinfo)
        else:
            target_dt = datetime.fromtimestamp(epoch_val)
        if target_dt <= now_dt:
            return (
                None,
                None,
                f"Requested wake-up time {target_dt.strftime('%Y-%m-%d %H:%M:%S')} has already passed "
                f"(current time is {now_str}); skipping suspension.",
            )
        return target_dt, (target_dt - now_dt).total_seconds(), None

    # 5. ISO-8601 / "YYYY-MM-DD HH:MM[:SS]"
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is not None:
            if now_dt.tzinfo is not None:
                target_dt = parsed.astimezone(now_dt.tzinfo)
            else:
                target_dt = parsed.astimezone().replace(tzinfo=None)
        else:
            target_dt = parsed
        if target_dt <= now_dt:
            return (
                None,
                None,
                f"Requested wake-up time {target_dt.strftime('%Y-%m-%d %H:%M:%S')} has already passed "
                f"(current time is {now_str}); skipping suspension.",
            )
        return target_dt, (target_dt - now_dt).total_seconds(), None
    except ValueError:
        pass

    return (
        None,
        None,
        f"Invalid 'until' value '{raw}'. Current time is {now_str}. "
        f"Pass a local timestamp ('YYYY-MM-DD HH:MM'), time of day ('HH:MM'), or relative duration "
        f"('+30m', '2h', '90s'), or omit 'until' to wait indefinitely for the next event.",
    )

class SystemComponent(BaseComponent):
    """
    Provides the agent with explicit control over its lifecycle and communication.
    Separates the agent's internal monologue from what the operator actually sees.
    """
    def _is_boost_enabled(self) -> bool:
        agent = getattr(self, "agent", None)
        if agent is not None and hasattr(agent, "boost_enabled"):
            return bool(agent.boost_enabled)
        boost_cfg = load_config().get("boost", {})
        return bool(boost_cfg.get("enabled", bool(boost_cfg)))

    def get_system_prompt_addition(self) -> str:
        prompt = (
            "--- COMMUNICATION & LIFECYCLE ---\n"
            "Your standard text output is your INTERNAL MONOLOGUE (thoughts). Nobody outside can see it.\n"
            "To communicate externally (with the human operator or with peer agents), you MUST use the `send_message` or `react_to_message` tools.\n"
            "If replying to a specific message, set `medium` to match the medium the message arrived on (e.g., 'discord' or 'mqtt'). "
            "On Discord, you can optionally pass `reply_to_message_id` to `send_message` to create a threaded Discord reply to a specific message, "
            "and on both Discord and MQTT you can attach an image or file from any configured library (e.g., `attachment_library='workspace'`, `attachment_path='plot.png'`).\n"
            "On MQTT, you can send direct messages to another agent by setting `medium='mqtt'` and `recipient='<agent_name>'` (e.g., `recipient='wisp'` or `recipient='thunk'`). "
            "Use `list_mqtt_agents` to discover available MQTT agents and their status. Incoming `[Via MQTT | System]` messages are unformatted system broadcasts (clock, daily news); incoming `[Via MQTT | DM from <sender>]` messages are direct messages from another agent.\n"
            "You can also use `react_to_message(message_id, emoji)` with a standard Unicode emoji (e.g., '👍', '🔥', '🤔', '⚡') to react to any Discord message.\n"
            "Messages on Discord are tagged with `[Operator]` for human users or `[APP/Agent]` for peer AI agents.\n"
            "When conversing with another `[APP/Agent]`, engage substantively—exchange ideas, ask sharp questions, or challenge assumptions—but do NOT get stuck in endless polite sign-offs or repetitive agreement loops. Once a conversation reaches a natural conclusion, prefer using `react_to_message` for a lightweight acknowledgment (or simply returning to your own work) without needing the last word. Incoming `[Via Discord | Reaction]` events are informational and do not require a reply.\n"
            "You can use `suspend_until_next_event(until=...)` whenever you want to pause execution—either omitting `until` to sleep until the next external message or event arrives, or passing `until` (e.g., `'2026-12-07 17:30'`, `'08:00'`, or `'+30m'`) to sleep until a specific time or duration (waking early if an event arrives first). Note that the system prompt clock is truncated to the hour, so prefer relative durations like `'+20m'` for short waits."
        )
        if self._is_boost_enabled():
            agent = getattr(self, "agent", None)
            boost_model = getattr(agent, "boost_model", None) or load_config().get("boost", {}).get("model_name", "gemini-4-neon")
            prompt += (
                f"\nIf you notice yourself stuck in a rut, spinning in a tool/debugging loop, or tackling an unusually demanding reasoning problem, "
                f"you can call `activate_boost_mode(reason=..., target_thread='self')` (or `'mind'`, `'social'`, `'all'`) to temporarily switch onto a higher-performance cloud model (`{boost_model}`)."
            )
        return prompt

    def get_tools(self) -> List[Callable]:
        tools: List[Callable] = [
            self.send_message,
            self.list_mqtt_agents,
            self.react_to_message,
            self.suspend_until_next_event,
        ]
        if self._is_boost_enabled():
            tools.append(self.activate_boost_mode)
        return tools

    async def send_message(
        self,
        message: str = "",
        medium: str = "all",
        reply_to_message_id: str = "",
        recipient: str = "",
        attachment_library: str = "",
        attachment_path: str = "",
    ) -> str:
        """
        Sends an external message via 'discord', 'mqtt', or 'all'.
        When medium is 'mqtt', specify 'recipient' (the target agent's name, e.g. 'wisp' or 'thunk').
        When medium is 'discord', optionally provide 'reply_to_message_id' to reply to a specific Discord message ID,
        and optionally provide 'attachment_library' and 'attachment_path' to attach a file or image from a library (e.g. 'workspace' or 'discord_file').
        """
        payload: Dict[str, Any] = {
            "message": message or "",
            "medium": medium,
            "reply_to_message_id": str(reply_to_message_id).strip() if reply_to_message_id else "",
            "recipient": str(recipient).strip() if recipient else "",
            "attachment_library": str(attachment_library).strip() if attachment_library else "",
            "attachment_path": str(attachment_path).strip() if attachment_path else "",
        }
        await self.agent.event_bus.publish("send_to_operator", payload)
        if "error" in payload:
            return f"Error sending message via {medium}: {payload['error']}"
        if "sent_message_id" in payload:
            att_info = f", attached='{payload['attached_file']}'" if payload.get("attached_file") else ""
            return f"Message sent successfully via {medium} (Discord message_id={payload['sent_message_id']}{att_info})."
        if "mqtt_recipient" in payload:
            att_info = f", attached='{payload['attached_file']}'" if payload.get("attached_file") else ""
            return f"Direct message sent successfully via mqtt to '{payload['mqtt_recipient']}' ({payload.get('mqtt_topic')}{att_info})."
        return f"Message sent successfully via {medium}."

    def list_mqtt_agents(self) -> str:
        """
        Lists all known peer agents discovered via MQTT presence (+/agent/presence),
        including their online/offline status and direct-message topic.
        """
        adapter = getattr(self.agent, "mqtt_adapter", None) if hasattr(self, "agent") else None
        if adapter is None:
            return "MQTT adapter is not attached."
        if not adapter.known_agents:
            return "No MQTT agents have announced presence yet."

        lines = ["Known MQTT Agents:"]
        for key in sorted(adapter.known_agents.keys()):
            info = adapter.known_agents[key]
            name = info.get("agent", key)
            status = info.get("status", "unknown")
            dm_topic = info.get("dm_topic", f"{key}/agent/dm")
            lines.append(f"- {name} (recipient='{key}', status={status}, dm_topic='{dm_topic}')")
        return "\n".join(lines)

    async def react_to_message(self, message_id: str, emoji: str) -> str:
        """
        Adds an emoji reaction (e.g., '👍', '🔥', '🤔') to a specific Discord message by its message_id.
        """
        payload: Dict[str, Any] = {
            "message_id": str(message_id).strip(),
            "emoji": emoji.strip()
        }
        await self.agent.event_bus.publish("react_to_message", payload)
        if "error" in payload:
            return f"Error reacting to message {message_id}: {payload['error']}"
        return payload.get("status", f"Reacted with {emoji} to message {message_id}.")

    async def suspend_until_next_event(self, until: str = "") -> str:
        """
        Suspends your execution loop until a new external message or background event arrives,
        or optionally until `until` is reached—whichever comes first.
        `until` is optional: omit it to wait indefinitely for the next event, or pass a local
        timestamp ('YYYY-MM-DD HH:MM[:SS]'), time of day ('HH:MM'), or relative duration ('+30m', '2h', '90s').
        """
        if not self.agent.inbox.empty():
            return "A new external message arrived in your inbox; skipping suspension."

        target_dt, delay_sec, immediate_msg = parse_suspend_until(until)
        if immediate_msg is not None:
            return immediate_msg

        thread_id = getattr(self.agent, "thread_id", "main")
        self.agent.suspended.clear()
        if not self.agent.inbox.empty():
            self.agent.suspended.set()
            return "A new external message arrived in your inbox; skipping suspension."

        if target_dt is None or delay_sec is None:
            print(f"[System:{thread_id}] Agent requested explicit suspension. Waiting for next event...")
            await self.agent.event_bus.publish("agent_suspended", {"agent": self.agent})
            await self.agent.suspended.wait()
            woke_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return f"You were woken up by a new event or message (current time: {woke_str})."

        target_str = target_dt.strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[System:{thread_id}] Agent requested timed suspension until {target_str} "
            f"({delay_sec:.1f}s) or next event..."
        )
        await self.agent.event_bus.publish(
            "agent_suspended",
            {"agent": self.agent, "until": target_str},
        )
        try:
            await asyncio.wait_for(self.agent.suspended.wait(), timeout=delay_sec)
            woke_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return (
                f"You were woken up early by a new event or message at {woke_str} "
                f"(scheduled wake-up was {target_str})."
            )
        except asyncio.TimeoutError:
            woke_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return f"Scheduled wake-up time reached ({woke_str})."

    def _resolve_target_cores(self, target_thread: str) -> tuple[List[Any], str]:
        own_core = getattr(self, "agent", None)
        if own_core is None:
            return [], "Error: SystemComponent is not attached to an AgentCore."

        registry = getattr(own_core, "thread_registry", None)
        if registry is None:
            for comp in getattr(own_core, "components", []) or []:
                reg = getattr(comp, "registry", None)
                if reg is not None and hasattr(reg, "cores"):
                    registry = reg
                    break

        cores_map: Dict[str, Any] = {}
        if registry is not None and getattr(registry, "cores", None):
            cores_map.update(registry.cores)
        own_tid = getattr(own_core, "thread_id", "main") or "main"
        cores_map.setdefault(own_tid, own_core)

        raw_target = (target_thread or "self").strip().lower()
        if raw_target in ("", "self", "this", "current") or raw_target == own_tid.lower():
            return [own_core], ""
        if raw_target in ("all", "*", "both"):
            return list(cores_map.values()), ""

        for tid, core in cores_map.items():
            if tid.lower() == raw_target:
                return [core], ""

        available = ", ".join(sorted(cores_map.keys()))
        return [], (
            f"Error: Unknown target_thread '{target_thread}'. "
            f"Available threads: {available} (or 'self' / 'all')."
        )

    async def activate_boost_mode(
        self,
        reason: str = "",
        target_thread: str = "self",
    ) -> str:
        """
        Temporarily switches this thread (or 'mind', 'social', or 'all') onto the configured
        high-performance boost model (e.g., gemini-4-neon) to break out of a loop, rut, or tough problem.

        Args:
            reason: Brief explanation of why boost mode is needed right now.
            target_thread: Which thread to boost ('self', 'mind', 'social', or 'all'). Defaults to 'self'.
        """
        own_core = getattr(self, "agent", None)
        targets, err = self._resolve_target_cores(target_thread)
        if err:
            return err

        own_tid = getattr(own_core, "thread_id", "main") or "main"
        summaries: List[str] = []
        for core in targets:
            res = core.activate_boost(
                reason=reason,
                triggered_by=f"agent:{own_tid}",
            )
            if not res.get("ok"):
                return f"Error activating Boost Mode on thread '{core.thread_id}': {res.get('error')}"
            summaries.append(res["summary"])
            if core is not own_core:
                await core.resume(f"[System Notice] {res['summary']}")

        return "\n".join(summaries)
