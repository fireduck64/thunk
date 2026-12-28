import asyncio
from datetime import datetime
import json
import inspect
import re
import sys
import time
import uuid
from openai import AsyncOpenAI
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

from src.core.events import EventBus
from src.core.gemini_client import GeminiOpenAIClientAdapter
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens, extract_chunk_usage, infer_exec_location
from src.components.base import BaseComponent
from src.utils.schema import function_to_schema

class AgentCore:
    def __init__(self, thread_id: str = "main", provider: str = None, model_name: str = None):
        self.config = load_config()
        self.thread_id = (thread_id or "main").strip() or "main"
        agent_cfg = self.config.get("agent", {})
        if "name" not in agent_cfg or not agent_cfg["name"]:
            raise ValueError("AgentCore requires 'name' to be explicitly defined in config under [agent].name")
        self.name = agent_cfg["name"]

        self.event_bus = EventBus()
        self.components: list[BaseComponent] = []

        llm_cfg = self.config.get("llm", {})
        self.provider = (provider or llm_cfg.get("provider", "openai")).strip().lower()
        self.model = (model_name or llm_cfg.get("model_name", "gemma4:31b")).strip()
        self._default_headers = {"X-Agent-ID": f"{self.name}-{self.thread_id}-core"}
        self.client, self.exec_location = self._build_llm_client(
            provider=self.provider,
            section_cfg=llm_cfg,
            default_headers=self._default_headers,
        )

        self.max_output_tokens = int(llm_cfg.get("max_output_tokens", 16384))
        self.base_provider = self.provider
        self.base_model = self.model
        self.base_client = self.client
        self.base_exec_location = self.exec_location
        self.base_max_output_tokens = self.max_output_tokens

        boost_cfg = self.config.get("boost", {})
        self.boost_enabled = bool(boost_cfg.get("enabled", bool(boost_cfg)))
        self.boost_provider = str(boost_cfg.get("provider") or "gemini").strip().lower()
        self.boost_model = str(
            boost_cfg.get("model_name") or boost_cfg.get("model") or "gemini-4-neon"
        ).strip()
        self.boost_default_compactions = int(boost_cfg.get("default_compactions", 3))
        self.boost_default_turns = int(boost_cfg.get("default_turns", 75))
        self.boost_max_output_tokens = int(
            boost_cfg.get("max_output_tokens", self.max_output_tokens)
        )
        self._boost_client = None
        self._boost_exec_location = None
        self.boost_state: dict | None = None
        self._boost_seq: int = 0
        self.thread_registry = None

        self.event_bus.subscribe(
            "memory_compaction_sweep_completed", self._on_memory_compaction_sweep_completed
        )
        self.min_turn_interval_sec = float(llm_cfg.get("min_turn_interval_sec", 0.0))
        self.max_retries = int(llm_cfg.get("max_retries", 5))
        self.retry_base_delay = float(llm_cfg.get("retry_base_delay", 2.0))
        self.debug_stream = self.config.get("debug", {}).get("stream_output", False)
        self.last_finish_reason = None
        self.last_ttft_ms = None
        self.last_usage = None
        self.last_reasoning = None
        self.last_agent_turn_prompt_tokens = 0
        self._bg_event_tasks: set = set()
        self.consecutive_no_tool_turns = 0
        self.consecutive_length_truncations = 0
        default_max_no_tool = 2 if self.thread_id == "social" else 3
        self.max_no_tool_turns = int(
            agent_cfg.get(
                "max_no_tool_turns",
                llm_cfg.get("max_no_tool_turns", default_max_no_tool),
            )
        )
        
        # State
        self.messages = []
        self.tools = []
        self.tool_map = {}
        
        # Concurrency / Lifecycle
        self.suspended = asyncio.Event()
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.pending_tool_images: list[str] = []

    def _build_llm_client(
        self, provider: str, section_cfg: dict, default_headers: dict
    ) -> tuple[object, str]:
        prov = (provider or "openai").strip().lower()
        llm_cfg = self.config.get("llm", {})
        if prov == "gemini":
            gemini_key = (
                section_cfg.get("gemini_api_key")
                or section_cfg.get("api_key")
                or self.config.get("oracle", {}).get("gemini_api_key")
                or llm_cfg.get("gemini_api_key")
                or llm_cfg.get("api_key")
            )
            client = GeminiOpenAIClientAdapter(
                api_key=gemini_key,
                default_headers=default_headers,
            )
            return client, "cloud"

        # Initialize OpenAI Client (Compatible with standard endpoints and Ollama)
        # We disable the local client timeout entirely (timeout=None)
        # and rely on the streaming keep-alive to bypass Nginx timeouts.
        api_url = section_cfg.get("api_url") or llm_cfg["api_url"]
        api_key = (
            section_cfg["api_key"]
            if "api_key" in section_cfg and section_cfg["api_key"] is not None
            else llm_cfg["api_key"]
        )
        client = AsyncOpenAI(
            base_url=api_url,
            api_key=api_key,
            default_headers=default_headers,
            timeout=None,
        )
        return client, infer_exec_location(api_url)

    @property
    def is_boosted(self) -> bool:
        return bool(self.boost_state and self.boost_state.get("active"))

    @staticmethod
    def format_boost_budget(state: dict | None) -> str:
        if not state or not state.get("active"):
            return "inactive"
        rem_comp = int(state.get("remaining_compactions") or 0)
        rem_turns = int(state.get("remaining_turns") or 0)
        parts = []
        if rem_comp > 0:
            parts.append(f"{rem_comp} compaction(s)")
        if rem_turns > 0:
            parts.append(f"{rem_turns} turn(s)")
        return " or ".join(parts) if parts else "until deactivated"

    def _ensure_boost_client(self) -> None:
        if self._boost_client is not None:
            if not self._boost_exec_location:
                self._boost_exec_location = (
                    "cloud"
                    if self.boost_provider == "gemini"
                    else infer_exec_location(
                        self.config.get("boost", {}).get("api_url")
                        or self.config.get("llm", {}).get("api_url")
                    )
                )
            return
        boost_cfg = self.config.get("boost", {})
        self._boost_client, self._boost_exec_location = self._build_llm_client(
            provider=self.boost_provider,
            section_cfg=boost_cfg,
            default_headers=self._default_headers,
        )

    def _schedule_event_publish(self, event_name: str, payload: dict) -> None:
        """Schedules an async EventBus publish from a synchronous lifecycle method when a loop is running."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.event_bus.publish(event_name, payload))
        self._bg_event_tasks.add(task)
        task.add_done_callback(self._bg_event_tasks.discard)

    def _persist_boost_state(self) -> None:
        for comp in self.components:
            save_fn = getattr(comp, "save_boost_state", None)
            if callable(save_fn):
                try:
                    save_fn(self.boost_state)
                except Exception as e:
                    print(f"[Boost Warning:{self.thread_id}] Failed to persist boost state: {e}")
                break

    def activate_boost(
        self,
        compactions: int | None = None,
        turns: int | None = None,
        reason: str = "",
        triggered_by: str = "agent",
    ) -> dict:
        """
        Switches this AgentCore thread onto the configured [boost] provider and model
        until `remaining_compactions` or `remaining_turns` reaches 0.
        """
        if not self.boost_enabled:
            return {
                "ok": False,
                "error": "Boost mode is disabled (enable [boost] in config.toml).",
            }

        if compactions is None and turns is None:
            rem_comp = max(0, int(self.boost_default_compactions))
            rem_turns = max(0, int(self.boost_default_turns))
        else:
            rem_comp = max(0, int(compactions)) if compactions is not None else 0
            rem_turns = max(0, int(turns)) if turns is not None else 0

        if rem_comp <= 0 and rem_turns <= 0:
            return {
                "ok": False,
                "error": "Boost duration must specify at least 1 compaction or 1 turn.",
            }

        try:
            self._ensure_boost_client()
        except Exception as e:
            return {
                "ok": False,
                "error": f"Failed to initialize boost client ({self.boost_provider}/{self.boost_model}): {e}",
            }

        if not self.is_boosted:
            self.base_provider = self.provider
            self.base_model = self.model
            self.base_client = self.client
            self.base_exec_location = self.exec_location
            self.base_max_output_tokens = self.max_output_tokens

        self.provider = self.boost_provider
        self.model = self.boost_model
        self.client = self._boost_client
        self.exec_location = self._boost_exec_location
        self.max_output_tokens = self.boost_max_output_tokens

        self._boost_seq += 1
        self.boost_state = {
            "active": True,
            "provider": self.boost_provider,
            "model": self.boost_model,
            "remaining_compactions": rem_comp,
            "remaining_turns": rem_turns,
            "compactions_completed": 0,
            "turns_completed": 0,
            "reason": (reason or "").strip(),
            "triggered_by": (triggered_by or "agent").strip(),
            "activated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._persist_boost_state()

        budget_str = self.format_boost_budget(self.boost_state)
        reason_suffix = f" Reason: {self.boost_state['reason']}" if self.boost_state["reason"] else ""
        summary = (
            f"Boost Mode ACTIVATED on thread '{self.thread_id}' -> {self.model} "
            f"(provider: {self.provider}, budget: {budget_str}, triggered_by: {self.boost_state['triggered_by']})."
            f"{reason_suffix}"
        )
        print(f"[Boost:{self.thread_id}] {summary}", flush=True)
        self._schedule_event_publish(
            "boost_activated",
            {
                "thread_id": self.thread_id,
                "model": self.model,
                "provider": self.provider,
                "base_model": self.base_model,
                "restored": False,
                "state": dict(self.boost_state),
            },
        )
        return {"ok": True, "state": dict(self.boost_state), "summary": summary}

    def restore_boost_state(self, saved_state: dict) -> bool:
        """Restores persisted boost state during startup if [boost] is enabled and remaining budget > 0."""
        if not self.boost_enabled or not isinstance(saved_state, dict) or not saved_state.get("active"):
            return False
        rem_comp = max(0, int(saved_state.get("remaining_compactions") or 0))
        rem_turns = max(0, int(saved_state.get("remaining_turns") or 0))
        if rem_comp <= 0 and rem_turns <= 0:
            self._persist_boost_state()
            return False

        try:
            self._ensure_boost_client()
        except Exception as e:
            print(f"[Boost Warning:{self.thread_id}] Could not restore boost client on startup: {e}")
            return False

        self.provider = self.boost_provider
        self.model = self.boost_model
        self.client = self._boost_client
        self.exec_location = self._boost_exec_location
        self.max_output_tokens = self.boost_max_output_tokens
        self._boost_seq += 1
        self.boost_state = {
            "active": True,
            "provider": self.boost_provider,
            "model": self.boost_model,
            "remaining_compactions": rem_comp,
            "remaining_turns": rem_turns,
            "compactions_completed": int(saved_state.get("compactions_completed") or 0),
            "turns_completed": int(saved_state.get("turns_completed") or 0),
            "reason": str(saved_state.get("reason") or ""),
            "triggered_by": str(saved_state.get("triggered_by") or "restored"),
            "activated_at": str(
                saved_state.get("activated_at") or datetime.now().isoformat(timespec="seconds")
            ),
        }
        print(
            f"[Boost:{self.thread_id}] Restored active Boost Mode -> {self.model} "
            f"(remaining: {self.format_boost_budget(self.boost_state)}).",
            flush=True,
        )
        self._schedule_event_publish(
            "boost_activated",
            {
                "thread_id": self.thread_id,
                "model": self.model,
                "provider": self.provider,
                "base_model": self.base_model,
                "restored": True,
                "state": dict(self.boost_state),
            },
        )
        return True

    async def deactivate_boost(self, reason: str = "completed", append_notice: bool = True) -> dict:
        """Restores this AgentCore thread back to its configured base provider and model."""
        was_boosted = self.is_boosted
        prev_model = self.model
        prev_state = dict(self.boost_state) if self.boost_state else {}

        self.provider = self.base_provider
        self.model = self.base_model
        self.client = self.base_client
        self.exec_location = self.base_exec_location
        self.max_output_tokens = self.base_max_output_tokens
        self.boost_state = None
        self._persist_boost_state()

        if not was_boosted:
            return {
                "ok": True,
                "was_boosted": False,
                "summary": f"Thread '{self.thread_id}' is already running on base model '{self.model}'.",
            }

        summary = (
            f"Boost Mode ended on thread '{self.thread_id}' ({reason}; completed "
            f"{prev_state.get('turns_completed', 0)} turn(s) and "
            f"{prev_state.get('compactions_completed', 0)} compaction(s) on {prev_model}). "
            f"Returned to base model: {self.model} (provider: {self.provider})."
        )
        print(f"[Boost:{self.thread_id}] {summary}", flush=True)
        if append_notice and self.messages:
            await self.add_message("system", f"[System Notice] {summary}")
        await self.event_bus.publish(
            "boost_deactivated",
            {
                "agent": self,
                "thread_id": self.thread_id,
                "reason": reason,
                "boost_model": prev_model,
                "base_model": self.model,
                "base_provider": self.provider,
                "previous_state": prev_state,
            },
        )
        return {"ok": True, "was_boosted": True, "summary": summary}

    async def _on_memory_compaction_sweep_completed(self, event_name: str, payload: dict) -> None:
        if not self.is_boosted or not self.boost_state:
            return
        self.boost_state["compactions_completed"] = int(self.boost_state.get("compactions_completed") or 0) + 1
        rem_comp = int(self.boost_state.get("remaining_compactions") or 0)
        if rem_comp > 0:
            rem_comp -= 1
            self.boost_state["remaining_compactions"] = rem_comp
            if rem_comp <= 0:
                await self.deactivate_boost(reason="compaction budget reached", append_notice=True)
                return
        self._persist_boost_state()

    async def _record_boost_turn_completed(self, expected_seq: int | None = None) -> None:
        if not self.is_boosted or not self.boost_state:
            return
        if expected_seq is not None and self._boost_seq != expected_seq:
            return
        self.boost_state["turns_completed"] = int(self.boost_state.get("turns_completed") or 0) + 1
        rem_turns = int(self.boost_state.get("remaining_turns") or 0)
        if rem_turns > 0:
            rem_turns -= 1
            self.boost_state["remaining_turns"] = rem_turns
            if rem_turns <= 0:
                await self.deactivate_boost(reason="turn budget reached", append_notice=True)
                return
        self._persist_boost_state()

    def register_component(self, component: BaseComponent):
        """Attaches a component to the agent."""
        subconscious_types = {"SubconsciousRecallComponent", "SpreadingActivationComponent"}
        robot_types = {"RobotComponent", "RoboctlComponent"}
        comp_name = component.__class__.__name__
        if comp_name in subconscious_types:
            for existing in self.components:
                if existing.__class__.__name__ in subconscious_types:
                    raise ValueError(
                        f"Cannot register {comp_name}: {existing.__class__.__name__} is already registered. "
                        "SubconsciousRecallComponent and SpreadingActivationComponent are mutually exclusive."
                    )
        if comp_name in robot_types:
            for existing in self.components:
                if existing.__class__.__name__ in robot_types:
                    raise ValueError(
                        f"Cannot register {comp_name}: {existing.__class__.__name__} is already registered. "
                        "RobotComponent and RoboctlComponent are mutually exclusive."
                    )

        component.agent = self
        self.components.append(component)
        # Bind the component to the event bus
        self.event_bus.subscribe("agent_started", component.on_event)
        self.event_bus.subscribe("tool_executed", component.on_event)
        self.event_bus.subscribe("message_added", component.on_event)
        self.event_bus.subscribe("before_user_message_added", component.on_event)
        self.event_bus.subscribe("context_window_check", component.on_event)
        self.event_bus.subscribe("before_llm_call", component.on_event)
        self.event_bus.subscribe("after_llm_call", component.on_event)
        self.event_bus.subscribe("agent_suspended", component.on_event)
        self.event_bus.subscribe("messages_evicted", component.on_event)
        self.event_bus.subscribe("memory_compaction_sweep_completed", component.on_event)
        self.event_bus.subscribe("boost_activated", component.on_event)
        self.event_bus.subscribe("boost_deactivated", component.on_event)
        self.event_bus.subscribe("subconscious_recall_injected", component.on_event)
        self.event_bus.subscribe("assistant_briefing_injected", component.on_event)
        self.event_bus.subscribe("worldview_injected", component.on_event)
        self.event_bus.subscribe("assistant_notes_updated", component.on_event)
        self.event_bus.subscribe("assistant_note_compacted", component.on_event)

    def _build_system_prompt(self) -> str:
        """Aggregates all component system instructions."""
        prompt = f"You are {self.name}, an autonomous, long-running AI agent.\n\n"
        for comp in self.components:
            addition = comp.get_system_prompt_addition()
            if addition:
                prompt += f"{addition}\n\n"
        return prompt

    def _build_tools(self):
        """Gathers all tools from components and builds their schemas."""
        self.tools = []
        self.tool_map = {}
        
        for comp in self.components:
            for func in comp.get_tools():
                schema = function_to_schema(func)
                self.tools.append(schema)
                self.tool_map[func.__name__] = func

    @staticmethod
    def _extract_tc_tuple(tc: dict | object) -> tuple[str, str, str]:
        if isinstance(tc, dict):
            tc_id = str(tc.get("id") or "")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or tc.get("name") or "tool")
            args = str(fn.get("arguments") if "function" in tc else tc.get("arguments") or "{}")
        else:
            tc_id = str(getattr(tc, "id", "") or "")
            fn = getattr(tc, "function", None)
            name = str(getattr(fn, "name", "tool") if fn else "tool")
            args = str(getattr(fn, "arguments", "{}") if fn else "{}")
        return tc_id, name, args

    @classmethod
    def normalize_wire_messages(cls, raw_messages: list[dict]) -> list[dict]:
        """
        Normalizes working memory messages into a clean, strictly ordered wire format
        for both OpenAI/Ollama and Gemini:
        1. Expands transient `_images` into image_url content parts and strips private `_*` keys.
        2. Converts mid-conversation `system` notices into `user` context blocks.
        3. Guarantees every `assistant (tool_calls)` turn has a complete, ordered sequence of
           matching `role='tool'` results (synthesizing results for any tool calls interrupted
           by shutdown/restart, such as `suspend_until_next_event`), and converts any legacy
           orphaned `role='tool'` rows into `role='user'` blocks.
        4. Guarantees the first turn after `system` is `role='user'` and prevents
           consecutive `assistant` turns without an intervening `user` or `tool` turn.
        """
        if not raw_messages:
            return []

        def _format_tool_or_user_msg(msg_dict: dict, default_role: str = "user") -> dict:
            out = {k: v for k, v in msg_dict.items() if not k.startswith("_")}
            out["role"] = msg_dict.get("role", default_role)
            imgs = msg_dict.get("_images")
            if imgs:
                parts = [{"type": "text", "text": str(msg_dict.get("content") or "")}]
                for img_url in imgs:
                    parts.append({"type": "image_url", "image_url": {"url": img_url}})
                out["content"] = parts
            return out

        wire_messages: list[dict] = []
        consumed_tool_indices: set[int] = set()

        for idx, msg in enumerate(raw_messages):
            if idx in consumed_tool_indices:
                continue

            role = msg.get("role", "user")
            content = msg.get("content")
            images = msg.get("_images")

            # 1. Keep primary system prompt at index 0; convert mid-stream system notices to user turns
            if role == "system":
                if idx == 0 and not wire_messages:
                    wire_messages.append({"role": "system", "content": content or ""})
                elif content and str(content).strip():
                    text_val = str(content).strip()
                    if not text_val.startswith("[System Notice]"):
                        text_val = f"[System Notice]\n{text_val}"
                    wire_messages.append({"role": "user", "content": text_val})
                continue

            # 2. Assistant turn
            if role == "assistant":
                out_msg = {
                    k: v
                    for k, v in msg.items()
                    if not k.startswith("_") and k not in ("reasoning", "model")
                }

                # Guarantee every assistant turn follows a user or tool turn
                has_non_system = any(m.get("role") != "system" for m in wire_messages)
                if not has_non_system:
                    wire_messages.append({"role": "user", "content": "[Continuing from Core Summary]"})
                elif wire_messages[-1].get("role") == "assistant":
                    wire_messages.append({"role": "user", "content": "[Continue]"})

                wire_messages.append(out_msg)

                tcs = msg.get("tool_calls") or []
                if tcs:
                    # Collect contiguous role='tool' messages immediately following this assistant turn
                    following_tools_by_id: dict[str, tuple[int, dict]] = {}
                    look = idx + 1
                    while look < len(raw_messages) and raw_messages[look].get("role") == "tool":
                        tid = str(raw_messages[look].get("tool_call_id") or "")
                        if tid and tid not in following_tools_by_id:
                            following_tools_by_id[tid] = (look, raw_messages[look])
                        look += 1

                    for tc in tcs:
                        tc_id, tc_name, _ = cls._extract_tc_tuple(tc)
                        if tc_id and tc_id in following_tools_by_id:
                            t_idx, t_msg = following_tools_by_id[tc_id]
                            consumed_tool_indices.add(t_idx)
                            wire_messages.append(_format_tool_or_user_msg(t_msg, default_role="tool"))
                        else:
                            synth_text = (
                                "You were woken up by a new event or message."
                                if tc_name == "suspend_until_next_event"
                                else "[Tool execution interrupted by session restart.]"
                            )
                            wire_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc_id or f"synth_tc_{idx}",
                                    "name": tc_name,
                                    "content": synth_text,
                                }
                            )
                continue

            # 3. Orphaned tool result turn (not paired with a preceding assistant tool_calls turn)
            if role == "tool":
                fn_name = str(msg.get("name") or "tool")
                fallback_text = f"[Tool Result from {fn_name}]:\n{content or ''}"
                if images:
                    content_parts = [{"type": "text", "text": fallback_text}]
                    for img_url in images:
                        content_parts.append({"type": "image_url", "image_url": {"url": img_url}})
                    wire_messages.append({"role": "user", "content": content_parts})
                else:
                    wire_messages.append({"role": "user", "content": fallback_text})
                continue

            # 4. Standard user turn
            wire_messages.append(_format_tool_or_user_msg(msg, default_role="user"))

        return wire_messages

    def _prepare_llm_messages(self) -> list[dict]:
        """Builds the normalized wire-format messages list for the LLM."""
        return self.normalize_wire_messages(self.messages)

    def _clear_ephemeral_images(self) -> None:
        """Strips transient base64 `_images`, transient presence footers, transient recall blocks, transient worldview blocks, and transient assistant briefings from working memory after they have been sent to the LLM once."""
        for idx in range(len(self.messages) - 1, -1, -1):
            if (
                self.messages[idx].get("_transient_presence")
                or self.messages[idx].get("_transient_recall")
                or self.messages[idx].get("_transient_briefing")
                or self.messages[idx].get("_transient_worldview")
            ):
                del self.messages[idx]
            else:
                self.messages[idx].pop("_images", None)

    def rebuild_system_prompt(self):
        """Rebuilds the system prompt (Index 0 of messages) using all current component states."""
        system_prompt = self._build_system_prompt()
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = system_prompt
            
    async def _append_message(self, message: dict, publish_event: bool = True):
        """Internal helper to safely append a message and notify the event bus."""
        self.messages.append(message)
        if publish_event:
            await self.event_bus.publish("message_added", {"message": message})

    async def add_message(self, role: str, content: str, publish_event: bool = True):
        """Adds a message to the agent's working memory context."""
        await self._append_message({"role": role, "content": content}, publish_event)

    async def execute_tool(self, name: str, args_str: str) -> str:
        """Safely executes a Python tool function and returns the string result."""
        with MetricSpan(
            operation="tool_call",
            agent=self.name,
            thread=self.thread_id,
            component="core",
            type=name,
        ) as span:
            span.inc("request_bytes", len((args_str or "").encode("utf-8")))
            if name not in self.tool_map:
                span.fail()
                err = f"Error: Tool '{name}' not found."
                span.inc("response_bytes", len(err.encode("utf-8")))
                return err
                
            args = {}
            valid_params = []
            try:
                args = json.loads(args_str) if args_str else {}
                if not isinstance(args, dict):
                    args = {}
                func = self.tool_map[name]
                
                sig = inspect.signature(func)
                accepts_var_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                valid_params = [
                    p.name
                    for p in sig.parameters.values()
                    if p.name != "self"
                    and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                ]
                normalized_args = dict(args)

                # Normalize common path, message, and chunk/page parameter aliases
                alias_map = {
                    "path": ("filepath", "file_path", "filename", "subdir", "video"),
                    "filepath": ("path", "file_path", "filename", "video"),
                    "subdir": ("path", "filepath", "file_path"),
                    "dest_path": ("dest", "destination", "target_path", "output_path"),
                    "chunk": ("page_number", "page"),
                    "page": ("chunk", "page_number"),
                    "message": ("msg", "text"),
                    "target_thread": ("thread", "thread_id", "target"),
                    "until": ("wake_at", "wake_time", "resume_at", "duration"),
                    "action": ("command", "endpoint", "op", "operation"),
                    "topic": ("section", "category"),
                    "timestamp": ("ts", "time", "at"),
                    "camera": ("camera_name", "camera_id", "cam"),
                }
                for target_param, aliases in alias_map.items():
                    if target_param in valid_params and target_param not in normalized_args:
                        for alias in aliases:
                            if alias in normalized_args:
                                normalized_args[target_param] = (
                                    normalized_args.pop(alias) if accepts_var_kwargs else normalized_args[alias]
                                )
                                break

                # Filter out any hallucinated arguments not in the function signature
                # (unless the tool explicitly accepts **kwargs, e.g. a dispatcher tool)
                if accepts_var_kwargs:
                    safe_args = dict(normalized_args)
                else:
                    safe_args = {k: v for k, v in normalized_args.items() if k in valid_params}
                
                # If the tool is an async function, await it, otherwise just call it.
                if asyncio.iscoroutinefunction(func):
                    result = await func(**safe_args)
                else:
                    result = func(**safe_args)
                    
                await self.event_bus.publish("tool_executed", {"name": name, "args": safe_args, "result": result})
                res_str = str(result)
                span.inc("response_bytes", len(res_str.encode("utf-8")))
                return res_str
                
            except TypeError as e:
                span.fail()
                err = (
                    f"Error executing tool '{name}': {str(e)} "
                    f"(received args: {list(args.keys())}, expected params: {valid_params})"
                )
                span.inc("response_bytes", len(err.encode("utf-8")))
                return err
            except Exception as e:
                span.fail()
                err = f"Error executing tool '{name}': {str(e)}"
                span.inc("response_bytes", len(err.encode("utf-8")))
                return err

    async def _accumulate_stream(self, stream) -> ChatCompletionMessage:
        """
        Consumes an OpenAI async stream chunk-by-chunk to prevent proxy timeouts,
        then reconstructs and returns the final parsed ChatCompletionMessage
        (preserving separate reasoning/thinking text when emitted by the model).
        """
        content = ""
        reasoning = ""
        tool_calls_dict = {}
        finish_reason = None
        t0 = time.perf_counter()
        ttft_ms = None
        usage_dict = None
        streamed_reasoning = False
        streamed_content = False
        
        async for chunk in stream:
            parsed_usage = extract_chunk_usage(chunk, prev_usage=usage_dict)
            if parsed_usage is not None:
                usage_dict = parsed_usage

            if not chunk.choices:
                continue
                
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

            delta = chunk.choices[0].delta

            delta_reasoning = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "reasoning", None)
            )
            if not delta_reasoning:
                extra = getattr(delta, "model_extra", None)
                if isinstance(extra, dict):
                    delta_reasoning = extra.get("reasoning_content") or extra.get("reasoning")
            if delta_reasoning:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                reasoning_chunk = str(delta_reasoning)
                reasoning += reasoning_chunk
                if self.debug_stream:
                    if not streamed_reasoning:
                        print(f"\n[Thinking:{self.thread_id}] ", end="", flush=True)
                        streamed_reasoning = True
                    print(reasoning_chunk, end="", flush=True)
            
            if delta.content:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                content += delta.content
                if self.debug_stream:
                    if streamed_reasoning and not streamed_content:
                        print(f"\n[Monologue:{self.thread_id}] ", end="", flush=True)
                    streamed_content = True
                    print(delta.content, end="", flush=True)
                
            if delta.tool_calls:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_dict:
                        tool_calls_dict[idx] = {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": ""},
                            "thought_signature": getattr(tc, "thought_signature", None),
                        }
                    if getattr(tc, "thought_signature", None) and not tool_calls_dict[idx].get("thought_signature"):
                        tool_calls_dict[idx]["thought_signature"] = getattr(tc, "thought_signature", None)
                    if tc.function.arguments:
                        tool_calls_dict[idx]["function"]["arguments"] += tc.function.arguments

        # Fallback: if a model emitted leading inline <think>...</think> tags inside content
        # instead of a separate delta.reasoning / delta.reasoning_content field, split it cleanly.
        if not reasoning and content:
            m_think = re.match(r"^\s*<think>(.*?)</think>\s*(.*)$", content, flags=re.DOTALL | re.IGNORECASE)
            if m_think:
                extracted_thought = m_think.group(1).strip()
                if extracted_thought:
                    reasoning = extracted_thought
                content = m_think.group(2)

        clean_reasoning = reasoning.strip() or None
        self.last_finish_reason = finish_reason
        self.last_ttft_ms = ttft_ms
        self.last_usage = usage_dict
        self.last_reasoning = clean_reasoning

        tool_calls = []
        if tool_calls_dict:
            # Sort by index to ensure order is preserved
            for idx in sorted(tool_calls_dict.keys()):
                tc_data = tool_calls_dict[idx]
                if finish_reason == "length":
                    # Discard truncated tool calls with incomplete JSON arguments
                    try:
                        if not tc_data["function"]["name"]:
                            continue
                        json.loads(tc_data["function"]["arguments"] or "{}")
                    except Exception:
                        print(f"\n[Core Warning] Dropping truncated tool call '{tc_data['function']['name']}' due to max_output_tokens limit.")
                        continue
                tc_obj = ChatCompletionMessageToolCall(
                    id=tc_data["id"],
                    type="function",
                    function=Function(
                        name=tc_data["function"]["name"], 
                        arguments=tc_data["function"]["arguments"]
                    )
                )
                if tc_data.get("thought_signature"):
                    tc_obj._thought_signature = tc_data["thought_signature"]
                tool_calls.append(tc_obj)

        if self.debug_stream and (streamed_reasoning or streamed_content):
            print(flush=True) # Print a final newline after the stream finishes

        if not tool_calls and content and "[Called tool " in content:
            content, recovered_tcs = self._recover_text_tool_calls(content)
            if recovered_tcs:
                tool_calls = recovered_tcs

        msg_kwargs: dict = {
            "role": "assistant",
            "content": content if content else None,
            "tool_calls": tool_calls if tool_calls else None,
        }
        if clean_reasoning:
            msg_kwargs["reasoning_content"] = clean_reasoning
        return ChatCompletionMessage(**msg_kwargs)

    def _recover_text_tool_calls(self, content: str) -> tuple[str, list[ChatCompletionMessageToolCall]]:
        """
        Safety net: if a model emits literal `[Called tool <name>(<json_args>)]` in its text content
        instead of a structured tool call, parse and promote matching tool invocations into real
        ChatCompletionMessageToolCall objects and strip them from `content`.
        """
        marker = "[Called tool "
        recovered: list[ChatCompletionMessageToolCall] = []
        spans_to_remove: list[tuple[int, int]] = []
        pos = 0
        n = len(content)

        while True:
            start = content.find(marker, pos)
            if start == -1:
                break
            paren_open = content.find("(", start + len(marker))
            if paren_open == -1:
                pos = start + len(marker)
                continue
            fn_name = content[start + len(marker) : paren_open].strip()
            if not fn_name or (self.tool_map and fn_name not in self.tool_map):
                pos = paren_open + 1
                continue

            # Scan forward for balanced JSON object inside `(...)` followed by `]`
            depth = 0
            in_str = False
            escape = False
            end_span = -1
            args_str = None
            for i in range(paren_open + 1, n):
                ch = content[i]
                if escape:
                    escape = False
                    continue
                if ch == "\\":
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and i + 2 <= n and content[i + 1 : i + 3] == ")]":
                        candidate = content[paren_open + 1 : i + 1].strip()
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                args_str = candidate
                                end_span = i + 3
                                break
                        except Exception:
                            pass
                elif depth == 0 and ch == ")" and i + 1 < n and content[i + 1] == "]":
                    candidate = content[paren_open + 1 : i].strip() or "{}"
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            args_str = candidate
                            end_span = i + 2
                            break
                    except Exception:
                        pass

            if end_span != -1 and args_str is not None:
                recovered.append(
                    ChatCompletionMessageToolCall(
                        id=f"recovered_tc_{uuid.uuid4().hex[:10]}",
                        type="function",
                        function=Function(name=fn_name, arguments=args_str),
                    )
                )
                spans_to_remove.append((start, end_span))
                pos = end_span
            else:
                pos = paren_open + 1

        if not recovered:
            return content, []

        cleaned_parts: list[str] = []
        last_idx = 0
        for s, e in spans_to_remove:
            cleaned_parts.append(content[last_idx:s])
            last_idx = e
        cleaned_parts.append(content[last_idx:])
        cleaned_content = "".join(cleaned_parts).strip()
        return cleaned_content, recovered

    async def _call_llm_with_retries(self, wire_messages: list[dict]) -> ChatCompletionMessage:
        """
        Calls the configured LLM with exponential backoff up to self.max_retries.
        Records metrics via MetricSpan and exits the process (sys.exit(1)) if all attempts fail.
        """
        exec_loc = getattr(self, "exec_location", None) or infer_exec_location(
            self.config.get("llm", {}).get("api_url")
        )
        with MetricSpan(
            operation="llm_call",
            agent=self.name,
            thread=self.thread_id,
            component="core",
            type="agent_turn",
            model=self.model,
            exec_location=exec_loc,
        ) as llm_span:
            req_bytes = len(json.dumps(wire_messages, default=str).encode("utf-8"))
            llm_span.inc("request_messages", len(wire_messages))
            llm_span.inc("request_bytes", req_bytes)

            message = None
            for attempt in range(self.max_retries):
                try:
                    with llm_span.subtimer("llm_call_ms"):
                        response_stream = await self.client.chat.completions.create(
                            model=self.model,
                            messages=wire_messages,
                            tools=self.tools if self.tools else None,
                            tool_choice="auto" if self.tools else "none",
                            max_tokens=self.max_output_tokens,
                            stream=True,
                            stream_options={"include_usage": True},
                        )
                        message = await self._accumulate_stream(response_stream)
                    break
                except Exception as e:
                    print(
                        f"[Core ERROR] LLM call attempt {attempt + 1}/{self.max_retries} failed: {e}",
                        flush=True,
                    )
                    if attempt + 1 < self.max_retries:
                        llm_span.inc("retries", 1)
                        delay = self.retry_base_delay * (2 ** attempt)
                        if delay > 0:
                            await asyncio.sleep(delay)

            if message is None:
                llm_span.fail()
                llm_span.set_field("finish_reason", "error")
                llm_span.finish()
                print(
                    f"[Core FATAL] All {self.max_retries} LLM call attempts failed. Exiting process.",
                    flush=True,
                )
                sys.exit(1)

            if self.last_ttft_ms is not None:
                llm_span.add_timer("ttft_ms", self.last_ttft_ms)

            usage = self.last_usage or {}
            req_tok = usage.get("prompt_tokens")
            if req_tok is not None:
                self.last_agent_turn_prompt_tokens = int(req_tok)
            if req_tok is None:
                req_tok = count_tokens(wire_messages, agent=self)
            reasoning_text = (
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
                or self.last_reasoning
                or ""
            )
            resp_text_for_tok = (
                (str(reasoning_text) if reasoning_text else "")
                + (message.content or "")
                + (str(message.tool_calls) if message.tool_calls else "")
            )
            resp_tok = usage.get("completion_tokens")
            if resp_tok is None:
                resp_tok = count_tokens(resp_text_for_tok, agent=self)

            llm_span.inc("request_tokens", req_tok)
            llm_span.inc("response_tokens", resp_tok)
            if usage.get("cached_tokens") is not None:
                llm_span.inc("cached_tokens", int(usage["cached_tokens"]))
            if usage.get("thinking_tokens") is not None:
                llm_span.inc("thinking_tokens", int(usage["thinking_tokens"]))
            elif reasoning_text:
                llm_span.inc("thinking_tokens", count_tokens(str(reasoning_text), agent=self))
            llm_span.inc("response_bytes", len(resp_text_for_tok.encode("utf-8")))
            llm_span.inc("tool_calls", len(message.tool_calls or []))
            llm_span.set_field("finish_reason", self.last_finish_reason or "stop")
            return message

    def _strip_transient_nudges(self) -> None:
        """Removes any transient no-tool / length truncation nudge messages from working memory."""
        self.messages = [
            m for m in self.messages if not (isinstance(m, dict) and m.get("_transient_nudge"))
        ]

    async def _trip_circuit_breaker(self) -> None:
        """Trips the consecutive no-tool-call / length-truncation circuit breaker and suspends the thread."""
        self._strip_transient_nudges()
        self.consecutive_no_tool_turns = 0
        self.consecutive_length_truncations = 0
        self.suspended.clear()
        await self.event_bus.publish("agent_suspended", {"agent": self})

    async def _handle_post_turn_loop_control(self, message: ChatCompletionMessage) -> None:
        """
        Applies post-turn loop control for tool vs no-tool turns (WP2.1 & WP2.2):
        - Resets counters and strips transient nudges when tools are called.
        - Allows at most 1 retry on empty finish_reason=='length' turns before tripping the circuit breaker.
        - Persists _transient_nudge across consecutive no-tool turns up to self.max_no_tool_turns before suspending.
        """
        if message.tool_calls:
            self.consecutive_no_tool_turns = 0
            self.consecutive_length_truncations = 0
            self._strip_transient_nudges()
            return

        self.consecutive_no_tool_turns += 1
        content_stripped = (message.content or "").strip()

        # Case A: finish_reason == "length" with empty visible content and 0 tool calls
        if self.last_finish_reason == "length" and not content_stripped:
            self.consecutive_length_truncations += 1
            print(
                f"[Core Warning:{self.thread_id}] Empty generation hit max_output_tokens ({self.max_output_tokens}) "
                f"(truncation streak {self.consecutive_length_truncations}/2)."
            )
            if self.consecutive_length_truncations == 1 and self.consecutive_no_tool_turns < self.max_no_tool_turns:
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[System Notice] Your previous response exhausted max_tokens during internal reasoning "
                            "before emitting any text or tool call. Keep internal thinking brief (<200 tokens) and "
                            "immediately call a tool (e.g. suspend_until_next_event if done)."
                        ),
                        "_transient_nudge": True,
                    }
                )
                self.suspended.set()
            else:
                print(
                    f"[Core CircuitBreaker:{self.thread_id}] Tripping circuit breaker after repeated empty length truncation."
                )
                await self._trip_circuit_breaker()
            return

        self.consecutive_length_truncations = 0

        # Case B: Standard no-tool turn below max_no_tool_turns
        if self.consecutive_no_tool_turns < self.max_no_tool_turns:
            nudge_text = (
                f"[System Notice — Turn {self.consecutive_no_tool_turns}/{self.max_no_tool_turns} without a tool call] "
                "Your plain-text output is private internal monologue. Nobody on Discord/MQTT can see it unless you "
                "call send_message or react_to_message. If you have nothing to send or do, call suspend_until_next_event() now."
            )
            if self.last_finish_reason == "length":
                nudge_text = (
                    f"[System Notice: Your previous generation hit the {self.max_output_tokens}-token output limit and was cut off.]\n"
                    + nudge_text
                )
            self.messages.append(
                {
                    "role": "user",
                    "content": nudge_text,
                    "_transient_nudge": True,
                }
            )
            self.suspended.set()
            return

        # Case C: Reached max_no_tool_turns -> trip circuit breaker
        print(
            f"[Core CircuitBreaker:{self.thread_id}] Reached {self.consecutive_no_tool_turns}/{self.max_no_tool_turns} "
            "consecutive turns without a tool call. Suspending thread."
        )
        await self._trip_circuit_breaker()
    def build_startup_message(self, now: datetime = None) -> str:
        """Builds the system startup notification message with current time, main LLM model, and local/cloud execution location."""
        dt = now or datetime.now()
        current_time = dt.strftime("%Y-%m-%d %H:%M:%S")
        day_of_week = dt.strftime("%A")
        exec_loc = getattr(self, "exec_location", None) or (
            "cloud"
            if self.provider == "gemini"
            else infer_exec_location(self.config.get("llm", {}).get("api_url"))
        )
        msg = (
            f"[System Startup] Agent startup complete at {current_time} ({day_of_week}) "
            f"on thread '{self.thread_id}'. Main LLM: {self.model} ({exec_loc}, provider: {self.provider})."
        )
        if self.is_boosted:
            msg += (
                f" [Boost Mode ACTIVE — remaining: {self.format_boost_budget(self.boost_state)}, "
                f"base LLM: {self.base_model}]."
            )
        return msg

    async def start(self):
        """The main continuous thinking loop."""
        self._build_tools()
        system_prompt = self._build_system_prompt()
        
        # Ensure system prompt is always at the top of working memory
        if not self.messages or self.messages[0].get("role") != "system":
            self.messages.insert(0, {"role": "system", "content": system_prompt})
            
        # Tell components the agent is starting (e.g. to load their own state)
        await self.event_bus.publish("agent_started", {"agent": self})
        startup_msg = self.build_startup_message()
        await self.add_message("user", startup_msg, publish_event=True)
        print(f"[Core:{self.thread_id}] Agent loop started. (Model: {self.model}, exec_location: {self.exec_location})")

        # Automatically wake the agent up on boot so it can process background tasks
        self.suspended.set()

        try:
            while True:
                print(f"  [Core:{self.thread_id}] Agent loop top")
                # Wait until there's an explicit reason to run (like a user message or un-suspended state)
                await self.suspended.wait()
                # self.suspended.clear() # Clear the flag so it suspends again after processing

                print(f"  [Core:{self.thread_id}] Doing things")
                    
                try:
                    # 0. Drain any external messages that arrived while we were mid-turn
                    await self._drain_inbox()

                    # 4. Context Window Check
                    # We moved this to the TOP of the loop so it guarantees the context 
                    # is pruned before the LLM is called, preventing timeout death spirals.
                    await self.event_bus.publish("context_window_check", {"agent": self})

                    # Tell the logger exactly what we are sending to the LLM
                    await self.event_bus.publish("before_llm_call", {"agent": self, "messages": self.messages})
                    
                    wire_messages = self._prepare_llm_messages()
                    turn_boost_seq = self._boost_seq if self.is_boosted else None
                    turn_model = self.model
                    message = await self._call_llm_with_retries(wire_messages)

                    # Clear transient base64 images now that the LLM has seen them on this call
                    self._clear_ephemeral_images()
                    
                    # Tell the logger exactly what the LLM returned
                    # (We pass the reconstructed message instead of the raw stream)
                    await self.event_bus.publish("after_llm_call", {"agent": self, "response": message, "model": turn_model})
                    
                    # Convert the object to a dict safely to store in our messages list
                    msg_dict = {"role": "assistant", "model": turn_model}
                    reasoning_text = (
                        getattr(message, "reasoning_content", None)
                        or getattr(message, "reasoning", None)
                        or self.last_reasoning
                    )
                    if reasoning_text:
                        msg_dict["reasoning"] = str(reasoning_text)
                    if message.content:
                        msg_dict["content"] = message.content
                    if message.tool_calls:
                        # We have to keep the exact pydantic objects for tool calls for OpenAI compatibility
                        msg_dict["tool_calls"] = message.tool_calls
                        
                    # OpenAI strictly forbids assistant messages with both null content AND no tool_calls,
                    # though it shouldn't happen, we provide a fallback empty string just in case
                    if "content" not in msg_dict and "tool_calls" not in msg_dict:
                        msg_dict["content"] = ""
                        
                    await self._append_message(msg_dict)

                    if reasoning_text and not self.debug_stream:
                        print(f"[Agent Thinking:{self.thread_id}]: {reasoning_text}", flush=True)
                    
                    # 2. Check for Tool Calls
                    if message.tool_calls:
                        for tool_call in message.tool_calls:
                            print(f"\n[Tool Execution:{self.thread_id}] -> {tool_call.function.name}({tool_call.function.arguments})")
                            
                            result = await self.execute_tool(
                                name=tool_call.function.name, 
                                args_str=tool_call.function.arguments
                            )
                            
                            print(f"[Tool Result:{self.thread_id}] -> {result}\n")
                            
                            # Add tool result back to the context
                            tool_msg = {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": tool_call.function.name,
                                "content": result
                            }
                            if self.pending_tool_images:
                                tool_msg["_images"] = list(self.pending_tool_images)
                                self.pending_tool_images.clear()
                            await self._append_message(tool_msg)
                            
                        # Set the flag so it loops immediately to see tool results
                        self.suspended.set()
                        # We do NOT 'continue' here because we still need to run 
                        # the context window checks and trigger other event hooks!

                    # 3. Check for standard text output
                    if message.content:
                        print(f"[Agent Monologue:{self.thread_id}]: {message.content}")

                    if turn_boost_seq is not None:
                        await self._record_boost_turn_completed(expected_seq=turn_boost_seq)

                    # 4. Apply post-turn no-tool-call & length-truncation circuit breaker (WP2.1 & WP2.2)
                    await self._handle_post_turn_loop_control(message)

                except Exception as e:
                    print(f"[Core Error] LLM Call Failed: {e}")
                    import traceback
                    traceback.print_exc()
                    await asyncio.sleep(5) # Prevent tight error loops
        finally:
            await self.event_bus.publish("agent_stopped", {"agent": self})

    async def _drain_inbox(self):
        """Drains all queued external messages at a safe boundary between turns, batching subconscious recall."""
        if self.inbox.empty():
            return

        batch = []
        while not self.inbox.empty():
            item = await self.inbox.get()
            if isinstance(item, dict):
                batch.append((item.get("content", ""), list(item.get("images") or [])))
            else:
                batch.append((str(item), []))

        if batch:
            self.consecutive_no_tool_turns = 0
            self.consecutive_length_truncations = 0
            self._strip_transient_nudges()

        non_clock_messages = [
            msg for msg, _ in batch if msg and not msg.startswith("[System Clock]")
        ]

        recall_prefix = ""
        if non_clock_messages:
            combined_text = "\n".join(non_clock_messages)
            msg_context = {"content": combined_text}
            await self.event_bus.publish("before_user_message_added", msg_context)

            modified = msg_context["content"]
            if modified != combined_text:
                if "--- End Recall ---\n\n" in modified:
                    recall_prefix = modified.split("--- End Recall ---\n\n", 1)[0] + "--- End Recall ---\n\n"
                elif modified.endswith(combined_text):
                    recall_prefix = modified[: -len(combined_text)]

        # Drain any straggler messages that arrived while subconscious recall was running
        # without triggering a second synthesis cycle.
        while not self.inbox.empty():
            item = await self.inbox.get()
            if isinstance(item, dict):
                batch.append((item.get("content", ""), list(item.get("images") or [])))
            else:
                batch.append((str(item), []))

        first_non_clock_db_id = None
        for user_message, images in batch:
            # Save the clean message to the archival log and working memory
            await self.add_message("user", user_message, publish_event=True)

            if (
                first_non_clock_db_id is None
                and user_message
                and not user_message.startswith("[System Clock]")
            ):
                first_non_clock_db_id = self.messages[-1].get("_db_id")

            if images:
                self.messages[-1]["_images"] = list(images)

        if recall_prefix.strip():
            # Remove any leftover transient recall block before inserting the fresh one at the tail
            for idx in range(len(self.messages) - 1, -1, -1):
                if isinstance(self.messages[idx], dict) and self.messages[idx].get("_transient_recall"):
                    del self.messages[idx]

            insert_idx = len(self.messages)
            for idx in range(len(self.messages) - 1, -1, -1):
                if isinstance(self.messages[idx], dict) and self.messages[idx].get("_transient_presence"):
                    insert_idx = idx
                else:
                    break

            self.messages.insert(
                insert_idx,
                {
                    "role": "user",
                    "content": recall_prefix.strip(),
                    "_transient_recall": True,
                },
            )
            await self.event_bus.publish(
                "subconscious_recall_injected",
                {
                    "thread_id": self.thread_id,
                    "recall": recall_prefix.strip(),
                    "archival_log_id": first_non_clock_db_id,
                },
            )

    async def resume(self, user_message: str = None, images: list[str] = None):
        """Wakes the agent up, optionally enqueueing new external information (and transient images) for the next turn boundary."""
        if user_message:
            if images:
                await self.inbox.put({"content": user_message, "images": list(images)})
            else:
                await self.inbox.put(user_message)
        self.suspended.set()
