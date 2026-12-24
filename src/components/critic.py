import os
import re
import sqlite3
from typing import Any, Dict, Optional

from src.components.base import BaseComponent
from src.components.notes import DEFAULT_CRITIC_PROMPT
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens, infer_exec_location

CRITIC_PROMPT_KEY = "prompts/critic"


class CriticComponent(BaseComponent):
    """
    Acts as the subconscious supervisor of the agent.
    Periodically reviews recent actions using the agent-editable `prompts/critic` note
    and injects feelings/intuitions directly into working memory to course-correct.
    """

    def __init__(self, frequency: int = None, notes_comp: Any = None):
        # How many tools must be executed before the critic wakes up
        self.config = load_config()
        critic_cfg = self.config.get("critic", {})
        if frequency is not None:
            self.frequency = int(frequency)
        else:
            self.frequency = int(critic_cfg.get("frequency", 16))
        self.max_output_tokens = int(critic_cfg.get("max_output_tokens", 1536))
        self.notes_comp = notes_comp
        self.action_count = 0
        self.needs_evaluation = False

    def get_system_prompt_addition(self) -> str:
        return (
            "You have a periodic subconscious Critic that reviews your recent actions and occasionally "
            "injects a brief '[Internal Feeling]' observation. You can inspect or tune your Critic's "
            f"evaluation prompt anytime by editing '{CRITIC_PROMPT_KEY}' via `get_note` / `put_note`."
        )

    def _discover_notes_component(self) -> Optional[Any]:
        if self.notes_comp is not None:
            return self.notes_comp
        agent = getattr(self, "agent", None)
        if agent is None:
            return None
        for comp in getattr(agent, "components", []) or []:
            if comp.__class__.__name__ == "StructuredNotesComponent":
                self.notes_comp = comp
                return comp
        return None

    def _resolve_critic_prompt_template(self) -> str:
        notes_comp = self._discover_notes_component()
        if notes_comp is not None and hasattr(notes_comp, "assistant_get_note"):
            try:
                val = notes_comp.assistant_get_note(CRITIC_PROMPT_KEY)
                if val and str(val).strip():
                    return str(val).strip()
            except Exception:
                pass

        notes_db = (self.config.get("notes") or {}).get("db_path")
        if notes_db:
            abs_db = os.path.abspath(notes_db)
            if os.path.exists(abs_db):
                conn = None
                try:
                    conn = sqlite3.connect(f"file:{abs_db}?mode=ro", uri=True, timeout=5.0)
                    conn.execute("PRAGMA busy_timeout=5000;")
                    row = conn.execute(
                        "SELECT value FROM notes WHERE key = ?",
                        (CRITIC_PROMPT_KEY,),
                    ).fetchone()
                    if row and str(row[0] or "").strip():
                        return str(row[0]).strip()
                except Exception:
                    pass
                finally:
                    if conn is not None:
                        conn.close()

        return DEFAULT_CRITIC_PROMPT

    @staticmethod
    def build_evaluation_prompt(template: str, transcript: str) -> str:
        clean_template = (template or DEFAULT_CRITIC_PROMPT).strip() or DEFAULT_CRITIC_PROMPT
        if "{transcript}" in clean_template:
            return clean_template.replace("{transcript}", transcript)
        transcript_block = f"<transcript>\n{transcript}\n</transcript>"
        if "<transcript>" in clean_template:
            return f"{clean_template}\n\n{transcript_block}"
        return (
            f"{clean_template}\n\n"
            f"Review the following recent transcript of the agent's actions:\n\n"
            f"{transcript_block}"
        )

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if event_name == "tool_executed":
            self.action_count += 1
            if self.action_count >= self.frequency:
                self.action_count = 0
                self.needs_evaluation = True
        elif event_name == "before_llm_call":
            if self.needs_evaluation:
                self.needs_evaluation = False
                await self._evaluate_progress()

    async def _evaluate_progress(self):
        thread_id = getattr(self.agent, "thread_id", None) or "main"
        print(f"\n[Critic:{thread_id}] Waking up to evaluate recent progress...")
        if not self.agent:
            return

        # Grab up to the last 50 non-system messages in working memory so the critic
        # can see the broader arc across multiple cycles (including past critic feelings)
        recent_msgs = self.agent.messages[1:][-50:]
        transcript = ""

        for msg in recent_msgs:
            if not isinstance(msg, dict):
                continue
            if (
                msg.get("_transient_presence")
                or msg.get("_transient_recall")
                or msg.get("_transient_briefing")
                or msg.get("_transient_worldview")
                or msg.get("_transient_nudge")
            ):
                continue
            role = msg.get("role", "unknown")
            content = str(msg.get("content") or "")

            # Strip transient subconscious recall blocks so the critic sees the actual incoming message
            if role == "user" and "--- End Recall ---\n\n" in content:
                content = content.split("--- End Recall ---\n\n", 1)[1]

            if msg.get("tool_calls"):
                calls = []
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        t_name = fn.get("name") or tc.get("name") or "tool"
                        t_args = fn.get("arguments") if "function" in tc else tc.get("arguments")
                    else:
                        fn = getattr(tc, "function", None)
                        t_name = getattr(fn, "name", None) if fn is not None else "tool"
                        t_args = getattr(fn, "arguments", "") if fn is not None else ""
                    calls.append(f"{t_name}({t_args})")
                calls_str = "Called tools: " + ", ".join(calls)
                content = f"{content}\n{calls_str}".strip() if content else calls_str

            # If the tool result is massive, we truncate it for the critic
            if role == "tool" and len(content) > 600:
                content = content[:600] + "... [TRUNCATED]"

            transcript += f"[{role.upper()}]: {content}\n"

        template = self._resolve_critic_prompt_template()
        prompt = self.build_evaluation_prompt(template, transcript)

        agent_name = getattr(self.agent, "name", None) or self.config.get("agent", {}).get("name", "Thunk")
        thread_id = getattr(self.agent, "thread_id", None) or "main"
        exec_loc = getattr(self.agent, "exec_location", None) or (
            "cloud"
            if self.config.get("llm", {}).get("provider", "").strip().lower() == "gemini"
            else infer_exec_location(self.config.get("llm", {}).get("api_url"))
        )

        with MetricSpan(
            operation="llm_call",
            agent=agent_name,
            thread=thread_id,
            component="critic",
            type="critic",
            model=getattr(self.agent, "model", None),
            exec_location=exec_loc,
        ) as span:
            span.inc("request_tokens", count_tokens(prompt, agent=self.agent))
            span.inc("request_bytes", len(prompt.encode("utf-8")))
            prev_usage = getattr(self.agent, "last_usage", None)
            prev_finish_reason = getattr(self.agent, "last_finish_reason", None)
            prev_reasoning = getattr(self.agent, "last_reasoning", None)
            prev_debug_stream = getattr(self.agent, "debug_stream", False)
            try:
                self.agent.debug_stream = False
                with span.subtimer("llm_call_ms"):
                    create_kwargs: Dict[str, Any] = {
                        "model": self.agent.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.7,
                        "max_tokens": self.max_output_tokens,
                        "extra_headers": {
                            "X-Agent-ID": f"{agent_name}-{thread_id}-critic",
                            "X-Cache-Scope": "stateless",
                        },
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    response_stream = await self.agent.client.chat.completions.create(**create_kwargs)
                    message = await self.agent._accumulate_stream(response_stream)
                usage = getattr(self.agent, "last_usage", None) or {}
                raw_feeling = re.sub(r"<think>.*?</think>", "", message.content or "", flags=re.DOTALL).strip()
                if "<think>" in raw_feeling:
                    raw_feeling = raw_feeling.split("<think>", 1)[0].strip()
                feeling = raw_feeling
                if usage.get("prompt_tokens"):
                    span.set_counter("request_tokens", int(usage["prompt_tokens"]))
                if usage.get("cached_tokens") is not None:
                    span.set_counter("cached_tokens", int(usage["cached_tokens"]))
                if usage.get("thinking_tokens") is not None:
                    span.set_counter("thinking_tokens", int(usage["thinking_tokens"]))
                elif getattr(self.agent, "last_reasoning", None):
                    span.set_counter(
                        "thinking_tokens",
                        count_tokens(str(self.agent.last_reasoning), agent=self.agent),
                    )
                span.inc("response_tokens", usage.get("completion_tokens") or count_tokens(feeling, agent=self.agent))
                span.inc("response_bytes", len(feeling.encode("utf-8")))

                if feeling and feeling.upper() not in ("PASS", "NONE"):
                    print(f"[Critic Feeling:{thread_id}]: {feeling}\n")
                    await self.agent.add_message("system", f"[Internal Feeling]: {feeling}")
            except Exception as e:
                span.fail()
                print(f"[Critic Error:{thread_id}] {e}")
            finally:
                self.agent.last_usage = prev_usage
                self.agent.last_finish_reason = prev_finish_reason
                self.agent.last_reasoning = prev_reasoning
                self.agent.debug_stream = prev_debug_stream
