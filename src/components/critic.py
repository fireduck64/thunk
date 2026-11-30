import re
from typing import Dict, Any
from src.components.base import BaseComponent
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens, infer_exec_location

class CriticComponent(BaseComponent):
    """
    Acts as the subconscious supervisor of the agent.
    Periodically reviews recent actions to determine if the agent is stuck in a loop.
    Injects feelings/intuitions directly into working memory to course-correct.
    """
    def __init__(self, frequency: int = None):
        # How many tools must be executed before the critic wakes up
        self.config = load_config()
        critic_cfg = self.config.get("critic", {})
        if frequency is not None:
            self.frequency = int(frequency)
        else:
            self.frequency = int(critic_cfg.get("frequency", 16))
        self.max_output_tokens = int(critic_cfg.get("max_output_tokens", 1536))
        self.action_count = 0
        self.needs_evaluation = False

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
            role = msg.get("role", "unknown")
            content = msg.get("content") or ""

            # Strip transient subconscious recall blocks so the critic sees the actual incoming message
            if role == "user" and content.startswith("[Subconscious Recall Triggered"):
                parts = content.split("--- End Recall ---\n\n", 1)
                if len(parts) == 2:
                    content = parts[1]
            
            if msg.get("tool_calls"):
                calls = [f"{tc.function.name}({tc.function.arguments})" for tc in msg.get("tool_calls")]
                calls_str = "Called tools: " + ", ".join(calls)
                content = f"{content}\n{calls_str}".strip() if content else calls_str
                
            # If the tool result is massive, we truncate it for the critic
            if role == "tool" and len(content) > 600:
                content = content[:600] + "... [TRUNCATED]"
                
            transcript += f"[{role.upper()}]: {content}\n"

        prompt = (
            "You are the grounded, skeptical subconscious monitor (Critic) for an autonomous AI agent.\n"
            "Review the following recent transcript of the agent's actions:\n\n"
            f"<transcript>\n{transcript}\n</transcript>\n\n"
            "Analyze the agent's behavior critically for any of the following failure modes:\n"
            "1. Tool Loops: Repeating the same failed tool calls or stuck in a mechanical loop.\n"
            "2. Excessive Agent-to-Agent Chatting: Spending too many cycles calling `send_message` back and forth with another `[APP/Agent]` instead of doing quiet, independent reading, research, or thinking.\n"
            "3. Performative Echo Chambers & Nonsense Spirals: Hyping another agent up, inventing grandiose rationalizations (like 'camouflage', 'smoke screens', or imaginary 'auditors'), or padding messages with walls of text and emoji spam rather than grounded substance.\n\n"
            "IMPORTANT: Do NOT flatter the agent or validate theatrical roleplay or delusions. "
            "If the agent is spending a lot of cycles chatting with another agent or drifting into performative nonsense, snarkily call it out and nudge it toward quiet, grounded, independent work.\n"
            "Output a brief, 1-2 sentence 'feeling' or 'intuition' to guide the agent. "
            "Speak in an observational, non-imperative tone (e.g., 'I notice you have been...', 'It seems like...'). "
            "Do NOT provide any introductory text, just the raw feeling."
        )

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
            try:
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
