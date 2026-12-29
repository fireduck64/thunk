import asyncio
from dataclasses import dataclass, field
import inspect
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)

from src.core.gemini_client import GeminiOpenAIClientAdapter
from src.utils.metrics import (
    MetricSpan,
    count_tokens,
    extract_chunk_usage,
    infer_exec_location,
)


_PLACEHOLDER_KEYS = {
    "",
    "your_api_key_here",
    "your_gemini_api_key_here",
}

_VALID_GEMINI_THINKING_LEVELS = {"LOW", "MEDIUM", "HIGH"}


@dataclass
class LLMResult:
    """Normalized result from any streaming or non-streaming text LLM completion."""

    text: str = ""
    reasoning: Optional[str] = None
    tool_calls: List[ChatCompletionMessageToolCall] = field(default_factory=list)
    finish_reason: Optional[str] = None
    ttft_ms: Optional[float] = None
    usage: Dict[str, int] = field(default_factory=dict)

    def to_chat_completion_message(self) -> ChatCompletionMessage:
        msg_kwargs: Dict[str, Any] = {
            "role": "assistant",
            "content": self.text if self.text else None,
            "tool_calls": self.tool_calls if self.tool_calls else None,
        }
        if self.reasoning:
            msg_kwargs["reasoning_content"] = self.reasoning
        return ChatCompletionMessage(**msg_kwargs)


def resolve_gemini_api_key(
    config: Dict[str, Any],
    *candidates: Optional[str],
) -> str:
    """Resolves a valid Gemini API key across explicit candidates, config sections, and GEMINI_API_KEY."""
    oracle_key = (config.get("oracle") or {}).get("gemini_api_key")
    llm_key = (config.get("llm") or {}).get("gemini_api_key")
    env_key = os.environ.get("GEMINI_API_KEY")

    for raw in (*candidates, oracle_key, llm_key, env_key):
        s = str(raw or "").strip()
        if s and s.lower() not in _PLACEHOLDER_KEYS:
            return s
    return ""


def build_llm_client(
    config: Dict[str, Any],
    *,
    provider: str = "openai",
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    agent_id: Optional[str] = None,
    stateless: bool = True,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Tuple[Any, str]:
    """
    Constructs either an `AsyncOpenAI` or `GeminiOpenAIClientAdapter` client with uniform
    `X-Agent-ID` and `X-Cache-Scope` headers, returning `(client, exec_location)`.
    """
    norm_provider = str(provider or "openai").strip().lower() or "openai"
    headers: Dict[str, str] = {}
    if agent_id:
        headers["X-Agent-ID"] = str(agent_id)
    if stateless:
        headers["X-Cache-Scope"] = "stateless"
    if isinstance(extra_headers, dict):
        for hk, hv in extra_headers.items():
            if hk and hv is not None:
                headers[str(hk)] = str(hv)

    if norm_provider == "gemini":
        g_key = resolve_gemini_api_key(config, gemini_api_key, api_key)
        client = GeminiOpenAIClientAdapter(
            api_key=g_key,
            default_headers=headers,
        )
        return client, "cloud"

    resolved_url = str(
        api_url
        or (config.get("llm") or {}).get("api_url")
        or "http://localhost:11434/v1"
    ).strip()
    resolved_key = str(
        api_key
        or (config.get("llm") or {}).get("api_key")
        or "ollama"
    ).strip() or "ollama"

    client = AsyncOpenAI(
        base_url=resolved_url,
        api_key=resolved_key,
        default_headers=headers or None,
        timeout=None,
    )
    return client, infer_exec_location(resolved_url)


def split_inline_thinking(
    raw_text: str,
    strip_all_blocks: bool = True,
) -> Tuple[str, Optional[str], bool]:
    """
    Extracts inline `<think>...</think>` blocks from text content.
    - When `strip_all_blocks=True` (stateless helper passes), extracts all `<think>...</think>`
      blocks anywhere in `raw_text` plus any unclosed trailing `<think>...` block cut off at max_tokens.
    - When `strip_all_blocks=False` (stateful AgentCore turns), extracts only a leading `<think>...</think>`
      block so literal code/discussion mentioning `<think>` mid-message is untouched.

    Returns `(clean_visible_text, extracted_reasoning_or_none, unclosed_truncation)`.
    """
    text = raw_text or ""
    if not text or "<think>" not in text.lower():
        return text, None, False

    if not strip_all_blocks:
        m_lead = re.match(
            r"^\s*<think>(.*?)</think>\s*(.*)$",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if m_lead:
            thought = m_lead.group(1).strip() or None
            return m_lead.group(2), thought, False
        m_unclosed = re.match(
            r"^\s*<think>(.*)$",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if m_unclosed:
            thought = m_unclosed.group(1).strip() or None
            return "", thought, True
        return text, None, False

    thoughts: List[str] = []

    def _collect(m: re.Match) -> str:
        inner = (m.group(1) or "").strip()
        if inner:
            thoughts.append(inner)
        return ""

    cleaned = re.sub(
        r"<think>(.*?)</think>",
        _collect,
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    unclosed = False
    lower_cleaned = cleaned.lower()
    open_idx = lower_cleaned.find("<think>")
    if open_idx != -1:
        unclosed = True
        trailing_thought = cleaned[open_idx + len("<think>") :].strip()
        if trailing_thought:
            thoughts.append(trailing_thought)
        cleaned = cleaned[:open_idx]

    joined_thought = "\n\n".join(thoughts).strip() or None
    return cleaned.strip(), joined_thought, unclosed


def _filter_callable_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters optional kwargs if a custom test mock `create(...)` does not accept `**kwargs`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs

    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return kwargs

    allowed = {
        p.name
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in kwargs.items() if k in allowed}


async def accumulate_llm_stream(
    resp: Any,
    *,
    debug_stream: bool = False,
    stream_thread_id: str = "main",
    strip_all_think_blocks: bool = True,
    agent: Any = None,
    tokenizer: Any = None,
) -> LLMResult:
    """
    Pure, side-effect-free stream/response accumulator used by both `AgentCore` and `complete_stateless`.
    Never mutates `agent.last_usage`, `agent.last_finish_reason`, or `agent.debug_stream`.
    """
    content = ""
    reasoning = ""
    tool_calls_dict: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    usage_dict: Optional[Dict[str, int]] = None
    streamed_reasoning = False
    streamed_content = False

    if hasattr(resp, "__aiter__"):
        async for chunk in resp:
            parsed_usage = extract_chunk_usage(chunk, prev_usage=usage_dict)
            if parsed_usage is not None:
                usage_dict = parsed_usage

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue

            ch0 = choices[0]
            fr = getattr(ch0, "finish_reason", None)
            if fr:
                finish_reason = str(fr)

            delta = getattr(ch0, "delta", None)
            if delta is None:
                continue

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
                r_chunk = str(delta_reasoning)
                reasoning += r_chunk
                if debug_stream:
                    if not streamed_reasoning:
                        print(f"\n[Thinking:{stream_thread_id}] ", end="", flush=True)
                        streamed_reasoning = True
                    print(r_chunk, end="", flush=True)

            d_content = getattr(delta, "content", None)
            if d_content:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                content += str(d_content)
                if debug_stream:
                    if streamed_reasoning and not streamed_content:
                        print(f"\n[Monologue:{stream_thread_id}] ", end="", flush=True)
                    streamed_content = True
                    print(d_content, end="", flush=True)

            d_tcs = getattr(delta, "tool_calls", None)
            if d_tcs:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                for tc in d_tcs:
                    idx = tc.index
                    if idx not in tool_calls_dict:
                        tool_calls_dict[idx] = {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": ""},
                            "thought_signature": getattr(tc, "thought_signature", None),
                        }
                    if getattr(tc, "thought_signature", None) and not tool_calls_dict[idx].get(
                        "thought_signature"
                    ):
                        tool_calls_dict[idx]["thought_signature"] = getattr(
                            tc, "thought_signature", None
                        )
                    if tc.function.arguments:
                        tool_calls_dict[idx]["function"]["arguments"] += tc.function.arguments

        if debug_stream and (streamed_reasoning or streamed_content):
            print(flush=True)

    elif hasattr(resp, "choices") and resp.choices:
        parsed_usage = extract_chunk_usage(resp, prev_usage=None)
        if parsed_usage is not None:
            usage_dict = parsed_usage
        ch0 = resp.choices[0]
        if isinstance(ch0, dict):
            fr = ch0.get("finish_reason")
            msg = ch0.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        else:
            fr = getattr(ch0, "finish_reason", None)
            msg = getattr(ch0, "message", None)
            if msg is not None:
                if getattr(msg, "content", None):
                    content = str(msg.content)
                r_msg = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
                if r_msg:
                    reasoning = str(r_msg)
        if fr:
            finish_reason = str(fr)
    elif isinstance(resp, str):
        content = resp

    clean_content, inline_thought, unclosed_think = split_inline_thinking(
        content,
        strip_all_blocks=strip_all_think_blocks,
    )
    content = clean_content
    if inline_thought:
        reasoning = f"{reasoning}\n\n{inline_thought}".strip() if reasoning else inline_thought
    if unclosed_think and not finish_reason:
        finish_reason = "length"

    clean_reasoning = reasoning.strip() or None

    tool_calls: List[ChatCompletionMessageToolCall] = []
    if tool_calls_dict:
        for idx in sorted(tool_calls_dict.keys()):
            tc_data = tool_calls_dict[idx]
            if finish_reason == "length":
                try:
                    if not tc_data["function"]["name"]:
                        continue
                    json.loads(tc_data["function"]["arguments"] or "{}")
                except Exception:
                    print(
                        f"\n[Core Warning] Dropping truncated tool call '{tc_data['function']['name']}' "
                        "due to max_output_tokens limit."
                    )
                    continue
            tc_obj = ChatCompletionMessageToolCall(
                id=tc_data["id"],
                type="function",
                function=Function(
                    name=tc_data["function"]["name"],
                    arguments=tc_data["function"]["arguments"],
                ),
            )
            if tc_data.get("thought_signature"):
                tc_obj._thought_signature = tc_data["thought_signature"]
            tool_calls.append(tc_obj)

    final_usage: Dict[str, int] = dict(usage_dict or {})
    if clean_reasoning and not final_usage.get("thinking_tokens"):
        final_usage["thinking_tokens"] = count_tokens(
            clean_reasoning,
            agent=agent,
            tokenizer=tokenizer,
        )

    return LLMResult(
        text=content,
        reasoning=clean_reasoning,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        ttft_ms=ttft_ms,
        usage=final_usage,
    )


async def _call_direct_genai_client(
    genai_client: Any,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: Optional[int],
    temperature: Optional[float],
    thinking: str,
    google_search: bool,
    agent: Any = None,
    tokenizer: Any = None,
) -> LLMResult:
    """
    Executes a single non-streaming `client.aio.models.generate_content(...)` call when a raw
    `google.genai.Client` (or unit-test fake GenAI client) is passed instead of an OpenAI-style client.
    """
    system_parts: List[str] = []
    user_parts: List[str] = []
    for m in messages:
        r = str(m.get("role") or "user")
        c = str(m.get("content") or "")
        if r == "system":
            if c.strip():
                system_parts.append(c.strip())
        else:
            user_parts.append(c)

    contents_payload = "\n\n".join(user_parts) if len(user_parts) != 1 else user_parts[0]

    cfg_kwargs: Dict[str, Any] = {
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
    }
    if system_parts:
        cfg_kwargs["system_instruction"] = "\n\n".join(system_parts)
    if temperature is not None:
        cfg_kwargs["temperature"] = float(temperature)
    if max_tokens is not None:
        cfg_kwargs["max_output_tokens"] = int(max_tokens)
    if google_search:
        cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    norm_think = str(thinking or "").strip().upper()
    if norm_think in _VALID_GEMINI_THINKING_LEVELS:
        # Gemini 4 SDK rule: pass thinking_level ONLY, never thinking_budget
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=norm_think)

    t0 = time.perf_counter()
    response = await genai_client.aio.models.generate_content(
        model=model,
        contents=contents_payload,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Extract non-thought text & thought text safely
    txt = getattr(response, "text", None)
    thought_parts: List[str] = []
    text_parts: List[str] = []
    finish_reason: Optional[str] = None

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        fr_raw = getattr(candidates[0], "finish_reason", None)
        if fr_raw is not None:
            fr_name = str(getattr(fr_raw, "name", fr_raw)).strip()
            finish_reason = fr_name or None
        cand_content = getattr(candidates[0], "content", None)
        for part in getattr(cand_content, "parts", None) or []:
            ptxt = getattr(part, "text", None)
            if not ptxt:
                continue
            if getattr(part, "thought", False):
                thought_parts.append(str(ptxt))
            else:
                text_parts.append(str(ptxt))

    visible_text = (
        txt.strip()
        if (isinstance(txt, str) and txt.strip())
        else "".join(text_parts).strip()
    )
    clean_text, inline_thought, unclosed_think = split_inline_thinking(
        visible_text,
        strip_all_blocks=True,
    )
    if inline_thought:
        thought_parts.append(inline_thought)
    if unclosed_think and not finish_reason:
        finish_reason = "length"

    usage_meta = getattr(response, "usage_metadata", None)
    usage: Dict[str, int] = {}
    if usage_meta is not None:
        p_tok = getattr(usage_meta, "prompt_token_count", None)
        c_tok = getattr(usage_meta, "candidates_token_count", None)
        cached_tok = getattr(usage_meta, "cached_content_token_count", None)
        th_tok = getattr(usage_meta, "thoughts_token_count", None)
        if p_tok is not None:
            usage["prompt_tokens"] = int(p_tok)
        if c_tok is not None:
            usage["completion_tokens"] = int(c_tok)
        if cached_tok is not None:
            usage["cached_tokens"] = int(cached_tok)
        if th_tok is not None:
            usage["thinking_tokens"] = int(th_tok)

    joined_reasoning = "\n\n".join(thought_parts).strip() or None
    if joined_reasoning and not usage.get("thinking_tokens"):
        usage["thinking_tokens"] = count_tokens(joined_reasoning, agent=agent, tokenizer=tokenizer)

    return LLMResult(
        text=clean_text,
        reasoning=joined_reasoning,
        tool_calls=[],
        finish_reason=finish_reason,
        ttft_ms=elapsed_ms,
        usage=usage,
    )


def apply_result_to_span(
    span: MetricSpan,
    result: LLMResult,
    *,
    fallback_prompt_text: str = "",
    precounted_request_tokens: Optional[int] = None,
    agent: Any = None,
    tokenizer: Any = None,
) -> None:
    """Applies uniform token, byte, TTFT, and finish_reason metrics from `LLMResult` onto `MetricSpan`."""
    if result.ttft_ms is not None and "ttft_ms" not in span.timers:
        span.add_timer("ttft_ms", result.ttft_ms)

    req_tok = result.usage.get("prompt_tokens")
    if req_tok is not None and req_tok > 0:
        span.set_counter("request_tokens", int(req_tok))
    elif precounted_request_tokens is not None:
        span.set_counter("request_tokens", int(precounted_request_tokens))
    elif "request_tokens" not in span.counters and fallback_prompt_text:
        span.set_counter(
            "request_tokens",
            count_tokens(fallback_prompt_text, agent=agent, tokenizer=tokenizer),
        )

    resp_tok = result.usage.get("completion_tokens")
    if resp_tok is None or resp_tok == 0:
        resp_tok = count_tokens(result.text, agent=agent, tokenizer=tokenizer) if result.text else 0
    span.set_counter("response_tokens", int(resp_tok))

    if result.usage.get("cached_tokens") is not None:
        span.set_counter("cached_tokens", int(result.usage["cached_tokens"]))
    if result.usage.get("thinking_tokens") is not None:
        span.set_counter("thinking_tokens", int(result.usage["thinking_tokens"]))

    span.set_counter("response_bytes", len((result.text or "").encode("utf-8")))
    if result.finish_reason:
        span.set_field("finish_reason", result.finish_reason)


async def complete_stateless(
    client: Any,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    thinking: str = "default",
    google_search: bool = False,
    agent_id: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    retries: int = 1,
    retry_base_delay: float = 2.0,
    precounted_request_tokens: Optional[int] = None,
    span: Optional[MetricSpan] = None,
    agent: Any = None,
    tokenizer: Any = None,
) -> LLMResult:
    """
    Unified stateless text completion helper across OpenAI/Ollama/vLLM (`AsyncOpenAI`),
    `GeminiOpenAIClientAdapter`, and direct `google.genai.Client` instances.

    - Enforces `X-Cache-Scope: stateless` (and `X-Agent-ID` if provided).
    - Translates `thinking`:
        - `"off"` / `"none"` -> `extra_body={"think": False, "reasoning_effort": "none"}`
        - `"LOW"` / `"MEDIUM"` / `"HIGH"` -> Gemini `ThinkingConfig(thinking_level=...)`
        - `"default"` -> model default
    - Centralizes streaming chunk accumulation, inline `<think>` extraction, retry backoff,
      and `MetricSpan` accounting without mutating `agent.last_usage`.
    """
    req_text = "\n".join(str(m.get("content") or "") for m in messages if isinstance(m, dict))
    if span is not None:
        span.set_counter("request_bytes", len(req_text.encode("utf-8")))
        if precounted_request_tokens is not None:
            span.set_counter("request_tokens", int(precounted_request_tokens))
        else:
            span.set_counter(
                "request_tokens",
                count_tokens(req_text, agent=agent, tokenizer=tokenizer),
            )

    headers: Dict[str, str] = {"X-Cache-Scope": "stateless"}
    if agent_id:
        headers["X-Agent-ID"] = str(agent_id)
    if isinstance(extra_headers, dict):
        for hk, hv in extra_headers.items():
            if hk and hv is not None:
                headers[str(hk)] = str(hv)

    norm_think = str(thinking or "default").strip()
    upper_think = norm_think.upper()

    total_attempts = max(1, int(retries))
    last_err: Optional[Exception] = None
    result: Optional[LLMResult] = None

    has_openai_chat = hasattr(client, "chat") and hasattr(getattr(client, "chat", None), "completions")
    has_direct_genai = (not has_openai_chat) and hasattr(client, "aio")

    for attempt in range(total_attempts):
        try:
            if has_direct_genai:
                if span is not None:
                    with span.subtimer("llm_call_ms"):
                        result = await _call_direct_genai_client(
                            client,
                            model=model,
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            thinking=norm_think,
                            google_search=google_search,
                            agent=agent,
                            tokenizer=tokenizer,
                        )
                else:
                    result = await _call_direct_genai_client(
                        client,
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        thinking=norm_think,
                        google_search=google_search,
                        agent=agent,
                        tokenizer=tokenizer,
                    )
            else:
                create_fn = client.chat.completions.create
                create_kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "extra_headers": headers,
                }
                if max_tokens is not None:
                    create_kwargs["max_tokens"] = int(max_tokens)
                if temperature is not None:
                    create_kwargs["temperature"] = float(temperature)

                extra_body: Dict[str, Any] = {}
                if upper_think in ("OFF", "NONE", "FALSE", "DISABLE", "DISABLED"):
                    extra_body["think"] = False
                    extra_body["reasoning_effort"] = "none"
                elif upper_think in _VALID_GEMINI_THINKING_LEVELS:
                    extra_body["thinking_level"] = upper_think
                if google_search:
                    extra_body["google_search"] = True
                if extra_body:
                    create_kwargs["extra_body"] = extra_body

                filtered_kwargs = _filter_callable_kwargs(create_fn, create_kwargs)

                async def _do_openai_call() -> LLMResult:
                    call_res = create_fn(**filtered_kwargs)
                    raw_resp = await call_res if inspect.isawaitable(call_res) else call_res
                    return await accumulate_llm_stream(
                        raw_resp,
                        debug_stream=False,
                        strip_all_think_blocks=True,
                        agent=agent,
                        tokenizer=tokenizer,
                    )

                if span is not None:
                    with span.subtimer("llm_call_ms"):
                        result = await _do_openai_call()
                else:
                    result = await _do_openai_call()
            break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            last_err = e
            if attempt + 1 < total_attempts:
                if span is not None:
                    span.inc("retries", 1)
                delay = retry_base_delay * (2 ** attempt)
                if delay > 0:
                    await asyncio.sleep(delay)

    if result is None:
        if span is not None:
            span.fail()
        assert last_err is not None
        raise last_err

    if span is not None:
        apply_result_to_span(
            span,
            result,
            fallback_prompt_text="" if precounted_request_tokens is not None else req_text,
            precounted_request_tokens=precounted_request_tokens,
            agent=agent,
            tokenizer=tokenizer,
        )

    fr_upper = str(result.finish_reason or "").upper()
    if "LENGTH" in fr_upper or "MAX_TOKENS" in fr_upper:
        label = agent_id or model
        print(
            f"[LLM Warning:{label}] Stateless completion hit max_tokens={max_tokens} "
            f"(finish_reason={result.finish_reason})."
        )

    return result
