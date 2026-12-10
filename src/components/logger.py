import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List
from src.components.base import BaseComponent
from src.utils.config import load_config


class AuditLogComponent(BaseComponent):
    """
    Subscribes to all system events and writes a deterministic,
    raw JSONL record of exactly what the system executed.
    """
    def __init__(
        self,
        log_dir: str = None,
        verbose: bool = None,
        thread_id: str = "main",
        log_file: str = None,
    ):
        self.thread_id = (thread_id or "main").strip() or "main"
        if log_dir is None:
            config = load_config()
            logging_cfg = config.get("logging", {})
            if not log_file and ("log_dir" not in logging_cfg or not logging_cfg["log_dir"]):
                raise ValueError(
                    "AuditLogComponent requires 'log_dir' to be explicitly defined in config under [logging].log_dir"
                )
            self.log_dir = logging_cfg.get("log_dir") or (
                os.path.dirname(os.path.abspath(log_file)) if log_file else "."
            )
            if verbose is None:
                self.verbose = logging_cfg.get("verbose", False)
            else:
                self.verbose = verbose
        else:
            self.log_dir = log_dir
            self.verbose = verbose if verbose is not None else False

        if log_file:
            self.log_file = log_file
            os.makedirs(os.path.dirname(os.path.abspath(self.log_file)), exist_ok=True)
        else:
            os.makedirs(self.log_dir, exist_ok=True)
            session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = os.path.join(self.log_dir, f"session_{session_id}.jsonl")
        print(f"[AuditLogger:{self.thread_id}] Writing session log to {self.log_file}")

    @staticmethod
    def _serialize_tool_calls(raw_tool_calls: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for tc in raw_tool_calls or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                name = fn.get("name") if isinstance(fn, dict) and "name" in fn else tc.get("name")
                arguments = (
                    fn.get("arguments")
                    if isinstance(fn, dict) and "arguments" in fn
                    else tc.get("arguments")
                )
                entry: Dict[str, Any] = {"name": name, "arguments": arguments}
                if tc.get("id"):
                    entry["id"] = tc["id"]
                out.append(entry)
            else:
                fn = getattr(tc, "function", None)
                entry = {
                    "name": getattr(fn, "name", None) if fn is not None else getattr(tc, "name", None),
                    "arguments": getattr(fn, "arguments", None) if fn is not None else getattr(tc, "arguments", None),
                }
                tc_id = getattr(tc, "id", None)
                if tc_id:
                    entry["id"] = tc_id
                out.append(entry)
        return out

    @classmethod
    def _serialize_message_dict(cls, msg: Dict[str, Any]) -> Dict[str, Any]:
        safe_msg: Dict[str, Any] = {
            "role": msg.get("role"),
            "content": msg.get("content"),
        }
        if msg.get("reasoning"):
            safe_msg["reasoning"] = msg["reasoning"]
        if msg.get("model"):
            safe_msg["model"] = msg["model"]
        if msg.get("tool_calls"):
            safe_msg["tool_calls"] = cls._serialize_tool_calls(msg["tool_calls"])
        if msg.get("tool_call_id"):
            safe_msg["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            safe_msg["name"] = msg["name"]
        return safe_msg

    def _write_log(self, event_name: str, payload: Dict[str, Any]):
        """Helper to serialize and write an event to the JSONL file."""
        try:
            serializable_payload: Dict[str, Any] = {}
            include_agent_state = self.verbose and event_name in ("before_llm_call", "after_llm_call")

            for k, v in payload.items():
                if k == "agent":
                    if include_agent_state:
                        # In verbose mode on full LLM turn hooks, dump working memory context
                        try:
                            messages = [
                                self._serialize_message_dict(msg)
                                for msg in getattr(v, "messages", [])
                                if isinstance(msg, dict)
                            ]
                            serializable_payload["agent_state"] = {"messages": messages}
                        except Exception:
                            serializable_payload["agent_state"] = "Error serializing agent state"
                    continue  # Never serialize the live AgentCore instance itself

                if k == "message" and isinstance(v, dict):
                    serializable_payload[k] = self._serialize_message_dict(v)
                elif k == "messages" and isinstance(v, list):
                    serializable_payload[k] = [
                        self._serialize_message_dict(msg) if isinstance(msg, dict) else str(msg)
                        for msg in v
                    ]
                elif k == "response":
                    try:
                        serializable_payload[k] = v.model_dump()
                    except Exception:
                        serializable_payload[k] = "Error serializing raw response object"
                else:
                    serializable_payload[k] = v

            agent_obj = payload.get("agent") or getattr(self, "agent", None)
            resolved_thread_id = (
                payload.get("thread_id")
                or getattr(agent_obj, "thread_id", None)
                or self.thread_id
                or "main"
            )
            log_entry = {
                "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "thread_id": resolved_thread_id,
                "event": event_name,
                "payload": serializable_payload,
            }

            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

        except Exception as e:
            print(f"[AuditLogger Error] Failed to serialize event '{event_name}': {e}")

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        # Skip high-frequency idle/housekeeping ticks
        if event_name in ("context_window_check", "agent_suspended"):
            return

        # Only log massive full-prompt before/after_llm_call dumps when verbose is True;
        # all lightweight narrative events (message_added, tool_executed, boost_activated/deactivated,
        # subconscious_recall_injected, assistant_briefing_injected, worldview_injected,
        # assistant_notes_updated, assistant_note_compacted, memory_compaction_sweep_completed)
        # are always recorded regardless of verbose.
        if event_name in ("before_llm_call", "after_llm_call") and not self.verbose:
            return

        self._write_log(event_name, payload)
