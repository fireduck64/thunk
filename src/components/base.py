from typing import Any, Callable, Dict, List, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])


def read_only_tool(func: _F) -> _F:
    """Marks a component tool method as strictly read-only (safe for Librarian / inspection workers)."""
    setattr(func, "_read_only", True)
    return func


class BaseComponent:
    """
    The foundational class for all modules attached to the Agent Core.
    """
    agent: Any = None # Will be populated by AgentCore during registration
    
    def get_system_prompt_addition(self) -> str:
        """Return text to be appended to the agent's main system prompt."""
        return ""

    def get_tools(self) -> List[Callable]:
        """Return a list of Python functions to be exposed as tools to the LLM."""
        return []

    def get_read_only_tools(self) -> List[Callable]:
        """Return the subset of `get_tools()` marked with `@read_only_tool`."""
        return [f for f in self.get_tools() if getattr(f, "_read_only", False)]

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        """
        Hook into the event bus. 
        Examples: 'agent_start', 'before_llm_call', 'tool_executed'
        """
        pass
