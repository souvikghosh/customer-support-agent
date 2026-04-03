"""
Shared state definition for the customer support agent graph.

LangGraph passes this state dict through every node. Each node can read
any field and return a partial update — only the returned keys are merged.

The `add_messages` reducer on `messages` appends new messages instead of
overwriting, which is what we want for a conversation history.

State persists across turns via MemorySaver — so `attempt_count`, `escalated`,
and `ticket_id` survive between user messages in the same session.
"""

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class SupportState(TypedDict):
    # Full conversation history — reducer appends, never overwrites
    messages: Annotated[list, add_messages]

    # Classified intent for the current user turn
    # Values: "faq" | "technical" | "billing" | "escalate" | "greeting"
    intent: str

    # KB articles retrieved for the current turn
    kb_results: list[str]

    # How many times the agent has tried to resolve this session
    # Increments each turn. Auto-escalates when it exceeds MAX_ATTEMPTS.
    attempt_count: int

    # Whether the issue has been flagged for human escalation
    escalated: bool

    # Support ticket ID — set once escalation occurs
    ticket_id: Optional[str]
