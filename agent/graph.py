"""
Customer support agent graph.

Graph structure (one turn per invocation):

    START
      │
      ▼
  classify_intent
      │
      ├─── "greeting"  ──► greet ──────────────────────► END
      │
      ├─── "faq"       ──► answer_from_kb ─────────────► END
      │
      ├─── "billing"   ──► billing_support ────────────► END
      │
      ├─── "technical" ──► technical_support ──────────► END
      │
      └─── "escalate"  ──► human_escalation ───────────► END

The graph is compiled with MemorySaver so state (attempt_count, escalated,
ticket_id) persists across multiple turns in the same session.

Each user message is a new graph invocation on the same thread_id.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import SupportState
from agent.nodes import (
    classify_intent,
    answer_from_kb,
    technical_support,
    billing_support,
    human_escalation,
    greet,
)


def route_by_intent(
    state: SupportState,
) -> Literal["greet", "answer_from_kb", "technical_support", "billing_support", "human_escalation"]:
    """
    Conditional edge: routes to the correct handler based on classified intent.
    """
    intent = state.get("intent", "faq")

    routing = {
        "greeting": "greet",
        "faq":       "answer_from_kb",
        "technical": "technical_support",
        "billing":   "billing_support",
        "escalate":  "human_escalation",
    }

    return routing.get(intent, "answer_from_kb")


def build_graph():
    """
    Build and compile the customer support agent graph.

    Returns a compiled LangGraph application ready to invoke.
    """
    memory = MemorySaver()
    builder = StateGraph(SupportState)

    # Register all nodes
    builder.add_node("classify_intent",    classify_intent)
    builder.add_node("greet",              greet)
    builder.add_node("answer_from_kb",     answer_from_kb)
    builder.add_node("technical_support",  technical_support)
    builder.add_node("billing_support",    billing_support)
    builder.add_node("human_escalation",   human_escalation)

    # Entry point: always classify first
    builder.add_edge(START, "classify_intent")

    # After classification, route to the appropriate handler
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        [
            "greet",
            "answer_from_kb",
            "technical_support",
            "billing_support",
            "human_escalation",
        ],
    )

    # All handlers terminate the turn
    for node in ["greet", "answer_from_kb", "technical_support", "billing_support", "human_escalation"]:
        builder.add_edge(node, END)

    return builder.compile(checkpointer=memory)


# Singleton graph — built once, reused across sessions
_graph = None


def get_graph():
    """Return the compiled graph, building it on first call."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
