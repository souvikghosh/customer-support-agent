"""
Customer Support Agent — interactive CLI

Simulates a multi-turn support conversation. Each user message is processed
by the LangGraph agent, which classifies intent and routes to the appropriate
handler (FAQ, technical, billing, or human escalation).

State persists across turns via MemorySaver — the agent remembers prior
messages and increments the attempt counter until the issue is resolved
or escalated.

Usage:
    python main.py                        # new session, random session ID
    python main.py --session my-session   # resume a named session
    python main.py --tickets              # list all created support tickets
"""

import sys
import os
import argparse
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# Add project root to path so imports work regardless of working directory
sys.path.insert(0, os.path.dirname(__file__))

from agent.graph import get_graph
from storage.tickets import list_tickets

# ---------------------------------------------------------------------------
# ANSI colour helpers for readable terminal output
# ---------------------------------------------------------------------------

def _cyan(text: str) -> str:
    return f"\033[96m{text}\033[0m"

def _green(text: str) -> str:
    return f"\033[92m{text}\033[0m"

def _yellow(text: str) -> str:
    return f"\033[93m{text}\033[0m"

def _dim(text: str) -> str:
    return f"\033[2m{text}\033[0m"


# ---------------------------------------------------------------------------
# Ticket listing mode
# ---------------------------------------------------------------------------

def show_tickets():
    """Print all support tickets in a readable table."""
    tickets = list_tickets()
    if not tickets:
        print("No tickets found.")
        return

    print(f"\n{'ID':<14} {'Priority':<10} {'Status':<10} {'Subject'}")
    print("-" * 70)
    for t in tickets:
        print(f"{t['id']:<14} {t['priority']:<10} {t['status']:<10} {t['subject'][:44]}")
    print()


# ---------------------------------------------------------------------------
# Interactive chat loop
# ---------------------------------------------------------------------------

def chat(session_id: str):
    """
    Run an interactive multi-turn support session.

    Each user message is one graph invocation. State (message history,
    attempt count, escalation status) persists across turns.
    """
    graph = get_graph()
    config = {"configurable": {"thread_id": session_id}}

    print(_cyan("\n╔══════════════════════════════════════╗"))
    print(_cyan("║   TaskFlow Customer Support Agent    ║"))
    print(_cyan("╚══════════════════════════════════════╝"))
    print(_dim(f"Session: {session_id}"))
    print(_dim("Type 'quit' or Ctrl-C to exit.\n"))

    while True:
        # Get user input
        try:
            user_input = input(_green("You: ")).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "bye"):
            print(_dim("Session ended."))
            break

        # Run one turn through the graph
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        # Extract and display the agent's latest response
        last_message = result["messages"][-1]
        if isinstance(last_message, AIMessage):
            print(f"\n{_cyan('Agent:')} {last_message.content}\n")

        # Show escalation notice if the session was just escalated
        if result.get("escalated") and result.get("ticket_id"):
            ticket_id = result["ticket_id"]
            print(_yellow(f"  [Ticket {ticket_id} created — a human agent will follow up]\n"))

        # Show intent classification for transparency (debug info)
        intent = result.get("intent", "")
        attempt = result.get("attempt_count", 0)
        print(_dim(f"  [{intent} | attempt {attempt}]"))
        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="TaskFlow Customer Support Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          Start a new support session
  python main.py --session user-123       Resume session 'user-123'
  python main.py --tickets                List all support tickets
        """,
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Session ID. Defaults to a random UUID (new session).",
    )
    parser.add_argument(
        "--tickets",
        action="store_true",
        help="List all support tickets and exit.",
    )
    args = parser.parse_args()

    if args.tickets:
        show_tickets()
        return

    session_id = args.session or str(uuid.uuid4())[:8]
    chat(session_id)


if __name__ == "__main__":
    main()
