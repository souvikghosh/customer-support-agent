"""
Simple ticket store — persists support tickets to a JSON file.

In production this would be a database (Postgres, Jira, Zendesk API, etc.).
Here we use a flat JSON file so the project has zero infrastructure dependencies
and can be run anywhere.
"""

import json
import os
import uuid
import datetime
from typing import Optional

_TICKET_FILE = os.path.join(os.path.dirname(__file__), "tickets.json")


def _load() -> dict:
    """Load all tickets from disk."""
    if not os.path.exists(_TICKET_FILE):
        return {}
    with open(_TICKET_FILE) as f:
        return json.load(f)


def _save(tickets: dict) -> None:
    """Persist tickets to disk."""
    with open(_TICKET_FILE, "w") as f:
        json.dump(tickets, f, indent=2)


def create_ticket(
    subject: str,
    description: str,
    priority: str = "medium",
    conversation_history: Optional[list[str]] = None,
) -> str:
    """
    Create a new support ticket and return its ID.

    Args:
        subject: Short description of the issue.
        description: Full issue details.
        priority: "low" | "medium" | "high" | "urgent"
        conversation_history: Prior chat messages for agent context.

    Returns:
        Ticket ID string (e.g. "TKT-3a7f2b")
    """
    tickets = _load()
    ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"

    tickets[ticket_id] = {
        "id": ticket_id,
        "subject": subject,
        "description": description,
        "priority": priority,
        "status": "open",
        "created_at": datetime.datetime.utcnow().isoformat(),
        "conversation_history": conversation_history or [],
    }

    _save(tickets)
    return ticket_id


def get_ticket(ticket_id: str) -> Optional[dict]:
    """Retrieve a ticket by ID. Returns None if not found."""
    return _load().get(ticket_id)


def list_tickets() -> list[dict]:
    """Return all tickets sorted by creation time (newest first)."""
    tickets = _load()
    return sorted(tickets.values(), key=lambda t: t["created_at"], reverse=True)
