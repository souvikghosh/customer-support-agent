"""
Tools available to the technical support agent.

These are LangChain @tool functions — the agent can call them freely
when trying to diagnose and resolve a user's technical issue.

In production these would call real APIs (Stripe, internal auth service, etc.).
Here they return realistic simulated responses so the agent behaves credibly.
"""

import random
from langchain_core.tools import tool
from data.knowledge_base import search as kb_search


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the TaskFlow knowledge base for help articles relevant to the query.

    Use this first for any technical question — the KB often has the answer.

    Args:
        query: The user's question or issue description.

    Returns:
        Top 3 relevant KB article excerpts, or a message if nothing is found.
    """
    results = kb_search(query, top_k=3)
    if not results:
        return "No relevant articles found in the knowledge base."

    formatted = "\n\n---\n\n".join(results)
    return f"Relevant KB articles:\n\n{formatted}"


@tool
def check_account_status(email: str) -> str:
    """
    Look up a user's account status by email address.

    Use this when the user reports login issues, access problems, or
    suspects their account has been suspended.

    Args:
        email: The user's email address.

    Returns:
        Account status string with plan, status, and last login info.
    """
    # Simulated — in production calls the auth/user service
    statuses = ["active", "active", "active", "suspended", "pending_verification"]
    plans = ["free", "pro", "pro", "enterprise"]

    status = random.choice(statuses)
    plan = random.choice(plans)

    return (
        f"Account: {email}\n"
        f"Status: {status}\n"
        f"Plan: {plan}\n"
        f"Last login: 2 hours ago\n"
        f"2FA: enabled"
    )


@tool
def reset_user_session(email: str) -> str:
    """
    Force-expire all active sessions for a user account.

    Use this when the user is stuck in a broken session state,
    seeing stale data, or experiencing unexplained UI errors.

    Args:
        email: The user's email address.

    Returns:
        Confirmation that sessions were cleared.
    """
    # Simulated — in production calls the session service
    return (
        f"All active sessions for {email} have been cleared. "
        "Ask the user to log in again. If the issue persists, escalate."
    )


@tool
def check_integration_status(integration_name: str) -> str:
    """
    Check the current status of a TaskFlow integration (Slack, GitHub, etc.).

    Use this when the user reports that an integration has stopped working.

    Args:
        integration_name: Name of the integration (e.g. "Slack", "GitHub", "Zapier").

    Returns:
        Integration health status and last sync time.
    """
    # Simulated
    statuses = [
        ("operational", "synced 5 minutes ago"),
        ("operational", "synced 1 hour ago"),
        ("degraded", "last sync failed 3 hours ago — retry in progress"),
        ("outage", "integration service is down — engineering is investigating"),
    ]
    status, detail = random.choice(statuses)

    return (
        f"Integration: {integration_name}\n"
        f"Status: {status}\n"
        f"Detail: {detail}\n"
        f"Status page: status.taskflow.io"
    )


@tool
def check_system_status() -> str:
    """
    Check the current operational status of TaskFlow services.

    Use this when the user reports the app is slow, not loading, or
    returning errors — a platform incident may be the root cause.

    Returns:
        Current status of all TaskFlow services.
    """
    # Simulated
    return (
        "TaskFlow System Status:\n"
        "  API:          operational\n"
        "  Web app:      operational\n"
        "  Integrations: operational\n"
        "  Notifications: minor degradation (some delays)\n"
        "Last updated: 3 minutes ago\n"
        "Full status: status.taskflow.io"
    )
