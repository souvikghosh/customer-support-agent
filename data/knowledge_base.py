"""
Knowledge base for TaskFlow — a fictional project management SaaS.

Articles are loaded into ChromaDB on first run. The collection is persisted
to disk so subsequent runs don't re-index.

This module exposes a single function: `search(query, top_k)` that returns
the most relevant article excerpts for a given user query.
"""

import os
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# ---------------------------------------------------------------------------
# Knowledge base articles
# ---------------------------------------------------------------------------

ARTICLES = [
    {
        "id": "kb-001",
        "title": "How to reset your password",
        "content": (
            "To reset your TaskFlow password: go to the login page and click 'Forgot password'. "
            "Enter your email address and you'll receive a reset link within 5 minutes. "
            "The link expires after 24 hours. If you don't receive the email, check your spam folder "
            "or contact support. Admins can also reset passwords for team members via Settings → Team → Users."
        ),
    },
    {
        "id": "kb-002",
        "title": "Inviting team members",
        "content": (
            "To invite team members to your TaskFlow workspace: go to Settings → Team → Invite Members. "
            "Enter their email address and select a role (Admin, Member, or Viewer). "
            "Free plan allows up to 5 members. Pro plan allows unlimited members. "
            "Invites expire after 7 days. Resend an invite from Settings → Team → Pending Invites."
        ),
    },
    {
        "id": "kb-003",
        "title": "Billing and invoices",
        "content": (
            "TaskFlow bills on the 1st of each month for the prior month's usage. "
            "Invoices are emailed to the billing contact and available in Settings → Billing → Invoices. "
            "We accept Visa, Mastercard, and American Express. "
            "Annual plans receive a 20% discount. To update payment methods go to Settings → Billing → Payment Method. "
            "Invoices cannot be backdated. For billing disputes email billing@taskflow.io."
        ),
    },
    {
        "id": "kb-004",
        "title": "API rate limits",
        "content": (
            "TaskFlow API rate limits: Free plan — 100 requests/minute, 10,000/day. "
            "Pro plan — 1,000 requests/minute, 100,000/day. "
            "Enterprise — custom limits. "
            "Rate limit headers are returned with every response: X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset. "
            "When you exceed the limit, requests return HTTP 429. Implement exponential backoff to handle 429s gracefully."
        ),
    },
    {
        "id": "kb-005",
        "title": "Slack and GitHub integrations",
        "content": (
            "To connect Slack: Settings → Integrations → Slack → Authorize. "
            "TaskFlow sends notifications to a Slack channel when tasks are completed or deadlines approach. "
            "To connect GitHub: Settings → Integrations → GitHub → Authorize. "
            "Link a GitHub repo to a project. Pull request status will appear on linked tasks automatically. "
            "To disconnect an integration: Settings → Integrations → [name] → Disconnect."
        ),
    },
    {
        "id": "kb-006",
        "title": "Exporting your data",
        "content": (
            "To export TaskFlow data: Settings → Data → Export. Choose CSV (tasks and comments) "
            "or JSON (full workspace snapshot). Exports are emailed within 30 minutes for large workspaces. "
            "Small workspaces download immediately. Exports include: tasks, subtasks, comments, attachments metadata, "
            "and member activity. Attachment files are bundled in a ZIP. Free plan: one export per month. Pro: unlimited."
        ),
    },
    {
        "id": "kb-007",
        "title": "Storage limits and file attachments",
        "content": (
            "Storage limits by plan: Free — 2 GB total workspace storage. Pro — 50 GB. Enterprise — unlimited. "
            "Individual file size limit: 25 MB on Free, 250 MB on Pro. "
            "To view storage usage: Settings → Billing → Storage. "
            "To free up storage, delete unused attachments from tasks or archive completed projects. "
            "Storage overages block new uploads but do not delete existing files."
        ),
    },
    {
        "id": "kb-008",
        "title": "Two-factor authentication (2FA)",
        "content": (
            "To enable 2FA: Profile → Security → Two-Factor Authentication → Enable. "
            "Scan the QR code with an authenticator app (Google Authenticator, Authy, 1Password). "
            "Save your backup codes — they're shown once. "
            "Admins can enforce 2FA for all workspace members via Settings → Security → Require 2FA. "
            "If you lose your authenticator, use a backup code or contact support with photo ID verification."
        ),
    },
    {
        "id": "kb-009",
        "title": "Changing or cancelling your plan",
        "content": (
            "To upgrade: Settings → Billing → Plans → Select Plan → Confirm. Upgrade takes effect immediately; "
            "you're charged a prorated amount for the remainder of the billing cycle. "
            "To downgrade: Settings → Billing → Plans → Downgrade. Downgrade takes effect at the next billing date. "
            "To cancel: Settings → Billing → Cancel Subscription. Your data is retained for 30 days after cancellation "
            "and then permanently deleted. Export your data before cancelling."
        ),
    },
    {
        "id": "kb-010",
        "title": "TaskFlow is not loading or showing an error",
        "content": (
            "If TaskFlow won't load: 1) Clear browser cache and cookies. 2) Try a different browser. "
            "3) Disable browser extensions (especially ad blockers). 4) Check status.taskflow.io for outages. "
            "5) Try incognito/private mode. "
            "If you see 'Service Unavailable', there may be a temporary outage — check status.taskflow.io. "
            "If the issue persists after 30 minutes, contact support with your browser version and a screenshot."
        ),
    },
    {
        "id": "kb-011",
        "title": "Notifications and email settings",
        "content": (
            "To manage notifications: Profile → Notifications. You can configure alerts for task assignments, "
            "comments, due date reminders, and @mentions. "
            "Email digest options: real-time, daily summary, or weekly summary. "
            "To unsubscribe from a specific task's notifications, open the task and click the bell icon → Unsubscribe. "
            "Mobile push notifications require the TaskFlow mobile app (iOS and Android)."
        ),
    },
    {
        "id": "kb-012",
        "title": "Permissions and roles",
        "content": (
            "TaskFlow has three roles: Admin, Member, Viewer. "
            "Admins can manage billing, invite/remove members, create/delete projects, and change settings. "
            "Members can create and edit tasks, comment, and manage their own projects. "
            "Viewers can only read tasks and comments — they cannot create or edit. "
            "Role changes take effect immediately. Only Admins can change roles (Settings → Team → Users → Edit Role)."
        ),
    },
]


# ---------------------------------------------------------------------------
# ChromaDB setup
# ---------------------------------------------------------------------------

_COLLECTION_NAME = "taskflow_kb"
_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma")

_client = None
_collection = None


def _get_collection():
    """Lazy-initialize ChromaDB and return the KB collection."""
    global _client, _collection

    if _collection is not None:
        return _collection

    _client = chromadb.PersistentClient(path=_PERSIST_DIR)
    embedding_fn = DefaultEmbeddingFunction()

    # Create or retrieve the existing collection
    _collection = _client.get_or_create_collection(
        name=_COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    # Index articles if the collection is empty
    if _collection.count() == 0:
        print("[KB] Indexing knowledge base articles...")
        _collection.add(
            ids=[a["id"] for a in ARTICLES],
            documents=[f"{a['title']}\n\n{a['content']}" for a in ARTICLES],
            metadatas=[{"title": a["title"]} for a in ARTICLES],
        )
        print(f"[KB] Indexed {len(ARTICLES)} articles.")

    return _collection


def search(query: str, top_k: int = 3) -> list[str]:
    """
    Search the knowledge base for articles relevant to the query.

    Args:
        query: The user's question or issue description.
        top_k: Number of articles to return.

    Returns:
        List of article strings (title + content), most relevant first.
    """
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=min(top_k, len(ARTICLES)))
    return results["documents"][0]  # list of strings
