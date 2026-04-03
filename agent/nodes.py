"""
Graph nodes for the customer support agent.

Each node is a plain Python function that receives the current SupportState
and returns a partial state update (only the keys it wants to modify).

Node responsibilities:
  classify_intent   — reads the latest user message, determines intent
  answer_from_kb    — retrieves KB articles, generates a grounded response
  technical_support — ReAct agent with diagnostic tools for technical issues
  billing_support   — handles billing and subscription questions
  human_escalation  — creates a ticket, writes a handoff summary, informs user
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.prebuilt import create_react_agent

from agent.state import SupportState
from agent.tools import (
    search_knowledge_base,
    check_account_status,
    reset_user_session,
    check_integration_status,
    check_system_status,
)
from data.knowledge_base import search as kb_search
from storage.tickets import create_ticket

# Maximum automated resolution attempts before forcing human escalation
MAX_ATTEMPTS = 3


def _get_llm(temperature: float = 0.0):
    """Return an LLM instance based on MODEL_PROVIDER env var."""
    from dotenv import load_dotenv
    load_dotenv()

    provider = os.getenv("MODEL_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-opus-4-6", temperature=temperature, max_tokens=1024)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o", temperature=temperature)


# ---------------------------------------------------------------------------
# Node: classify_intent
# ---------------------------------------------------------------------------

INTENT_SYSTEM_PROMPT = """You are a customer support triage agent for TaskFlow (a project management SaaS).

Read the user's latest message and classify their intent into one of these categories:

- faq        : General how-to questions, feature questions, policy questions
- technical  : Something is broken, not working, error messages, performance issues
- billing    : Charges, invoices, plan changes, payment methods, refunds
- escalate   : User is frustrated, explicitly asks for a human, or threat to cancel
- greeting   : Hello, hi, or other opening messages with no specific issue yet

Reply with ONLY the intent word. No explanation."""


def classify_intent(state: SupportState) -> dict:
    """
    Classify the user's latest message intent.

    Also increments attempt_count — each user turn is one resolution attempt.
    If the count exceeds MAX_ATTEMPTS, override intent to 'escalate' so the
    agent doesn't keep looping on an unresolvable issue.
    """
    llm = _get_llm(temperature=0.0)

    # Only send the last user message for classification (not full history)
    last_user_message = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )

    if last_user_message is None:
        return {"intent": "greeting", "attempt_count": state.get("attempt_count", 0)}

    response = llm.invoke([
        SystemMessage(content=INTENT_SYSTEM_PROMPT),
        HumanMessage(content=last_user_message.content),
    ])

    intent = response.content.strip().lower()

    # Guard: ensure only valid intents come through
    valid_intents = {"faq", "technical", "billing", "escalate", "greeting"}
    if intent not in valid_intents:
        intent = "faq"

    # Increment attempt counter
    new_count = state.get("attempt_count", 0) + 1

    # Force escalation if max attempts exceeded
    if new_count > MAX_ATTEMPTS and not state.get("escalated", False):
        print(f"[Triage] Max attempts ({MAX_ATTEMPTS}) reached — escalating.")
        intent = "escalate"

    print(f"[Triage] Intent: {intent} (attempt {new_count})")
    return {"intent": intent, "attempt_count": new_count}


# ---------------------------------------------------------------------------
# Node: answer_from_kb
# ---------------------------------------------------------------------------

ANSWER_SYSTEM_PROMPT = """You are a helpful customer support agent for TaskFlow (a project management SaaS).

Answer the user's question using the knowledge base articles provided.
- Be friendly, clear, and concise.
- Give step-by-step instructions when appropriate.
- If the KB articles don't fully answer the question, say so honestly and suggest contacting support.
- Do NOT make up features or policies not mentioned in the KB.
- End your response by asking if this resolved their issue."""


def answer_from_kb(state: SupportState) -> dict:
    """
    Retrieve relevant KB articles and generate a grounded answer.

    Used for FAQ and general inquiries. Falls back to a generic helpful
    response if no relevant articles are found.
    """
    llm = _get_llm(temperature=0.3)

    # Get the latest user message for the KB search query
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )

    # Retrieve relevant KB articles
    articles = kb_search(last_user_msg, top_k=3)
    kb_context = "\n\n---\n\n".join(articles) if articles else "No relevant articles found."

    messages = [
        SystemMessage(content=ANSWER_SYSTEM_PROMPT),
        SystemMessage(content=f"Knowledge base context:\n\n{kb_context}"),
        *state["messages"],
    ]

    response = llm.invoke(messages)
    return {"messages": [response], "kb_results": articles}


# ---------------------------------------------------------------------------
# Node: technical_support
# ---------------------------------------------------------------------------

TECH_SUPPORT_PROMPT = """You are a technical support specialist for TaskFlow (a project management SaaS).

A user has a technical problem. Use your tools to diagnose and resolve it:
1. Search the knowledge base first — the answer is often there.
2. Check system status if they report the app not working.
3. Check account status if they have login or access issues.
4. Reset their session if they're stuck in a broken state.
5. Check integration status if they report a broken integration.

Be methodical. Try the most likely solution first.
If you cannot resolve the issue after using available tools, say clearly:
"I wasn't able to resolve this automatically and will escalate to our technical team."

Always be empathetic and keep the user informed of what you're doing."""


def technical_support(state: SupportState) -> dict:
    """
    ReAct agent that uses diagnostic tools to resolve technical issues.

    The agent can search the KB, check account/system/integration status,
    and reset user sessions. It loops (reason → act → observe) until it
    either resolves the issue or exhausts its options.
    """
    llm = _get_llm(temperature=0.0)

    tools = [
        search_knowledge_base,
        check_account_status,
        reset_user_session,
        check_integration_status,
        check_system_status,
    ]

    agent = create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=TECH_SUPPORT_PROMPT,
    )

    result = agent.invoke({"messages": state["messages"]})
    last_response = result["messages"][-1]

    return {"messages": [last_response]}


# ---------------------------------------------------------------------------
# Node: billing_support
# ---------------------------------------------------------------------------

BILLING_SYSTEM_PROMPT = """You are a billing support specialist for TaskFlow (a project management SaaS).

Handle billing inquiries accurately and empathetically.

What you know:
- Billing cycles: 1st of each month
- Plans: Free (5 members, 2GB), Pro ($12/user/month, unlimited members, 50GB), Enterprise (custom)
- Annual plans: 20% discount
- Accepted cards: Visa, Mastercard, Amex
- Refund policy: Refunds available within 14 days of charge for annual plans. Monthly plans: no refunds.
- Billing contact: billing@taskflow.io
- Invoice changes: Cannot be backdated.

If the user wants a refund or plan change, provide the exact steps.
If they have a dispute you cannot resolve, tell them to email billing@taskflow.io and that response time is 1 business day.
Always confirm: is there anything else I can help you with?"""


def billing_support(state: SupportState) -> dict:
    """
    Handle billing and subscription inquiries directly using LLM knowledge
    of TaskFlow's billing policies (no tools needed for most billing questions).
    """
    llm = _get_llm(temperature=0.2)

    messages = [
        SystemMessage(content=BILLING_SYSTEM_PROMPT),
        *state["messages"],
    ]

    response = llm.invoke(messages)
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Node: human_escalation
# ---------------------------------------------------------------------------

ESCALATION_SUMMARY_PROMPT = """You are preparing a support ticket handoff.

Summarize the conversation below in 3-5 sentences for a human support agent.
Include:
1. What the user's issue is
2. What was already tried (if anything)
3. Why it couldn't be resolved automatically
4. Suggested priority: low / medium / high / urgent

Format as:
SUBJECT: [one-line issue summary]
PRIORITY: [low/medium/high/urgent]
SUMMARY: [3-5 sentences]"""


def human_escalation(state: SupportState) -> dict:
    """
    Escalate the conversation to a human support agent.

    Steps:
    1. Summarize the conversation for the human agent
    2. Create a support ticket with full conversation history
    3. Respond to the user with the ticket ID and next steps
    """
    llm = _get_llm(temperature=0.0)

    # Build a text transcript of the conversation
    transcript = []
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            transcript.append(f"USER: {msg.content}")
        elif isinstance(msg, AIMessage):
            transcript.append(f"AGENT: {msg.content}")

    transcript_text = "\n".join(transcript)

    # Generate handoff summary for the human agent
    summary_response = llm.invoke([
        SystemMessage(content=ESCALATION_SUMMARY_PROMPT),
        HumanMessage(content=f"Conversation:\n{transcript_text}"),
    ])

    summary_text = summary_response.content.strip()

    # Parse subject and priority from the summary
    subject = "Customer support escalation"
    priority = "medium"
    for line in summary_text.split("\n"):
        if line.startswith("SUBJECT:"):
            subject = line.replace("SUBJECT:", "").strip()
        elif line.startswith("PRIORITY:"):
            priority = line.replace("PRIORITY:", "").strip().lower()
            if priority not in {"low", "medium", "high", "urgent"}:
                priority = "medium"

    # Create the ticket
    ticket_id = create_ticket(
        subject=subject,
        description=summary_text,
        priority=priority,
        conversation_history=transcript,
    )

    print(f"[Escalation] Ticket created: {ticket_id} (priority: {priority})")

    # Inform the user
    user_message = AIMessage(content=(
        f"I've escalated your case to our support team. 🎫\n\n"
        f"**Ticket ID: {ticket_id}**\n\n"
        f"A human agent will review your conversation and follow up within:\n"
        f"- Urgent/High: 2 business hours\n"
        f"- Medium: 1 business day\n"
        f"- Low: 2 business days\n\n"
        f"You'll receive an email confirmation shortly. "
        f"You can reference ticket **{ticket_id}** in any follow-up messages. "
        f"Is there anything else I can help you with in the meantime?"
    ))

    return {
        "messages": [user_message],
        "escalated": True,
        "ticket_id": ticket_id,
    }


# ---------------------------------------------------------------------------
# Node: greet
# ---------------------------------------------------------------------------

GREETING_SYSTEM_PROMPT = """You are a friendly customer support agent for TaskFlow, a project management SaaS.

The user has just started a conversation. Greet them warmly and ask how you can help.
Keep it short — 2-3 sentences maximum. Don't list every feature you support."""


def greet(state: SupportState) -> dict:
    """Respond to greeting messages and prompt the user to describe their issue."""
    llm = _get_llm(temperature=0.5)
    response = llm.invoke([
        SystemMessage(content=GREETING_SYSTEM_PROMPT),
        *state["messages"],
    ])
    return {"messages": [response]}
