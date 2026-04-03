# Customer Support Agent

A production-pattern customer support agent built with LangGraph. Handles multi-turn conversations, classifies intent, resolves issues automatically using a knowledge base and diagnostic tools, and escalates to a human agent when needed.

This project maps directly to the most common agentic AI system design interview question: *"Design a customer support agent with auto-response and human escalation."*

---

## Architecture

```
User message
     │
     ▼
classify_intent          ← LLM triage: faq / technical / billing / escalate
     │
     ├── faq       ──►  answer_from_kb        ← RAG over 12 KB articles (ChromaDB)
     │
     ├── technical ──►  technical_support     ← ReAct agent with diagnostic tools
     │                      ├── search_knowledge_base
     │                      ├── check_account_status
     │                      ├── reset_user_session
     │                      ├── check_integration_status
     │                      └── check_system_status
     │
     ├── billing   ──►  billing_support       ← LLM with billing policy context
     │
     └── escalate  ──►  human_escalation      ← Creates ticket, writes handoff summary
                            └── tickets.json  ← Persisted support tickets
```

**State persists across turns** via LangGraph's `MemorySaver`. The agent remembers conversation history, tracks resolution attempts, and auto-escalates after 3 failed attempts.

---

## Setup

```bash
git clone https://github.com/souvikghosh/customer-support-agent
cd customer-support-agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
```

---

## Usage

```bash
# Start a new support session
python main.py

# Resume a named session (preserves conversation history)
python main.py --session user-123

# List all created support tickets
python main.py --tickets
```

### Example conversation

```
You: My Slack integration stopped working yesterday

Agent: I'll check on that for you. Let me look at the current
       integration status...

       [checks check_integration_status tool]

       The Slack integration is showing a degraded status —
       the last sync failed 3 hours ago with a retry in progress.
       This is a known issue on our end. Expected resolution: 2 hours.
       You can monitor status.taskflow.io for updates.
       Did this answer your question?

You: I've been waiting 3 hours already, I need this fixed now

Agent: I completely understand your frustration — a broken integration
       directly impacts your team's workflow. I've escalated this to our
       technical team.

       Ticket ID: TKT-4A9F2C

       A human agent will follow up within 2 business hours.
```

---

## Key patterns demonstrated

| Pattern | Where |
|---------|-------|
| Intent classification → routing | `classify_intent` + `route_by_intent` |
| RAG with ChromaDB | `answer_from_kb` + `data/knowledge_base.py` |
| ReAct agent with tools | `technical_support` |
| Auto-escalation after N attempts | `classify_intent` (MAX_ATTEMPTS guard) |
| Multi-turn session memory | `MemorySaver` + `thread_id` |
| Structured ticket creation | `human_escalation` + `storage/tickets.py` |
| LLM-generated handoff summary | `human_escalation` (ESCALATION_SUMMARY_PROMPT) |

---

## Tech stack

- **LangGraph** — stateful multi-turn graph with MemorySaver checkpointing
- **LangChain** — LLM abstraction, tool definitions, ReAct agent
- **ChromaDB** — local vector store for knowledge base retrieval
- **Anthropic Claude** / **OpenAI GPT-4o** — switchable via `MODEL_PROVIDER` env var
