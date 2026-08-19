# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

**RCA-TicketGenie** is a **ServiceNow order-fallout remediation assistant** for a
telecom OSS/BSS context. For each *open* fallout ticket it retrieves the most
similar *closed* tickets, validates the current system state with a deterministic
check, and produces a recommended resolution + remediation. A human agent reviews
it and, on approval, the exact recommendation is posted **as a comment** on the
ServiceNow ticket.

**Recommend-only + human-in-the-loop.** The app NEVER closes, resolves, or
transitions a ticket. The only write it performs is posting a comment (a
low-privilege action). Approval posts the *exact* text the agent saw/edited — the
LLM is not re-run on approve.

> History note: this replaced an earlier Jira + LangGraph triage app. Anything
> referencing Jira, LangGraph, a chat UI, or voice/Whisper is vestigial. Two old
> endpoints (`/transcribe`, `/add-to-watchlist`) and `data_manager.py` still exist
> in the backend but nothing in the current UI calls them.

## Architecture

```
ServiceNow (incidents)
   │  read incidents, parse the labelled block inside the `comments` journal field
   ▼
Backend (FastAPI, backend/)
   ├─ servicenow_client.py   read + post_comment (never closes)
   ├─ fallout_store.py       ChromaDB + BM25 hybrid search over CLOSED tickets (the KB)
   ├─ fallout_engine.py      recommend(): retrieve → route tool → validate → generate → decide
   ├─ validation_tools.py    @tool registry — deterministic system-state checks
   ├─ provisioning_store.py  mock OMS inventory (data/provisioning_data.json)
   ├─ prompts.py             all LLM system prompts + user-prompt builders
   ├─ fallout_api.py         /fallout/* endpoints
   ├─ fake_tickets.py        synthetic demo tickets (data/fake_tickets.json)
   └─ mcp_server.py          exposes the same checks as MCP tools
   ▼
Frontend (React + Vite + Tailwind, frontend/)
   ├─ App.jsx                state container (queue → recommend → approve)
   ├─ components/QueueSidebar.jsx        open queue
   ├─ components/RecommendationView.jsx  the recommendation + approve/edit bar
   ├─ components/SimilarTicket.jsx       expandable historical-match breakdown
   └─ components/ui.jsx                  shared presentational primitives
```

### The recommendation pipeline (`fallout_engine.recommend`)

1. **RETRIEVE** top-K similar *closed* tickets via hybrid search.
2. **ROUTE** — an LLM router reads how those tickets were resolved + the available
   tools and picks WHICH validation tool to run and which identifiers to pull.
3. **VALIDATE** — the chosen tool runs **deterministically** and returns a verdict
   (`confirmed` / `ambiguous` / `not_confirmed`). If no tool fits but grounding is
   strong, the verdict is `not_applicable` (neutral, not a failure).
4. **GENERATE** — a *Resolution* (history-only, from the top-3 matches; always
   produced) and a *Remediation* (validation-driven; only when a tool ran).
5. **DECIDE** — `recommend` vs `needs_review`, with a confidence level.

The LLM **routes and writes prose**; the **verdict and pulled identifiers are
deterministic**. Retrieval confidence gate: `SIM_STRONG = 0.60`.

### ServiceNow data quirk (important)

Native incident fields are NOT populated. Every structured field (State, Location
ID, order refs, Service Type, Resolution Code, Description, Work/Resolution Notes)
lives as a labelled text block inside the `comments` journal field.
`servicenow_client._canonical_block()` picks the newest journal entry containing
both `Location ID:` and `Description:`; `_parse_block()` is generic
(`Label: value` → fields, bare `Label:` → sections), so new fallout types need no
parser change. Fallout tickets are found by `short_descriptionLIKEfallout`.

### Embedding policy

Problem-side ONLY: `short_description + description + subcategory + service_type`.
The **resolution is never embedded** (it's the answer — embedding it would break
query/document symmetry). Everything else rides in Chroma metadata and is used
after retrieval.

## Running

Backend (from `backend/`, needs the env vars below):

```bash
uvicorn main:app --port 8000
```

Frontend (from `frontend/`, Vite dev server on **5050**):

```bash
npm install
npm run dev
```

CORS in `main.py` allows ports 5050 / 5173 / 5174. The frontend calls the backend
at `http://localhost:8000` (`frontend/src/api.js`).

Optional MCP server (exposes the validation checks as MCP tools):

```bash
python mcp_server.py            # Streamable HTTP at http://127.0.0.1:8765/mcp
python mcp_server.py --stdio    # stdio transport
```

## Configuration (`backend/.env`)

Create `backend/.env` (do NOT commit it — it is gitignored). Keys used:

| Key | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI chat + embeddings |
| `OPENAI_MODEL` | chat model (default `gpt-4o`) |
| `OPENAI_EMBED_MODEL` | embedding model (default `text-embedding-3-small`) |
| `SERVICENOW_INSTANCE` | instance base URL |
| `SERVICENOW_USER` / `SERVICENOW_PASSWORD` | ServiceNow Table API basic auth |

`JIRA_*` and `NGROK_AUTHTOKEN` keys are vestigial from the old app and unused.

## Conventions & gotchas

- **Never add a write beyond `post_comment`.** No close/resolve/transition.
- **Approve posts stored text**, it does not re-run the LLM — keep it that way so
  what's written is exactly what the human approved.
- **Verdicts are deterministic.** Add new checks as `@tool` functions in
  `validation_tools.py`; the LLM only routes to them. Mirror new tools in
  `mcp_server.py` with a thin wrapper.
- **All prompts live in `prompts.py`** — keep them there, not inline.
- **Data files** (`data/*.json`, `data/chroma_db/`) are read fresh where noted so
  they can be edited without a restart. `data/chroma_db/` is gitignored.
- **Secrets: never commit `backend/.env`.** If a real key is ever committed, rotate
  it — gitignore does not un-track an already-committed file.
