"""
Fallout Remediation API
-----------------------
Endpoints the queue-driven agent UI consumes. Recommend-only + human-in-the-loop:
approving a recommendation posts a COMMENT to ServiceNow. It never closes,
resolves, or transitions the ticket.
"""

import os
import csv
from datetime import datetime
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional

import servicenow_client
import provisioning_store
import fallout_store
import fallout_engine
import validation_tools

router = APIRouter(prefix="/fallout", tags=["fallout"])

AUDIT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fallout_audit.csv")
AUDIT_COLUMNS = ["timestamp", "ticket", "resolution_code", "confidence", "best_match", "agent"]


class ApproveRequest(BaseModel):
    number: str
    comment: str                          # the EXACT text the agent approved (what they saw)
    agent: Optional[str] = ""
    resolution_code: Optional[str] = ""    # audit metadata, carried from the shown recommendation
    confidence: Optional[str] = ""
    best_match: Optional[str] = ""


class BreakdownRequest(BaseModel):
    number: str                       # the historical (closed) ticket to break down
    against: Optional[str] = None      # the open ticket it was matched against


def _audit(row: dict):
    new = not os.path.exists(AUDIT_PATH)
    with open(AUDIT_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=AUDIT_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


@router.get("/health")
def health():
    return {"status": "ok", "kb_size": fallout_store.count()}


@router.post("/rebuild-kb")
def rebuild_kb():
    n = fallout_store.build_kb()
    return {"status": "ok", "kb_size": n}


@router.get("/tickets")
def tickets():
    """The open fallout queue the agent works, plus the closed KB for reference.

    Also keeps the KB in sync with ServiceNow on every load: any incident that was
    newly closed, updated, re-opened, or deleted is reflected in the KB here — so
    the knowledge base tracks live ticket state without needing a restart."""
    all_t = servicenow_client.fetch_fallout_tickets()
    open_q = [t for t in all_t if not t["is_closed"]]
    kb = [t for t in all_t if t["is_closed"]]
    try:
        fallout_store.sync_kb(kb)   # incremental: only changed tickets re-embed
    except Exception as e:
        print(f"[FALLOUT] KB sync on queue load failed: {e}")
    return {"open": open_q, "closed": kb, "open_count": len(open_q), "kb_count": len(kb)}


@router.get("/recommend/{number}")
def recommend(number: str):
    return fallout_engine.recommend(number)


@router.post("/breakdown")
def breakdown(req: BreakdownRequest):
    """AI breakdown of one historical ticket (symptom correlation + root cause +
    resolution steps), matched against the open ticket. Read-only."""
    return fallout_engine.generate_breakdown(req.number, req.against)


@router.get("/provisioning")
def provisioning():
    return {"active_services": provisioning_store.all_active_services()}


@router.get("/tools")
def tools():
    """The registered validation tools (name / description / input schema).
    Function-calling / MCP shaped — ready for an LLM router or an MCP server."""
    return {"tools": validation_tools.tool_schemas()}


@router.post("/approve")
def approve(req: ApproveRequest):
    """Post the EXACT comment the agent approved to ServiceNow (never closes).

    The recommendation is generated ONCE in /recommend; this posts that stored,
    agent-approved text verbatim. It does NOT re-run the LLM — so what gets
    written is exactly what the human saw and approved (human-in-the-loop), and
    approval costs no extra LLM/retrieval calls."""
    if not (req.comment or "").strip():
        return {"success": False, "error": "no comment to post"}

    result = servicenow_client.post_comment(req.number, req.comment)

    _audit({
        "timestamp": datetime.now().isoformat(),
        "ticket": req.number,
        "resolution_code": req.resolution_code or "",
        "confidence": req.confidence or "",
        "best_match": req.best_match or "",
        "agent": req.agent or "",
    })

    return {"success": True, "posted": result, "comment": req.comment}
