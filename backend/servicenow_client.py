"""
ServiceNow Client
-----------------
Read + comment access to the fallout incidents in ServiceNow. This is the single
source of truth for ticket data (replacing the old Jira layer).

Design constraints (agreed with the product owner):
  * READ tickets and PARSE the labelled block that lives in the `comments`
    journal field (native incident fields are not populated).
  * WRITE ONLY as a comment (post_comment). This client NEVER closes,
    resolves, or transitions a ticket.
"""

import os
import re
import requests
from requests.auth import HTTPBasicAuth
from dotenv import load_dotenv

import truststore
truststore.inject_into_ssl()

import fake_tickets

load_dotenv()

INSTANCE = os.getenv("SERVICENOW_INSTANCE", "").rstrip("/")
USER = os.getenv("SERVICENOW_USER", "")
PASSWORD = os.getenv("SERVICENOW_PASSWORD", "")

AUTH = HTTPBasicAuth(USER, PASSWORD)
HEADERS = {"Accept": "application/json"}

# Fallout incidents are identified purely by short_description (native
# category/subcategory are not set on this instance).
FALLOUT_QUERY = "short_descriptionLIKEfallout^ORDERBYnumber"

INCIDENT_FIELDS = "number,sys_id,short_description,state,comments,sys_created_on,sys_updated_on"

# ── low-level HTTP ──────────────────────────────────────────────────────

def _table_get(table: str, params: dict) -> list:
    url = f"{INSTANCE}/api/now/table/{table}"
    resp = requests.get(url, auth=AUTH, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json().get("result", [])


def _dv(field):
    """Pull the display value from a sysparm_display_value=all field shape."""
    if isinstance(field, dict):
        return field.get("display_value", field.get("value", "")) or ""
    return field or ""


# ── comment-block parsing ───────────────────────────────────────────────

_ENTRY_SPLIT = re.compile(r"(?m)^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} - .+? \(Comments\)\s*$")

# A single-line "Label: value" field pair.
_FIELD_LINE = re.compile(r"^([A-Za-z][\w /#().&-]*?):[ \t]+(\S.*)$")
# A section header — a label on its own line with no value (e.g. "Description:").
_SECTION_HEADER = re.compile(r"^([A-Za-z][\w /#().&-]*?):[ \t]*$")


def _canonical_block(comments: str) -> str:
    """Return the most relevant comment block.

    The journal contains newest-first entries and often several near-duplicate
    re-saves. We take the FIRST (newest) entry that looks like a genuine fallout
    block (contains 'Location ID:' AND 'Description:'), falling back to the first
    entry that merely contains 'Location ID:'. This keeps parsing stable even as
    more comments are appended over time.
    """
    if not comments:
        return ""
    parts = _ENTRY_SPLIT.split(comments)
    parts = [p.strip() for p in parts if p.strip()]

    genuine = [p for p in parts if "Location ID:" in p and "Description:" in p]
    if genuine:
        return genuine[0]
    with_loc = [p for p in parts if "Location ID:" in p]
    if with_loc:
        return with_loc[0]
    # No structured block — return the whole thing so callers still get text.
    return comments.strip()


def _parse_block(block: str):
    """Generically split a labelled comment block into:
      - fields:   ordered list of {label, value} single-line 'Label: value' pairs
      - sections: dict of multi-line free-text sections keyed by their header
                  (e.g. 'Description', 'Work Notes', 'Resolution Notes').
    Fallout-type agnostic: whatever labels a ticket uses are captured, so new
    fallout types with different fields need no parser changes."""
    fields = []
    sections = {}
    current = None
    buf = []
    in_sections = False
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            if in_sections and current is not None:
                buf.append("")
            continue
        header = _SECTION_HEADER.match(line)          # 'Label:' with no value
        if header:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = header.group(1).strip()
            buf = []
            in_sections = True
            continue
        if in_sections:
            buf.append(line)
            continue
        pair = _FIELD_LINE.match(line)                # 'Label: value' on one line
        if pair:
            fields.append({"label": pair.group(1).strip(), "value": pair.group(2).strip()})
        elif fields:
            fields[-1]["value"] += " " + line          # continuation of prior value
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return fields, sections


def _first(pattern: str, text: str) -> str:
    m = re.search(pattern, text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def parse_ticket(raw: dict) -> dict:
    """Convert a raw incident record (sysparm_display_value=all) into a clean
    structured fallout record. Extraction is generic — every labelled line is
    captured in `fields`, every free-text section in `sections` — while a few
    convenience keys are derived for the remediation engine."""
    number = _dv(raw.get("number"))
    state = _dv(raw.get("state"))
    short_desc = _dv(raw.get("short_description"))
    comments = _dv(raw.get("comments"))
    block = _canonical_block(comments)

    fields, sections = _parse_block(block)
    fmap = {f["label"].lower(): f["value"] for f in fields}

    def sect(name):
        for k, v in sections.items():
            if k.lower() == name.lower():
                return v
        return ""

    # Order reference: Customer Order / Provisioning Request / Dispatch Request.
    order_ref, order_type = "", ""
    for label in ("Customer Order", "Provisioning Request", "Dispatch Request"):
        if fmap.get(label.lower()):
            order_ref, order_type = fmap[label.lower()], label
            break
    if not order_ref:
        order_ref = _first(r"((?:CO|PR|DR)-\d+)", block)

    location_id = fmap.get("location id") or _first(r"(LOC-\d+)", block)
    tn = fmap.get("tn") or _first(r"(\(\d{3}\)\s*\d{3}-\d{4})", short_desc)

    return {
        "number": number,
        "sys_id": _dv(raw.get("sys_id")),
        "state": state,
        "is_closed": state.strip().lower() in ("closed", "resolved"),
        "short_description": short_desc,
        "subcategory": fmap.get("subcategory", ""),
        "location_id": location_id,
        "tn": tn,
        "order_ref": order_ref,
        "order_type": order_type,
        "service_type": fmap.get("service type", ""),
        "resolution_code": fmap.get("resolution code", ""),
        "referenced_service_id": _first(r"(SVC-\d+)", block),
        "description": sect("Description"),
        "work_notes": sect("Work Notes"),
        "resolution_notes": sect("Resolution Notes"),
        # Generic, type-agnostic views for the dynamic UI:
        "fields": fields,
        "sections": [{"label": k, "text": v} for k, v in sections.items()],
        "updated": _dv(raw.get("sys_updated_on")),
    }


# ── public API ──────────────────────────────────────────────────────────

def fetch_fallout_tickets() -> list:
    """Fetch and parse every fallout incident. Returns a list of structured dicts."""
    rows = _table_get("incident", {
        "sysparm_query": FALLOUT_QUERY,
        "sysparm_fields": INCIDENT_FIELDS,
        "sysparm_display_value": "all",
        "sysparm_limit": 200,
    })
    # Real ServiceNow tickets, plus any synthetic demo tickets (data/fake_tickets.json).
    return [parse_ticket(r) for r in rows] + fake_tickets.all_fake()


def fetch_closed_kb() -> list:
    """Closed fallout tickets (with resolutions) — the historical knowledge base."""
    return [t for t in fetch_fallout_tickets() if t["is_closed"]]


def fetch_open_queue() -> list:
    """Open fallout tickets — the queue an agent works."""
    return [t for t in fetch_fallout_tickets() if not t["is_closed"]]


def get_ticket(number: str) -> dict | None:
    # Synthetic demo tickets are already in parsed shape — return them directly.
    fake = fake_tickets.get(number)
    if fake:
        return fake
    rows = _table_get("incident", {
        "sysparm_query": f"number={number}",
        "sysparm_fields": INCIDENT_FIELDS,
        "sysparm_display_value": "all",
        "sysparm_limit": 1,
    })
    return parse_ticket(rows[0]) if rows else None


def _sys_id_for(number: str) -> str | None:
    rows = _table_get("incident", {
        "sysparm_query": f"number={number}",
        "sysparm_fields": "sys_id",
        "sysparm_limit": 1,
    })
    return rows[0]["sys_id"] if rows else None


def post_comment(number: str, text: str) -> dict:
    """Append a customer-visible comment to a ticket. Does NOT change state,
    close, or resolve the ticket — comment only."""
    # Synthetic demo tickets don't exist in ServiceNow — simulate the post.
    if fake_tickets.is_fake(number):
        return {"number": number, "sys_id": None, "posted": False, "simulated": True,
                "note": "Demo ticket — comment was not posted to ServiceNow."}
    sys_id = _sys_id_for(number)
    if not sys_id:
        raise ValueError(f"Ticket {number} not found")
    url = f"{INSTANCE}/api/now/table/incident/{sys_id}"
    resp = requests.patch(
        url, auth=AUTH,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        json={"comments": text}, timeout=30,
    )
    resp.raise_for_status()
    return {"number": number, "sys_id": sys_id, "posted": True}
