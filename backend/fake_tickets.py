"""
Fake / Demo Tickets
-------------------
Inject synthetic OPEN fallout tickets into the queue WITHOUT touching the
ServiceNow instance. Tickets are read from data/fake_tickets.json in the
already-parsed shape produced by servicenow_client.parse_ticket(), so they flow
through the whole pipeline (queue -> recommend -> breakdown) exactly like real
tickets — only the write-back is simulated.

Purely additive: real ServiceNow tickets are unaffected. Approving a fake ticket
returns a simulated result and never posts a comment to ServiceNow.

Turn off by setting "enabled": false (or deleting) data/fake_tickets.json.
"""

import os
import json

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fake_tickets.json")


def _load() -> list:
    """Read fresh on every call so the queue reflects live edits to the JSON."""
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    if not data.get("enabled", True):
        return []
    return data.get("tickets", [])


def all_fake() -> list:
    return _load()


def get(number: str) -> dict | None:
    for t in _load():
        if t.get("number") == number:
            return t
    return None


def is_fake(number: str) -> bool:
    return get(number) is not None
