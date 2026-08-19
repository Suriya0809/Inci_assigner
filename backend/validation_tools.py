"""
Validation Tools
----------------
Each "check the current system state" operation is a function registered with the
@tool decorator. A tool has a name, a description (its docstring), a JSON input
schema, and a DETERMINISTIC body that pulls the relevant value from a system and
returns a validation verdict:

    { label, status, passed, summary, details: [{label, value}], data }
    status ∈ {"confirmed", "ambiguous", "not_confirmed"}

The verdict is deterministic (no LLM). An LLM ROUTER (fallout_engine) only decides
WHICH tool to run and WHICH identifiers to pass, guided by how similar tickets were
resolved — it never produces the verdict itself.

To support a new fallout type, add one more @tool below.
"""

import inspect
import provisioning_store

TOOLS = {}


class _Tool:
    def __init__(self, name, description, input_schema, fn):
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.fn = fn

    def run(self, identifiers: dict) -> dict:
        params = inspect.signature(self.fn).parameters
        kwargs = {k: v for k, v in (identifiers or {}).items() if k in params}
        return self.fn(**kwargs)

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def tool(name, description=None, input_schema=None):
    """Register a validation tool. Pulls a system value -> deterministic verdict."""
    def deco(fn):
        TOOLS[name] = _Tool(
            name,
            (description or fn.__doc__ or "").strip(),
            input_schema or {"type": "object", "properties": {}, "required": []},
            fn,
        )
        return fn
    return deco


def _verdict(status, summary, details=None, data=None):
    return {
        "label": "Validation",
        "status": status,
        "passed": status == "confirmed",
        "summary": summary,
        "details": details or [],
        "data": data or {},
    }


# ── provisioning domain ──────────────────────────────────────────────────

@tool(
    "provisioning.check_active_service",
    input_schema={
        "type": "object",
        "properties": {
            "location_id": {"type": "string", "description": "The Location ID to check, e.g. 'LOC-482910'."}
        },
        "required": ["location_id"],
    },
)
def check_active_service(location_id: str = "") -> dict:
    """Check the provisioning/OMS inventory for an existing active service at a
    Location ID and decide whether a new order there is a duplicate. Use this when
    the resolution involves verifying an already-provisioned / active service at a
    location."""
    service = provisioning_store.get_active_service(location_id) or {}
    found = bool(service)
    active = str(service.get("status", "")).lower() == "active"
    pending = bool(service.get("pending_disconnect"))
    if found and active and not pending:
        details = [
            {"label": "Active service", "value": service.get("service_id", "")},
            {"label": "Plan", "value": service.get("service_type", "")},
            {"label": "On telephone", "value": service.get("telephone_number", "")},
            {"label": "Standing", "value": service.get("standing", "")},
        ]
        return _verdict("confirmed", f"Active service confirmed at {location_id}.", details, service)
    if found and pending:
        return _verdict("ambiguous", f"Existing service at {location_id} is pending disconnect — may not be a duplicate.",
                        [{"label": "Active service", "value": service.get("service_id", "")},
                         {"label": "Status", "value": "Pending disconnect"}], service)
    return _verdict("not_confirmed", f"No active service found at {location_id} in the provisioning inventory.")


# ── registry API ─────────────────────────────────────────────────────────

def get_tool(name):
    return TOOLS.get(name)


def run_tool(name, identifiers: dict) -> dict:
    t = TOOLS.get(name)
    if t is None:
        return {"error": f"unknown tool: {name}"}
    return t.run(identifiers)


def tool_schemas() -> list:
    """All tool descriptors — for the router, /fallout/tools, or MCP."""
    return [t.schema() for t in TOOLS.values()]
