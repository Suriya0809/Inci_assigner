"""
MCP Server — OSS Remediation Checks
-----------------------------------
Exposes the validation checks as real MCP tools so any MCP client (an agent, an
LLM tool-use loop, Claude Desktop, etc.) can discover and call them.

Design:
  * Each tool is a THIN `@mcp.tool()` wrapper that delegates to `validation_tools`.
    The check logic lives in one place; the core app stays MCP-free + deterministic.
  * Tools return FACTS only — never a resolution or prose.
  * Adding a check for a new fallout type = add one ValidationTool in
    validation_tools.py + one small @mcp.tool() wrapper here.

Run:
    python mcp_server.py            # Streamable HTTP  (http://127.0.0.1:8765/mcp)
    python mcp_server.py --stdio    # stdio (for a local client like Claude Desktop)

Inspect:
    npx @modelcontextprotocol/inspector
"""

import sys
from mcp.server.fastmcp import FastMCP

import validation_tools

mcp = FastMCP("OSS Remediation Checks", host="127.0.0.1", port=8765)


# ── provisioning domain ──────────────────────────────────────────────────

@mcp.tool(name="provisioning.check_active_service")
def check_active_service(location_id: str) -> dict:
    """Check the provisioning/OMS inventory for an existing active service at a
    Location ID, and report whether a new order there would be a duplicate.

    Args:
        location_id: The Location ID to check, e.g. "LOC-482910".

    Returns:
        Facts only: found, active, pending_disconnect, is_duplicate, and the
        service record. Never a resolution.
    """
    return validation_tools.run_tool(
        "provisioning.check_active_service", {"location_id": location_id}
    )


if __name__ == "__main__":
    transport = "stdio" if "--stdio" in sys.argv else "streamable-http"
    print(f"[MCP] Starting 'OSS Remediation Checks' over {transport} ...")
    mcp.run(transport=transport)
