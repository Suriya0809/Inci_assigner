"""
Fallout Remediation Engine
--------------------------
Resolution-driven pipeline (Option B):

    1. RETRIEVE  top-K similar CLOSED tickets from the KB (hybrid search).
    2. ROUTE     an LLM router reads HOW those similar tickets were resolved and the
                 available system-check tools, then picks WHICH tool to run and which
                 identifiers to pull from the current ticket.
    3. VALIDATE  the chosen tool runs DETERMINISTICALLY and returns a verdict
                 (confirmed / ambiguous / not_confirmed). If NO tool fits but the
                 historical grounding is strong, the verdict is 'not_applicable'
                 (a neutral state, not a failure).
    4. GENERATE  two separate outputs:
                   RESOLUTION  — history-only, combined from the top-3 similar tickets
                                 (each ticket's steps + a merged summary). Always produced.
                   REMEDIATION — validation-driven action steps, produced ONLY when a
                                 system tool actually ran.
    5. DECIDE    recommend vs needs_review.

The LLM ROUTES (picks the check) and writes prose (resolution + remediation). The
verdict and the pulled values are deterministic. Recommend-only: nothing is written
to ServiceNow here — approval posts a comment, and never closes the ticket.
"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv

import fallout_store
import validation_tools
import servicenow_client
import prompts

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SIM_STRONG = 0.60   # retrieval confidence gate

# Out-of-context / unmatched: genuinely could not be validated -> human review.
_NO_CHECK = {"label": "Remediation", "status": "not_confirmed", "passed": False,
             "summary": "No applicable system check was identified for this ticket.",
             "details": [], "data": {}}

# Real fallout type with strong historical grounding but no wired system-check tool.
# Not a failure — the Resolution block (combined from similar tickets) stands on its own.
_NO_TOOL = {"label": "Remediation", "status": "not_applicable", "passed": False,
            "summary": "No automated system check applies to this fallout type. The "
                       "resolution below is based on the closest historical resolutions.",
            "details": [], "data": {}}


def _parse_json(raw: str) -> dict:
    """Robustly extract a JSON object from an LLM response."""
    raw = (raw or "").strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1:
        raw = raw[start:end + 1]
    return json.loads(raw)


def _route_validation(ticket: dict, results: list) -> dict:
    """LLM router: pick which validation tool to run + identifiers, guided by how
    the similar tickets were resolved. Returns {tool, identifiers, rationale}.
    Only tool names in the registry are accepted (guardrail)."""
    tools = validation_tools.tool_schemas()
    user_prompt = prompts.build_router_user_prompt(ticket, results, tools)
    try:
        resp = _client.chat.completions.create(
            model=MODEL, max_tokens=300, temperature=0,
            messages=[{"role": "system", "content": prompts.ROUTER_SYSTEM_PROMPT},
                      {"role": "user", "content": user_prompt}],
        )
        data = _parse_json(resp.choices[0].message.content)
        tool = data.get("tool")
        if tool not in validation_tools.TOOLS:
            tool = None
        ids = data.get("identifiers")
        return {"tool": tool, "identifiers": ids if isinstance(ids, dict) else {},
                "rationale": str(data.get("rationale", "")).strip()}
    except Exception as e:
        print(f"[ENGINE] router failed: {e}")
        return {"tool": None, "identifiers": {}, "rationale": ""}


def _generate_remediation(ticket: dict, validation: dict, results: list) -> dict:
    """AI recommendation body: {summary, steps[]}, grounded in the retrieved
    historical resolutions + the validation verdict."""
    user_prompt = prompts.build_remediation_user_prompt(ticket, validation, results)
    try:
        resp = _client.chat.completions.create(
            model=MODEL, max_tokens=900, temperature=0.2,
            messages=[{"role": "system", "content": prompts.REMEDIATION_SYSTEM_PROMPT},
                      {"role": "user", "content": user_prompt}],
        )
        data = _parse_json(resp.choices[0].message.content)
        return {"summary": str(data.get("summary", "")).strip(),
                "steps": [str(s).strip() for s in (data.get("steps") or [])]}
    except Exception as e:
        print(f"[ENGINE] remediation generation failed: {e}")
        return {"summary": "", "steps": []}


def _generate_resolution(ticket: dict, results: list) -> dict:
    """History-only 'Resolution' block. For each of the top-3 similar resolved
    tickets it lays out that ticket's own resolution steps, then a merged summary
    that reconciles them for the current ticket. Needs NO validation tool.
    Returns {per_ticket: [{number, similarity, resolution_code, steps[]}], merged_summary}."""
    top = results[:3]

    def _skeleton():
        return [{"number": r["metadata"].get("number", ""),
                 "similarity": r["similarity"],
                 "resolution_code": r["metadata"].get("resolution_code", ""),
                 "steps": []} for r in top]

    if not top:
        return {"per_ticket": [], "merged_summary": ""}

    user_prompt = prompts.build_resolution_user_prompt(ticket, top)
    try:
        resp = _client.chat.completions.create(
            model=MODEL, max_tokens=1200, temperature=0.2,
            messages=[{"role": "system", "content": prompts.RESOLUTION_SYSTEM_PROMPT},
                      {"role": "user", "content": user_prompt}],
        )
        data = _parse_json(resp.choices[0].message.content)
        steps_by_num = {}
        for pt in (data.get("per_ticket") or []):
            num = str(pt.get("number", "")).strip()
            steps_by_num[num] = [str(s).strip() for s in (pt.get("steps") or []) if str(s).strip()]
        # Enrich with real similarity/code from metadata (never trust the LLM for those).
        per_ticket = []
        for r in top:
            meta = r["metadata"]
            num = meta.get("number", "")
            per_ticket.append({"number": num, "similarity": r["similarity"],
                               "resolution_code": meta.get("resolution_code", ""),
                               "steps": steps_by_num.get(num, [])})
        return {"per_ticket": per_ticket,
                "merged_summary": str(data.get("merged_summary", "")).strip()}
    except Exception as e:
        print(f"[ENGINE] resolution generation failed: {e}")
        return {"per_ticket": _skeleton(), "merged_summary": ""}


def generate_breakdown(hist_number: str, against: str = None) -> dict:
    """AI breakdown of ONE resolved historical ticket (symptom_correlation +
    root_cause + numbered resolution steps), matched against the open ticket."""
    hist = servicenow_client.get_ticket(hist_number)
    if not hist:
        return {"error": f"Ticket {hist_number} not found"}
    open_ticket = servicenow_client.get_ticket(against) if against else {}
    user_prompt = prompts.build_breakdown_user_prompt(hist, open_ticket or {})
    try:
        resp = _client.chat.completions.create(
            model=MODEL, max_tokens=800, temperature=0.2,
            messages=[{"role": "system", "content": prompts.BREAKDOWN_SYSTEM_PROMPT},
                      {"role": "user", "content": user_prompt}],
        )
        data = _parse_json(resp.choices[0].message.content)
        return {"number": hist_number,
                "symptom_correlation": str(data.get("symptom_correlation", "")).strip(),
                "root_cause": str(data.get("root_cause", "")).strip(),
                "steps": [str(s).strip() for s in (data.get("steps") or [])]}
    except Exception as e:
        print(f"[ENGINE] breakdown generation failed: {e}")
        return {"number": hist_number, "symptom_correlation": "", "root_cause": "",
                "steps": [], "error": "Failed to generate breakdown."}


def _candidates(results: list) -> list:
    return [{
        "number": r["metadata"]["number"],
        "similarity": r["similarity"],
        "resolution_code": r["metadata"].get("resolution_code", ""),
        "location_id": r["metadata"].get("location_id", ""),
        "resolution": r["metadata"].get("resolution_notes", ""),
    } for r in results]


def recommend(number: str) -> dict:
    """Produce a recommendation for an open fallout ticket by INC number."""
    ticket = servicenow_client.get_ticket(number)
    if not ticket:
        return {"error": f"Ticket {number} not found"}

    query_text = fallout_store.build_document(ticket)
    results = fallout_store.search(query_text, k=5)

    base = {"ticket": ticket}
    if not results:
        base.update({"decision": "needs_review", "confidence": "Low",
                     "reason": "No historical match found in the knowledge base.",
                     "validation": dict(_NO_CHECK), "routed_tool": None, "route_rationale": "",
                     "resolution_code": ticket.get("resolution_code", "") or "Pending",
                     "remediation_summary": "", "remediation_steps": [],
                     "resolution": {"per_ticket": [], "merged_summary": ""},
                     "best_match": {}, "candidates": []})
        base["comment_preview"] = format_comment(base)
        return base

    best = results[0]
    best_sim = best["similarity"]

    # ── resolution-driven routing → deterministic verdict ────────────
    route = _route_validation(ticket, results)
    tool = route["tool"]
    if tool:
        validation = validation_tools.run_tool(tool, route["identifiers"])
    elif best_sim >= SIM_STRONG:
        # Real fallout type, strong historical grounding, but no wired tool.
        # Not a failure — the combined Resolution stands on its own.
        validation = dict(_NO_TOOL)
    else:
        # No tool AND weak retrieval → likely out of context → human review.
        validation = dict(_NO_CHECK)

    status = validation.get("status", "not_confirmed")
    codes = {r["metadata"].get("resolution_code", "") for r in results if r["similarity"] >= SIM_STRONG}
    agree = len(codes) <= 1

    if status == "confirmed" and best_sim >= SIM_STRONG:
        decision, confidence = "recommend", ("High" if agree else "Medium")
        reason = ("Historical matches agree and the system check confirms the condition."
                  if agree else
                  "The system check confirms the condition; historical matches were mixed, "
                  "recommending the validated resolution.")
    elif status == "confirmed" and best_sim < SIM_STRONG:
        decision, confidence = "recommend", "Medium"
        reason = "The system check confirms the condition, but retrieval similarity is weak."
    elif status == "not_applicable":
        decision, confidence = "recommend", ("High" if agree else "Medium")
        reason = ("No automated system check applies to this fallout type; the resolution is "
                  "grounded in the closest historical resolutions."
                  if agree else
                  "No automated system check applies to this fallout type; the closest historical "
                  "resolutions differ (different underlying causes), so review the combined "
                  "resolution before acting.")
    elif status == "ambiguous":
        decision, confidence = "needs_review", "Medium"
        reason = validation.get("summary", "") + " Human review required."
    else:
        decision, confidence = "needs_review", "Low"
        reason = validation.get("summary", "") + " The condition could not be validated automatically."

    if status in ("confirmed", "not_applicable"):
        resolution_code = best["metadata"].get("resolution_code") or "Resolved"
    elif status == "ambiguous":
        resolution_code = "Manual Review"
    else:
        resolution_code = ticket.get("resolution_code", "") or "Pending"

    # Remediation (validation-driven actions) only when a system tool actually ran.
    remediation = _generate_remediation(ticket, validation, results) if tool else {"summary": "", "steps": []}
    # Resolution (combined from the top-3 similar tickets) — always available.
    resolution = _generate_resolution(ticket, results)

    base.update({
        "decision": decision,
        "confidence": confidence,
        "reason": reason,
        "validation": validation,
        "routed_tool": tool,
        "route_rationale": route["rationale"],
        "resolution_code": resolution_code,
        "remediation_summary": remediation["summary"],
        "remediation_steps": remediation["steps"],
        "resolution": resolution,
        "best_match": {"number": best["metadata"]["number"], "similarity": best_sim},
        "candidates": _candidates(results),
    })
    base["comment_preview"] = format_comment(base)
    return base


def format_comment(rec: dict) -> str:
    """Render the recommendation as the comment posted to ServiceNow on approval.

    Two clearly separated sections:
      RESOLUTION  — combined from the top similar resolved tickets (history-driven).
      REMEDIATION — the system-state validation + any validated actions (tool-driven),
                    or a neutral note when no system check applies to this fallout type.
    """
    best = rec.get("best_match", {})
    val = rec.get("validation", {})
    res = rec.get("resolution", {}) or {}
    header = ("[Remediation Recommendation]" if rec.get("decision") == "recommend"
              else "[Remediation - Human Review Required]")

    lines = [header, "", f"Recommended Resolution Code: {rec.get('resolution_code', '')}", ""]

    # ── RESOLUTION (from similar resolved tickets) ──
    lines.append("RESOLUTION (based on similar resolved tickets)")
    if res.get("merged_summary"):
        lines += [f"Combined guidance: {res['merged_summary']}", ""]
    per = res.get("per_ticket", [])
    if per:
        for pt in per:
            sim = int(round((pt.get("similarity") or 0) * 100))
            code = pt.get("resolution_code") or ""
            hdr = f"From {pt.get('number', 'n/a')} ({sim}% similar)"
            hdr += f" - {code}" if code else ""
            lines.append(hdr + ":")
            steps = pt.get("steps", [])
            lines += [f"  {i}. {s}" for i, s in enumerate(steps, 1)] if steps else ["  (no steps recorded)"]
            lines.append("")
    else:
        lines += ["(no similar resolved tickets found)", ""]

    # ── REMEDIATION (system validation) ──
    lines.append("REMEDIATION (system validation)")
    if val.get("status") == "not_applicable":
        lines.append("No automated system check applies to this fallout type; the resolution "
                     "above is based on the closest historical resolutions.")
    else:
        detail_str = "; ".join(f"{d['label']}: {d['value']}" for d in val.get("details", [])) or val.get("summary", "")
        lines.append(f"Validation ({val.get('label', 'Remediation')} via {rec.get('routed_tool') or 'no tool'}): {detail_str}.")
    rem_steps = rec.get("remediation_steps", [])
    if rem_steps:
        lines.append("Recommended actions:")
        lines += [f"  {i}. {s}" for i, s in enumerate(rem_steps, 1)]

    lines += ["", f"Best historical match: {best.get('number', 'n/a')} ({int(best.get('similarity', 0)*100)}% similar)."]
    return "\n".join(lines)
