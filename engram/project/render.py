from __future__ import annotations


def render_orientation(data: dict) -> str:
    out = ["PROJECT ORIENTATION", data["freshness"]["map"]]
    if not data["freshness"]["source_current"]:
        out.append("SOURCE CHANGED: " + data["freshness"]["instruction"])
    elif data["freshness"]["model_refresh_required"]:
        out.append("MODEL REFRESH REQUIRED: " + data["freshness"]["instruction"])
    purpose = data.get("purpose")
    out.append("\nPURPOSE")
    out.append(f"  {purpose['text']} [{purpose['id']}; {purpose['origin']}]" if purpose else
               "  No project overview extracted; this remains unknown.")
    out.append("\nCOMPONENTS")
    if data["components"]:
        out.extend(f"  {c['id']}  {c['label']}  ({c['size']} nodes)" for c in data["components"])
    else:
        out.append("  No communities recorded.")
    out.append("\nMAIN WORKFLOWS")
    if data["workflows"]:
        for workflow in data["workflows"]:
            flag = "; contains inferred/ambiguous connections" if workflow["uncertain"] else ""
            out.append(f"  {workflow['id']}  {workflow['entrypoint']}  "
                       f"({len(workflow['connections'])} connections{flag})")
    else:
        out.append("  No marked entry-point workflows extracted.")
    out.append("\nAGENT-DEVELOPED UNDERSTANDING")
    if data["model"]["cold"]:
        out.append("  No agent-authored understanding recorded yet.")
    for claim in data["claims"]:
        warning = "; refresh required" if claim["refresh_required"] else ""
        out.append(f"  {claim['id']}  [{claim['kind']}; {claim['status']}{warning}] {claim['text']}")
    out.append("\nIMPORTANT UNKNOWNS")
    if data["gaps"]:
        out.extend(f"  {g['id']}  [{g['kind']}] {g['question']}" for g in data["gaps"])
    else:
        out.append("  No open gaps recorded.")
    out.append("\nUNMODELED AREAS")
    steps = [item for item in data["unmodeled"] if item.get("step") == "frontier"]
    if steps:
        # room by room: only what the understood parts lead to; the rest is a count
        total_steps = data["model"].get("next_steps", len(steps))
        out.append(f"  NEXT STEPS (one step from what is already understood; showing "
                   f"{len(steps)} of {total_steps})")
        for item in steps:
            out.append(f"  {item['key']}  (from {item['via']}; {item['link']})  "
                       f"[priority {item['priority']}: {', '.join(item['reasons'])}]")
        elsewhere = data["model"].get("unmodeled_callables", 0) - total_steps
        if elsewhere > 0:
            out.append(f"  ELSEWHERE: {elsewhere} more, not connected to anything understood yet")
    elif data["unmodeled"]:
        for item in data["unmodeled"]:
            out.append(f"  {item['key']}  [priority {item['priority']}: {', '.join(item['reasons'])}]")
    else:
        out.append("  No unmodeled callable components detected.")
    if data["boundaries"]:
        out.append("\nBOUNDARIES")
        out.extend(f"  {b['key']}  [{b['kind']}]" for b in data["boundaries"])
    if data["commands"]:
        out.append("\nDECLARED COMMANDS")
        out.extend(f"  {c['text']}  [{c['file_path']}:{c['line_start']}; documentation]"
                   for c in data["commands"])
    omitted = {k: v for k, v in data["omitted"].items() if v}
    if omitted:
        out.append("\nOMITTED FROM COMPACT VIEW: " + ", ".join(f"{k}={v}" for k, v in omitted.items()))
    next_offset = data["workflow_page"]["next_offset"]
    if next_offset is not None:
        out.append(f"\nMORE WORKFLOWS: engram orient --workflow-offset {next_offset} "
                   f"--workflow-limit {data['workflow_page']['limit']}")
    out.append("\nUse engram orient --show ID to inspect evidence and relationships.")
    return "\n".join(out)
