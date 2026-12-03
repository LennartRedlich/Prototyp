"""Protocols per run: full JSON log, readable decision trace (Markdown), summary row."""
import csv
import json
from pathlib import Path

from prototype.guardrail import RULES
from prototype.state import MODES, STRATEGIES

SUMMARY_FIELDS = ["case_id", "set", "mode", "device_type", "strategy_system", "strategy_final",
                  "expected_strategy", "match", "rules_triggered", "route", "human_answer",
                  "runtime_s", "error_type"]


def summary_row(case: dict, device: dict, state: dict, runtime_s: float) -> dict:
    """One line of summary.csv. `match` compares the SYSTEM strategy with the expected one."""
    system = (state.get("disposition") or {}).get("strategy") or ""
    expected = case.get("expected_strategy") or ""
    has_expectation = expected in STRATEGIES
    return {
        "case_id": case["case_id"], "set": case["set"], "mode": state["mode"],
        "device_type": device["device_type"], "strategy_system": system,
        "strategy_final": state.get("strategy_final") or "",
        "expected_strategy": expected,
        "match": ("yes" if system == expected else "no") if has_expectation else "",
        "rules_triggered": "|".join(state.get("rules_triggered", [])),
        "route": state.get("route", ""), "human_answer": state.get("human_answer") or "",
        "runtime_s": f"{runtime_s:.1f}",
        "error_type": "",  # filled in manually by the author
    }


def write_run(run_dir: Path, case: dict, device: dict, state: dict, metadata: dict) -> dict:
    """Write <case>_<mode>.json and <case>_<mode>.md, append to summary.csv, return the row."""
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f"{case['case_id']}_{state['mode']}"
    row = summary_row(case, device, state, metadata["runtime_s"])
    logs = {log["agent"]: log for log in state.get("agent_logs", [])}
    record = {
        "input": {"case_id": case["case_id"], "set": case["set"], "serial": case["serial"],
                  "mode": state["mode"], "report_file": case["report_file"],
                  "report_text": state["report_text"], "device_data": device},
        "agents": logs,
        "assessment": state.get("assessment"), "assessment_error": state.get("assessment_error"),
        "disposition": state.get("disposition"),
        "disposition_error": state.get("disposition_error"),
        "criteria_checked": [c["criterion_id"] for c in
                             (state.get("disposition") or {}).get("criteria_checked", [])],
        "rules_triggered": state.get("rules_triggered", []),
        "route": state.get("route"),
        "human_answer": state.get("human_answer"),
        "strategy_final": state.get("strategy_final"),
        "order": state.get("order"), "notification": state.get("notification"),
        "outcome": state.get("outcome"),
        "summary": row, "metadata": metadata,
    }
    (run_dir / f"{name}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    (run_dir / f"{name}.md").write_text(decision_trace(record), encoding="utf-8")

    summary_path = run_dir / "summary.csv"
    is_new = not summary_path.exists()
    with open(summary_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row


def decision_trace(record: dict) -> str:
    """Short human-readable trace: report -> assessment -> criteria -> strategy -> guardrails -> result."""
    inp, meta = record["input"], record["metadata"]
    assessment, disposition = record["assessment"] or {}, record["disposition"] or {}
    device = inp["device_data"]
    lines = [f"# Decision trace {inp['case_id']} - mode {inp['mode']} ({MODES[inp['mode']]})", "",
             f"Device: {device['device_type']} {device['model']} ({inp['serial']}, {device['source']}), "
             f"resale value {device['resale_value_eur']:.0f} EUR, harvestable parts value "
             f"{device['harvestable_parts_value_eur']:.0f} EUR",
             f"Diagnostics: functional test {device['functional_test']}, battery health "
             f"{device['battery_health_pct']} %, battery swollen: {device['battery_swollen']}, "
             f"data wipe: {device['data_wipe_status']}",
             f"Model: {meta['model']} (digest {str(meta.get('digest'))[:12]}), "
             f"runtime {meta['runtime_s']:.1f} s", "",
             "## 1 Inspection report", "", "```", inp["report_text"].strip(), "```", "",
             "## 2 Assessment (assessment agent)", ""]
    if assessment:
        lines += [f"- Mainboard findings: {assessment['mainboard_findings']}",
                  f"- Mainboard functional: {assessment['mainboard_functional']}",
                  f"- Defective components: {', '.join(assessment['defective_components']) or 'none'}",
                  f"- Cosmetic condition: {assessment['cosmetic_condition']}",
                  f"- Harvestable components: "
                  f"{', '.join(assessment['harvestable_components']) or 'none'}",
                  f"- Report complete: {assessment['report_complete']}"]
        lines += [f"  - missing/unclear: {m}" for m in assessment["missing_information"]]
        lines += [f"- Summary: {assessment['summary']}"]
    else:
        lines += [f"- No valid assessment: {record['assessment_error']}"]

    lines += ["", "## 3 Cost estimate (tool estimate_costs)", ""]
    calls = (record["agents"].get("disposition") or {}).get("tool_calls", [])
    estimates = next((c["result"]["estimates"] for c in reversed(calls)
                      if "estimates" in c.get("result", {})), None)
    if estimates:
        lines += ["| Strategy | Cost EUR | % of resale value | Parts value EUR |", "|---|---|---|---|"]
        lines += [f"| {e['strategy']} {STRATEGIES[e['strategy']]} | {e['total_cost_eur']:.2f} | "
                  f"{e['cost_pct_of_resale_value']:.1f} | {e.get('parts_value_eur', '')} |"
                  for e in estimates]
    else:
        lines += ["- No cost estimate available."]

    lines += ["", "## 4 Criteria checked (disposition agent)", ""]
    if disposition:
        lines += ["| Criterion | Fulfilled | Values used |", "|---|---|---|"]
        lines += [f"| {c['criterion_id']} | {'yes' if c['fulfilled'] else 'no'} | {c['values_used']} |"
                  for c in disposition["criteria_checked"]]
        strategy = disposition["strategy"]
        lines += ["", "## 5 Strategy of the system", "",
                  f"**{strategy} {STRATEGIES[strategy]}** (decisive criterion "
                  f"{disposition['decisive_criterion']}, estimated cost "
                  f"{disposition['estimated_cost_eur']} EUR)", "", disposition["justification"]]
    else:
        lines += [f"- No valid disposition: {record['disposition_error']}",
                  "", "## 5 Strategy of the system", "", "- none"]

    lines += ["", "## 6 Guardrails (code)", ""]
    lines += [f"- {r}: {RULES[r]}" for r in record["rules_triggered"]] or ["- none triggered"]
    lines += ["", "## 7 Result", "", f"- Route: {record['route']}",
              f"- Human answer: {record['human_answer'] or '- (no human involved)'}",
              f"- Final strategy: {record['strategy_final'] or '-'}",
              f"- Outcome: {record['outcome']}"]
    if record["order"]:
        lines += [f"- Order: {record['order']['order_id']} "
                  f"(decided by {record['order']['decided_by']})"]
    if record["notification"]:
        lines += [f"- Notification: {record['notification']}"]
    return "\n".join(lines) + "\n"
