"""The two LLM agents: prompts, a bounded tool loop and a fixed output schema.

Both agents use the same LLM. They differ in role (system prompt), in the single tool
they may call and in their output schema (see state.py).
"""
import json

import yaml
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from prototype.state import Assessment, Disposition
from prototype.tools import ROOT, estimate_costs, get_device_data

MAX_TOOL_ITERATIONS = 3
CRITERIA_FILE = ROOT / "config" / "decision_criteria.yaml"

ASSESSMENT_SYSTEM = """\
You are the Assessment Agent of an IT refurbisher (IT asset disposition). You receive the \
technician's free-text inspection report of one returned used device (business laptop, \
smartphone or tablet). Your task is to acquire and analyse information. You do NOT choose a \
processing strategy.

Procedure:
1. Call the tool get_device_data once with the serial number. It returns the master data, the \
diagnostics measured by the test station and the valid component names for this device type.
2. Read the report, compare it with the diagnostics and assess the condition of the device.
3. Give your final assessment in the required structure.

Rules:
- Use only facts from the report and the tool result. Never invent findings.
- The diagnostics are measured values. If the report contradicts them, use the diagnostics and \
list the contradiction in missing_information.
- defective_components: every replaceable component that is defective, damaged or has to be \
replaced. Use only exact names from "replaceable_components". The battery is defective if \
battery_swollen is true or battery_health_pct is below {battery_health_min_pct}. Scratches \
alone do not make housing_parts defective; list housing_parts only if housing parts are \
cracked, broken or must be replaced.
- mainboard_functional: "yes" if the device boots and works, "no" if report or diagnostics \
show a mainboard defect (e.g. no power with a known-good charger, corrosion on the board), \
"unclear" if this cannot be told.
- cosmetic_condition: the visible wear of the device as described in the report.
- harvestable_components: every component from "replaceable_components" that the report or the \
diagnostics show to be intact and working (e.g. "display ok", "all functions ok"); these could \
be removed and reused as spare parts. Fill this list for every device, also for devices that \
can be repaired. Never list a defective component, and leave out components whose condition is \
doubtful (e.g. after liquid damage) or not reported.
- report_complete is false if information needed for a disposition decision is missing: tests \
were skipped or are pending, components were not inspected, or statements contradict each \
other. List every gap or contradiction in missing_information.
"""

DISPOSITION_SYSTEM = """\
You are the Disposition Agent of an IT refurbisher (IT asset disposition). You receive the \
structured assessment of one returned used device and decide which R-strategy is applied: \
R3 Reuse, R4 Repair, R5 Refurbish, R6 Remanufacture (harvest intact components as spare \
parts) or R8 Recycle.

Procedure:
1. Call the tool estimate_costs once with the serial number, the defective_components and the \
harvestable_components from the assessment (empty lists if there are none).
2. Check the decision criteria below in the given order. Use the assessment and the tool result \
(diagnostics, total_cost_eur, cost_pct_of_resale_value, and for R6 parts_value_eur compared \
with total_cost_eur).
3. Give your decision in the required structure.

Decision criteria (cost limits refer to the {reference_value}):
{criteria}

Rules:
- A criterion is fulfilled only if ALL its conditions hold and the cost is below its limit.
- criteria_checked: start with K-R3 and continue in evaluation order until the first fulfilled \
criterion. If none of K-R3 to K-R6 is fulfilled, K-R8 is the decisive criterion. One entry per \
checked criterion with its ID, whether it is fulfilled and the concrete values used (functional \
test, battery health, number of defects, mainboard, cost in EUR, percentage of resale value, \
limit, parts value).
- Keep values_used to one short sentence per criterion: state the values and the result, do \
not discuss alternatives.
- strategy is the strategy of the decisive criterion; decisive_criterion is its ID.
- Use only values from the assessment and the tool result. Do not calculate costs yourself.
- If the assessment is incomplete, decide on what is known and say so in the justification.
"""

FINAL_INSTRUCTION = "Now give your final answer as JSON with exactly these fields, in this order:"


def load_criteria(path=CRITERIA_FILE) -> dict:
    """Read the decision criteria from config/decision_criteria.yaml."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def render_criteria(criteria: dict) -> str:
    """Turn the criteria YAML into the text block shown to the disposition agent."""
    by_id = {c["id"]: c for c in criteria["criteria"]}
    parameters = criteria.get("parameters", {})
    lines = ["Evaluation order: " + " -> ".join(criteria["evaluation_order"]),
             criteria["order_note"].strip(), ""]
    for cid in criteria["evaluation_order"]:
        c = by_id[cid]
        lines.append(f"{cid} -> {c['strategy']} {c['name']}")
        lines += [f"  - {cond.format(**parameters)}" for cond in c["conditions"]]
        limit = c.get("max_cost_pct_of_resale_value")
        limit_text = (f"total cost of {c['strategy']} must be below {limit} % of the resale value"
                      if limit is not None else "none")
        lines.append(f"  Cost limit: {limit_text}. {c.get('cost_note', '')}".rstrip())
    return "\n".join(lines)


def final_instruction(schema) -> str:
    """Final prompt with the field descriptions of the schema.

    Ollama enforces the JSON structure but does not show the descriptions to the model,
    so they are repeated here in plain text.
    """
    fields = [f"- {name}: {field.description or ''}".rstrip(": ")
              for name, field in schema.model_fields.items()]
    return "\n".join([FINAL_INSTRUCTION, *fields])


def run_agent(llm, name: str, system_prompt: str, user_prompt: str, tool, schema) -> dict:
    """Run one agent: at most MAX_TOOL_ITERATIONS tool rounds, then structured output.

    The tool loop ends as soon as the tool returned a result without error; further
    rounds only happen if the call failed (wrong tool, wrong arguments, unknown names).
    Returns {"output": dict | None, "error": str | None, "log": dict}. The log holds the
    prompts, every LLM turn and every tool call with input and output.
    """
    log = {"agent": name, "allowed_tool": tool.name, "system_prompt": system_prompt,
           "user_prompt": user_prompt, "llm_turns": [], "tool_calls": []}
    messages = [SystemMessage(system_prompt), HumanMessage(user_prompt)]
    llm_with_tool = llm.bind_tools([tool])

    for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
        reply = llm_with_tool.invoke(messages)
        messages.append(reply)
        log["llm_turns"].append({"iteration": iteration, "content": reply.content,
                                 "tool_calls": [{"name": c["name"], "args": c["args"]}
                                                for c in reply.tool_calls]})
        if not reply.tool_calls:
            if log["tool_calls"]:
                break  # the model gave up on the tool and wants to answer
            messages.append(HumanMessage(f"You must call the tool {tool.name} before you answer."))
            continue
        succeeded = False
        for call in reply.tool_calls:
            if call["name"] != tool.name:  # an agent may only use its own tool
                result = {"error": f"Tool '{call['name']}' is not available. Use {tool.name}."}
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as exc:  # e.g. wrong argument types from the LLM
                    result = {"error": f"Invalid tool call: {exc}"}
            log["tool_calls"].append({"iteration": iteration, "name": call["name"],
                                      "args": call["args"], "result": result})
            messages.append(ToolMessage(json.dumps(result), tool_call_id=call["id"]))
            succeeded = succeeded or "error" not in result
        if succeeded:
            break  # the agent has its data; go straight to the structured answer

    # Final answer: the schema is enforced by the provider (Ollama: JSON-schema constrained).
    structured = llm.with_structured_output(schema, include_raw=True)
    log["final_instruction"] = final_instruction(schema)
    final = structured.invoke(messages + [HumanMessage(log["final_instruction"])])
    parsed, error = final.get("parsed"), final.get("parsing_error")
    log["final_raw"] = getattr(final.get("raw"), "content", None)
    log["output"] = parsed.model_dump() if parsed is not None else None
    log["error"] = str(error) if error else (None if parsed is not None else "no structured output")
    return {"output": log["output"], "error": log["error"], "log": log}


def run_assessment(llm, criteria: dict, serial: str, report_text: str) -> dict:
    """Assessment agent: reads the report, may call get_device_data, returns an Assessment."""
    system_prompt = ASSESSMENT_SYSTEM.format(**criteria.get("parameters", {}))
    user_prompt = f'Serial number: {serial}\n\nInspection report:\n"""\n{report_text.strip()}\n"""'
    return run_agent(llm, "assessment", system_prompt, user_prompt, get_device_data, Assessment)


def run_disposition(llm, criteria: dict, serial: str, assessment: dict) -> dict:
    """Disposition agent: may call estimate_costs, applies the criteria, returns a Disposition."""
    system_prompt = DISPOSITION_SYSTEM.format(criteria=render_criteria(criteria),
                                              reference_value=criteria["reference_value"])
    user_prompt = (f"Serial number: {serial}\n\nAssessment of the Assessment Agent:\n"
                   f"{json.dumps(assessment, indent=2)}")
    return run_agent(llm, "disposition", system_prompt, user_prompt, estimate_costs, Disposition)
