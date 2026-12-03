"""The LangGraph StateGraph: START -> assessment -> disposition -> guardrail
-> (suggest | approval -> order | order) -> END.

Each node maps to a function type after Parasuraman et al. (2000):
assessment = acquire/analyse, disposition = analyse/decide, order = execute.
guardrail and order are plain code; suggest and approval pause for the human.
"""
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from prototype import agents, guardrail, tools
from prototype.state import STRATEGIES, DispositionState, parse_human_answer


def build_graph(llm, criteria: dict, checkpointer=None):
    """Build and compile the graph. `llm` is shared by both agents."""
    criteria_ids = {c["id"] for c in criteria["criteria"]}

    def assessment_node(state: DispositionState) -> dict:
        result = agents.run_assessment(llm, criteria, state["serial"], state["report_text"])
        return {"assessment": result["output"], "assessment_error": result["error"],
                "agent_logs": [result["log"]]}

    def disposition_node(state: DispositionState) -> dict:
        if not state.get("assessment"):  # nothing to decide on -> G4 and G5 will fire
            return {"disposition": None, "disposition_error": "no valid assessment available"}
        result = agents.run_disposition(llm, criteria, state["serial"], state["assessment"])
        return {"disposition": result["output"], "disposition_error": result["error"],
                "agent_logs": [result["log"]]}

    def guardrail_node(state: DispositionState) -> dict:
        device = tools.load_device(state["serial"])  # master data + diagnostics, not LLM output
        rules = guardrail.check_rules(device, state.get("assessment"), state.get("disposition"),
                                      criteria_ids)
        return {"rules_triggered": rules, "route": guardrail.decide_route(state["mode"], rules)}

    def review_payload(state: DispositionState) -> dict:
        """What the human sees when the graph pauses."""
        disposition = state.get("disposition") or {}
        return {
            "case_id": state["case_id"], "serial": state["serial"], "mode": state["mode"],
            "strategy_system": disposition.get("strategy"),
            "justification": disposition.get("justification"),
            "assessment_summary": (state.get("assessment") or {}).get("summary"),
            "rules_triggered": {r: guardrail.RULES[r] for r in state.get("rules_triggered", [])},
            "hint": "Handover to human: inspection report incomplete."
                    if "G4" in state.get("rules_triggered", []) else None,
            "options": "approve | reject | modify:<R3|R4|R5|R6|R8>",
        }

    def human_decision(state: DispositionState) -> tuple[str, str | None]:
        """Pause for the human and return (answer, final strategy or None)."""
        answer = interrupt(review_payload(state))  # resumes with Command(resume=<answer>)
        decision, chosen = parse_human_answer(answer)
        system_strategy = (state.get("disposition") or {}).get("strategy")
        if decision == "modify":
            return answer, chosen
        if decision == "approve" and system_strategy in STRATEGIES:
            return answer, system_strategy
        return answer, None  # reject, or approve without a valid system strategy

    def suggest_node(state: DispositionState) -> dict:
        """Mode A: show the suggestion, record the human's decision, never create an order."""
        answer, final = human_decision(state)
        return {"human_answer": answer, "strategy_final": final, "outcome": "suggestion_only"}

    def approval_node(state: DispositionState) -> dict:
        """Human approval (modes B and C with guardrail): approve, reject or modify."""
        answer, final = human_decision(state)
        update = {"human_answer": answer, "strategy_final": final}
        if final is None:
            update["outcome"] = "rejected_handover_to_human"
        return update

    def order_node(state: DispositionState, config: RunnableConfig) -> dict:
        """Execute: write the order. Without prior approval the human is informed afterwards."""
        approved = state.get("human_answer") is not None
        strategy = state["strategy_final"] if approved else state["disposition"]["strategy"]
        order = tools.create_order(
            config["configurable"]["orders_path"], state["case_id"], state["mode"],
            state["serial"], strategy, STRATEGIES[strategy],
            decided_by="human" if approved else "system",
            rules_triggered=state.get("rules_triggered", []))
        notification = None if approved else (
            f"For information: order {order['order_id']} ({strategy} {STRATEGIES[strategy]}) "
            "was created autonomously.")
        return {"order": order, "strategy_final": strategy, "notification": notification,
                "outcome": "order_created"}

    graph = StateGraph(DispositionState)
    graph.add_node("assessment", assessment_node)
    graph.add_node("disposition", disposition_node)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("suggest", suggest_node)
    graph.add_node("approval", approval_node)
    graph.add_node("order", order_node)

    graph.add_edge(START, "assessment")
    graph.add_edge("assessment", "disposition")
    graph.add_edge("disposition", "guardrail")
    graph.add_conditional_edges("guardrail", lambda s: s["route"],
                                {"suggest": "suggest", "approval": "approval", "order": "order"})
    graph.add_conditional_edges("approval", lambda s: "order" if s.get("strategy_final") else "end",
                                {"order": "order", "end": END})
    graph.add_edge("suggest", END)
    graph.add_edge("order", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
