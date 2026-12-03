"""End-to-end runs through the graph with the fake LLM: modes, guardrails, human answers."""
import csv

import pytest

from tests.conftest import GOOD_ASSESSMENT, GOOD_DISPOSITION, FakeLLM


def orders(result):
    path = result["orders_file"]
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


# --- mode A: suggestion only ---------------------------------------------------------
@pytest.mark.parametrize("answer, final", [("approve", "R4"), ("modify:R6", "R6"), ("reject", None)])
def test_mode_a_never_creates_an_order(run_graph, answer, final):
    result = run_graph(mode="A", answer=answer)
    assert result["route"] == "suggest" and result["interrupted"]
    assert result["outcome"] == "suggestion_only" and result["strategy_final"] == final
    assert result.get("order") is None and orders(result) == []


# --- mode B: always approval ---------------------------------------------------------
def test_mode_b_approve_creates_order_decided_by_human(run_graph):
    result = run_graph(mode="B", answer="approve")
    assert result["route"] == "approval" and result["interrupted"]
    assert result["outcome"] == "order_created" and result["order"]["strategy"] == "R4"
    assert orders(result)[0]["decided_by"] == "human" and result["notification"] is None


def test_mode_b_modify_uses_the_humans_strategy(run_graph):
    result = run_graph(mode="B", answer="modify:R6")
    assert result["strategy_final"] == "R6" and orders(result)[0]["strategy"] == "R6"
    assert result["disposition"]["strategy"] == "R4"  # system suggestion stays in the log


def test_mode_b_reject_creates_no_order(run_graph):
    result = run_graph(mode="B", answer="reject")
    assert result["outcome"] == "rejected_handover_to_human"
    assert result.get("order") is None and orders(result) == []


# --- mode C: autonomous with exceptions ----------------------------------------------
def test_mode_c_without_rule_orders_directly_and_informs(run_graph):
    result = run_graph(mode="C")
    assert result["route"] == "order" and not result["interrupted"]
    assert result["rules_triggered"] == [] and result.get("human_answer") is None
    assert orders(result)[0]["decided_by"] == "system"
    assert "created autonomously" in result["notification"]


@pytest.mark.parametrize("serial, llm, rule", [
    ("T-SWOLLEN", FakeLLM(assessment={**GOOD_ASSESSMENT, "defective_components": ["battery"],
                                      "harvestable_components": ["display"]}), "G1"),
    ("T-NOWIPE", None, "G2"),
    ("T-NOTDONE", None, "G2"),
    ("T-HIGH", None, "G3"),
    ("T-STD", FakeLLM(assessment={**GOOD_ASSESSMENT, "report_complete": False,
                                  "missing_information": ["camera test"]}), "G4"),
    ("T-STD", FakeLLM(disposition={**GOOD_DISPOSITION, "strategy": "R7"}), "G5"),
    ("T-STD", FakeLLM(disposition={**GOOD_DISPOSITION, "criteria_checked": []}), "G5"),
])
def test_mode_c_with_rule_goes_to_approval(run_graph, serial, llm, rule):
    result = run_graph(serial=serial, mode="C", answer="reject", llm=llm)
    assert rule in result["rules_triggered"]
    assert result["route"] == "approval" and result["interrupted"]
    assert orders(result) == []  # rejected -> nothing was executed


def test_invalid_disposition_cannot_be_approved_but_modified(run_graph):
    broken = FakeLLM(disposition={**GOOD_DISPOSITION, "strategy": "R7"})
    approved = run_graph(mode="C", answer="approve", llm=broken)
    assert approved["disposition"] is None and approved["disposition_error"]
    assert approved["outcome"] == "rejected_handover_to_human" and orders(approved) == []
    modified = run_graph(mode="C", answer="modify:R5", llm=broken)
    assert modified["order"]["strategy"] == "R5"


def test_failed_assessment_triggers_g4_and_g5(run_graph):
    result = run_graph(mode="C", answer="reject",
                       llm=FakeLLM(assessment={**GOOD_ASSESSMENT, "mainboard_functional": "bad"}))
    assert result["assessment"] is None
    assert result["rules_triggered"] == ["G4", "G5"] and len(result["agent_logs"]) == 1


# --- agents: tool discipline ---------------------------------------------------------
def test_each_agent_calls_only_its_own_tool(run_graph):
    logs = {log["agent"]: log for log in run_graph(mode="C")["agent_logs"]}
    assert [c["name"] for c in logs["assessment"]["tool_calls"]] == ["get_device_data"]
    assert [c["name"] for c in logs["disposition"]["tool_calls"]] == ["estimate_costs"]
    costs = logs["disposition"]["tool_calls"][0]["result"]
    assert costs["estimates"][1]["total_cost_eur"] == 80.0  # R4, from the fixture cost table
    assert "below 80" in logs["assessment"]["system_prompt"]  # battery threshold from the YAML
    assert logs["disposition"]["system_prompt"].count("K-R") >= 5  # criteria are in the prompt


def test_successful_tool_call_ends_the_loop(run_graph):
    logs = run_graph(mode="C")["agent_logs"]
    assert [len(log["llm_turns"]) for log in logs] == [1, 1]
    assert all("report_complete" in log["final_instruction"] or "criteria_checked"
               in log["final_instruction"] for log in logs)


def test_foreign_tool_call_is_refused_and_loop_stops_after_three_iterations(run_graph):
    logs = run_graph(mode="C", llm=FakeLLM(tool_behaviour="foreign"))["agent_logs"]
    assert all("not available" in c["result"]["error"] for log in logs for c in log["tool_calls"])
    assert [len(log["llm_turns"]) for log in logs] == [3, 3]
    assert all(log["output"] is not None for log in logs)  # still ends with structured output


def test_wrong_tool_arguments_are_reported_back_to_the_agent(run_graph):
    logs = {log["agent"]: log for log in
            run_graph(mode="C", llm=FakeLLM(tool_behaviour="wrong_args"))["agent_logs"]}
    calls = logs["disposition"]["tool_calls"]
    assert len(calls) == 3 and all("Unknown component" in c["result"]["error"] for c in calls)
    assert len(logs["assessment"]["tool_calls"]) == 1  # get_device_data is unaffected


def test_agent_is_reminded_if_it_skips_the_tool(run_graph):
    logs = run_graph(mode="C", llm=FakeLLM(tool_behaviour="never"))["agent_logs"]
    assert all(log["tool_calls"] == [] and len(log["llm_turns"]) == 3 for log in logs)
