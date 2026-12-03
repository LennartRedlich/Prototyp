"""Shared test setup: small fixture data and a scripted fake LLM (no Ollama needed)."""
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from prototype.agents import load_criteria
from prototype.graph import build_graph

FIXTURES = Path(__file__).parent / "fixtures"

GOOD_ASSESSMENT = {
    "summary": "Keyboard defective, rest fine.",
    "mainboard_findings": "boots normally", "mainboard_functional": "yes",
    "defective_components": ["keyboard"], "cosmetic_condition": "light_wear",
    "harvestable_components": ["battery", "display"],
    "missing_information": [], "report_complete": True,
}
GOOD_DISPOSITION = {
    "criteria_checked": [
        {"criterion_id": "K-R3", "fulfilled": False, "values_used": "1 defect (keyboard)"},
        {"criterion_id": "K-R4", "fulfilled": True, "values_used": "R4 80 EUR = 20.0 %, limit 40 %"},
    ],
    "strategy": "R4", "decisive_criterion": "K-R4", "estimated_cost_eur": 80.0,
    "justification": "Exactly one defective component, cost below limit.",
}


class FakeLLM:
    """Scripted stand-in for a chat model with the three methods the agents use.

    tool_behaviour: "normal" (one correct tool call), "never" (no tool call), "foreign"
    (calls a tool the agent is not allowed to use) or "wrong_args" (unknown component).
    """

    def __init__(self, assessment=None, disposition=None, tool_behaviour="normal", tool=None):
        self.outputs = {"Assessment": assessment if assessment is not None else GOOD_ASSESSMENT,
                        "Disposition": disposition if disposition is not None else GOOD_DISPOSITION}
        self.tool_behaviour = tool_behaviour
        self.tool = tool

    def bind_tools(self, tools):
        return FakeLLM(self.outputs["Assessment"], self.outputs["Disposition"],
                       self.tool_behaviour, tools[0])

    def invoke(self, messages):
        used = any(isinstance(m, ToolMessage) for m in messages)
        if self.tool_behaviour == "never" or (self.tool_behaviour == "normal" and used):
            return AIMessage(content="I am ready to answer.")
        serial = messages[1].content.split("Serial number: ")[1].split()[0]
        args = {"serial": serial}
        if self.tool.name == "estimate_costs":
            assessment = self.outputs["Assessment"]
            args["defective_components"] = (["flux_capacitor"] if self.tool_behaviour == "wrong_args"
                                            else assessment["defective_components"])
            args["harvestable_components"] = assessment["harvestable_components"]
        name = "create_order" if self.tool_behaviour == "foreign" else self.tool.name
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])

    def with_structured_output(self, schema, include_raw=False):
        return _FakeStructured(self.outputs[schema.__name__], schema)


class _FakeStructured:
    def __init__(self, payload, schema):
        self.payload, self.schema = payload, schema

    def invoke(self, messages):
        raw = AIMessage(content=json.dumps(self.payload))
        try:
            return {"raw": raw, "parsed": self.schema.model_validate(self.payload),
                    "parsing_error": None}
        except ValidationError as exc:
            return {"raw": raw, "parsed": None, "parsing_error": exc}


@pytest.fixture(autouse=True)
def fixture_data(monkeypatch):
    """All tests read the small CSV files in tests/fixtures instead of data/."""
    monkeypatch.setenv("DATA_DIR", str(FIXTURES))


@pytest.fixture
def criteria():
    return load_criteria()


@pytest.fixture
def run_graph(criteria, tmp_path):
    """Run one case through the graph and answer a possible interrupt with `answer`."""
    def _run(serial="T-STD", mode="B", answer="approve", llm=None):
        graph = build_graph(llm or FakeLLM(), criteria)
        config = {"configurable": {"thread_id": "t1", "orders_path": str(tmp_path / "orders.csv")}}
        state = {"case_id": "X01", "serial": serial, "mode": mode,
                 "report_text": "Keyboard defective."}
        result = graph.invoke(state, config)
        interrupted = "__interrupt__" in result
        if interrupted:
            result = graph.invoke(Command(resume=answer), config)
        result["interrupted"] = interrupted
        result["orders_file"] = tmp_path / "orders.csv"
        return result
    return _run
