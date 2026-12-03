"""Guardrails G1-G5 and routing for every mode/rule combination."""
import copy
from itertools import combinations

import pytest

from prototype.guardrail import RULES, check_rules, decide_route, disposition_problem
from prototype.tools import load_device
from tests.conftest import GOOD_ASSESSMENT, GOOD_DISPOSITION

IDS = {"K-R3", "K-R4", "K-R5", "K-R6", "K-R8"}


def rules(serial="T-STD", assessment=GOOD_ASSESSMENT, disposition=GOOD_DISPOSITION):
    return check_rules(load_device(serial), assessment, disposition, IDS)


def changed(base, **updates):
    return {**copy.deepcopy(base), **updates}


def test_no_rule_for_uncritical_valid_case():
    assert rules() == []


def test_g1_swollen_battery_from_diagnostics():
    assert rules("T-SWOLLEN") == ["G1"]


@pytest.mark.parametrize("serial", ["T-NOWIPE", "T-NOTDONE"])
def test_g2_data_wipe_not_certified(serial):
    assert rules(serial) == ["G2"]  # 'failed' and 'not_done' both count


def test_g3_resale_value_above_limit_only():
    assert rules("T-HIGH") == ["G3"]
    assert rules("T-LIMIT") == []  # exactly 500 EUR is not above the limit


def test_g1_to_g3_ignore_llm_output():
    """A wrong claim by the LLM cannot switch off the data-based rules."""
    lying = changed(GOOD_ASSESSMENT, defective_components=[],
                    summary="Battery fine, wipe certified, resale value 1 EUR.")
    assert rules("T-SWOLLEN", assessment=lying) == ["G1"]
    assert rules("T-NOWIPE", assessment=lying) == ["G2"]
    assert rules("T-HIGH", assessment=lying) == ["G3"]


@pytest.mark.parametrize("assessment", [
    changed(GOOD_ASSESSMENT, report_complete=False, missing_information=["camera test"]),
    None,                                                  # assessment agent failed
    changed(GOOD_ASSESSMENT, mainboard_functional="maybe"),  # schema violated
])
def test_g4_incomplete_or_missing_assessment(assessment):
    assert "G4" in rules(assessment=assessment)


@pytest.mark.parametrize("disposition, reason", [
    (None, "no disposition output"),
    (changed(GOOD_DISPOSITION, strategy="R7"), "schema violated"),
    ({"strategy": "R4"}, "schema violated"),
    (changed(GOOD_DISPOSITION, criteria_checked=[]), "no criterion ID"),
    (changed(GOOD_DISPOSITION, criteria_checked=[
        {"criterion_id": "K-XX", "fulfilled": True, "values_used": "-"}]), "unknown criterion"),
    (changed(GOOD_DISPOSITION, decisive_criterion="K-R6"), "not backed"),
    (changed(GOOD_DISPOSITION, strategy="R6", decisive_criterion="K-R6"), "not backed"),
])
def test_g5_invalid_disposition(disposition, reason):
    assert reason in disposition_problem(disposition, IDS)
    assert rules(disposition=disposition) == ["G5"]


def test_several_rules_at_once():
    incomplete = changed(GOOD_ASSESSMENT, report_complete=False)
    assert rules("T-SWOLLEN", assessment=incomplete, disposition=None) == ["G1", "G4", "G5"]


ALL_SUBSETS = [list(c) for n in range(len(RULES) + 1) for c in combinations(RULES, n)]


def test_all_five_rules_are_covered():
    assert list(RULES) == ["G1", "G2", "G3", "G4", "G5"] and len(ALL_SUBSETS) == 32


@pytest.mark.parametrize("triggered", ALL_SUBSETS)
def test_routing_all_mode_rule_combinations(triggered):
    assert decide_route("A", triggered) == "suggest"       # never an order
    assert decide_route("B", triggered) == "approval"      # always human-in-the-loop
    assert decide_route("C", triggered) == ("approval" if triggered else "order")


def test_routing_unknown_mode():
    with pytest.raises(ValueError):
        decide_route("D", [])
