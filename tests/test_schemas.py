"""Output schemas of the agents and the human answer format."""
import pytest
from pydantic import ValidationError

from prototype.agents import render_criteria
from prototype.state import Assessment, Disposition, parse_human_answer
from tests.conftest import GOOD_ASSESSMENT, GOOD_DISPOSITION


def test_valid_outputs_pass():
    assert Assessment.model_validate(GOOD_ASSESSMENT).report_complete is True
    assert Disposition.model_validate(GOOD_DISPOSITION).strategy == "R4"


@pytest.mark.parametrize("field, value", [
    ("mainboard_functional", "ok"), ("cosmetic_condition", "used"), ("report_complete", "unknown"),
    ("defective_components", "keyboard"), ("harvestable_components", None),
])
def test_assessment_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        Assessment.model_validate({**GOOD_ASSESSMENT, field: value})


@pytest.mark.parametrize("field, value", [
    ("strategy", "R7"), ("strategy", "Repair"), ("criteria_checked", "K-R4"),
    ("criteria_checked", [{"criterion_id": "K-R4"}]),
])
def test_disposition_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        Disposition.model_validate({**GOOD_DISPOSITION, field: value})


def test_text_fields_are_length_limited():
    """A model that rambles in a text field produces an invalid output (caught by G4/G5)."""
    rambling = [{"criterion_id": "K-R3", "fulfilled": False, "values_used": "x" * 301}]
    with pytest.raises(ValidationError):
        Disposition.model_validate({**GOOD_DISPOSITION, "criteria_checked": rambling})
    with pytest.raises(ValidationError):
        Disposition.model_validate({**GOOD_DISPOSITION, "justification": "x" * 601})
    with pytest.raises(ValidationError):
        Assessment.model_validate({**GOOD_ASSESSMENT, "summary": "x" * 601})
    schema = Disposition.model_json_schema()
    assert schema["$defs"]["CriterionCheck"]["properties"]["values_used"]["maxLength"] == 300


@pytest.mark.parametrize("schema, good", [(Assessment, GOOD_ASSESSMENT), (Disposition, GOOD_DISPOSITION)])
def test_schemas_require_all_fields(schema, good):
    assert set(good) == set(schema.model_fields)
    for field in good:
        incomplete = {k: v for k, v in good.items() if k != field}
        with pytest.raises(ValidationError):
            schema.model_validate(incomplete)


@pytest.mark.parametrize("answer, expected", [
    ("approve", ("approve", None)), (" Reject ", ("reject", None)),
    ("modify:R6", ("modify", "R6")), ("modify: r5", ("modify", "R5")),
])
def test_parse_human_answer(answer, expected):
    assert parse_human_answer(answer) == expected


@pytest.mark.parametrize("answer", ["", "yes", "modify", "modify:R7", "modify:Repair"])
def test_parse_human_answer_rejects_invalid(answer):
    with pytest.raises(ValueError):
        parse_human_answer(answer)


def test_criteria_are_rendered_in_evaluation_order(criteria):
    text = render_criteria(criteria)
    positions = [text.index(f"{cid} -> ") for cid in criteria["evaluation_order"]]
    assert positions == sorted(positions)
    assert "below 40 % of the resale value" in text and "below 50 % of the resale value" in text
    assert "Battery health at least 80 %" in text and "{" not in text  # parameter filled in
