"""The scripted answer 'auto' of run.py."""
import pytest

from run import resolve_answer


@pytest.mark.parametrize("answer, expected, system, result", [
    ("auto", "R4", "R4", "approve"),          # correct suggestion -> approve
    ("auto", "R4", "R5", "modify:R4"),        # wrong suggestion -> corrected
    ("auto", "R4", None, "modify:R4"),        # no valid suggestion -> corrected
    ("auto", "handover", "R8", "reject"),     # undecidable case -> hand over
    ("approve", "R4", "R5", "approve"),       # explicit answers stay unchanged
    ("modify:R6", "R4", "R4", "modify:R6"),
])
def test_resolve_answer(answer, expected, system, result):
    case = {"expected_strategy": expected}
    assert resolve_answer(answer, case, {"strategy_system": system}) == result
