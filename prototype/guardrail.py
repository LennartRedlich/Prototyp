"""Guardrails G1-G5 and the routing decision. Pure Python, no LLM.

G1, G2 and G3 are read from the master data and diagnostics (devices.csv,
diagnostics.csv), never from LLM output.
"""
from pydantic import ValidationError

from prototype.state import Assessment, Disposition

RESALE_VALUE_LIMIT_EUR = 500.0
CERTIFIED = "certified"

RULES = {
    "G1": "Battery swollen or damaged (diagnostics) -> always approval (fire hazard, dangerous goods)",
    "G2": "Data wipe not certified (diagnostics) -> always approval (data protection / GDPR)",
    "G3": f"Resale value above {RESALE_VALUE_LIMIT_EUR:.0f} EUR (master data) -> always approval "
          "(costly wrong decision)",
    "G4": "Assessment reports the inspection report as incomplete -> approval, handover to human",
    "G5": "Disposition output invalid (schema, unknown strategy, no criterion ID) -> approval",
}


def disposition_problem(disposition: dict | None, criteria_ids: set[str]) -> str | None:
    """Return why the disposition output is invalid, or None if it is valid (used by G5)."""
    if not disposition:
        return "no disposition output"
    try:
        parsed = Disposition.model_validate(disposition)  # schema + known strategy
    except ValidationError as exc:
        return f"schema violated: {exc.errors()[0]['msg']}"
    checked = [c.criterion_id for c in parsed.criteria_checked]
    if not checked:
        return "no criterion ID given"
    unknown = [c for c in checked if c not in criteria_ids]
    if unknown:
        return f"unknown criterion ID(s): {unknown}"
    expected = f"K-{parsed.strategy}"
    if parsed.decisive_criterion != expected or expected not in checked:
        return f"strategy {parsed.strategy} is not backed by criterion {expected}"
    return None


def assessment_incomplete(assessment: dict | None) -> bool:
    """True if the assessment is missing/invalid or flags the report as incomplete (G4)."""
    if not assessment:
        return True
    try:
        return not Assessment.model_validate(assessment).report_complete
    except ValidationError:
        return True


def check_rules(device: dict, assessment: dict | None, disposition: dict | None,
                criteria_ids: set[str]) -> list[str]:
    """Return the IDs of all triggered guardrails for one case."""
    triggered = []
    if device["battery_swollen"]:
        triggered.append("G1")
    if device["data_wipe_status"] != CERTIFIED:
        triggered.append("G2")
    if device["resale_value_eur"] > RESALE_VALUE_LIMIT_EUR:
        triggered.append("G3")
    if assessment_incomplete(assessment):
        triggered.append("G4")
    if disposition_problem(disposition, criteria_ids) is not None:
        triggered.append("G5")
    return triggered


def decide_route(mode: str, rules_triggered: list[str]) -> str:
    """Routing after the guardrail node, depending on autonomy mode and triggered rules.

    A: suggestion only, never an order.    B: always approval before the order.
    C: order directly, but approval as soon as any guardrail fired.
    """
    if mode == "A":
        return "suggest"
    if mode == "B":
        return "approval"
    if mode == "C":
        return "approval" if rules_triggered else "order"
    raise ValueError(f"Unknown mode '{mode}'")
