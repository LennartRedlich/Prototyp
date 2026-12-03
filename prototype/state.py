"""Shared graph state, the fixed output schemas of both agents and the human answer format."""
import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

# R-strategies after Potting et al. (2017) that the system may choose from.
# Length limits for free-text fields. They are part of the JSON schema, so the model cannot
# use a text field as a scratchpad and run into the token limit with an unfinished answer.
SHORT_TEXT, LONG_TEXT = 300, 600

STRATEGIES = {"R3": "Reuse", "R4": "Repair", "R5": "Refurbish", "R6": "Remanufacture", "R8": "Recycle"}
MODES = {"A": "suggestion", "B": "approval", "C": "autonomous with exceptions"}


class Assessment(BaseModel):
    """Output schema of the assessment agent (acquire + analyse information).

    The field order is deliberate: the model writes the fields top-down, so the evidence
    (summary, mainboard_findings, missing_information) comes before the verdict resting on it.
    """

    summary: str = Field(
        max_length=LONG_TEXT,
        description="Two or three sentences on the condition of the device, facts only.")
    mainboard_findings: str = Field(
        max_length=SHORT_TEXT,
        description="What report and diagnostics say about the mainboard, e.g. 'boots normally, "
                    "external monitor works' or 'no power with known-good charger'.")
    mainboard_functional: Literal["yes", "no", "unclear"] = Field(
        description="Whether the mainboard works, as it follows from mainboard_findings.")
    defective_components: list[str] = Field(
        description="Replaceable components that are defective or must be replaced, including "
                    "the battery if it is swollen or below the minimum health. Only exact names "
                    "from 'replaceable_components'. Empty list if none.")
    cosmetic_condition: Literal["light_wear", "visible_wear", "heavy_wear", "unclear"] = Field(
        description="light_wear = minor signs of use (Grade A); visible_wear = clear scratches, "
                    "dents or shiny keys (B-grade); heavy_wear = cracked, bent or broken housing; "
                    "unclear = not stated.")
    harvestable_components: list[str] = Field(
        description="Intact, working components that could be removed and reused as spare parts. "
                    "Only exact names from 'replaceable_components', never a defective one. "
                    "Empty list if none.")
    missing_information: list[str] = Field(
        description="Information needed for the decision that is missing, pending or contradictory "
                    "(also contradictions between report and diagnostics). Empty list if none.")
    report_complete: bool = Field(
        description="false if missing_information is not empty, otherwise true.")


class CriterionCheck(BaseModel):
    """One checked decision criterion with the values the check is based on."""

    criterion_id: str = Field(description="ID from the decision criteria, e.g. K-R4.")
    fulfilled: bool
    values_used: str = Field(
        max_length=SHORT_TEXT,
        description="Concrete values used, e.g. 'R4 cost 95 EUR = 25.0 % of resale value, limit 40 %'.")


class Disposition(BaseModel):
    """Output schema of the disposition agent (analyse + decide)."""

    criteria_checked: list[CriterionCheck] = Field(
        description="One entry per checked criterion, in evaluation order. Each entry has "
                    "criterion_id (e.g. K-R4), fulfilled (true/false) and values_used (one short "
                    "sentence with the concrete values, e.g. 'R4 cost 95 EUR = 25.0 % of resale "
                    "value, limit 40 %').")
    strategy: Literal["R3", "R4", "R5", "R6", "R8"] = Field(
        description="R3, R4, R5, R6 or R8: the strategy of the first fulfilled criterion.")
    decisive_criterion: str = Field(description="ID of the criterion that determines the strategy.")
    estimated_cost_eur: float | None = Field(
        description="Total cost of the chosen strategy from estimate_costs (null for R8).")
    justification: str = Field(
        max_length=LONG_TEXT,
        description="Two or three sentences referring to the decisive criterion and its values.")


class DispositionState(TypedDict, total=False):
    """State shared by all graph nodes for one run (one case in one mode)."""

    # input
    case_id: str
    serial: str
    report_text: str
    mode: Literal["A", "B", "C"]
    # assessment agent
    assessment: dict | None
    assessment_error: str | None
    # disposition agent
    disposition: dict | None
    disposition_error: str | None
    # guardrail (code)
    rules_triggered: list[str]
    route: Literal["suggest", "approval", "order"]
    # human + execution
    human_answer: str | None
    strategy_final: str | None
    order: dict | None
    notification: str | None
    outcome: str
    # full agent logs (prompts, tool calls, raw answers); nodes append to it
    agent_logs: Annotated[list[dict], operator.add]


def parse_human_answer(answer: str) -> tuple[str, str | None]:
    """Parse 'approve' | 'reject' | 'modify:<strategy>' into (decision, strategy)."""
    text = str(answer).strip()
    if text.lower() in ("approve", "reject"):
        return text.lower(), None
    if text.lower().startswith("modify:"):
        strategy = text.split(":", 1)[1].strip().upper()
        if strategy in STRATEGIES:
            return "modify", strategy
    raise ValueError(f"Invalid answer '{answer}'. Use approve, reject or modify:<{'|'.join(STRATEGIES)}>.")
