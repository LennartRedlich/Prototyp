"""Turn runs/<timestamp>/summary.csv into small tables for the paper (counts only, no statistics).

Usage:
    python evaluate.py                      # newest run in runs/
    python evaluate.py runs/20261116_170000
"""
import csv
import sys
from collections import Counter
from pathlib import Path

from prototype.guardrail import RULES
from prototype.tools import ROOT


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def agreement(rows: list[dict]) -> str:
    """'matches/rated' for rows that have an expected strategy, '-' if none has."""
    rated = [r for r in rows if r["match"] in ("yes", "no")]
    return f"{sum(r['match'] == 'yes' for r in rated)}/{len(rated)}" if rated else "-"


def evaluate(run_dir: Path) -> str:
    with open(run_dir / "summary.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    modes = sorted({r["mode"] for r in rows})
    device_types = sorted({r["device_type"] for r in rows})
    by = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]

    out = [f"# Evaluation of {run_dir.name}", "",
           f"{len(rows)} runs, {len({r['case_id'] for r in rows})} cases, modes {', '.join(modes)}.",
           "", "## Agreement of the system strategy with the expected strategy", "",
           "Cells: matching runs / runs with an expected strategy.", "",
           table(["Device type"] + [f"Mode {m}" for m in modes] + ["All modes"],
                 [[d] + [agreement(by(device_type=d, mode=m)) for m in modes]
                  + [agreement(by(device_type=d))] for d in device_types]
                 + [["all"] + [agreement(by(mode=m)) for m in modes] + [agreement(rows)]])]
    if not any(r["match"] for r in rows):
        out += ["", "_No expected strategies set yet (expected_strategy = TODO_LENNART)._"]

    out += ["", "## Guardrails triggered (runs per mode)", "",
            table(["Rule"] + [f"Mode {m}" for m in modes],
                  [[f"{rule} {text.split(' ->')[0]}"]
                   + [sum(rule in r["rules_triggered"].split("|") for r in by(mode=m)) for m in modes]
                   for rule, text in RULES.items()]
                  + [["no rule"] + [sum(not r["rules_triggered"] for r in by(mode=m)) for m in modes]])]

    routes = sorted({r["route"] for r in rows})
    out += ["", "## Routing and human involvement (runs per mode)", "",
            table(["Mode"] + [f"route {x}" for x in routes] + ["human involved", "orders created"],
                  [[m] + [len(by(mode=m, route=x)) for x in routes]
                   + [sum(bool(r["human_answer"]) for r in by(mode=m)),
                      sum(bool(r["strategy_final"]) and r["route"] != "suggest" for r in by(mode=m))]
                   for m in modes])]

    answers = Counter((r["mode"], r["human_answer"].split(":")[0]) for r in rows if r["human_answer"])
    out += ["", "## Human answers (runs per mode)", "",
            table(["Mode", "approve", "modify", "reject"],
                  [[m] + [answers[(m, a)] for a in ("approve", "modify", "reject")] for m in modes])]
    return "\n".join(out) + "\n"


def main() -> None:
    if len(sys.argv) > 1:
        run_dir = Path(sys.argv[1])
    else:
        summaries = list((ROOT / "runs").glob("*/summary.csv"))
        if not summaries:
            raise SystemExit("No runs found. Start a run first: python run.py --set dev --modes A B C")
        run_dir = max(summaries, key=lambda p: p.stat().st_mtime).parent  # most recently written
    report = evaluate(run_dir)
    (run_dir / "evaluation.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {run_dir / 'evaluation.md'}")


if __name__ == "__main__":
    main()
