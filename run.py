"""Command line runner.

Examples:
    python run.py --case F01 --mode B --interactive
    python run.py --set dev --modes A B C
    python run.py --set test --modes A B C
"""
import argparse
import json
import platform
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import yaml
from langgraph.types import Command

from prototype import llm as llm_module
from prototype.agents import load_criteria
from prototype.graph import build_graph
from prototype.runlog import write_run
from prototype.state import MODES, STRATEGIES, parse_human_answer
from prototype.tools import ROOT, data_dir, load_device


def load_cases() -> list[dict]:
    return yaml.safe_load((data_dir() / "testcases.yaml").read_text(encoding="utf-8"))["cases"]


def ask_human(payload: dict) -> str:
    """Interactive mode: show the suggestion and read the answer from the keyboard."""
    print("\n--- Human decision required " + "-" * 40)
    print(json.dumps({k: v for k, v in payload.items() if v}, indent=2, ensure_ascii=False))
    while True:
        answer = input("Your answer (approve | reject | modify:<strategy>): ")
        try:
            parse_human_answer(answer)
            return answer.strip()
        except ValueError as exc:
            print(exc)


def resolve_answer(answer: str, case: dict, payload: dict) -> str:
    """Turn the scripted answer 'auto' into a concrete one: the human approves a correct
    suggestion, corrects a wrong one to the expected strategy, and rejects (hands over)
    cases without an expected strategy. Other answers are returned unchanged."""
    if str(answer).strip().lower() != "auto":
        return answer
    expected = case.get("expected_strategy")
    if expected not in STRATEGIES:
        return "reject"
    return "approve" if payload.get("strategy_system") == expected else f"modify:{expected}"


def run_case(graph, case: dict, mode: str, run_dir: Path, interactive: bool, metadata: dict) -> dict:
    """Run one case in one mode through the graph and write its protocols."""
    device = load_device(case["serial"])
    if device is None:
        raise SystemExit(f"{case['case_id']}: serial {case['serial']} is missing in devices.csv "
                         "or diagnostics.csv")
    report_text = (data_dir() / "cases" / case["report_file"]).read_text(encoding="utf-8")
    config = {"configurable": {"thread_id": f"{case['case_id']}_{mode}",
                               "orders_path": str(run_dir / "orders.csv")}}
    started = datetime.now()
    t0 = time.perf_counter()
    state = graph.invoke({"case_id": case["case_id"], "serial": case["serial"], "mode": mode,
                          "report_text": report_text}, config)
    while "__interrupt__" in state:  # the graph waits for the human (suggest/approval node)
        payload = state["__interrupt__"][0].value
        answer = (ask_human(payload) if interactive
                  else resolve_answer(case["human_answers"][mode], case, payload))
        parse_human_answer(answer)  # fail early on a typo in testcases.yaml
        state = graph.invoke(Command(resume=answer), config)
    run_meta = {**metadata, "started_at": started.isoformat(timespec="seconds"),
                "runtime_s": round(time.perf_counter() - t0, 2),
                "human_input": "interactive" if interactive else "scripted"}
    return write_run(run_dir, case, device, state, run_meta)


def main() -> None:
    parser = argparse.ArgumentParser(description="Return-disposition prototype (adjustable autonomy)")
    parser.add_argument("--case", nargs="+", help="case IDs, e.g. F01 F02")
    parser.add_argument("--set", choices=["dev", "test", "all"], help="run a whole case set")
    parser.add_argument("--mode", "--modes", dest="modes", nargs="+", choices=list(MODES),
                        default=["B"], help="autonomy mode(s): A suggestion, B approval, C autonomous")
    parser.add_argument("--interactive", action="store_true",
                        help="ask the human on the keyboard instead of using scripted answers")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = parser.parse_args()

    cases = load_cases()
    if args.case:
        wanted = [c.upper() for c in args.case]
        unknown = set(wanted) - {c["case_id"] for c in cases}
        if unknown:
            parser.error(f"unknown case(s): {sorted(unknown)}")
        cases = [c for c in cases if c["case_id"] in wanted]
    elif args.set:
        cases = [c for c in cases if args.set == "all" or c["set"] == args.set]
    else:
        parser.error("give --case or --set")

    settings = llm_module.settings()
    metadata = {**settings, "digest": llm_module.model_digest(settings),
                "langgraph_version": version("langgraph"),
                "langchain_core_version": version("langchain-core"),
                "python_version": platform.python_version()}
    graph = build_graph(llm_module.make_llm(), load_criteria())
    run_dir = Path(args.runs_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Model {settings['model']} via {settings['provider']} | logs: {run_dir}")

    for case in cases:
        for mode in args.modes:
            row = run_case(graph, case, mode, run_dir, args.interactive, metadata)
            print(f"{row['case_id']} mode {row['mode']}: system={row['strategy_system'] or '-'} "
                  f"final={row['strategy_final'] or '-'} rules={row['rules_triggered'] or '-'} "
                  f"route={row['route']} human={row['human_answer'] or '-'} ({row['runtime_s']} s)")
    print(f"Done. Summary: {run_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
