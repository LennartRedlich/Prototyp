"""Streamlit GUI for the return-disposition prototype.

Start:  streamlit run app.py
The GUI uses the same graph, agents, guardrails and logs as run.py. Every case run in the
GUI is logged to runs/<timestamp>_gui/ exactly like a command-line run.
"""
import csv
import platform
import re
import time
import uuid
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml
from langgraph.types import Command

from evaluate import evaluate
from prototype import llm as llm_module
from prototype.agents import load_criteria
from prototype.graph import build_graph
from prototype.pdf_input import extract_pdf_text, find_serial
from prototype.guardrail import RULES
from prototype.runlog import write_run
from prototype.state import MODES, STRATEGIES
from prototype.tools import ROOT, data_dir, load_device

st.set_page_config(page_title="Return Disposition Prototype", layout="wide")

NODE_LABELS = {
    "assessment": "Assessment agent (acquire + analyse)",
    "disposition": "Disposition agent (analyse + decide)",
    "guardrail": "Guardrails G1–G5 (code)",
    "suggest": "Suggestion shown to the human (mode A)",
    "approval": "Human approval",
    "order": "Order created (execute)",
}
MODE_HELP = {
    "A": "Agent suggests, human decides. No order is created.",
    "B": "Agent decides, human approves, rejects or modifies before the order.",
    "C": "Agent decides and acts. If a guardrail fires, the human must approve first.",
}


# ---------------------------------------------------------------- loading (cached)
@st.cache_data
def load_cases() -> list[dict]:
    return yaml.safe_load((data_dir() / "testcases.yaml").read_text(encoding="utf-8"))["cases"]


@st.cache_resource(show_spinner="Connecting to the model …")
def get_backend():
    """Graph and run metadata, created once per server process."""
    settings = llm_module.settings()
    metadata = {**settings, "digest": llm_module.model_digest(settings),
                "langgraph_version": version("langgraph"),
                "langchain_core_version": version("langchain-core"),
                "python_version": platform.python_version(),
                "human_input": "gui"}
    criteria = load_criteria()
    return build_graph(llm_module.make_llm(), criteria), metadata, criteria


@st.cache_data
def known_serials() -> list[str]:
    with open(data_dir() / "devices.csv", newline="", encoding="utf-8") as fh:
        return [row["serial"] for row in csv.DictReader(fh)]


def gui_run_dir() -> Path:
    """One log folder per GUI session, named like the folders of run.py."""
    if "run_dir" not in st.session_state:
        st.session_state.run_dir = ROOT / "runs" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_gui")
    return st.session_state.run_dir


# ---------------------------------------------------------------- running the graph
def stream(graph, graph_input, config, status) -> tuple[dict | None, float]:
    """Run the graph until it ends or pauses. Returns (interrupt payload or None, seconds)."""
    t0 = time.perf_counter()
    payload = None
    for chunk in graph.stream(graph_input, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                payload = update[0].value
                status.write("Paused: waiting for the human decision.")
            else:
                status.write(f"Done: {NODE_LABELS.get(node, node)} "
                             f"({time.perf_counter() - t0:.0f} s)")
    return payload, time.perf_counter() - t0


def start_run(case: dict, mode: str, report_text: str) -> None:
    graph, _, _ = get_backend()
    config = {"configurable": {"thread_id": f"{case['case_id']}_{mode}_{uuid.uuid4().hex[:8]}",
                               "orders_path": str(gui_run_dir() / "orders.csv")}}
    run = {"case": case, "mode": mode, "config": config,
           "started_at": datetime.now().isoformat(timespec="seconds"), "logged": False}
    with st.status(f"Running {case['case_id']} in mode {mode} …", expanded=True) as status:
        payload, seconds = stream(graph, {"case_id": case["case_id"], "serial": case["serial"],
                                          "mode": mode, "report_text": report_text}, config, status)
        status.update(label=f"{case['case_id']} mode {mode}: agents finished in {seconds:.0f} s",
                      state="complete", expanded=False)
    run.update(pending=payload, compute_s=seconds)
    st.session_state.run = run
    finish_if_done()


def resume_run(answer: str) -> None:
    graph, _, _ = get_backend()
    run = st.session_state.run
    with st.status("Continuing after the human decision …", expanded=True) as status:
        payload, seconds = stream(graph, Command(resume=answer), run["config"], status)
        status.update(label="Finished", state="complete", expanded=False)
    run.update(pending=payload, compute_s=run["compute_s"] + seconds)
    finish_if_done()


def finish_if_done() -> None:
    """Write the logs (JSON, decision trace, summary.csv) once the run has ended."""
    run = st.session_state.run
    if run["pending"] is not None or run["logged"]:
        return
    graph, metadata, _ = get_backend()
    state = graph.get_state(run["config"]).values
    device = load_device(run["case"]["serial"])
    meta = {**metadata, "started_at": run["started_at"],
            "runtime_s": round(run["compute_s"], 2)}  # agent time, human waiting excluded
    run["row"] = write_run(gui_run_dir(), run["case"], device, state, meta)
    run["logged"] = True


def current_state() -> dict:
    graph, _, _ = get_backend()
    return graph.get_state(st.session_state.run["config"]).values


# ---------------------------------------------------------------- display helpers
def show_input(case: dict, report_text: str) -> None:
    device = load_device(case["serial"])
    left, right = st.columns([3, 2])
    with left:
        source = ("text extracted from " + case["report_file"] if case["set"] == "upload"
                  else "free text")
        st.markdown(f"**Inspection report ({source})**")
        st.code(report_text, language=None, wrap_lines=True)
    with right:
        st.markdown("**Master data and diagnostics**")
        rows = [("Device", f"{device['device_type']} · {device['model']}"),
                ("Source", device["source"]),
                ("Resale value (Grade A)", f"{device['resale_value_eur']:.0f} EUR"),
                ("Harvestable parts value", f"{device['harvestable_parts_value_eur']:.0f} EUR"),
                ("Functional test", device["functional_test"]),
                ("Battery health", "not measurable" if device["battery_health_pct"] is None
                 else f"{device['battery_health_pct']} %"),
                ("Battery swollen", "yes" if device["battery_swollen"] else "no"),
                ("Data wipe", device["data_wipe_status"])]
        st.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]), hide_index=True,
                     width="stretch")


def show_pipeline(state: dict, pending: dict | None) -> None:
    """Which steps ran, as a row of boxes."""
    route = state.get("route")
    steps = ["assessment", "disposition", "guardrail"]
    if route == "suggest":
        steps.append("suggest")
    elif route == "approval":
        steps += ["approval"] + (["order"] if state.get("order") else [])
    elif route == "order":
        steps.append("order")
    cols = st.columns(len(steps))
    for col, step in zip(cols, steps):
        waiting = pending is not None and step == steps[-1]
        text = NODE_LABELS[step] + ("  \n**waiting for you**" if waiting else "")
        (col.warning if waiting else col.success)(text)


def show_assessment(state: dict) -> None:
    a = state.get("assessment")
    if not a:
        st.error(f"No valid assessment: {state.get('assessment_error')}")
        return
    st.write(a["summary"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Mainboard functional", a["mainboard_functional"])
    c2.metric("Cosmetic condition", a["cosmetic_condition"].replace("_", " "))
    c3.metric("Report complete", "yes" if a["report_complete"] else "no")
    st.markdown(f"- **Mainboard findings:** {a['mainboard_findings']}\n"
                f"- **Defective components:** {', '.join(a['defective_components']) or 'none'}\n"
                f"- **Harvestable components:** {', '.join(a['harvestable_components']) or 'none'}")
    for item in a["missing_information"]:
        st.warning(f"Missing / unclear: {item}")


def show_costs(state: dict) -> None:
    logs = {log["agent"]: log for log in state.get("agent_logs", [])}
    calls = (logs.get("disposition") or {}).get("tool_calls", [])
    estimates = next((c["result"]["estimates"] for c in reversed(calls)
                      if "estimates" in c.get("result", {})), None)
    if not estimates:
        st.info("No cost estimate available.")
        return
    st.dataframe(pd.DataFrame([{
        "Strategy": f"{e['strategy']} {STRATEGIES[e['strategy']]}",
        "Cost EUR": round(e["total_cost_eur"], 2),
        "% of resale value": round(e["cost_pct_of_resale_value"], 1),
        "Parts value EUR": e.get("parts_value_eur"),
    } for e in estimates]), hide_index=True, width="stretch")


def show_disposition(state: dict) -> None:
    d = state.get("disposition")
    if not d:
        st.error(f"No valid disposition: {state.get('disposition_error')}")
        return
    st.dataframe(pd.DataFrame([{
        "Criterion": c["criterion_id"], "Fulfilled": "yes" if c["fulfilled"] else "no",
        "Values used": c["values_used"]} for c in d["criteria_checked"]]),
        hide_index=True, width="stretch")
    st.success(f"**Strategy of the system: {d['strategy']} {STRATEGIES[d['strategy']]}** "
               f"(decisive criterion {d['decisive_criterion']}, estimated cost "
               f"{d['estimated_cost_eur']} EUR)  \n{d['justification']}")


def show_guardrails(state: dict) -> None:
    fired = state.get("rules_triggered", [])
    for rule, text in RULES.items():
        (st.error if rule in fired else st.caption)(
            f"{'FIRED' if rule in fired else 'ok'} · {rule}: {text}")
    if state["mode"] in ("A", "B") and fired:
        st.caption("In modes A and B the fired rules are logged; the human decides anyway.")


def human_panel(state: dict, payload: dict) -> None:
    mode = state["mode"]
    st.subheader("Your decision")
    if mode == "A":
        st.info("Mode A: the system only suggests. Your decision is recorded, no order is created.")
    elif mode == "C":
        st.info("Mode C: a guardrail fired, so the order needs your approval first.")
    else:
        st.info("Mode B: no order without your approval.")
    if payload.get("hint"):
        st.warning(payload["hint"])
    system = payload.get("strategy_system")
    label = f"{system} {STRATEGIES[system]}" if system in STRATEGIES else "none"
    st.write(f"Suggested strategy: **{label}**")
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("Approve", type="primary", disabled=system not in STRATEGIES,
                 width="stretch"):
        resume_run("approve")
        st.rerun()
    if c2.button("Reject (hand over)", width="stretch"):
        resume_run("reject")
        st.rerun()
    with c3:
        options = [s for s in STRATEGIES if s != system]
        choice = st.selectbox("Other strategy", options,
                              format_func=lambda s: f"{s} {STRATEGIES[s]}",
                              label_visibility="collapsed")
        if st.button(f"Modify to {choice}", width="stretch"):
            resume_run(f"modify:{choice}")
            st.rerun()


def show_result(state: dict, run: dict) -> None:
    st.subheader("Result")
    final = state.get("strategy_final")
    order = state.get("order")
    if order:
        st.success(f"Order **{order['order_id']}**: {order['strategy']} "
                   f"{STRATEGIES[order['strategy']]} · decided by **{order['decided_by']}**")
    elif state.get("outcome") == "suggestion_only":
        st.info(f"Suggestion only (mode A). Human decision: {state.get('human_answer')} "
                f"→ final strategy {final or '-'}. No order created.")
    else:
        st.warning("Rejected: no order, case handed over to a human.")
    if state.get("notification"):
        st.info(state["notification"])
    expected = run["case"].get("expected_strategy")
    system = (state.get("disposition") or {}).get("strategy")
    if expected in STRATEGIES:
        (st.success if system == expected else st.error)(
            f"Expected strategy (author): {expected} · system: {system or '-'} · "
            f"{'match' if system == expected else 'no match'}")
    name = f"{run['case']['case_id']}_{run['mode']}"
    trace = gui_run_dir() / f"{name}.md"
    if trace.exists():
        st.download_button("Download decision trace (.md)", trace.read_text(encoding="utf-8"),
                           file_name=f"{name}.md")
    st.caption(f"Logged to {gui_run_dir().relative_to(ROOT)}/ "
               f"(agent time {run['compute_s']:.0f} s, human waiting time excluded)")


# ---------------------------------------------------------------- pages
def uploaded_case() -> tuple[dict, str] | None:
    """Sidebar part for a PDF upload. Returns (case, report text) or None."""
    upload = st.file_uploader("Inspection report (PDF with text layer)", type="pdf")
    if upload is None:
        st.caption("The PDF must mention the serial number of a device in the master data "
                   "(devices.csv), e.g. 'Serial: SP-N810-0415'.")
        return None
    data = upload.getvalue()
    try:
        text = extract_pdf_text(data)
    except ValueError as exc:
        st.error(str(exc))
        return None
    serial = find_serial(text, known_serials())
    if serial is None:
        st.warning("No known serial number found in the PDF. Choose the device record:")
        serial = st.selectbox("Device (master data)", known_serials())
    else:
        st.success(f"Serial number found: {serial}")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(upload.name).stem)[:40]
    case = {"case_id": f"UP_{stem}", "serial": serial, "report_file": upload.name,
            "set": "upload", "tags": ["pdf_upload"], "expected_strategy": "",
            "human_answers": {}}
    # keep the original file next to the logs so the run stays traceable
    target = gui_run_dir() / "uploads" / upload.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return case, text


def page_run(cases: list[dict]) -> None:
    case_ids = [c["case_id"] for c in cases]
    with st.sidebar:
        st.header("Run a case")
        source = st.radio("Input", ["Test case", "Upload PDF"], horizontal=True)
        if source == "Test case":
            case_id = st.selectbox("Case", case_ids, format_func=lambda cid: next(
                f"{c['case_id']} · {load_device(c['serial'])['device_type']} ({c['set']})"
                for c in cases if c["case_id"] == cid))
            case = next(c for c in cases if c["case_id"] == case_id)
            report_text = (data_dir() / "cases" / case["report_file"]).read_text(encoding="utf-8")
        else:
            result = uploaded_case()
            case, report_text = result if result else (None, None)
        mode = st.radio("Autonomy mode", list(MODES), index=1,
                        format_func=lambda m: f"{m} – {MODES[m]}",
                        captions=[MODE_HELP[m] for m in MODES])
        st.caption("Mode B is the mode the framework recommends for standard returns "
                   "(Chapter 5). Mode C shows what the guardrails catch.")
        run_clicked = st.button("Run case", type="primary", width="stretch",
                                disabled=case is None)

    if case is None:
        st.info("Upload an inspection report as PDF in the sidebar.")
    else:
        st.subheader(f"Input · {case['case_id']}")
        show_input(case, report_text)
        if run_clicked:
            start_run(case, mode, report_text)

    run = st.session_state.get("run")
    if not run:
        st.info("Choose a case and a mode in the sidebar and press **Run case**. "
                "One run takes about 45–130 seconds with the local model.")
        return
    if case is None or run["case"]["case_id"] != case["case_id"] or run["mode"] != mode:
        st.caption(f"Showing the last run: {run['case']['case_id']} in mode {run['mode']}. "
                   "Press Run case to start the current selection.")

    state = current_state()
    st.divider()
    show_pipeline(state, run["pending"])
    left, right = st.columns(2)
    with left:
        with st.expander("1 · Assessment agent", expanded=True):
            show_assessment(state)
        with st.expander("2 · Cost estimate (tool estimate_costs)", expanded=True):
            show_costs(state)
    with right:
        with st.expander("3 · Disposition agent: criteria and strategy", expanded=True):
            show_disposition(state)
        with st.expander("4 · Guardrails", expanded=True):
            show_guardrails(state)
    st.divider()
    if run["pending"] is not None:
        human_panel(state, run["pending"])
    else:
        show_result(state, run)


def page_results() -> None:
    st.subheader("Batch results")
    run_dirs = sorted({p.parent for p in (ROOT / "runs").glob("*/summary.csv")}, reverse=True)
    if not run_dirs:
        st.info("No runs yet. Start one with `python run.py --set test --modes A B C`.")
        return
    run_dir = st.selectbox("Run folder", run_dirs, format_func=lambda p: p.name)
    summary = pd.read_csv(run_dir / "summary.csv", dtype=str).fillna("")
    st.dataframe(summary, hide_index=True, width="stretch")
    st.markdown(evaluate(run_dir))
    traces = sorted(p.stem for p in run_dir.glob("*.md") if p.name != "evaluation.md")
    if traces:
        name = st.selectbox("Decision trace", traces)
        st.markdown((run_dir / f"{name}.md").read_text(encoding="utf-8"))


def page_about(criteria: dict) -> None:
    st.subheader("How the prototype works")
    st.markdown(
        "Two LLM agents (same local model, different roles and tools) assess the returned "
        "device and choose an R-strategy. Plain code checks the guardrails and routes the case "
        "according to the autonomy mode. Function types after Parasuraman et al. (2000): "
        "assessment = acquire + analyse, disposition = analyse + decide, order = execute.")
    bpmn = ROOT / "BPMN_Ablauf_Prototyp.svg"
    if bpmn.exists():
        st.image(str(bpmn), width="stretch")
    st.markdown("**Autonomy modes**")
    st.dataframe(pd.DataFrame([{"Mode": m, "Name": MODES[m], "Behaviour": MODE_HELP[m]}
                               for m in MODES]), hide_index=True, width="stretch")
    st.markdown("**Guardrails (code, no LLM)**")
    st.dataframe(pd.DataFrame([{"Rule": r, "Description": t} for r, t in RULES.items()]),
                 hide_index=True, width="stretch")
    st.markdown("**Decision criteria** (checked from top to bottom, first fulfilled wins)")
    st.dataframe(pd.DataFrame([{
        "ID": c["id"], "Strategy": f"{c['strategy']} {c['name']}",
        "Conditions": "; ".join(c["conditions"]).replace(
            "{battery_health_min_pct}", str(criteria["parameters"]["battery_health_min_pct"])),
        "Cost limit (% of resale value)": str(c["max_cost_pct_of_resale_value"] or "-")}
        for c in criteria["criteria"]]), hide_index=True, width="stretch")


def main() -> None:
    st.title("Return disposition with adjustable autonomy")
    try:
        _, metadata, criteria = get_backend()
    except SystemExit as exc:  # Ollama not running or model missing (raised in prototype/llm.py)
        st.error(f"Model not available: {exc}")
        st.stop()
    st.sidebar.caption(f"Model: {metadata['model']} via {metadata['provider']} "
                       f"(digest {str(metadata.get('digest'))[:12]}) · temperature 0 · "
                       f"seed {metadata['seed']}")
    tab_run, tab_results, tab_about = st.tabs(["Run a case", "Batch results", "How it works"])
    with tab_run:
        page_run(load_cases())
    with tab_results:
        page_results()
    with tab_about:
        page_about(criteria)


main()
