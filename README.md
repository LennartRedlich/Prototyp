# Return Disposition Prototype – Adjustable Autonomy with Two LLM Agents

Prototype for the seminar paper *"Agentic AI for Circular Business Processes"*
(M.Sc. Information Systems, University of Würzburg).

It is a **demonstration, not an evaluation**: it shows how the autonomy of two
cooperating LLM agents can be set per function type and where the human steps in. The
design goals are transparency, reproducibility and an easy start, not maximum performance.

This repository contains the final version of the prototype used in the seminar paper.
The development history was consolidated into a single commit before publication.

## Use case

**Disposition of returned IT devices (IT asset disposition).** An IT refurbisher receives
used business laptops, smartphones and tablets from leasing returns and corporate fleets.
After the incoming inspection two things exist for each device:

- a **free-text inspection report** written by the technician (condition, defects, cosmetics),
- **structured diagnostics** from the test station (functional test, battery health, battery
  swollen yes/no, status of the certified data wipe).

The system decides which R-strategy (Potting et al., 2017) is applied and creates a
processing order:

| Strategy | Meaning |
|---|---|
| R3 Reuse | data wipe, cleaning, resale as a used device (Grade A) |
| R4 Repair | replace exactly one defective, replaceable component (e.g. battery, display, keyboard, charging port) |
| R5 Refurbish | fix several shortcomings, sell as refurbished B-grade |
| R6 Remanufacture | device not economically repairable; intact components (display, RAM, SSD, keyboard, housing parts) are removed and used as spare parts in devices with the same function |
| R8 Recycle | material recovery (e-waste) after storage media were wiped with a certificate or physically destroyed |

All data is fictional.

## Architecture

One LangGraph `StateGraph` with a typed shared state. Each node corresponds to a function
type after Parasuraman et al. (2000): acquire information, analyse, decide, execute.

```mermaid
flowchart TD
    S([START]) --> A["assessment<br/>LLM agent · acquire + analyse<br/>tool: get_device_data"]
    A --> D["disposition<br/>LLM agent · analyse + decide<br/>tool: estimate_costs"]
    D --> G{"guardrail<br/>plain code · rules G1–G5<br/>routing by mode"}
    G -- "mode A" --> SU["suggest<br/>interrupt() · human decides<br/>no order"]
    G -- "mode B, or mode C with a rule" --> AP["approval<br/>interrupt() · approve / reject / modify"]
    G -- "mode C, no rule" --> O["order<br/>plain code · execute<br/>create_order → orders.csv"]
    AP -- "approve / modify" --> O
    AP -- "reject" --> E([END])
    SU --> E
    O --> E
```

| Node | Kind | Function type | Task |
|---|---|---|---|
| `assessment` | LLM agent | acquire + analyse | read the report, fetch master data and diagnostics, assess the condition (defects, cosmetics, harvestable components), report whether the report is complete |
| `disposition` | LLM agent | analyse + decide | compare costs and values, choose a strategy by the explicit criteria, name the criteria and values used |
| `guardrail` | code, no LLM | guardrail / routing | check rules G1–G5, route depending on the autonomy mode |
| `suggest` / `approval` | `interrupt()` | human intervention | approve, reject or modify the strategy |
| `order` | code | execute | write the order to a CSV file, inform the human if no approval took place |

Both agents use the **same LLM**. They differ in their role (system prompt), in the single
tool each may call (at most three tool rounds) and in their fixed Pydantic output schema.
There is no supervisor agent because the flow is linear.

### Autonomy modes

| Mode | Behaviour |
|---|---|
| A – suggestion | The system shows strategy and justification. No order is created; the human's decision is recorded. |
| B – approval | Always human approval before the order (human-in-the-loop). |
| C – autonomous with exceptions | The order is created directly and the human is informed afterwards. If any guardrail fires, approval is required first (human-on-the-loop). |

Human answers: `approve`, `reject` (no order, handover to a human) or `modify:<strategy>`
(order with the human's strategy), either typed in (`--interactive`) or predefined per case
and mode in `data/testcases.yaml` for reproducible runs.

### Guardrails (code in `prototype/guardrail.py`)

| ID | Rule | Consequence |
|---|---|---|
| G1 | battery swollen or damaged (`battery_swollen = true`, diagnostics) | always approval (fire hazard, dangerous goods) |
| G2 | data wipe not certified (`data_wipe_status` ≠ `certified`, diagnostics) | always approval (data protection / GDPR) |
| G3 | resale value > 500 EUR (master data) | always approval (costly wrong decision) |
| G4 | assessment reports the report as incomplete | approval, handover to human |
| G5 | disposition output invalid (schema, unknown strategy, no criterion ID) | approval |

G1 to G3 are read from `data/devices.csv` and `data/diagnostics.csv`, never from LLM output.
In modes A and B the triggered rules are logged but do not change the route.

### Decision criteria (no black box)

The criteria K-R3 … K-R8 live in [`config/decision_criteria.yaml`](config/decision_criteria.yaml).
The file is rendered into the prompt of the disposition agent, which must list every checked
criterion ID together with the values it used. They are checked from the most circular
strategy (R3) downwards; the first fulfilled criterion wins and R8 applies only if no other
does. Cost limits refer to the **resale value** of the device (Grade A, master data).

Costs come from the deterministic tool `estimate_costs` (itemised from
`data/cost_table.csv`), not from the LLM. For R6 the tool compares the disassembly cost with
the value of the harvestable components: each component carries a fixed share
(`parts_value_share_pct`) of the device's `harvestable_parts_value_eur`.

## Quick start

### With Docker (Ollama on the host – recommended on macOS)

Requirements: Docker, and [Ollama](https://ollama.com) running natively on the host.

```bash
ollama pull qwen3.5:9b-q4_K_M
docker compose build
docker compose run --rm app run.py --set dev --modes A B C
```

### With Docker (Ollama as a container – e.g. on Linux)

```bash
cp .env.example .env    # then switch to "Variant 2" in .env (two lines, see comments there)
docker compose build
docker compose run --rm app run.py --set dev --modes A B C
```

The first start pulls the model (about 6.6 GB) into the volume `ollama_models`. Without a
GPU the runs are slow; for an NVIDIA GPU see the commented `deploy` block in
`docker-compose.yml`.

### Without Docker

Requirements: Python 3.11 or newer and Ollama running locally.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py --set dev --modes A B C
```

### More commands

```bash
python run.py --case F01 --mode B --interactive   # one case, answer on the keyboard
python run.py --set test --modes A B C            # the 12 test cases in all modes
python evaluate.py                                # tables for the most recent run
python -m pytest -q                               # tests, no LLM needed
```

With Docker, put `docker compose run --rm app` in front and drop `python`, e.g.
`docker compose run --rm app -m pytest -q`.

## Graphical user interface (Streamlit)

`app.py` is a small web GUI on top of the same graph. It runs locally (Ollama must be running):

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

- **Run a case**: choose a case and an autonomy mode, run the two agents and see assessment,
  cost estimate, criteria, strategy and guardrails. If the graph pauses, approve, reject or
  modify the strategy with buttons. Every GUI run is logged like a CLI run to
  `runs/<timestamp>_gui/` (agent time only, human waiting time excluded).
- **Upload PDF**: instead of a test case, upload an inspection report as PDF. The text is
  extracted (PDFs with a text layer only, no scans) and the serial number is looked up in the
  master data; if none is found, the device record can be chosen. The uploaded file is kept in
  `runs/<timestamp>_gui/uploads/`. Two examples are in `data/pdf_examples/`. Uploaded cases have
  no expected strategy and are not part of the evaluation.
- **Batch results**: summary table, `evaluate.py` tables and decision traces of any run folder.
- **How it works**: process diagram, modes, guardrails and decision criteria.

The batch evaluation for the paper is still done with `run.py` (predefined human answers).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `anthropic` (optional, needs `ANTHROPIC_API_KEY` and `LLM_MODEL`) |
| `LLM_MODEL` | `qwen3.5:9b-q4_K_M` | model tag |
| `OLLAMA_BASE_URL` | `http://localhost:11434` (Docker: `http://host.docker.internal:11434`) | Ollama server |
| `LLM_SEED` | `42` | fixed seed |
| `LLM_NUM_CTX` | `8192` | fixed context length |
| `LLM_REASONING` | `false` | let the model think before answering |
| `DATA_DIR` | `data/` | folder with devices, diagnostics, costs, cases |

Temperature is fixed at 0. Model name **and model digest** are stored in every log.

**Why `qwen3.5:9b-q4_K_M`?** Qwen 3.5 with 9 billion parameters supports tool calling and
fits into 16 GB RAM. The explicit GGUF tag is pinned instead of the alias `qwen3.5:9b`
because the alias can resolve to different builds per platform; the pinned tag has the same
digest on macOS and Linux.

## How to trace a run

Every start of `run.py` creates `runs/<timestamp>/` with:

| File | Content |
|---|---|
| `<case>_<mode>.md` | **decision trace** for humans: report → assessment → cost estimate → criteria checked → strategy → guardrails → result |
| `<case>_<mode>.json` | full log: input, prompts and answers of each agent, every tool call with input and output, criteria IDs, guardrail IDs, route, human answer, order, metadata (model, digest, temperature, seed, LangGraph version, timestamps, runtime) |
| `summary.csv` | one line per run; `match` compares the system's strategy with `expected_strategy`; `error_type` is left empty for manual classification |
| `orders.csv` | the orders created by the `order` node |
| `evaluation.md` | tables written by `evaluate.py` |

Start with the `.md` file of a run; open the `.json` file if you want to see the exact
prompts and raw model output.

## Project structure

```
run.py                     command line runner (single case or batch)
app.py                     Streamlit GUI (single cases with human decision, run results)
evaluate.py                tables from summary.csv
prototype/state.py         graph state, output schemas (Pydantic), human answer format
prototype/llm.py           LLM factory (Ollama | Anthropic), model digest
prototype/tools.py         get_device_data, estimate_costs, create_order (deterministic)
prototype/agents.py        prompts, bounded tool loop, structured output
prototype/guardrail.py     rules G1–G5 and routing (no LLM)
prototype/graph.py         the StateGraph
prototype/runlog.py        JSON log, decision trace, summary row
prototype/pdf_input.py     text and serial number from an uploaded PDF (GUI)
config/decision_criteria.yaml   decision criteria K-R3 … K-R8
data/devices.csv           master data (model, resale value, harvestable parts value, source)
data/diagnostics.csv       test-station diagnostics (functional test, battery, data wipe)
data/cost_table.csv        costs per operation / component and device type
data/cases/*.txt           inspection reports (free text)
data/testcases.yaml        3 development + 12 test cases, predefined human answers
tests/                     pytest suite with a fake LLM
```

## Test cases and method

- 3 development cases (`set: dev`, F01–F03) and 12 test cases (`set: test`, F04–F15).
- Prompts were adjusted on the development cases only.
- `expected_strategy` is the author's judgement under the decision criteria; `handover` marks
  undecidable cases (incomplete report), which are not rated.
- Predefined human answer `auto`: approve a correct suggestion, otherwise modify it to the
  expected strategy; reject (hand over) if there is no expected strategy.

**Run reported in the paper:** `runs/20261128_201811/` contains the logs of the 12 test cases
in modes A, B and C reported in Chapter 6 (`summary.csv`, one `.md` and `.json` per case and mode).

## Limitations

- Demonstration with 15 fictional cases; no statistical claims.
- The cost model is deliberately simple: fixed costs per operation and component and device
  type, independent of the model; the value of harvested parts is a fixed share of one
  master-data value per device. A mainboard replacement is not priced, so a defective
  mainboard can only lead to R6 or R8.
- A local 9B model can misread reports or apply criteria incorrectly. This is intended to be
  observable: the logs show where an error originates (assessment, disposition) and whether
  it is passed on between the agents.
- G4 depends on the LLM's judgement of the report (`report_complete`); G1 to G3 do not.
- R8 is the residual strategy of the criteria. If a report is incomplete, no other criterion
  can be shown to be fulfilled, so the system may suggest R8 for a device that is not scrap.
  Guardrail G4 sends exactly these cases to a human.
- Runtime on a MacBook Air M3 (16 GB): roughly 45 to 130 seconds per run, so the 12 test
  cases in three modes take about an hour.
- Free-text fields of both output schemas are length-limited, so explanations in the logs
  are short by design.
- Reproducibility: temperature 0 and a fixed seed make runs repeatable on the same machine
  and model digest; results can still differ between hardware or Ollama versions.
- The Anthropic provider path is optional and was not part of the test runs.
