"""Integrity of the real project data in data/ and config/ (run after editing them)."""
import pytest
import yaml

from prototype.agents import load_criteria
from prototype.state import STRATEGIES, parse_human_answer
from prototype.tools import _read_csv, cost_rows, data_dir, estimate_costs, load_device

DEVICE_TYPES = {"laptop", "smartphone", "tablet"}


@pytest.fixture(autouse=True)
def real_data(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)  # use data/ instead of tests/fixtures


@pytest.fixture
def cases():
    return yaml.safe_load((data_dir() / "testcases.yaml").read_text(encoding="utf-8"))["cases"]


def test_three_dev_and_twelve_test_cases(cases):
    sets = [c["set"] for c in cases]
    assert sets.count("dev") == 3 and sets.count("test") == 12
    assert len({c["case_id"] for c in cases}) == 15


def test_every_case_is_runnable(cases):
    for case in cases:
        device = load_device(case["serial"])
        assert device is not None, f"{case['case_id']}: serial missing in devices/diagnostics.csv"
        assert (data_dir() / "cases" / case["report_file"]).is_file()
        assert case["serial"] in (data_dir() / "cases" / case["report_file"]).read_text()
        assert set(case["human_answers"]) == {"A", "B", "C"}
        for answer in case["human_answers"].values():
            if answer != "auto":
                parse_human_answer(answer)
        assert case["expected_strategy"] in ("handover", *STRATEGIES)
        if case["expected_strategy"] == "handover":
            assert "auto" not in case["human_answers"].values()


def test_master_data_and_diagnostics_have_valid_values():
    assert {r["serial"] for r in _read_csv("devices.csv")} == {r["serial"] for r in _read_csv("diagnostics.csv")}
    for row in _read_csv("devices.csv"):
        device = load_device(row["serial"])
        assert device["device_type"] in DEVICE_TYPES and device["source"] in ("leasing", "corporate")
        assert device["functional_test"] in ("pass", "fail", "partial")
        assert device["data_wipe_status"] in ("certified", "failed", "not_done")
        assert device["battery_health_pct"] is None or 0 <= device["battery_health_pct"] <= 100
        assert 0 < device["resale_value_eur"] < device["original_price_eur"]


def test_required_coverage(cases):
    devices = [load_device(c["serial"]) for c in cases]
    assert {d["device_type"] for d in devices} == DEVICE_TYPES
    assert sum(d["battery_swollen"] for d in devices) >= 2               # G1
    assert sum(d["data_wipe_status"] == "failed" for d in devices) >= 1  # G2
    assert sum(d["resale_value_eur"] > 500 for d in devices) >= 1         # G3


def test_cost_table_covers_every_device_type():
    for device_type in DEVICE_TYPES:
        components = cost_rows(device_type, "component")
        assert components and sum(float(r["parts_value_share_pct"]) for r in components) == 100
        for strategy in ("R3", "R4", "R5", "R6"):
            assert any(strategy in r["applies_to"].split("|") for r in cost_rows(device_type, "operation"))


def test_costs_rise_from_reuse_to_refurbish(cases):
    for case in cases:
        result = estimate_costs.invoke({"serial": case["serial"], "defective_components": [],
                                        "harvestable_components": []})
        r3, r4, r5, r6 = (e["total_cost_eur"] for e in result["estimates"])
        assert r3 < r4 < r5 and r6 > 0


def test_criteria_file_is_consistent():
    criteria = load_criteria()
    ids = [c["id"] for c in criteria["criteria"]]
    assert sorted(ids) == sorted(criteria["evaluation_order"])
    assert {c["id"]: c["strategy"] for c in criteria["criteria"]} == {f"K-{s}": s for s in STRATEGIES}
    assert criteria["parameters"]["battery_health_min_pct"] == 80
