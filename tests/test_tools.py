"""Deterministic tools: device data, cost estimation, order creation."""
import csv

from prototype.tools import create_order, estimate_costs, get_device_data, load_device

ARGS = {"serial": "T-STD", "defective_components": ["keyboard"],
        "harvestable_components": ["battery", "display"]}


def estimate(result, strategy):
    return next(e for e in result["estimates"] if e["strategy"] == strategy)


def test_load_device_merges_master_data_and_diagnostics():
    device = load_device("T-SWOLLEN")
    assert device["device_type"] == "smartphone" and device["resale_value_eur"] == 300.0
    assert device["battery_swollen"] is True and device["battery_health_pct"] == 70
    assert device["data_wipe_status"] == "certified" and device["functional_test"] == "pass"
    assert load_device("T-DEAD")["battery_health_pct"] is None  # not readable by the station
    assert load_device("UNKNOWN") is None


def test_get_device_data_returns_diagnostics_and_component_vocabulary():
    data = get_device_data.invoke({"serial": "T-STD"})
    assert data["replaceable_components"] == ["battery", "display", "keyboard"]
    assert data["diagnostics"] == {"functional_test": "partial", "battery_health_pct": 90,
                                   "battery_swollen": False, "data_wipe_status": "certified"}
    assert data["resale_value_eur"] == 400.0 and "battery_swollen" not in data
    assert "error" in get_device_data.invoke({"serial": "NOPE"})


def test_estimate_costs_itemised_per_strategy():
    result = estimate_costs.invoke(ARGS)
    totals = {e["strategy"]: (e["total_cost_eur"], e["cost_pct_of_resale_value"])
              for e in result["estimates"]}
    assert totals == {"R3": (20.0, 5.0),    # data_wipe + cleaning
                      "R4": (80.0, 20.0),   # + repair_labor + keyboard
                      "R5": (100.0, 25.0),  # + refurbish_labor + keyboard
                      "R6": (40.0, 10.0)}   # data_wipe + parts_harvesting_disassembly
    r4 = estimate(result, "R4")
    assert [i["item"] for i in r4["items"]] == ["data_wipe", "cleaning", "repair_labor", "keyboard"]
    assert sum(i["cost_eur"] for i in r4["items"]) == r4["total_cost_eur"]
    assert result["diagnostics"]["battery_health_pct"] == 90 and result["resale_value_eur"] == 400.0


def test_estimate_costs_r6_parts_value_from_shares():
    r6 = estimate(estimate_costs.invoke(ARGS), "R6")
    assert r6["parts_value_items"] == [
        {"component": "battery", "share_pct": 20.0, "value_eur": 20.0},   # 20 % of 100 EUR
        {"component": "display", "share_pct": 50.0, "value_eur": 50.0}]
    assert r6["parts_value_eur"] == 70.0 and r6["parts_value_minus_cost_eur"] == 30.0


def test_estimate_costs_nothing_harvestable_means_no_parts_value():
    result = estimate_costs.invoke({**ARGS, "harvestable_components": []})
    r6 = estimate(result, "R6")
    assert r6["parts_value_eur"] == 0.0 and r6["parts_value_minus_cost_eur"] == -40.0


def test_defective_component_is_never_harvested():
    result = estimate_costs.invoke({**ARGS, "harvestable_components": ["keyboard", "display"]})
    assert result["harvestable_components"] == ["display"]
    assert estimate(result, "R6")["parts_value_eur"] == 50.0


def test_estimate_costs_is_deterministic_and_ignores_duplicates():
    args = {"serial": "T-STD", "defective_components": ["battery", "battery"],
            "harvestable_components": ["display", "display"]}
    first, second = estimate_costs.invoke(args), estimate_costs.invoke(args)
    assert first == second
    assert first["defective_components"] == ["battery"] and first["harvestable_components"] == ["display"]


def test_estimate_costs_errors():
    assert "Unknown component" in estimate_costs.invoke({**ARGS, "defective_components": ["fan"]})["error"]
    assert "Unknown component" in estimate_costs.invoke({**ARGS, "harvestable_components": ["ssd"]})["error"]
    assert "Unknown serial" in estimate_costs.invoke({**ARGS, "serial": "NOPE"})["error"]


def test_create_order_appends_rows_with_single_header(tmp_path):
    path = tmp_path / "runs" / "orders.csv"
    first = create_order(str(path), "X01", "B", "T-STD", "R4", "Repair", "human", ["G1"])
    create_order(str(path), "X02", "C", "T-SWOLLEN", "R6", "Remanufacture", "system", [])
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert first["order_id"] == "ORD-X01-B"
    assert [r["strategy"] for r in rows] == ["R4", "R6"]
    assert rows[0]["rules_triggered"] == "G1" and rows[1]["device_type"] == "smartphone"
