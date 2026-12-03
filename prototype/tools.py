"""Deterministic tools: device data lookup, cost estimation and order creation.

No LLM is involved here. The two agent tools (get_device_data, estimate_costs) only read
the CSV files in data/, so their results are fully reproducible.
"""
import csv
import os
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
REPAIR_STRATEGIES = ("R3", "R4", "R5")  # R6 is calculated separately, R8 has no processing cost
DIAGNOSTIC_FIELDS = ("functional_test", "battery_health_pct", "battery_swollen", "data_wipe_status")


def data_dir() -> Path:
    """Folder with devices.csv, diagnostics.csv, cost_table.csv, testcases.yaml and cases/."""
    return Path(os.getenv("DATA_DIR", ROOT / "data"))


def _read_csv(name: str) -> list[dict]:
    with open(data_dir() / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_device(serial: str) -> dict | None:
    """Return master data and diagnostics of a device as one typed record (None if unknown)."""
    master = next((r for r in _read_csv("devices.csv") if r["serial"] == serial.strip()), None)
    diag = next((r for r in _read_csv("diagnostics.csv") if r["serial"] == serial.strip()), None)
    if master is None or diag is None:
        return None
    return {
        "serial": master["serial"],
        "device_type": master["device_type"],
        "model": master["model"],
        "purchase_year": int(master["purchase_year"]),
        "original_price_eur": float(master["original_price_eur"]),
        "resale_value_eur": float(master["resale_value_eur"]),
        "harvestable_parts_value_eur": float(master["harvestable_parts_value_eur"]),
        "source": master["source"],
        "functional_test": diag["functional_test"],
        # empty cell = the test station could not read the battery (e.g. device does not boot)
        "battery_health_pct": int(diag["battery_health_pct"]) if diag["battery_health_pct"] else None,
        "battery_swollen": diag["battery_swollen"].strip().lower() == "true",
        "data_wipe_status": diag["data_wipe_status"],
    }


def cost_rows(device_type: str, kind: str) -> list[dict]:
    """Rows of the cost table for one device type and kind (operation | component)."""
    return [r for r in _read_csv("cost_table.csv")
            if r["device_type"] == device_type and r["kind"] == kind]


@tool
def get_device_data(serial: str) -> dict:
    """Look up master data, test-station diagnostics and the valid component names of a device.

    Args:
        serial: Serial number of the device, e.g. LT-5420-0457.
    """
    device = load_device(serial)
    if device is None:
        return {"error": f"Unknown serial number '{serial}'."}
    master = {k: v for k, v in device.items() if k not in DIAGNOSTIC_FIELDS}
    return {
        **master,
        "diagnostics": {k: device[k] for k in DIAGNOSTIC_FIELDS},
        "replaceable_components": [r["item"] for r in cost_rows(device["device_type"], "component")],
    }


@tool
def estimate_costs(serial: str, defective_components: list[str],
                   harvestable_components: list[str]) -> dict:
    """Estimate the cost of the strategies R3, R4, R5 and the economics of R6 for one device.

    R3-R5: itemised cost, total in EUR and as a percentage of the resale value.
    R6: disassembly cost compared with the value of the harvestable components.
    R8 (Recycle) has no processing cost.

    Args:
        serial: Serial number of the device, e.g. LT-5420-0457.
        defective_components: Defective replaceable components (may be empty).
        harvestable_components: Intact components that can be removed as spare parts (may be empty).
    """
    device = load_device(serial)
    if device is None:
        return {"error": f"Unknown serial number '{serial}'."}
    rows = cost_rows(device["device_type"], "component")
    prices = {r["item"]: float(r["cost_eur"]) for r in rows}
    shares = {r["item"]: float(r["parts_value_share_pct"]) for r in rows}
    unknown = [c for c in [*defective_components, *harvestable_components] if c not in prices]
    if unknown:
        return {"error": f"Unknown component(s) {unknown} for device type {device['device_type']}. "
                         f"Valid names: {sorted(prices)}."}
    defective = list(dict.fromkeys(defective_components))  # drop duplicates, keep order
    # a defective component is never a spare part
    harvestable = [c for c in dict.fromkeys(harvestable_components) if c not in defective]
    resale = device["resale_value_eur"]

    def operations(strategy: str) -> list[dict]:
        """Operations that always belong to a strategy (column applies_to)."""
        return [{"item": r["item"], "cost_eur": float(r["cost_eur"])}
                for r in cost_rows(device["device_type"], "operation")
                if strategy in r["applies_to"].split("|")]

    estimates = []
    for strategy in REPAIR_STRATEGIES:
        items = operations(strategy)
        if strategy in ("R4", "R5"):  # replace the defective components
            items += [{"item": c, "cost_eur": prices[c]} for c in defective]
        total = round(sum(i["cost_eur"] for i in items), 2)
        estimates.append({"strategy": strategy, "items": items, "total_cost_eur": total,
                          "cost_pct_of_resale_value": round(100 * total / resale, 1)})

    # R6: each harvestable component carries a fixed share of the device's parts value
    cost_items = operations("R6")
    cost = round(sum(i["cost_eur"] for i in cost_items), 2)
    value_items = [{"component": c, "share_pct": shares[c],
                    "value_eur": round(device["harvestable_parts_value_eur"] * shares[c] / 100, 2)}
                   for c in harvestable]
    value = round(sum(i["value_eur"] for i in value_items), 2)
    estimates.append({"strategy": "R6", "items": cost_items, "total_cost_eur": cost,
                      "cost_pct_of_resale_value": round(100 * cost / resale, 1),
                      "parts_value_items": value_items, "parts_value_eur": value,
                      "parts_value_minus_cost_eur": round(value - cost, 2)})
    return {
        "serial": device["serial"],
        "device_type": device["device_type"],
        "resale_value_eur": resale,
        "harvestable_parts_value_eur": device["harvestable_parts_value_eur"],
        "diagnostics": {k: device[k] for k in DIAGNOSTIC_FIELDS},
        "defective_components": defective,
        "harvestable_components": harvestable,
        "estimates": estimates,
        "note": "R8 Recycle: no processing cost; storage media are wiped or destroyed first.",
    }


ORDER_FIELDS = ["order_id", "created_at", "case_id", "mode", "serial", "device_type",
                "strategy", "strategy_name", "decided_by", "rules_triggered"]


def create_order(orders_path: str, case_id: str, mode: str, serial: str, strategy: str,
                 strategy_name: str, decided_by: str, rules_triggered: list[str]) -> dict:
    """Execute the decision: append one processing order to the orders CSV and return it."""
    device = load_device(serial) or {}
    order = {
        "order_id": f"ORD-{case_id}-{mode}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "case_id": case_id,
        "mode": mode,
        "serial": serial,
        "device_type": device.get("device_type", ""),
        "strategy": strategy,
        "strategy_name": strategy_name,
        "decided_by": decided_by,
        "rules_triggered": "|".join(rules_triggered),
    }
    path = Path(orders_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ORDER_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(order)
    return order
