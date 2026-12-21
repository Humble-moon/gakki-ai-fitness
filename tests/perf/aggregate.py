"""汇总各阶段原始指标为 reports/perf/metrics.json（单一原始数据入口）。"""
import json
import os

PERF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "reports", "perf")


def load(name):
    p = os.path.join(PERF, name)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"missing": True}


def main():
    out = {
        "smoke": load("metrics_smoke.json"),
        "load_single_worker": load("metrics_load_singleworker.json"),
        "load_4worker_tiers_10_50": None,
        "load_4worker_tiers_100_200_costcapped": load("metrics_load_costcapped.json"),
        "load_4worker_tiers_100_200": load("metrics_load_high.json"),
        "ui": load("metrics_ui.json"),
        "frontend_cdp": load("metrics_frontend.json"),
        "lighthouse": load("lighthouse-mobile.json"),
        "fault": load("metrics_fault.json"),
    }
    full = load("metrics_load.json")
    if "tiers" in full:
        out["load_4worker_tiers_10_50"] = {
            "tiers": [t for t in full["tiers"] if t["vus"] in (10, 50)]}
    with open(os.path.join(PERF, "metrics.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("metrics.json written")


if __name__ == "__main__":
    main()