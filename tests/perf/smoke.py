"""关键接口冒烟＋幂等/重复提交观察（隔离实例 8511，mock LLM）。

步骤：health live/ready → 游客身份 → 档案 PATCH/GET → 生成(SSE, mock) →
保存 → 列表 → 单份 → 删除 → 训练日志写/读 → 重复提交观察。
输出 JSON：每步 status/ms/ok；失败不中断后续步骤（记录继续）。
用法：.venv/bin/python tests/perf/smoke.py --out reports/perf/metrics_smoke.json
"""
import argparse
import json
import time

import httpx

BASE = "http://127.0.0.1:8511"


def step(rec, name, fn):
    t0 = time.monotonic()
    try:
        status, ok, extra = fn()
    except Exception as e:
        status, ok, extra = -1, False, {"exception": str(e)[:200]}
    rec.append({"step": name, "status": status, "ok": ok,
                "ms": round((time.monotonic() - t0) * 1000, 1), **extra})
    print(f"{name}: {status} ok={ok}", flush=True)
    return ok, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/perf/metrics_smoke.json")
    args = ap.parse_args()
    rec = []
    client = httpx.Client(timeout=60)
    step(rec, "health_live", lambda: (
        (r := client.get(f"{BASE}/health/live")).status_code, r.status_code == 200, {}))
    step(rec, "health_ready", lambda: (
        (r := client.get(f"{BASE}/health/ready")).status_code, r.status_code == 200,
        {"body": r.json() if r.status_code == 200 else r.text[:200]}))

    state = {}

    def guest():
        r = client.post(f"{BASE}/api/auth/guest")
        # 前端约定：guest_token 本身即 athlete_key（index.html:5521）
        key = r.json().get("guest_token")
        state["key"] = key
        return r.status_code, r.status_code == 200 and bool(key), {}
    step(rec, "guest", guest)
    key = state.get("key", "")

    step(rec, "profile_patch", lambda: (
        (r := client.patch(f"{BASE}/api/profile", params={"athlete_key": key},
                           json={"nickname": "perf-smoke"})).status_code,
        r.status_code in (200, 201), {}))
    step(rec, "profile_get", lambda: (
        (r := client.get(f"{BASE}/api/profile", params={"athlete_key": key})).status_code,
        r.status_code == 200, {}))

    def generate():
        t0 = time.monotonic()
        events = []
        plan = None
        chunks = []
        with client.stream("POST", f"{BASE}/api/generate-plan", json={
            "height": 175, "weight": 70, "training_years": 1, "goal": "增肌",
            "available_equipment": ["哑铃", "自重"], "days_per_week": 3,
            "injuries": [], "query": "冒烟：三天增肌", "athlete_key": key,
        }) as resp:
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    try:
                        evt = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    et = evt.get("event") or evt.get("type") or "data"
                    events.append(et)
                    data = evt.get("data")
                    if et == "writer_chunk" and isinstance(data, str):
                        chunks.append(data)
                    if isinstance(data, dict) and "days" in data:
                        plan = data
                    if et == "error":
                        plan = None
        if plan is None and chunks:
            try:
                cand = json.loads("".join(chunks))
                if isinstance(cand, dict) and "days" in cand:
                    plan = cand
            except Exception:
                pass
        state["plan"] = plan
        return resp.status_code, resp.status_code == 200 and plan is not None, {
            "events": events[:12], "sse_ms": round((time.monotonic() - t0) * 1000, 1),
            "plan_days": len(plan.get("days", [])) if plan else 0}
    step(rec, "generate_mock_sse", generate)

    plan = state.get("plan") or {"plan_name": "冒烟兜底", "delivery_status": "safe_delivered",
                                "days": [{"day": 1, "exercises": []}]}
    plan.setdefault("delivery_status", "safe_delivered")

    def save():
        r = client.post(f"{BASE}/api/plans", json={"athlete_key": key, "plan": plan})
        pid = (r.json() or {}).get("plan_id") if r.status_code == 200 else None
        state["pid"] = pid
        return r.status_code, r.status_code == 200 and bool(pid), {"plan_id": pid}
    step(rec, "save_plan", save)
    pid = state.get("pid")

    step(rec, "list_plans", lambda: (
        (r := client.get(f"{BASE}/api/plans", params={"athlete_key": key})).status_code,
        r.status_code == 200, {"count": len((r.json() or {}).get("plans", []))}))
    if pid:
        step(rec, "get_plan", lambda: (
            (r := client.get(f"{BASE}/api/plans/{pid}",
                             params={"athlete_key": key})).status_code,
            r.status_code == 200, {}))

    def dup_save():
        r1 = client.post(f"{BASE}/api/plans", json={"athlete_key": key, "plan": plan})
        r2 = client.post(f"{BASE}/api/plans", json={"athlete_key": key, "plan": plan})
        ids = [(r.json() or {}).get("plan_id") for r in (r1, r2)]
        return r2.status_code, r1.status_code == 200 and r2.status_code == 200, {
            "idempotent": ids[0] == ids[1], "ids": ids}
    step(rec, "duplicate_submit_observation", dup_save)

    def log_write():
        r = client.post(f"{BASE}/api/training-logs", json={
            "athlete_key": key, "exercise_name": "高脚杯深蹲",
            "sets": [{"weight": 20, "reps": 10, "done": True}],
            "session_id": "perf-smoke-session"})
        return r.status_code, r.status_code in (200, 201), {}
    step(rec, "log_write", log_write)
    step(rec, "log_read", lambda: (
        (r := client.get(f"{BASE}/api/training-logs",
                         params={"athlete_key": key})).status_code,
        r.status_code == 200, {}))

    if pid:
        step(rec, "delete_plan", lambda: (
            (r := client.delete(f"{BASE}/api/plans/{pid}",
                                params={"athlete_key": key})).status_code,
            r.status_code in (200, 204), {}))
    # 清理本冒烟产生的其余计划与日志（仅 perf 游客身份）
    r = client.get(f"{BASE}/api/plans", params={"athlete_key": key})
    for p in (r.json() or {}).get("plans", []):
        client.delete(f"{BASE}/api/plans/{p['plan_id']}", params={"athlete_key": key})
    with open(args.out, "w") as f:
        json.dump({"base": BASE, "steps": rec,
                   "all_ok": all(s["ok"] for s in rec)}, f, ensure_ascii=False, indent=1)
    print("all_ok:", all(s["ok"] for s in rec), flush=True)


if __name__ == "__main__":
    main()