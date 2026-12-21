"""轻量故障注入（只作用于隔离环境，不碰演示实例与共享依赖）。

P1 mock 慢响应(3s)：生成链路超时/降级行为
P2 mock 429：限流下错误处理与降级链（LLM_FALLBACK_CHAIN 已置空）
P3 隔离 PG pause 8s：读接口降级与恢复
P4 隔离应用重启：恢复时间与健康检查
结束恢复 mock normal。输出 metrics_fault.json。
"""
import asyncio
import json
import os
import subprocess
import time

import httpx

BASE = "http://127.0.0.1:8511"
MOCK = "http://127.0.0.1:8599"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PERF = f"{ROOT}/reports/perf"


def control(mode, latency_ms=3000):
    httpx.post(f"{MOCK}/_control", json={"mode": mode, "latency_ms": latency_ms},
               timeout=10)


def guest_key(client):
    return client.post(f"{BASE}/api/auth/guest", timeout=15).json()["guest_token"]


def generate_once(client, key):
    t0 = time.monotonic()
    status, ok, err_evt = -1, False, False
    chunks = []
    plan = None
    try:
        with client.stream("POST", f"{BASE}/api/generate-plan", timeout=60, json={
            "height": 175, "weight": 70, "training_years": 1, "goal": "增肌",
            "available_equipment": ["哑铃"], "days_per_week": 3, "injuries": [],
            "query": "故障注入", "athlete_key": key}) as r:
            status = r.status_code
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    evt = json.loads(line[5:].strip())
                except Exception:
                    continue
                et = evt.get("event")
                d = evt.get("data")
                if et == "writer_chunk" and isinstance(d, str):
                    chunks.append(d)
                if isinstance(d, dict) and "days" in d:
                    plan = d
                if et == "error":
                    err_evt = True
        if plan is None and chunks:
            try:
                cand = json.loads("".join(chunks))
                plan = cand if isinstance(cand, dict) and "days" in cand else None
            except Exception:
                plan = None
        ok = status == 200 and plan is not None
    except Exception:
        pass
    return {"ms": round((time.monotonic() - t0) * 1000, 1), "status": status,
            "ok": ok, "error_event": err_evt}


async def read_load(seconds, vus, pause_at=None, pause_s=8):
    rows = []
    stop = {"v": False}

    async def vu(i):
        async with httpx.AsyncClient(timeout=8) as c:
            try:
                key = (await c.post(f"{BASE}/api/auth/guest",
                                    timeout=15)).json()["guest_token"]
            except Exception:
                return
            while not stop["v"]:
                t0 = time.monotonic()
                try:
                    r = await c.get(f"{BASE}/api/plans", params={"athlete_key": key})
                    rows.append((time.monotonic(), r.status_code,
                                 (time.monotonic() - t0) * 1000))
                except Exception:
                    rows.append((time.monotonic(), -1,
                                 (time.monotonic() - t0) * 1000))
                await asyncio.sleep(0.05)

    tasks = [asyncio.create_task(vu(i)) for i in range(vus)]
    t_start = time.monotonic()
    if pause_at is not None:
        await asyncio.sleep(pause_at)
        subprocess.run(["docker", "pause", "perf-pg"], capture_output=True)
        await asyncio.sleep(pause_s)
        subprocess.run(["docker", "unpause", "perf-pg"], capture_output=True)
    await asyncio.sleep(max(0, seconds - (time.monotonic() - t_start)))
    stop["v"] = True
    await asyncio.gather(*tasks, return_exceptions=True)
    return rows


def window_stats(rows, t0, t1):
    sel = [r for r in rows if t0 <= r[0] <= t1]
    if not sel:
        return {"n": 0}
    bad = sum(1 for r in sel if r[1] != 200)
    lat = sorted(r[2] for r in sel)
    return {"n": len(sel), "error_rate": round(bad / len(sel), 3),
            "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 1)}


def main():
    out = {"phases": []}
    client = httpx.Client(timeout=70)
    # P1 slow
    control("slow", 3000)
    key = guest_key(client)
    p1 = [generate_once(client, key) for _ in range(2)]
    out["phases"].append({"phase": "mock_slow_3s", "runs": p1})
    # P2 429
    control("429")
    p2 = [generate_once(client, key) for _ in range(2)]
    out["phases"].append({"phase": "mock_429", "runs": p2})
    control("normal")
    # P3 pg pause during read load
    rows = asyncio.run(read_load(24, 10, pause_at=6, pause_s=8))
    t0 = rows[0][0] if rows else 0
    out["phases"].append({
        "phase": "pg_pause_8s",
        "before": window_stats(rows, t0, t0 + 6),
        "during": window_stats(rows, t0 + 6, t0 + 14),
        "after": window_stats(rows, t0 + 14, t0 + 24)})
    # P4 app restart
    pid = int(open(f"{PERF}/app.pid").read().strip())
    rows2 = asyncio.run(read_load(6, 5))
    os.kill(pid, 15)
    time.sleep(1)
    env = dict(os.environ)
    for line in open(f"{ROOT}/tests/perf/isolated.env"):
        line = line.strip()
        if line.startswith("export "):
            k, v = line[7:].split("=", 1)
            env[k] = v
    log = open(f"{PERF}/app8511.log", "a")
    proc = subprocess.Popen(
        [f"{ROOT}/.venv/bin/python", "-c",
         "import uvicorn; "
         "uvicorn.run('app.server:app', host='127.0.0.1', port=8511, workers=4)"],
        cwd=ROOT, env=env, stdout=log, stderr=log)
    open(f"{PERF}/app.pid", "w").write(str(proc.pid))
    t_kill = time.monotonic()
    ready_ms = None
    for _ in range(60):
        try:
            if httpx.get(f"{BASE}/health/live", timeout=2).status_code == 200:
                ready_ms = round((time.monotonic() - t_kill) * 1000, 1)
                break
        except Exception:
            time.sleep(0.5)
    rows3 = asyncio.run(read_load(6, 5))
    out["phases"].append({"phase": "app_restart", "health_ready_ms": ready_ms,
                          "during_restart_errors": sum(1 for r in rows2 if r[1] != 200),
                          "after": window_stats(rows3, rows3[0][0] if rows3 else 0,
                                                (rows3[-1][0] if rows3 else 0) + 1)})
    control("normal")
    with open(f"{PERF}/metrics_fault.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({p["phase"]: p.get("health_ready_ms", len(p.get("runs", [])))
                      for p in out["phases"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()