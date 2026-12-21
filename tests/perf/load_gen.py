"""阶梯混合压测生成器（asyncio + httpx，零额外依赖）。

环境无 k6/autocannon/artillery 二进制（见 assumptions.md 决策 D4），
用本脚本等价实现：阶梯并发、混合场景、P50/P95/P99、错误率、自动停压。

场景权重：读档案 30% / 计划列表 20% / 生成(mock SSE) 20% / 保存 10% /
训练日志写 10% / 健康 10%。每 VU 独立游客身份（隔离 Redis）。

停压条件（任一命中立即结束当前档并记录）：
  * 滚动 10s 窗口 5xx/失败率 > 5%
  * 应用进程消失
  * CPU > 90% 持续 30s
用法：.venv/bin/python tests/perf/load_gen.py --tiers 10,50,100,200 \
        --duration 120 --out reports/perf/metrics_load.json
"""
import argparse
import asyncio
import json
import os
import random
import subprocess
import time

import httpx

BASE = "http://127.0.0.1:8511"
SCENARIOS = ["profile", "plans", "generate", "save", "log", "health"]
WEIGHTS = [30, 20, 20, 10, 10, 10]


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = max(0, min(len(s) - 1, int(round(p / 100 * (len(s) - 1)))))
    return round(s[k], 1)


class Recorder:
    def __init__(self):
        self.rows = []          # (t, scen, status, ms, ok)
        self.lock = asyncio.Lock()

    async def add(self, scen, status, ms, ok):
        async with self.lock:
            self.rows.append((time.monotonic(), scen, status, ms, ok))

    def window_bad_rate(self, now, win=10.0):
        rows = [r for r in self.rows if r[0] >= now - win]
        if len(rows) < 20:
            return 0.0
        return sum(1 for r in rows if self._bad(r)) / len(rows)

    @staticmethod
    def _bad(r):
        # 429 是限流生效（单独计 throttled），不算服务错误
        return r[2] >= 500 or r[2] == -1 or (not r[4] and r[2] != 429)


async def guest(client):
    r = await client.post(f"{BASE}/api/auth/guest")
    r.raise_for_status()
    data = r.json()
    # 前端约定：guest_token 本身即 athlete_key（index.html:5521）
    return data.get("guest_token")


async def do_generate(client, key, rec, plan_cache):
    t0 = time.monotonic()
    status, ok = 0, False
    chunks = []
    plan = None
    try:
        async with client.stream("POST", f"{BASE}/api/generate-plan", json={
            "height": 175, "weight": 70, "training_years": 1, "goal": "增肌",
            "available_equipment": ["哑铃", "自重"], "days_per_week": 3,
            "injuries": [], "query": "压测混合场景", "athlete_key": key,
        }, timeout=45) as resp:
            status = resp.status_code
            async for line in resp.aiter_lines():
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    try:
                        evt = json.loads(payload)
                    except Exception:
                        continue
                    et = evt.get("event") or evt.get("type")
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
            ok = status == 200 and plan is not None
            if ok:
                plan_cache[key] = plan
    except Exception:
        ok = False
        status = status or -1
    await rec.add("generate", status, (time.monotonic() - t0) * 1000, ok)
    return ok


async def do_save(client, key, rec, plan_cache):
    t0 = time.monotonic()
    status, ok = -1, False
    try:
        plan = plan_cache.get(key)
        if not plan:
            r = await client.post(f"{BASE}/api/auth/guest")
            plan = {"plan_name": "压测保存", "delivery_status": "safe_delivered",
                    "confidence": 0.9,
                    "days": [{"day": 1, "exercises": [
                        {"name": "高脚杯深蹲", "sets": 3, "reps": "10", "rest": "60s"}]}]}
        r = await client.post(f"{BASE}/api/plans",
                              json={"athlete_key": key, "plan": plan})
        status = r.status_code
        ok = status == 200
    except Exception:
        pass
    await rec.add("save", status, (time.monotonic() - t0) * 1000, ok)


async def do_log(client, key, rec):
    t0 = time.monotonic()
    status, ok = -1, False
    try:
        r = await client.post(f"{BASE}/api/training-logs", json={
            "athlete_key": key, "exercise_name": "高脚杯深蹲",
            "sets": [{"weight": 20, "reps": 10, "done": True}],
            "session_id": f"perf-{key[:8]}",
        })
        status = r.status_code
        ok = status in (200, 201)
    except Exception:
        pass
    await rec.add("log", status, (time.monotonic() - t0) * 1000, ok)


async def vu(wid, rec, deadline, plan_cache, stop_flag):
    limits = httpx.Limits(max_connections=8, max_keepalive_connections=4)
    async with httpx.AsyncClient(limits=limits, timeout=20) as client:
        try:
            key = await guest(client)
        except Exception:
            await rec.add("guest", -1, 0, False)
            return
        rnd = random.Random(wid)
        while time.monotonic() < deadline and not stop_flag["stop"]:
            scen = rnd.choices(SCENARIOS, WEIGHTS)[0]
            t0 = time.monotonic()
            status, ok = -1, False
            try:
                if scen == "profile":
                    r = await client.get(f"{BASE}/api/profile",
                                         params={"athlete_key": key})
                    status, ok = r.status_code, r.status_code in (200, 400, 404)
                elif scen == "plans":
                    r = await client.get(f"{BASE}/api/plans",
                                         params={"athlete_key": key})
                    status, ok = r.status_code, r.status_code == 200
                elif scen == "health":
                    r = await client.get(f"{BASE}/health/ready")
                    status, ok = r.status_code, r.status_code == 200
                elif scen == "generate":
                    ok = await do_generate(client, key, rec, plan_cache)
                    continue
                elif scen == "save":
                    await do_save(client, key, rec, plan_cache)
                    continue
                elif scen == "log":
                    await do_log(client, key, rec)
                    continue
            except Exception:
                ok = False
            await rec.add(scen, status, (time.monotonic() - t0) * 1000, ok)


def sample_resources(app_pid, out, stop_flag):
    while not stop_flag["stop"]:
        row = {"t": time.time()}
        try:
            pids = [str(app_pid)]
            kids = subprocess.run(["pgrep", "-P", str(app_pid)],
                                  capture_output=True, text=True, timeout=5)
            pids += kids.stdout.split()
            ps = subprocess.run(["ps", "-o", "rss=,pcpu=", "-p", ",".join(pids)],
                                capture_output=True, text=True, timeout=5)
            rss, cpu = 0, 0.0
            for line in ps.stdout.strip().splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    rss += int(parts[0])
                    cpu += float(parts[1])
            row["app_rss_mb"] = round(rss / 1024, 1)
            row["app_cpu"] = round(cpu, 1)
            row["workers"] = len(pids)
        except Exception:
            pass
        try:
            q = subprocess.run(["docker", "exec", "perf-pg", "psql", "-U", "ai_fitness",
                                "-d", "perf_test", "-tAc",
                                "select count(*) from pg_stat_activity"],
                               capture_output=True, text=True, timeout=5)
            row["pg_connections"] = int(q.stdout.strip() or 0)
        except Exception:
            pass
        out.append(row)
        time.sleep(5)


async def run_tier(vus, duration, app_pid):
    rec = Recorder()
    stop_flag = {"stop": False}
    resources = []
    plan_cache = {}
    import threading
    sampler = threading.Thread(target=sample_resources,
                               args=(app_pid, resources, stop_flag), daemon=True)
    sampler.start()
    deadline = time.monotonic() + duration
    tasks = [asyncio.create_task(vu(i, rec, deadline, plan_cache, stop_flag))
             for i in range(vus)]
    stop_reason = "completed"
    while time.monotonic() < deadline:
        await asyncio.sleep(2)
        if app_pid and not os.path.exists(f"/proc/{app_pid}") and \
                subprocess.run(["ps", "-p", str(app_pid)], capture_output=True).returncode != 0:
            stop_reason = "app_process_dead"
            stop_flag["stop"] = True
            break
        bad = rec.window_bad_rate(time.monotonic())
        if bad > 0.05:
            stop_reason = f"error_rate>{bad:.0%}_in_10s_window"
            stop_flag["stop"] = True
            break
        cpus = [r.get("app_cpu", 0) for r in resources[-6:]]
        caps = [90 * max(1, r.get("workers", 1)) for r in resources[-6:]]
        if len(cpus) >= 6 and all(c > cap for c, cap in zip(cpus, caps)):
            stop_reason = "cpu>90%_sustained_30s"
            stop_flag["stop"] = True
            break
    stop_flag["stop"] = True
    await asyncio.gather(*tasks, return_exceptions=True)
    rows = rec.rows
    per = {}
    for scen in SCENARIOS + ["guest"]:
        rs = [r for r in rows if r[1] == scen]
        if not rs:
            continue
        lat = [r[3] for r in rs]
        bad = sum(1 for r in rs if Recorder._bad(r))
        per[scen] = {"n": len(rs),
                     "errors": bad,
                     "throttled_429": sum(1 for r in rs if r[2] == 429),
                     "error_rate": round(bad / len(rs), 4),
                     "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
                     "p99_ms": pct(lat, 99)}
    elapsed = duration if stop_reason == "completed" else max(
        1, (rows[-1][0] - rows[0][0]) if rows else 1)
    return {"vus": vus, "duration_s": round(elapsed, 1), "requests": len(rows),
            "rps": round(len(rows) / elapsed, 1),
            "error_rate": round(sum(1 for r in rows if Recorder._bad(r)) / len(rows), 4) if rows else 0,
            "throttled_429": sum(1 for r in rows if r[2] == 429),
            "per_endpoint": per, "stop_reason": stop_reason,
            "resources": resources}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="10,50,100,200")
    ap.add_argument("--duration", type=int, default=120)
    ap.add_argument("--out", default="reports/perf/metrics_load.json")
    ap.add_argument("--app-pid", type=int, default=0)
    args = ap.parse_args()
    tiers = [int(x) for x in args.tiers.split(",")]
    result = {"base": BASE, "tiers": [], "thresholds": {
        "read_p95_ms": 300, "read_p99_ms": 800,
        "write_p95_ms": 800, "write_p99_ms": 1500, "error_rate": 0.01}}
    for v in tiers:
        print(f"tier {v} start", flush=True)
        t = await run_tier(v, args.duration, args.app_pid)
        result["tiers"].append(t)
        print(f"tier {v} done rps={t['rps']} err={t['error_rate']} stop={t['stop_reason']}",
              flush=True)
        with open(args.out, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        if t["stop_reason"] not in ("completed",):
            print("abort ladder:", t["stop_reason"], flush=True)
            break
        await asyncio.sleep(5)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("written", args.out, flush=True)


if __name__ == "__main__":
    asyncio.run(main())