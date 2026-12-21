"""本地假 LLM / Embedding 服务（仅压测用，禁止接真实付费 API）。

OpenAI 兼容 /v1/chat/completions（含 SSE）＋ DashScope 兼容 /compatible-mode/v1/embeddings。
按提示词内容路由到 planner / writer / factchecker 的罐头合法 JSON，
保证状态图全链路可在零真实模型调用下跑通。

故障注入控制面：
  POST /_control {"mode": "normal|slow|429|timeout", "latency_ms": 3000}
  GET  /_stats   路由计数与当前模式
"""
import hashlib
import json
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8599
STATE = {"mode": "normal", "latency_ms": 3000, "counts": {}}
LOCK = threading.Lock()

EXERCISES = ["高脚杯深蹲", "哑铃划船", "哑铃推举", "罗马尼亚硬拉", "平板支撑"]


def _vec(text: str):
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    rnd = random.Random(seed)
    v = [rnd.uniform(-1, 1) for _ in range(1024)]
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [round(x / norm, 6) for x in v]


def _route(content: str):
    if "is_safe" in content:
        return "checker", {"is_safe": True, "issues": [], "confidence": 0.9,
                           "requires_human_review": False}
    if "canonical goal" in content or "训练计划编写专家" in content:
        m = re.search(r'days_per_week["\s:：]+(\d+)', content)
        days = int(m.group(1)) if m else 4
        days = max(1, min(days, 7))
        plan = {"plan_name": "压测mock计划", "goal": "增肌", "weeks": 4,
                "sessions_per_week": days, "days": [], "notes": "mock"}
        for d in range(1, days + 1):
            plan["days"].append({
                "day": d, "focus": "全身",
                "exercises": [
                    {"name": EXERCISES[(d + i) % len(EXERCISES)], "sets": 3,
                     "reps": "8-12", "rest": "60s", "notes": "mock要点"}
                    for i in range(3)],
            })
        return "writer", plan
    if "skill_reasoning" in content or "retrieval_strategy" in content:
        return "planner", {"skill": "muscle_building", "requested_goal": "增肌",
                           "skill_reasoning": "mock", "subtasks": ["检索腿部动作"],
                           "retrieval_strategy": "all", "output_format": "增肌计划",
                           "constraints": []}
    return "generic", {"ok": True}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _bump(self, key):
        with LOCK:
            STATE["counts"][key] = STATE["counts"].get(key, 0) + 1

    def do_GET(self):
        if self.path == "/_stats":
            with LOCK:
                self._send(200, dict(STATE))
        elif self.path == "/health":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            req = json.loads(raw or b"{}")
        except Exception:
            req = {}
        mode, latency = STATE["mode"], STATE["latency_ms"]
        if self.path == "/_control":
            with LOCK:
                STATE.update({k: v for k, v in req.items()
                              if k in ("mode", "latency_ms")})
            self._send(200, {"ok": True, "mode": STATE["mode"]})
            return
        if mode == "429":
            self._bump("429")
            self._send(429, {"error": {"message": "mock rate limited",
                                       "type": "rate_limit"}})
            return
        if mode == "timeout":
            self._bump("timeout")
            time.sleep(30)
            self._send(200, {"ok": True})
            return
        if mode == "slow":
            time.sleep(latency / 1000.0)
        if self.path.endswith("/embeddings"):
            self._bump("embeddings")
            inp = req.get("input") or []
            if isinstance(inp, str):
                inp = [inp]
            data = [{"object": "embedding", "index": i, "embedding": _vec(t)}
                    for i, t in enumerate(inp)]
            self._send(200, {"object": "list", "data": data, "model": "mock-embed",
                             "usage": {"prompt_tokens": len(inp),
                                       "total_tokens": len(inp)}})
            return
        if self.path.endswith("/chat/completions"):
            content = "\n".join(m.get("content") or "" for m in req.get("messages", []))
            route, payload = _route(content)
            self._bump(route)
            text = json.dumps(payload, ensure_ascii=False)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for i in range(0, len(text), 24):
                    chunk = {"id": "mock", "object": "chat.completion.chunk",
                             "choices": [{"index": 0,
                                          "delta": {"content": text[i:i + 24]},
                                          "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                done = {"id": "mock", "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {},
                                     "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.close_connection = True
                return
            self._send(200, {"id": "mock", "object": "chat.completion",
                             "choices": [{"index": 0, "message":
                                          {"role": "assistant", "content": text},
                                          "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 10,
                                       "total_tokens": 20}})
            return
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"mock llm listening on {PORT}", flush=True)
    srv.serve_forever()