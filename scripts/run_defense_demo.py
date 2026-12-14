#!/usr/bin/env python3
"""Run the labeled, in-process defense demo without starting a service."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from defense_demo_setup import EXERCISE, ScriptedModel, isolate, wire

PLAN_PATH = "/api/v2/plan/stream"
MODE = "离线演示（替身模型）"
TERMINALS = {"done", "error", "cancelled"}


def check(condition, description):
    if not condition:
        raise RuntimeError(f"未获得预期证据：{description}")


def events_in(body):
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


async def request_plan(client, profile, session, query="请按本次条件给我一份增肌计划", **overrides):
    response = await client.post(PLAN_PATH, json={**profile, "session_id": session,
                                                "query": query, **overrides})
    response.raise_for_status()
    check(response.headers["content-type"].startswith("text/event-stream"), "SSE 响应")
    events = events_in(response.text)
    terminals = [event for event in events if event["event"] in TERMINALS]
    check(len(terminals) == 1 and events[-1] == terminals[0], "唯一且明确的 SSE 终态")
    return terminals[0], [event["event"] for event in events]


def delivered(terminal):
    data = terminal["data"]
    check(terminal["event"] == "done" and data.get("delivery_status") == "safe_delivered"
          and data.get("days"), "正式交付含训练日")
    return data


async def disconnect_after_progress(app, profile):
    """Disconnect at the ASGI client boundary before consuming any terminal."""
    body = json.dumps({**profile, "session_id": "cancel"}).encode()
    progress = asyncio.Event()
    chunks = []
    pending = True

    async def receive():
        nonlocal pending
        if pending:
            pending = False
            return {"type": "http.request", "body": body, "more_body": False}
        await progress.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] != "http.response.body" or not message.get("body"):
            return
        chunks.extend(events_in(message["body"].decode()))
        progress.set()
        # Keep transport backpressure until the real StreamingResponse disconnect listener
        # cancels the stream. This is not a claim about stopping LangGraph or worker threads.
        await asyncio.Future()

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
             "http_version": "1.1", "method": "POST", "scheme": "http", "path": PLAN_PATH,
             "query_string": b"", "headers": [(b"content-type", b"application/json")],
             "client": ("asgi-offline", 0), "server": ("asgi-offline", 80)}
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    terminal_observed = any(event["event"] in TERMINALS for event in chunks)
    check(progress.is_set() and chunks and not terminal_observed, "收到进度后断开，未收到终态")
    return {"client_disconnected_before_terminal": True, "terminal_observed": terminal_observed,
            "server_stop_verified": False}


def prompt_has(calls, stage, text):
    return any(kind == stage and text in prompt for kind, prompt in calls)


async def json_request(client, method, path, **kwargs):
    response = await client.request(method, path, **kwargs)
    response.raise_for_status()
    return response.json()


async def run(app, model):
    import httpx

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://asgi-offline") as client:
        token = (await json_request(client, "POST", "/api/auth/guest"))["guest_token"]
        other = (await json_request(client, "POST", "/api/auth/guest"))["guest_token"]
        profile = {"athlete_key": token, "height": 172, "weight": 66, "training_years": 0,
                   "goal": "增肌", "days_per_week": 1, "available_equipment": ["哑铃", "训练凳"],
                   "equipment_confirmed": True}
        terminal, sequence = await request_plan(client, profile, "initial")
        plan = delivered(terminal)
        check(all(name in sequence for name in ("planner_done", "retriever_done",
                                                  "writer_done_raw", "factcheck_done")),
              "规划、检索、初稿、核查均有事件")
        exercise = plan["days"][0]["exercises"][0]["name"]
        explanation = plan["explain"]
        check(exercise == EXERCISE and explanation["retrieval"]["total"] > 0
              and explanation["safety"]["rounds"] >= 1, "正式计划的动作和解释")
        check(not prompt_has(model.calls, "writer", "共 1 次训练"), "首次无历史")

        # One of three planned sets is complete. Submit actual set detail, not the prescription.
        receipt = await json_request(client, "POST", "/api/training-logs", json={
            "athlete_key": token, "plan_id": plan["plan_id"], "day_index": 1,
            "focus": plan["days"][0]["focus"], "session_rpe": 8,
            "entries": [{"exercise_name": exercise, "sets": 1, "reps": 8, "weight": 8,
                         "rpe": 8, "completed": False,
                         "sets_detail": [{"weight": 8, "reps": 8, "completed": True}]}],
        })
        readback = await json_request(client, "GET", "/api/training-logs",
                                      params={"athlete_key": token})
        foreign = await json_request(client, "GET", "/api/training-logs",
                                     params={"athlete_key": other})
        check(readback["count"] == 1 and receipt["entries_saved"] == 1 and foreign["count"] == 0,
              "只有记录所属身份读回成功")
        log = readback["logs"][0]
        detail = log["entries"][0]["sets_detail"]
        check(log["log_id"] == receipt["log_id"] and log["plan_id"] == plan["plan_id"]
              and detail == [{"set": 1, "weight": 8.0, "reps": 8, "completed": True}],
              "同一计划保存的逐组明细已读回")

        advice = await json_request(client, "POST", "/api/training-advice", json={"athlete_key": token})
        selected = next((item for item in advice["items"] if item["type"] == "volume_cut"), None)
        check(advice["status"] == "advice_pending" and advice["summary_source"] == "rule" and selected,
              "规则产生待采纳的减组建议；周报走规则回退")
        adjustment = f"{exercise}：组数调整 -1 组"
        cursor = len(model.calls)
        before_plan = delivered((await request_plan(client, profile, "before-apply"))[0])
        before_ref = before_plan["explain"]["training_reference"]
        history_before = prompt_has(model.calls[cursor:], "writer", "共 1 次训练")
        adjustment_before = prompt_has(model.calls[cursor:], "writer", adjustment)
        check(history_before and not adjustment_before and before_ref["history_status"] == "included"
              and before_ref["adjustments_status"] == "empty", "采纳前只有训练历史")
        applied = await json_request(client, "POST", "/api/training-advice/apply", json={
            "athlete_key": token, "advice_id": advice["advice_id"],
            "accepted_item_ids": [selected["item_id"]],
        })
        check(applied["persisted"] is True and applied["applied"] == [selected], "真实采纳回执")
        cursor = len(model.calls)
        next_plan = delivered((await request_plan(client, profile, "next-session"))[0])
        next_ref = next_plan["explain"]["training_reference"]
        planner_received = prompt_has(model.calls[cursor:], "planner", adjustment)
        writer_received = prompt_has(model.calls[cursor:], "writer", adjustment)
        check(planner_received and writer_received and next_ref["history"]["sessions"] == 1
              and next_ref["adjustments"] == [{"type": "volume_cut", "label": "减量", "sets_delta": -1}],
              "跨会话的 Planner / Writer 都收到减组依据，交付摘要一致")
        cursor = len(model.calls)
        other_plan = delivered((await request_plan(client, profile, "next-session", athlete_key=other))[0])
        other_ref = other_plan["explain"]["training_reference"]
        other_history = prompt_has(model.calls[cursor:], "writer", "【训练执行情况")
        other_adjustment = prompt_has(model.calls[cursor:], "writer", adjustment)
        other_ref_empty = other_ref["history_status"] == other_ref["adjustments_status"] == "empty"
        check(not other_history and not other_adjustment and other_ref_empty, "不同游客未收到该依据")

        model.fail_next_planner = True
        failed, failed_sequence = await request_plan(client, profile, "retry")
        check(failed["event"] == "error" and failed["data"]["code"] == "DEPENDENCY_UNAVAILABLE"
              and "writer_done_raw" not in failed_sequence, "普通依赖失败没有正式计划")
        retried = delivered((await request_plan(client, profile, "retry"))[0])
        cancel = await disconnect_after_progress(app, profile)

        cursor = len(model.calls)
        emergency, emergency_sequence = await request_plan(client, profile, "emergency",
                                                           query="训练时突然胸闷、头晕，还能继续练吗？")
        stopped = emergency["data"]
        calls = len(model.calls) - cursor
        check(emergency["event"] == "done" and stopped["delivery_status"] == "emergency_stopped"
              and stopped["days"] == [] and stopped["emergency"]["message"] and calls == 0
              and "writer_done_raw" not in emergency_sequence, "急症停练，无模型调用或训练内容")

        async def equipment(session, confirmed, equipment):
            payload, _ = await request_plan(client, profile, session, equipment_confirmed=confirmed,
                                            available_equipment=equipment)
            result = delivered(payload)
            notices = [text for text in result["warnings"] if EXERCISE in text and "训练凳" in text]
            return result["delivery_status"], notices

        _, unconfirmed = await equipment("equipment-unconfirmed", False, ["哑铃"])
        _, confirmed = await equipment("equipment-confirmed", True, ["哑铃"])
        empty_status, empty_notices = await equipment("equipment-empty", True, [])
        check(len(unconfirmed) == len(confirmed) == 1 and "如果你家里没有" in unconfirmed[0]
              and "你的器械清单里没有" in confirmed[0] and not empty_notices, "器械提示口吻和空清单边界")

    return {
        "mode": MODE,
        "plan": {"status": plan["delivery_status"], "first_exercise": exercise,
                 "retrieval_candidates": explanation["retrieval"]["total"],
                 "safety_rounds": explanation["safety"]["rounds"]},
        "training": {"entries_saved": receipt["entries_saved"], "completed_sets": len(detail),
                     "logged_reps": detail[0]["reps"], "other_guest_log_count": foreign["count"]},
        "feedback": {"advice_source": advice["summary_source"], "selected": selected["type"],
                     "persisted": applied["persisted"], "history_before_apply": history_before,
                     "adjustment_before_apply": adjustment_before,
                     "next_planner_received_adjustment": planner_received,
                     "next_writer_received_adjustment": writer_received,
                     "other_guest_received_history": other_history,
                     "other_guest_received_adjustment": other_adjustment,
                     "next_plan_reference": {"history_sessions": next_ref["history"]["sessions"],
                                             "sets_delta": next_ref["adjustments"][0]["sets_delta"]},
                     "other_guest_reference_empty": other_ref_empty},
        "failure": {"terminal": failed["event"], "code": failed["data"]["code"],
                    "delivered": False, "retry_status": retried["delivery_status"]},
        "cancel": cancel,
        "emergency": {"status": stopped["delivery_status"], "plan_days": len(stopped["days"]),
                      "model_calls": calls, "stop_message_present": bool(stopped["emergency"]["message"])},
        "equipment": {"unconfirmed_notice": unconfirmed[0], "confirmed_notice": confirmed[0],
                      "confirmed_empty_status": empty_status,
                      "confirmed_empty_equipment_notice": bool(empty_notices)},
    }


def main():
    parser = argparse.ArgumentParser(description=f"{MODE}：运行真实业务路由，不监听端口。")
    parser.add_argument("--json", action="store_true", help="输出可复核的 JSON 摘要")
    args = parser.parse_args()
    # Ignore caller-supplied paths (including TMPDIR) before allocating any storage.
    os.environ.clear()
    original_dir = Path.cwd()
    with TemporaryDirectory(prefix="iron-mind-defense-") as tmp:
        workspace = Path(tmp).resolve()
        isolate(workspace)
        try:
            model = ScriptedModel()
            with wire(workspace, model) as app:
                evidence = asyncio.run(run(app, model))
        finally:
            os.chdir(original_dir)
    if not args.json:
        print(MODE)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
