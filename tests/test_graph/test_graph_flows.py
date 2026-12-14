"""Offline flow tests for the LangGraph coach pipeline.

All dependencies are faked with ``SimpleNamespace`` / lambdas following the
project's existing mock idioms; no network, no live LLM. The graph uses an
in-memory checkpointer so interrupt/resume can be exercised within a test.
"""

import copy
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from src.core.goal_contract import GoalConsistencyError
from src.graph.builder import build_coach_graph
from src.graph.deps import CoachGraphDeps
from src.graph.events import build_inputs
from src.graph.runtime import GraphRuntime
from src.hitl.review_resolution import InMemoryReviewResolutionStore, ReviewThreadIndex
from src.hitl.review_store import InMemoryReviewArtifactStore
from src.llm.provider import LLMUnavailableError
from src.models.schemas import UserProfileInput


def valid_plan(goal="增肌"):
    return {
        "plan_id": "plan-1", "user_id": 1, "goal": goal, "weeks": 4,
        "sessions_per_week": 1,
        "days": [{"day": 1, "focus": "全身", "exercises": []}],
    }


def safe_check(**overrides):
    check = {"is_safe": True, "issues": [], "requires_human_review": False, "confidence": .9}
    check.update(overrides)
    return check


def unsafe_check(**overrides):
    check = {"is_safe": False, "issues": [{"issue": "强度过高", "severity": "warning"}],
             "requires_human_review": False, "confidence": .8}
    check.update(overrides)
    return check


class StoreSpy:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
        return record

    def assert_empty(self):
        assert self.calls == []

    def names(self):
        return [name for name, _, _ in self.calls]


def make_profile(goal="增肌", injuries=()):
    return UserProfileInput(height=180, weight=80, training_years=1.5, goal=goal,
                            available_equipment=["哑铃", "杠铃"], days_per_week=4,
                            injuries=list(injuries))


def make_runtime(*, plan=None, checks=None, rewrite_out=None, cache_return=None,
                 planner_raises=False, retrieved=None, planner_error_reason=None,
                 fact_checker=None):
    """Build a GraphRuntime with fully faked dependencies."""
    plan = plan if plan is not None else valid_plan()
    checks = list(checks) if checks else [safe_check()]
    rewrite_out = rewrite_out if rewrite_out is not None else plan
    retrieved = retrieved if retrieved is not None else {"exercises": []}
    planner_out = {"skill": "general", "subtasks": [], "skill_config": {}}

    checks_queue = list(checks) if checks else [safe_check()]
    fallback_check = checks_queue[-1]
    rewrite_calls = {"count": 0}

    def check_fn(p, prof):
        # Pop provided checks in order; once exhausted, reuse the last one so a
        # mis-sized list never raises StopIteration inside the graph.
        return checks_queue.pop(0) if checks_queue else fallback_check

    if planner_raises:
        # planner_error_reason 决定模拟哪一类失败：欠费（quota_exhausted）还是
        # 网络抖动（默认）。两者对用户的含义不同，见 provider._classify_failure。
        from src.llm.provider import UNAVAILABLE
        reason = planner_error_reason or UNAVAILABLE

        def plan_fn(*args, **kwargs):
            raise LLMUnavailableError("all models down",
                                      attempted_models=["m"], errors=["down"],
                                      reason=reason)
    else:
        def plan_fn(user_input, prof, conv_context="", plan_context="",
                    training_context="", long_term_context=""):
            return planner_out

    planner = SimpleNamespace(plan=plan_fn)
    retriever = SimpleNamespace(retrieve=lambda p, route=None: retrieved)

    def write_plan_stream(retr, prof, plan_config, plan_context="", user_query="",
                          training_context="", long_term_context=""):
        yield ("chunk", "生成中")
        yield ("done", copy.deepcopy(plan))

    def rewrite_plan(original, issues, retr, prof):
        rewrite_calls["count"] += 1
        return copy.deepcopy(rewrite_out)

    writer = SimpleNamespace(write_plan_stream=write_plan_stream, rewrite_plan=rewrite_plan)
    # 传入真实检查器时用它（验证规则引擎与重写回路的联动）；否则按顺序吐出
    # 预设的检查结果。
    fact_checker = fact_checker or SimpleNamespace(check=check_fn)

    cache = StoreSpy()
    if cache_return is not None:
        cache.get = lambda prof, q: cache_return

    conversation = SimpleNamespace(
        add_turn=lambda *a, **k: None,
        build_context_for_prompt=lambda *a, **k: "",
        get_plan_state=lambda *a, **k: "",
        set_plan_state=lambda *a, **k: None,
    )
    long_term = StoreSpy()
    review_store = InMemoryReviewArtifactStore()
    resolutions = InMemoryReviewResolutionStore()
    thread_index = ReviewThreadIndex()

    deps = CoachGraphDeps(planner=planner, retriever=retriever, writer=writer,
                          fact_checker=fact_checker, cache=cache, conversation=conversation,
                          long_term=long_term, review_store=review_store,
                          resolutions=resolutions, thread_index=thread_index)
    graph = build_coach_graph(deps, MemorySaver())
    runtime = GraphRuntime(graph=graph, deps=deps, resolutions=resolutions,
                           thread_index=thread_index, checkpointer=None)
    runtime._rewrite_calls = rewrite_calls
    return runtime


def invoke_plan(runtime, profile, query="帮我设计计划"):
    thread_id = runtime.new_thread_id()
    config = runtime.config_for(thread_id)
    inputs = build_inputs(profile, query=query, thread_id=thread_id)
    return runtime.graph.invoke(inputs, config), thread_id, config


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_happy_path_delivers_safe_and_persists():
    runtime = make_runtime()
    state, thread_id, config = invoke_plan(runtime, make_profile())

    final = state["final_payload"]
    assert final["delivery_status"] == "safe_delivered"
    assert final["days"] == valid_plan()["days"]
    assert state["rewrite_count"] == 0
    # persisted to semantic cache + long-term memory
    assert "set" in runtime.deps.cache.names()
    assert runtime.deps.long_term.names().count("save_preference") == 3


def test_long_term_memory_is_written_under_the_key_it_is_read_with():
    """画像落盘必须用 athlete_key——它正是 ingest 读回记忆时用的身份键。

    这里曾经漏传 athlete_key，于是 persist_if_safe 退回 make_user_key(profile)
    这个身高体重指纹，而 ingest_node 是拿 athlete_key 去读的。**写一个键、
    读另一个键，用户永远读不回自己刚存的运动习惯与旧伤**，而且不会报任何错。

    命令式编排一直传着这个参数，所以这不是"两边都错"，是两条后端分叉——
    受影响的是状态图这一侧，也就是前端实际走的那条。
    """
    runtime = make_runtime()
    thread_id = runtime.new_thread_id()
    config = runtime.config_for(thread_id)
    inputs = build_inputs(make_profile(), query="帮我设计计划",
                          thread_id=thread_id, athlete_key="athlete-42")
    runtime.graph.invoke(inputs, config)

    writes = [args for name, args, _ in runtime.deps.long_term.calls
              if name == "save_preference"]
    assert writes, "画像根本没有落盘"
    assert {args[0] for args in writes} == {"athlete-42"}, (
        "画像写在了 profile 指纹下，而读侧用的是 athlete_key——"
        "写入身份键与读取身份键不一致，跨会话记忆等于没写"
    )


def test_cache_hit_short_circuits_pipeline():
    cached = valid_plan() | {"_persistence_allowed": True, "requires_review": False, "warnings": []}
    runtime = make_runtime(cache_return=cached, planner_raises=True)  # planner must NOT run
    state, _, _ = invoke_plan(runtime, make_profile())

    payload = state["final_payload"]
    assert payload["plan_id"] == "plan-1"
    assert payload["days"] == cached["days"]
    # 缓存命中同样要带交付状态。缓存对象存的是计划内容，不含交付决定；
    # 交付节点原样返回它时，前端拿到的是没有 delivery_status 的载荷，
    # 而前端按 `!== 'safe_delivered'` 直接 return——计划有内容却整屏留白。
    assert payload["delivery_status"] == "safe_delivered"
    assert "delivery_status" not in cached, "交付状态不该被写回缓存对象"


# ---------------------------------------------------------------------------
# Rewrite loop
# ---------------------------------------------------------------------------

def test_current_training_reference_bypasses_shared_cache_and_reaches_writer(monkeypatch):
    from src.core.training_advice import InMemoryAdviceStore, resolve_advice
    from tests.test_core.test_training_history import FakeLongTerm, FakeStore, _log

    query = "帮我设计计划"
    runtime = make_runtime(cache_return=valid_plan() | {
        "plan_id": "cached", "_persistence_allowed": True, "requires_review": False,
        "explain": {"training_reference": {"history_status": "included"}},
    })
    logs = FakeStore([_log("2026-09-21", "卧推", 50)])
    get_logs = logs.get_logs
    logs.get_logs = lambda key, weeks: get_logs(key, weeks) if key == "owner-a" else []
    memory = FakeLongTerm()
    runtime.deps.long_term.redis = memory.redis
    runtime.deps.long_term.prefix = memory.prefix
    monkeypatch.setattr("src.core.training_history._default_store", lambda: logs)
    monkeypatch.setattr("src.core.training_history._default_long_term", lambda: memory)
    advice = InMemoryAdviceStore()
    artifact = advice.create("owner-a", [{"item_id": "private-id", "type": "progress",
                             "exercise_name": "卧推", "suggested": {"weight": 55.0}}], "")
    resolve_advice(artifact.advice_id, ["private-id"], store=advice, long_term=memory)

    captured = []
    writer = runtime.deps.writer.write_plan_stream

    def record_writer(*args, **kwargs):
        captured.append(kwargs["training_context"])
        yield from writer(*args, **kwargs)

    runtime.deps.writer.write_plan_stream = record_writer

    def invoke(key):
        tid = runtime.new_thread_id()
        inputs = build_inputs(make_profile(), query=query, thread_id=tid, athlete_key=key)
        return runtime.graph.invoke(inputs, runtime.config_for(tid))["final_payload"]

    fresh = invoke("owner-a")
    assert fresh["plan_id"] != "cached"
    assert "55kg" in captured[0] and "1 次训练" in captured[0]
    ref = fresh["explain"]["training_reference"]
    assert ref == {
        "history_status": "included", "adjustments_status": "included",
        "history": {"weeks": 8, "sessions": 1, "completion_pct": 100, "avg_rpe": 7.0},
        "adjustments": [{"type": "progress", "label": "加重", "target_weight_kg": 55.0}],
    }
    assert logs.calls == [("owner-a", 8)]
    assert "set" not in runtime.deps.cache.names()

    other = invoke("owner-b")
    assert other["plan_id"] == "cached"
    assert "training_reference" not in other["explain"]
    assert len(captured) == 1


def test_single_rewrite_then_safe_delivery():
    runtime = make_runtime(checks=[unsafe_check(), safe_check()])
    state, _, _ = invoke_plan(runtime, make_profile())

    assert state["rewrite_count"] == 1
    assert runtime._rewrite_calls["count"] == 1
    assert state["final_payload"]["delivery_status"] == "safe_delivered"
    # checks accumulated via the reducer: initial + post-rewrite
    assert len(state["checks"]) == 2


def test_rewrite_budget_exhausted_refuses_instead_of_queueing():
    """重写预算用尽仍不安全 → 直接拒绝，不再排队等审核。

    排队等审核意味着用户永远拿不到结果（本项目没有审核人这个角色）。
    拦截能力没有变：计划照样不给，只是终态从"等待"变成"说明原因"。
    """
    runtime = make_runtime(plan=valid_plan(),
                           checks=[unsafe_check(), unsafe_check(), unsafe_check(), unsafe_check()])
    state, thread_id, config = invoke_plan(runtime, make_profile(injuries=["膝盖疼"]))

    assert state["rewrite_count"] == 3
    assert runtime._rewrite_calls["count"] == 3
    assert "__interrupt__" not in state
    payload = state["final_payload"]
    assert payload["delivery_status"] == "safety_blocked"
    assert payload["days"] == []
    assert payload["safety"]["next_step"]


# ---------------------------------------------------------------------------
# Resume (human-in-the-loop)
# ---------------------------------------------------------------------------

def _needs_review_check():
    return safe_check(requires_human_review=True,
                      review_reason="伤病冲突需要人工确认",
                      review_severity="warning")


def test_resume_approved_delivers_without_polluting_cache(manual_review):
    from langgraph.types import Command
    runtime = make_runtime(checks=[_needs_review_check()])
    state, thread_id, config = invoke_plan(runtime, make_profile(injuries=["膝盖疼"]))
    assert "__interrupt__" in state

    cache_calls_before = len(runtime.deps.cache.calls)
    resumed = runtime.graph.invoke(Command(resume={"decision": "approved"}), config)
    assert resumed["review_decision"] == "approved"
    assert resumed["final_payload"]["delivery_status"] == "review_approved"
    # human approval must not write the semantic cache
    assert len(runtime.deps.cache.calls) == cache_calls_before


def test_resume_rejected_withholds_plan(manual_review):
    from langgraph.types import Command
    runtime = make_runtime(checks=[_needs_review_check()])
    state, thread_id, config = invoke_plan(runtime, make_profile(injuries=["膝盖疼"]))
    assert "__interrupt__" in state

    resumed = runtime.graph.invoke(Command(resume={"decision": "rejected"}), config)
    assert resumed["review_decision"] == "rejected"
    final = resumed["final_payload"]
    assert final["delivery_status"] == "review_rejected"
    assert "days" not in final
    assert final["review"]["review_id"] == state["review_id"]


def test_resume_with_invalid_decision_fails_closed_to_rejected(manual_review):
    from langgraph.types import Command
    runtime = make_runtime(checks=[_needs_review_check()])
    state, thread_id, config = invoke_plan(runtime, make_profile(injuries=["膝盖疼"]))
    resumed = runtime.graph.invoke(Command(resume={"decision": "banana"}), config)
    assert resumed["review_decision"] == "rejected"
    assert resumed["final_payload"]["delivery_status"] == "review_rejected"


# ---------------------------------------------------------------------------
# Failure semantics
# ---------------------------------------------------------------------------

def test_goal_mismatch_raises_goal_consistency_error():
    runtime = make_runtime(plan=valid_plan(goal="增肌"))
    with pytest.raises(GoalConsistencyError) as exc:
        invoke_plan(runtime, make_profile(goal="减脂"))
    assert exc.value.code == "GOAL_CONSISTENCY_FAILED"


def test_invalid_goal_fails_at_ingest():
    runtime = make_runtime()
    thread_id = runtime.new_thread_id()
    config = runtime.config_for(thread_id)
    inputs = {"profile": {"goal": "无效目标", "height": 180, "weight": 80},
              "query": "", "session_id": None, "thread_id": thread_id}
    with pytest.raises(GoalConsistencyError):
        runtime.graph.invoke(inputs, config)


def test_planner_unavailable_propagates():
    runtime = make_runtime(planner_raises=True)
    with pytest.raises(LLMUnavailableError):
        invoke_plan(runtime, make_profile())
