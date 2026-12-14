"""
训练历史上下文 — 把训练日志与已确认的调整渲染成可注入生成 Prompt 的文本。

这是**输入侧的单点真相**：手写编排器（orchestrator.py）与 LangGraph 编排
（graph/nodes.py）都只调用 build_training_context()，不各自拼装。这与
plan_finalization.py 在**输出侧**承担的角色对称——终态逻辑只有一份，
输入上下文也只有一份，两个后端因此不可能漂移。

设计约束：本模块所有对外函数**永不抛异常**。训练历史是生成质量的增强项，
不是必需项；Redis 或 PostgreSQL 不可用时应当退化成「没有历史」的正常生成，
而不是把整个计划生成链路带崩。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from math import isfinite

from src.core.training_analytics import compute_stats

logger = logging.getLogger(__name__)

# 长期记忆里存放「已确认调整」的偏好键名
ADJUSTMENT_KEY = "training_adjustments"

# 已确认调整的有效期：超过这个天数视为过时（用户水平可能已变化），不再注入
ADJUSTMENT_TTL_DAYS = 42

# 注入 Prompt 的动作条数上限——上下文不是越长越好，太长会稀释关键信息
MAX_EXERCISES_IN_CONTEXT = 6


def build_training_context(athlete_key: str | None, *, store=None, long_term=None,
                           weeks: int = 8) -> str:
    """兼容只消费提示词文本的调用方。"""
    return build_training_inputs(athlete_key, store=store, long_term=long_term, weeks=weeks)[0]


def build_training_inputs(athlete_key: str | None, *, store=None, long_term=None,
                          weeks: int = 8) -> tuple[str, dict]:
    """各读一次日志和已确认调整，同时生成提示词和其可展示的摘要。"""
    if not athlete_key:
        return "", {}

    ref = {"history_status": "unavailable", "adjustments_status": "unavailable",
           "adjustments": []}
    sections = []
    try:
        store = store if store is not None else _default_store()
        if store is not None and getattr(store, "enabled", True):
            logs = store.get_logs(athlete_key, weeks=weeks)
            if getattr(store, "enabled", True):  # 首次查询可能触发建表失败、返回 []
                stats = compute_stats(logs)
                text = _render_stats(stats, weeks)
                ref["history_status"] = "included" if text else "empty"
                if text:
                    totals = stats["totals"]
                    ref["history"] = {
                        "weeks": weeks, "sessions": totals["sessions"],
                        "completion_pct": round(totals["avg_completion"] * 100),
                        "avg_rpe": totals["avg_rpe"],
                    }
                    sections.append(text)
    except Exception as exc:  # 增强项失败不阻断生成，也不借用别人的数据
        ref["history_status"] = "unavailable"
        logger.warning("读取训练记录失败: %s", type(exc).__name__)

    try:
        text, adjustments = _render_adjustments(_read_adjustments(athlete_key, long_term))
        ref["adjustments_status"] = "included" if text else "empty"
        ref["adjustments"] = adjustments
        if text:
            sections.append(text)
    except Exception as exc:
        logger.warning("读取训练调整失败: %s", type(exc).__name__)
    return "\n\n".join(sections), ref


def can_use_shared_plan_cache(training_context: str, reference: dict, profile_context: str) -> bool:
    """缓存不复用个性化输入，也不掩盖本次历史读取失败。"""
    return not (training_context or profile_context or any(
        reference.get(key) == "unavailable" for key in ("history_status", "adjustments_status")
    ))


def save_adjustments(athlete_key: str | None, items: list[dict] | None,
                     *, long_term=None) -> bool:
    """保存用户确认采纳的调整项。返回是否保存成功。

    与画像共用存储，但只从专用路径读取，应用调整有效期。
    """
    if not athlete_key or not items:
        return False
    try:
        long_term = long_term if long_term is not None else _default_long_term()
        return long_term.save_preference(athlete_key, ADJUSTMENT_KEY, items) is True
    except Exception as exc:
        logger.warning("保存训练调整失败: %s", exc)
        return False


def load_adjustments(athlete_key: str | None, *, long_term=None,
                     ttl_days: int = ADJUSTMENT_TTL_DAYS) -> list[dict]:
    """读取仍然有效的已确认调整；过期或不存在时返回空列表。

    直接读 Redis 原始值而非 get_preferences()：后者只返回 value、丢掉了
    时间戳，而过期判断恰恰依赖时间戳。
    """
    try:
        return _read_adjustments(athlete_key, long_term, ttl_days)
    except Exception as exc:
        logger.warning("读取训练调整失败: %s", type(exc).__name__)
        return []


def _read_adjustments(athlete_key, long_term, ttl_days=ADJUSTMENT_TTL_DAYS) -> list[dict]:
    if not athlete_key:
        return []
    long_term = long_term if long_term is not None else _default_long_term()
    raw = long_term.redis.get(f"{long_term.prefix}{athlete_key}:pref:{ADJUSTMENT_KEY}")
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, dict) or _is_expired(data.get("ts"), ttl_days):
        return []
    value = data.get("v")
    return value if isinstance(value, list) else []


# ----------------------------------------------------------------------
# 渲染
# ----------------------------------------------------------------------

def _render_stats(stats: dict, weeks: int) -> str:
    """把统计渲染成「结论先行、细节在后」的紧凑文本。"""
    totals = stats.get("totals") or {}
    if not totals.get("sessions"):
        return ""

    lines = [f"【训练执行情况（最近 {weeks} 周）】"]
    summary = f"共 {totals['sessions']} 次训练，平均完成率 {totals.get('avg_completion', 0) * 100:.0f}%"
    if totals.get("avg_rpe") is not None:
        summary += f"，平均 RPE {totals['avg_rpe']}"
    lines.append(summary + "。")

    exercises = stats.get("exercises") or []
    if exercises:
        lines.append("主要动作进展：")
        for ex in exercises[:MAX_EXERCISES_IN_CONTEXT]:
            lines.append(f"- {_describe_exercise(ex)}")
    return "\n".join(lines)


def _describe_exercise(ex: dict) -> str:
    """描述单个动作的进展，优先说趋势，再说客观指标。

    趋势以估算 1RM 判定，不能只看重量有没有变：重量相同但次数从 10 掉到 8
    同样是退步，只比重量会把它误描述成"维持"，让模型错过减载信号。
    """
    name = ex.get("name", "")
    parts: list[str] = []

    first_w, last_w = ex.get("first_weight"), ex.get("last_weight")
    trend = ex.get("trend_pct")
    if first_w and last_w:
        if trend is None:
            parts.append(f"维持在 {last_w:g}kg")
        elif trend > 0.5:
            parts.append(f"{first_w:g}kg → {last_w:g}kg（力量 +{trend}%）")
        elif trend < -0.5:
            parts.append(f"力量下滑 {abs(trend)}%（以估算 1RM 计，当前 {last_w:g}kg）")
        else:
            parts.append(f"维持在 {last_w:g}kg")

    if ex.get("avg_rpe") is not None:
        parts.append(f"平均 RPE {ex['avg_rpe']}")
    if ex.get("completion") is not None:
        parts.append(f"完成率 {ex['completion'] * 100:.0f}%")
    parts.append(f"练了 {ex.get('sessions', 0)} 次")

    return f"{name}：" + "，".join(parts)


_ADJUSTMENT_LABELS = {"progress": "加重", "deload": "减载", "volume_cut": "减量", "swap": "替换"}


def _render_adjustments(adjustments: list[dict]) -> tuple[str, list[dict]]:
    """同一批有效条目渲染提示词和摘要；摘要不带自由文本、动作名或内部 ID。"""
    lines = []
    reference = []
    for item in adjustments[:MAX_EXERCISES_IN_CONTEXT]:
        if not isinstance(item, dict):
            continue
        name, kind, suggested = (item.get(key) for key in ("exercise_name", "type", "suggested"))
        if not isinstance(name, str) or not name.strip() or not isinstance(suggested, dict):
            continue
        if not isinstance(kind, str) or kind not in _ADJUSTMENT_LABELS:
            continue
        label = _ADJUSTMENT_LABELS[kind]
        entry = {"type": kind, "label": label}
        weight, sets = suggested.get("weight"), suggested.get("sets_delta")
        if (kind in {"progress", "deload"} and type(weight) in (int, float)
                and 0 < weight and isfinite(weight)):
            entry["target_weight_kg"] = weight
            text = f"目标重量 {weight:g}kg"
        elif kind == "volume_cut" and type(sets) is int and sets != 0:
            entry["sets_delta"] = sets
            text = f"组数调整 {sets:+d} 组"
        elif kind == "swap" and suggested.get("action") == "replace":
            text = "建议替换动作"
        else:
            continue
        lines.append(f"- {name}：{text}（{label}）")
        reference.append(entry)
    if not lines:
        return "", []
    return "\n".join(["【用户已确认的调整（供本次生成参考）】", *lines]), reference


# ----------------------------------------------------------------------
# 惰性默认实现
# ----------------------------------------------------------------------

def _default_store():
    """惰性构造 TrainingLogStore——避免模块导入时就建立数据库连接。"""
    try:
        from src.storage.training_log_store import TrainingLogStore
        return TrainingLogStore()
    except Exception as exc:
        logger.warning("训练日志存储不可用: %s", exc)
        return None


def _default_long_term():
    """惰性构造 LongTermMemory——避免模块导入时就连接 Redis。"""
    from src.memory.long_term import LongTermMemory
    return LongTermMemory()


def _is_expired(ts: str | None, ttl_days: int) -> bool:
    """仅在能确认调整仍在有效期内时使用。"""
    if not ts:
        return True
    try:
        saved = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if saved.tzinfo is None:
            saved = saved.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - saved
        return age < timedelta(0) or age > timedelta(days=ttl_days)
    except (ValueError, TypeError):
        return True
