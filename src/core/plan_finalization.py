"""Deterministic plan-finalization helpers shared by every orchestration backend.

This module is the single source of truth for the terminal-state logic of the
training-plan pipeline: cache validation, goal-contract enforcement, schema
validation, persistence gating, and review-payload construction.

It was extracted verbatim from ``Orchestrator`` so that both the legacy
synchronous orchestrator and the LangGraph-based graph pipeline finalize plans
through the *same* deterministic code path (required for a fair comparison in
the thesis). The functions are pure: every dependency is passed explicitly, so
they can be unit-tested with simple stand-ins and reused without constructing a
full ``Orchestrator``.
"""

import re

from src.agents.output_validation import OutputValidationError, validate_training_plan
from src.config import MANUAL_REVIEW_ENABLED
from src.core.nutrition import calc_calorie_target
from src.core.equipment_catalog import ALIASES as _EQUIPMENT_ALIASES
from src.core.goal_contract import (
    plan_goal_issue,
    plan_goal_matches,
    validate_requested_goal,
)

# Prohibited actions surfaced whenever a plan is held for human review.
#: 伤病类拦截的禁止事项。这类问题用户无法自行判断，因此连"替换动作"也一并禁止——
#: 换掉的替代动作同样可能与伤病冲突，而用户没有能力判断。
REVIEW_PROHIBITED_ACTIONS = [
    "不要开始训练计划",
    "不要加大训练强度",
    "不要自行替换或增加动作",
]

#: 非伤病类拦截（器械不满足、动作名有误等）的禁止事项。
#: 刻意**去掉**「不要自行替换或增加动作」：这类问题的解法恰恰就是替换——
#: 明细里已经给了替代动作，再禁止替换等于自相矛盾。实测中就出现过
#: 同一屏上「建议替换为俯身哑铃划船」与「不要自行替换或增加动作」并存。
REVIEW_PROHIBITED_ACTIONS_FIXABLE = [
    "不要按原样执行这份计划",
]

#: **确定性**的伤病信号。这三类都由规则引擎或语义匹配产生，文案固定、不含歧义。
#: 只要命中就一定是伤病问题，优先级最高。
_INJURY_STRONG = (
    "[语义匹配]",            # 语义匹配到伤病档案
    "[规则引擎] 伤病",        # 规则引擎的伤病—动作冲突
    "禁止动作:",             # 档案里的 banned_exercises
    "用户查询含伤病",         # 高危关键词命中
)

#: 非伤病类的确定性信号。
_FIXABLE_MARKERS = (
    ("equipment", ("器械约束", "未包含", "器械清单", "需要平凳", "需要可调",
                   "需要上斜凳", "需要TRX", "未列出")),
    ("naming", ("不在动作库", "未收录", "确认动作名称", "动作库中不存在")),
)

#: **宽松**的伤病词。只在没有更强信号时兜底。
_INJURY_LOOSE = ("伤病", "疼痛", "损伤", "急症", "冲突")


def _hold_texts(result: dict) -> str:
    """把这次送审的所有问题文本拼成一整块，供分类扫描。"""
    texts = []
    for issue in (result.get("active_issues") or []):
        texts.append(str(issue.get("issue", "")) if isinstance(issue, dict) else str(issue))
    for item in (result.get("review_suggestions") or []):
        texts.append(str(item.get("issue", "")) if isinstance(item, dict) else str(item))
    texts.append(str(result.get("review_reason") or ""))
    return " ".join(texts)


def classify_hold(result: dict) -> str:
    """判断这次扣下计划的主要原因属于哪一类。

    分类决定两件事：下一步该把用户引向哪里（看医生？补器械？改动作名？），
    以及禁止事项该说多严。写死一套文案的后果实测过——用户因为计划里
    用了一根他没有的 TRX 弹力带，被告知"去骨科或运动医学科评估"。

    **判定顺序是有讲究的，不能简单地"伤病优先"**：器械与动作名那两类问题的
    文案由大模型生成（检查器按提示词检查器械约束），措辞不受控，句子里
    顺带出现"伤病"两个字完全可能。若把宽松的伤病词排在前面，一条
    「器械约束不满足」的提示只要提到伤病就会被判成医疗问题，
    于是又回到"缺根带子去看骨科"。

    所以顺序是：确定性的伤病信号 → 可自行修复类 → 宽松伤病词兜底。
    真实的伤病问题一定带确定性信号（规则引擎与语义匹配都会打固定前缀），
    因此这样排不会漏判；而模糊时落到宽松词，仍然偏保守。
    """
    blob = _hold_texts(result)

    if any(m in blob for m in _INJURY_STRONG):
        return "injury"
    for category, markers in _FIXABLE_MARKERS:
        if any(m in blob for m in markers):
            return category
    if result.get("unknown_exercises"):
        return "naming"
    if any(m in blob for m in _INJURY_LOOSE):
        return "injury"
    return "other"


def hold_guidance(result: dict) -> tuple[list[str], str]:
    """按拦截原因给出（禁止事项, 下一步）。

    分开返回而不是各写各的，是为了让两者永远指向同一件事——
    一个说"去就医"、另一个说"自行替换即可"是最伤信任的组合。
    """
    category = classify_hold(result)

    if category == "injury":
        return REVIEW_PROHIBITED_ACTIONS, (
            "把上面的风险明细带给骨科或运动医学科评估；"
            "在获得专业意见前，不要执行或调整训练计划。")

    if category == "equipment":
        return REVIEW_PROHIBITED_ACTIONS_FIXABLE, (
            "这份计划用到了你的器械清单里没有的器械。"
            "在「编辑资料」里把器械补全（例如是否有平凳、TRX、可调卧推凳），"
            "或直接重新生成一份——系统会按你实际有的器械重新编排。")

    if category == "naming":
        return REVIEW_PROHIBITED_ACTIONS_FIXABLE, (
            "计划里有几个动作名不在动作库中，可能是模型自造的变体。"
            "可以重新生成一份；若你认识这些动作，也可以手动把它们换成"
            "名称规范、你熟悉的同类动作。")

    return REVIEW_PROHIBITED_ACTIONS_FIXABLE, (
        "请先查看上面的问题明细；确认无误后重新生成一份计划。"
        "若反复出现同类问题，可以补充你的训练条件（器械、伤病、时间）后重试。")


def safe_cached_result(result: dict | None, expected_goal: str | None = None,
                       profile: dict | None = None) -> dict | None:
    """Accept only cache entries that already passed the final gate and goal contract.

    传入 ``profile`` 时会重算热量目标再返回。原因是缓存指纹（``make_user_key``）
    只由身高/体重/目标/伤病组成，而热量还取决于年龄、性别、每周天数——这几项
    变化不会造成缓存失效，于是命中缓存的用户会拿到**上一份档案算出来的热量**。
    缓存的是计划，热量是当前档案的派生视图，交付时重算一次最省事也最准确。
    """
    if not isinstance(result, dict) or result.get("_persistence_allowed") is not True:
        return None
    if result.get("requires_review") is not False or result.get("warnings"):
        return None
    if expected_goal is not None and not plan_goal_matches(result, expected_goal):
        return None
    try:
        validate_training_plan(result)
    except OutputValidationError:
        return None
    return attach_nutrition(_without_training_reference(result), profile or {})


def _without_training_reference(result: dict) -> dict:
    """Do not mutate the live plan or carry a previous request's reference."""
    result = dict(result)
    explain = result.get("explain")
    if isinstance(explain, dict) and "training_reference" in explain:
        result["explain"] = {k: v for k, v in explain.items() if k != "training_reference"}
    return result


def check_with_goal_issue(result: dict, check: dict, expected_goal: str) -> dict:
    """Add the deterministic goal issue to a FactChecker result when needed."""
    merged = dict(check) if isinstance(check, dict) else {}
    issues = list(merged.get("issues") or [])
    issue = plan_goal_issue(result, expected_goal)
    if issue:
        issues.append(issue)
        merged["is_safe"] = False
    merged["issues"] = issues
    return merged


def attach_nutrition(result: dict, profile: dict) -> dict:
    """把每日热量与蛋白质目标挂到计划上（``result["nutrition"]``）。

    与上面覆盖 ``sessions_per_week`` / ``weeks`` 属于同一类事：模型不参与，
    全部由 profile 确定性算出来。热量是计划里唯一的「数字结论」，交给模型生成
    就无从核对——公式和依据文本都写在 src/core/nutrition.py。

    没有体重就不挂：算不出来的时候宁可不显示，也不给一个看着很确定的假数字。
    """
    weight = profile.get("weight")
    if not weight:
        return result
    result["nutrition"] = calc_calorie_target(
        weight_kg=weight,
        height_cm=profile.get("height"),
        age=profile.get("age"),
        sex=profile.get("sex", "不填"),
        goal=profile.get("goal") or "muscle_building",
        days_per_week=profile.get("days_per_week"),
    )
    return result


def normalize_plan(result: dict, *, profile: dict | None = None,
                   plan_config: dict | None = None) -> dict:
    """Normalize model keys and add only deterministic request metadata."""
    if not isinstance(result, dict):
        return {}
    profile = profile if isinstance(profile, dict) else {}
    plan_config = plan_config if isinstance(plan_config, dict) else {}
    for key in ("weekly_plan", "weekly_schedule", "days", "schedule", "plan"):
        if key in result:
            result["days"] = result.pop(key)
            break

    sessions_per_week = profile.get("days_per_week")
    if sessions_per_week is None:
        sessions_per_week = plan_config.get("sessions_per_week")
    if sessions_per_week is not None:
        result["sessions_per_week"] = sessions_per_week
    elif "sessions_per_week" not in result and "days_per_week" in result:
        result["sessions_per_week"] = result["days_per_week"]

    configured_weeks = plan_config.get("weeks")
    if configured_weeks is not None:
        result["weeks"] = configured_weeks
    else:
        result.setdefault("weeks", None)

    result.pop("days_per_week", None)
    for day in result.get("days", []):
        for ex in day.get("exercises", []):
            if "rest_seconds" in ex and "rest" not in ex:
                ex["rest"] = f"{ex.pop('rest_seconds')}s"
            if "exercise" in ex and "name" not in ex:
                ex["name"] = ex.pop("exercise")
            if "movement" in ex and "name" not in ex:
                ex["name"] = ex.pop("movement")
    attach_nutrition(result, profile)
    return result


#: 括号补充说明，如「保加利亚分腿蹲（扶支撑）」「上斜哑铃弯举（肱肌专注）」。
#: 中英文括号都算——库里两种写法都有。
_PAREN_NOTE = re.compile(r"[(（][^)）]*[)）]")

#: 常见的姿势/支撑类修饰词。它们加在动作名前只改变执行细节，
#: 不构成一个新动作——库里的基线名通常不带这些前缀。
_MODIFIER_PREFIXES = (
    "站姿", "坐姿", "跪姿", "俯卧", "仰卧", "平躺", "靠墙", "地面", "地板",
    "单臂", "双臂", "单手", "双手", "单腿", "双腿", "负重", "自重", "徒手",
    "上斜", "下斜", "坐姿", "扶墙",
)


def normalize_exercise_name(name: str) -> str:
    """把动作名归一化到"基线名"，用于与动作库比较。

    只做两件保守的事：去掉括号补充说明、剥掉姿势类修饰前缀。
    目的不是模糊匹配，而是把「同一个动作的说法差异」与「根本不存在的
    动作」分开——前者不该阻断交付，后者才该。

    实测依据：`保加利亚分腿蹲（扶支撑）`／`站姿哑铃弯举`／`地面哑铃飞鸟`
    这类名字精确匹配库时为 0，但它们显然指向库里真实存在的
    `保加利亚分腿蹲`／`哑铃弯举`／`哑铃飞鸟`。若一律当作编造动作送审，
    会把正常计划全部扣下。

    而归一化对真正的词素拼接无效：`慢离心哑铃地板卧推`（`慢离心卧推` +
    `哑铃地板卧推` 拼接而成）剥掉修饰前缀后不变，仍然落在库外——
    要抓的正是这种。
    """
    if not name:
        return ""
    normalized = _PAREN_NOTE.sub("", name).strip()
    # 只剥一层前缀：库里的基线名本身可能以这些词开头（如"单臂哑铃卧推"），
    # 多剥会把真实名字剥坏。循环一次即可覆盖"站姿哑铃弯举"这类单层修饰。
    for prefix in _MODIFIER_PREFIXES:
        if normalized.startswith(prefix) and len(normalized) > len(prefix):
            normalized = normalized[len(prefix):]
            break
    return normalized


def collect_unknown_exercises(result: dict, known_names) -> list[str]:
    """找出计划中不在动作库里的动作名（保持出现顺序，去重）。

    为什么需要这道校验：重写回路只做键名归一，**不校验动作名是否存在**。
    实测中首轮计划的动作名都是真的（哑铃卧推等），
    但重写 3 轮后出现了「慢离心哑铃地板卧推」这类库里查不到的名字——
    它们不是凭空编造，而是由真实动作名词素拼接而成，比纯幻觉更难发现。

    **比较前先做名称归一化**（见 :func:`normalize_exercise_name`）：
    否则「保加利亚分腿蹲（扶支撑）」这种"同一动作的另一种写法"会被误判为
    编造动作，把正常计划全扣下。库内名同样归一化后建索引，保证两侧口径一致。

    依赖显式传入 ``known_names`` 而非在此查库：本模块是纯函数模块，
    不做 IO（见模块 docstring）。
    """
    if not known_names:
        return []
    raw = known_names if isinstance(known_names, (set, frozenset)) else set(known_names)
    known = {normalize_exercise_name(n) for n in raw} | set(raw)
    unknown: list[str] = []
    seen: set[str] = set()
    for day in result.get("days") or []:
        if not isinstance(day, dict):
            continue
        for ex in day.get("exercises") or []:
            if not isinstance(ex, dict):
                continue
            name = ex.get("name") or ex.get("exercise") or ""
            if not name or name in seen:
                continue
            seen.add(name)
            if name not in known and normalize_exercise_name(name) not in known:
                unknown.append(name)
    return unknown


#: 单次训练与每周每部位的组数上限。与 FactChecker 提示词里的检查口径同源，
#: 但在这里**由计划确定性算出**：让模型口算组数实测出过"同一天两个合计
#: （23 组与 21 组）"并存的用户屏幕，数字结论不能交给口算。
SESSION_SET_CAP = 20
WEEKLY_MUSCLE_SET_CAP = 25

#: 训练量类 issue 的识别：数字+组 且 带总量/上限语境。命中即丢弃——
#: 训练量以确定性计算为唯一口径，模型再报一遍只会制造第二份矛盾数字。
_VOLUME_ISSUE_RE = re.compile(r"\d+\s*组")
_VOLUME_CONTEXT_RE = re.compile(r"上限|超过|超出|合计|总量|偏多")

#: 内部观察句：审查器自言自语（"用户无伤病记录…风险可控…仅提示"）。
#: 这类句子没有给用户的行动信息，落在屏幕上就是一屏看不懂的黑话。
#: 提示词已禁止输出，这里再兜一道——旧模型/缓存残留同样不该漏到用户眼前。
_INTERNAL_OBSERVATION_RE = re.compile(
    r"无伤病记录|风险可控|仅提示|功能性上没问题|injuries\s*为空")


def _is_volume_issue(text: str) -> bool:
    return bool(_VOLUME_ISSUE_RE.search(text) and _VOLUME_CONTEXT_RE.search(text))


#: 器械名词的受控提取表：审查器没给 user_tip 时，从 issue 原文里认器械只认
#: 这张表——自由造句不可靠，受控词表提取才能保证兜底文案不说错东西。
#: 长词在前，避免「可调训练凳」被短词「凳」先截走。
_EQUIPMENT_NOUNS = (
    "可调训练凳", "训练凳", "可调凳", "上斜凳", "卧推凳", "平凳", "凳",
    "单杠", "引体向上架", "TRX", "瑜伽垫", "跳箱", "壶铃", "杠铃", "史密斯机",
    "腿举机", "固定器械", "绳索",
)

#: 器械类 issue 的判定：确定性标记 或「需要/支撑＋器械名词」。
_EQUIPMENT_ISSUE_MARKERS = (
    "器械约束", "未包含", "器械清单", "需要平凳", "需要可调",
    "需要上斜凳", "需要TRX", "未列出",
)


def _equipment_noun(text: str) -> str:
    for noun in _EQUIPMENT_NOUNS:
        if noun in text:
            return noun
    return ""


def _is_equipment_issue(text: str) -> bool:
    if any(m in text for m in _EQUIPMENT_ISSUE_MARKERS):
        return True
    return bool(_equipment_noun(text)) and ("需要" in text or "支撑" in text)


def user_facing_issue_text(issue, profile: dict | None = None) -> str | None:
    """一条 issue 该给用户看的最终文本；``None`` 表示这条不上用户屏幕。

    双文本契约：``issue`` 是内部审计笔记（供重写回路、审核工件、日志），
    ``user_tip`` 是教练口吻的最终答案（第二人称、指向具体天/动作、一句结论+做法）。
    交付层只发后者——审查器的思考过程留在内部，用户只看到结论。

    回落路（模型没给 user_tip 的旧载荷/不合规输出）也不许把审计原文投上屏幕：
      * 器械类 → 用受控词表提取器械名词，合成教练口吻结论；**清单未经用户
        确认时一律假设口吻**（"如果你家里没有…"），不得断言用户有什么/没什么
        ——清单可能只是按训练场景推的，用户从未见过它；
      * 其余 → 剥内部标记＋把第三人称"用户"换成"你"。
    有 ``user_tip`` 键但为空 → 审查器明确表示"这条没有给用户的提醒"，丢弃。
    内部观察句（"无伤病记录/风险可控/仅提示"）在任何一路都丢弃。
    """
    if isinstance(issue, dict):
        if "user_tip" in issue:
            return str(issue.get("user_tip") or "").strip() or None
        text = str(issue.get("issue") or "")
    else:
        text = str(issue or "")
    if _INTERNAL_OBSERVATION_RE.search(text):
        return None
    text = _strip_internal_markers(text)
    if not text:
        return None
    if _is_equipment_issue(text):
        noun = _equipment_noun(text) or "相应器械"
        ex = issue.get("exercise") if isinstance(issue, dict) else ""
        subject = f"「{ex}」" if ex else "计划里的部分动作"
        if (profile or {}).get("equipment_confirmed"):
            return (f"{subject}需要{noun}，你的器械清单里没有；建议换成不需要它的"
                    f"同类动作，或在「编辑资料」里补上后重新生成。")
        return (f"{subject}会用到{noun}；如果你家里没有，可以换成不需要它的同类动作"
                f"（动作说明里有替代做法），或在「编辑资料」里核对器械清单后重新生成。")
    return text.replace("用户", "你")


def _ex_sets(ex: dict) -> int:
    try:
        return max(0, int(ex.get("sets") or 0))
    except (TypeError, ValueError):
        return 0


def _day_label(day: dict, idx: int):
    return day.get("day") or idx + 1


def session_volume_notices(result: dict, exercise_meta: dict | None = None) -> list[str]:
    """单次训练量超上限的**最终结论**：哪天、超多少、具体减哪几个动作几组。

    减组顺序先孤立后复合、同类型按组数从大到小——孤立动作对训练效果影响最小，
    先减它。减到每组动作至少保留 1 组仍不够时，明说还差几组、建议删一个孤立动作，
    不假装算平了。
    """
    notices = []
    for idx, day in enumerate(result.get("days") or []):
        if not isinstance(day, dict):
            continue
        exs = [e for e in (day.get("exercises") or []) if isinstance(e, dict)]
        total = sum(_ex_sets(e) for e in exs)
        if total <= SESSION_SET_CAP:
            continue
        need = total - SESSION_SET_CAP

        def rank(e):
            meta = (exercise_meta or {}).get(e.get("name") or "") or {}
            return (0 if meta.get("exercise_type") == "孤立" else 1, -_ex_sets(e))

        cuts = []
        for e in sorted(exs, key=rank):
            if need <= 0:
                break
            sets = _ex_sets(e)
            if sets <= 1:
                continue
            cut = min(need, sets - 1)
            need -= cut
            cuts.append(f"「{e.get('name')}」从 {sets} 组减到 {sets - cut} 组")
        advice = "、".join(cuts)
        if need > 0:
            advice = (advice + "，" if advice else "") + f"再删去一个孤立动作（还差 {need} 组）"
        notices.append(
            f"第{_day_label(day, idx)}天合计 {total} 组，比单次建议的 {SESSION_SET_CAP} 组"
            f"多 {total - SESSION_SET_CAP} 组；建议{advice}")
    return notices


def weekly_volume_notices(result: dict, exercise_meta: dict | None) -> list[str]:
    """每周每部位总量超上限的最终结论。部位取动作库 target_muscles 首项
    （主动肌）经 muscle_groups 归组；协同肌不重复计，否则卧推会把胸和三头
    各算一遍，总量虚高。库 metadata 缺失时跳过——宁可不提示，不报假数字。
    """
    if not exercise_meta:
        return []
    from src.core.muscle_groups import group_of

    totals: dict[str, int] = {}
    contributors: dict[str, list] = {}
    for idx, day in enumerate(result.get("days") or []):
        if not isinstance(day, dict):
            continue
        for e in day.get("exercises") or []:
            if not isinstance(e, dict):
                continue
            meta = exercise_meta.get(e.get("name") or "") or {}
            muscles = meta.get("target_muscles") or []
            if not muscles:
                continue
            group = group_of(muscles[0])
            sets = _ex_sets(e)
            totals[group] = totals.get(group, 0) + sets
            contributors.setdefault(group, []).append(
                (sets, _day_label(day, idx), e.get("name")))
    notices = []
    for group, total in totals.items():
        if total <= WEEKLY_MUSCLE_SET_CAP:
            continue
        need = total - WEEKLY_MUSCLE_SET_CAP
        parts = []
        for sets, dlabel, name in sorted(contributors[group],
                                         key=lambda t: (-t[0], t[1])):
            if need <= 0:
                break
            if sets <= 1:
                continue
            cut = min(need, sets - 1)
            need -= cut
            parts.append(f"第{dlabel}天的「{name}」减 {cut} 组")
        advice = "、".join(parts)
        if need > 0:
            advice = (advice + "，" if advice else "") + \
                f"其余 {need} 组把该部位的一次训练改为隔次安排"
        notices.append(
            f"一周「{group}」合计 {total} 组，超过每周 {WEEKLY_MUSCLE_SET_CAP} 组的"
            f"恢复上限；建议{advice or '把该部位的一次训练改为隔次安排'}")
    return notices


#: 复合器械写法的拆分符：库里存在「绳索或弹力带」「跳箱、杠铃杆」这类条目，
#: 任一成分拥有即视为满足。
_EQUIPMENT_SPLIT_RE = re.compile(r"[或、，,/]")
# 别名表同源 equipment_catalog（选择器选项与缺件口径共用一份字典）。


def equipment_notices(result: dict, profile: dict | None,
                      exercise_meta: dict | None) -> list[str]:
    """器械清单字面缺件的最终结论：哪些动作、缺什么、两条出路。

    只查动作库 equipment 字段与档案清单的字面匹配；动作描述里隐含的器械需求
    （如卧推要凳）由审查器以 user_tip 补充——两者信息不重叠。
    档案没填器械时不提示：不知道用户有什么，指责他缺件是误报。
    清单未经用户确认（equipment_confirmed=False，按场景推的）时用假设口吻：
    系统没有资格断言用户家里没有什么。
    """
    if not exercise_meta or not isinstance(profile, dict):
        return []
    owned_raw = profile.get("available_equipment") or []
    if isinstance(owned_raw, str):
        owned_raw = [owned_raw]
    owned = {_EQUIPMENT_ALIASES.get(str(o).strip(), str(o).strip())
             for o in owned_raw if str(o).strip()}
    if not owned:
        return []
    missing: dict[str, list[str]] = {}
    for day in result.get("days") or []:
        if not isinstance(day, dict):
            continue
        for e in day.get("exercises") or []:
            if not isinstance(e, dict):
                continue
            name = e.get("name") or ""
            meta = exercise_meta.get(name) or {}
            eq = str(meta.get("equipment") or "").strip()
            if not eq:
                continue
            parts = {_EQUIPMENT_ALIASES.get(p.strip(), p.strip())
                     for p in _EQUIPMENT_SPLIT_RE.split(eq) if p.strip()}
            if parts & owned:
                continue
            if name not in missing.setdefault(eq, []):
                missing[eq].append(name)
    return [
        (
            f"计划里的{'、'.join('「' + n + '」' for n in names)}需要{eq}，你的器械清单里没有；"
            f"建议在「编辑资料」里补上{eq}，或重新生成一份按你现有器械编排的计划"
            if profile.get("equipment_confirmed") else
            f"计划里的{'、'.join('「' + n + '」' for n in names)}会用到{eq}；如果你家里没有，"
            f"可以换成不需要{eq}的同类动作（动作说明里有替代做法），"
            f"或在「编辑资料」里核对器械清单后重新生成"
        )
        for eq, names in missing.items()
    ]


def finalize_result(result: dict, checks: list[dict], rewrite_count: int,
                    *, provider_degraded: bool = False,
                    expected_goal: str | None = None,
                    known_exercise_names=None,
                    profile: dict | None = None,
                    exercise_meta: dict | None = None) -> dict:
    """Normalize one terminal state and decide whether persistence is allowed.

    ``known_exercise_names`` 可选：动作库全部动作名的集合。传入时会校验计划中的
    动作名是否存在，把库外动作记为 ``unknown_exercises`` 并强制送审。
    不传则跳过该校验（老调用方保持原行为）。

    ``profile`` / ``exercise_meta`` 可选：用户档案与动作库 metadata
    （name → equipment/target_muscles/exercise_type）。传入时交付的 ``warnings``
    由确定性训练量/器械结论与审查器 ``user_tip`` 组装——用户只看到最终结论，
    内部审计笔记留在 ``active_issues``。不传时训练量仍按计划自身组数计算，
    器械与每周部位结论跳过（缺依据宁可不提示）。
    """
    result = dict(result) if isinstance(result, dict) else {}
    checks = checks if isinstance(checks, list) else []
    if expected_goal is not None:
        expected_goal = validate_requested_goal(expected_goal)
        checks = [check_with_goal_issue(result, check, expected_goal) for check in checks]
    final = checks[-1] if checks and isinstance(checks[-1], dict) else {}
    active_issues = final.get("issues") if isinstance(final.get("issues"), list) else []
    active_issue_values = {
        issue.get("issue", str(issue)) if isinstance(issue, dict) else str(issue)
        for issue in active_issues
    }
    resolved_issues = []
    seen_resolved = set()
    for check in checks[:-1]:
        if not isinstance(check, dict):
            continue
        for issue in check.get("issues") or []:
            value = issue.get("issue", str(issue)) if isinstance(issue, dict) else str(issue)
            if value not in active_issue_values and value not in seen_resolved:
                seen_resolved.add(value)
                resolved_issues.append(issue)
    try:
        validate_training_plan(result)
        schema_valid = True
    except OutputValidationError:
        schema_valid = False
    is_safe = final.get("is_safe") is True
    issues_empty = final.get("issues") == []
    # 只由**最终那一轮**检查决定是否送审。
    #
    # 这里曾用 any(... for c in checks) 扫描全部历史，后果是：重写回路修好的问题
    # 会永远留在历史里，导致最终检查明明返回 safe=True / issues=[] 的计划依然被扣下。
    # 而首轮草稿几乎总会被找出若干问题（LLM 被要求挑毛病），于是正常交付路径基本
    # 走不到——这与 resolved_issues 单独追踪「已修正问题」的设计意图也自相矛盾。
    #
    # 只看最终轮是安全的：计划层面的问题（某动作与伤病冲突）被重写改掉后，最后一轮
    # 自然不再报；查询层面的问题（用户问的就是危险动作）不随重写改变，最后一轮依然
    # 会报。两种情况的拦截能力都不受影响。
    # 动作库校验：库外动作名——**只提示，不阻断交付**。
    #
    # 曾经这里是强制送审（requires_review=True），实测证明那是错的：
    # 无伤病健康用户的正常计划被扣下两次，理由分别是"5 个动作库中不存在"
    # 与"6 个动作库中不存在"，而被点名的都是 「保加利亚分腿蹲（扶支撑）」
    # 「地面哑铃飞鸟」这类**同一动作的另一种写法**，以及 「帕洛夫推」这类
    # **真实存在、只是本库未收录**的动作。
    #
    # 更根本的原因是：LLM 生成的计划本来就不会严格只用库内动作名，
    # 把它们当阻断理由等于 100% 的计划都交付不出去。
    #
    # 定位修正：库外动作是"值得让用户知道"，不是"可能有害"。真正的安全
    # 拦截保持不变——伤病冲突、danger 级建议、低置信度仍然阻断。
    unknown_exercises = collect_unknown_exercises(result, known_exercise_names)
    unknown_notices = [
        f"动作「{name}」不在动作库中，请确认动作名称是否正确" for name in unknown_exercises
    ]

    # 功能性受限（活动度/柔韧/僵硬）的做法调整建议：**随计划一起交付**，不进任何闸门。
    #
    # 它和上面那些 warning 一样只是提示，区别在于来源不是 LLM 检查器，而是
    # HITL 的确定性规则/语义层。之所以要在这里明确声明"不参与闸门"：
    # 下面 hard_ok 只看 schema_valid / is_safe / requires_review / confidence，
    # 一旦把 cautions 接进那几个判据，"活动度不好"就会重新变回拒绝交付的理由，
    # 而这正是本次要修的问题。
    cautions = [
        str(c) for c in (final.get("review_cautions") or result.get("review_cautions") or [])
        if str(c).strip()
    ]

    # ── 交付层组装：用户看到的是"最终结论"，不是审查笔记 ──────────────
    # 顺序：既有确定性消息（如摘除冲突动作的回执）→ 做法调整 caution →
    # 审查器给用户的最终答案（user_tip）→ 确定性训练量/器械结论 → 库外动作。
    # 训练量类 issue 一律丢弃：组数由上面两个确定性函数算出，模型口算的
    # 第二份数字（实测 23 组与 21 组并存）只会让用户不知道信哪个。
    notices = [str(w) for w in (result.get("warnings") or []) if str(w).strip()]
    notices += cautions
    for issue in active_issues:
        raw = issue.get("issue", str(issue)) if isinstance(issue, dict) else str(issue)
        if _is_volume_issue(str(raw)):
            continue
        tip = user_facing_issue_text(issue, profile)
        if tip:
            notices.append(tip)
    notices += session_volume_notices(result, exercise_meta)
    notices += weekly_volume_notices(result, exercise_meta)
    notices += equipment_notices(result, profile, exercise_meta)
    notices += unknown_notices
    warnings = list(dict.fromkeys(notices))

    requires_review = final.get("requires_human_review") is True
    confidence = final.get("confidence")
    confidence_valid = isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
    result.update({"warnings": warnings, "active_issues": active_issues,
                   "resolved_issues": resolved_issues,
                   "unknown_exercises": unknown_exercises,
                   "cautions": cautions,
                   "requires_review": requires_review or not checks or not is_safe,
                   "review_reason": final.get("review_reason", ""),
                   "review_severity": final.get("review_severity", ""),
                   "review_suggestions": list(final.get("review_suggestions") or []),
                   "confidence": confidence if confidence_valid else 0,
                   "rewrite_count": rewrite_count})
    goal_matches = expected_goal is None or plan_goal_matches(result, expected_goal)
    degraded = bool(provider_degraded or result.get("_degraded", False))
    hard_ok = bool(schema_valid and is_safe and not requires_review
                   and confidence_valid and goal_matches and not degraded)
    # 缓存闸门：在"能交付"之上再要求问题清单干净。缓存是"同一份身体数据命中同一份
    # 计划"的去重产物，宁可少命中也不缓存带瑕疵的版本——这道额外要求是合理的。
    result["_persistence_allowed"] = bool(hard_ok and issues_empty)
    # 交付闸门：只要结果可以安全交付即可。它与缓存闸门只差 issues_empty 一项，
    # 而那一项衡量的是**计划的完成度**，不是**用户是谁**。
    result["_delivery_allowed"] = hard_ok

    # 交付被拒的非安全原因。安全类问题（is_safe / requires_human_review）走
    # 人工审核，其余的（结构、置信度、目标、降级）不该送审——审核员无从补齐
    # 一份缺字段的计划。这里把原因提前记下来，让终态能给用户说出具体哪一项没过。
    # 安全类阻断与"这次没生成好"要分开：前者要告诉用户具体哪些动作不能做、
    # 该找谁确认；后者只是模型这一次没给合格输出，重试即可。混成一句
    # "生成失败"会让一个真受伤病史的人以为产品坏了，而不是"这个动作我不该做"。
    safety_block = None
    if is_safe is False or requires_review:
        safety_block = {
            # 冲突明细在**检查结果**里（FactChecker 的产出），不在计划本身。
            # 从 result 取会永远是空的，拒绝文案就退化成一句笼统的
            # "发现 N 处冲突"，说不出是哪个动作。
            "conflicts": list(final.get("review_conflicts") or []),
            "reason": final.get("review_reason") or "",
            "severity": final.get("review_severity") or "",
        }
    result["_safety_block"] = safety_block

    block_reasons: list[str] = []
    if not schema_valid:
        block_reasons.append("计划结构不完整")
    if not confidence_valid:
        block_reasons.append("缺少置信度信息")
    if not goal_matches:
        block_reasons.append("计划目标与你的目标不一致")
    if degraded:
        block_reasons.append("生成服务降级")
    result["_delivery_block_reasons"] = block_reasons
    return result


def create_review_artifact(review_store, profile: dict, query: str, result: dict,
                           owner_key: str = ""):
    """Create and store a pending human-review artifact for an unsafe plan.

    The artifact's issue list combines the final check's active issues with the
    deterministic rule-engine/semantic-match findings (``review_suggestions``),
    so the reviewer sees *why* the plan was held even when the rewrite loop has
    already resolved every LLM issue. Severity prefers the merged deterministic
    verdict (``review_severity``) over per-issue severities.
    """
    issues = [dict(issue) if isinstance(issue, dict) else {"issue": str(issue)}
              for issue in (result.get("active_issues") or [])]
    seen = {issue.get("issue", "") for issue in issues}
    for suggestion in result.get("review_suggestions") or []:
        item = dict(suggestion) if isinstance(suggestion, dict) else {"issue": str(suggestion)}
        if not item.get("issue") or item["issue"] in seen:
            continue
        seen.add(item["issue"])
        item.setdefault("severity", result.get("review_severity") or "warning")
        issues.append(item)
    severity = result.get("review_severity") or next(
        (issue.get("severity") for issue in issues if issue.get("severity")),
        "warning",
    )
    prohibited, _ = hold_guidance(result)
    artifact = review_store.create(
        profile_summary={key: profile.get(key) for key in ("goal", "injuries", "training_years") if key in profile},
        query=query,
        issues=issues,
        severity=severity,
        prohibited_actions=prohibited,
        owner_key=owner_key or "",
    )
    # 审计只记"谁触发了审核、严重度、几条问题"，不落问题原文与画像。
    from src.audit import record_event
    record_event("review.created", actor=owner_key or "anonymous",
                 target_type="review", target_id=artifact.review_id,
                 detail={"severity": severity, "issue_count": len(issues)})
    return artifact


_INTERNAL_MARKER_RE = re.compile(r"^\s*\[(规则引擎|语义匹配)\]\s*")

#: 交付层的第二道剥离：把只对内部有意义、却会落到用户屏幕上的片段摘掉。
#:
#: 「（触发词: 背）」暴露的是关键词匹配这个实现——用户看到的是"系统按字面比对了
#: 一个『背』字"，比看到一句人话更容易让人怀疑整套判断。「，建议人工审核」则是
#: 内部流程术语，而这一屏本来就写着"需要专业人员确认"，再说一遍像在推诿。
#: 两者都不改变信息量，只改变它看起来像不像一个成品。
_INTERNAL_FRAGMENT_RE = re.compile(r"（触发词:[^）]*）|，建议人工审核")


def _strip_internal_markers(issue):
    """剥掉只对内部有意义的前缀标记与术语。

    ``[规则引擎]`` / ``[语义匹配]`` 标的是这条问题「由哪条通道发现」，
    供 classify_hold 分类与日志排查使用。但审核面板会把 issue 原文直接
    显示给用户，而普通用户不知道「规则引擎」是什么，只会觉得莫名其妙。
    「（触发词: X）」与「建议人工审核」同理。

    因此只在**交付给用户的载荷**这一步剥掉，原始数据保持不动——
    classify_hold 仍要按这些标记分流，剥早了分类就失效了。
    """
    def scrub(text: str) -> str:
        return _INTERNAL_FRAGMENT_RE.sub(
            "", _INTERNAL_MARKER_RE.sub("", text))

    if isinstance(issue, dict):
        cleaned = dict(issue)
        if cleaned.get("issue"):
            cleaned["issue"] = scrub(str(cleaned["issue"]))
        return cleaned
    return scrub(str(issue or ""))


def build_review_pending_payload(result: dict, artifact, thread_id: str | None = None) -> dict:
    """Build the ``review_pending`` delivery payload for a held plan."""
    final_check = result.get("active_issues") or []
    # 兜底那一路直接取了 issue 原文，会带上 [规则引擎] / （触发词: X）这类内部标记，
    # 而它是"风险原因"这一行的正文——比明细列表更显眼，必须同样过一遍剥离。
    reason = result.get("review_reason") or (
        final_check[0].get("issue") if final_check and isinstance(final_check[0], dict) else "安全检查需要人工确认"
    )
    reason = _strip_internal_markers(reason)
    payload = {
        "delivery_status": "review_pending",
        "requires_review": True,
        "review": {
            "review_id": artifact.review_id,
            "status": artifact.status,
            "created_at": artifact.created_at,
            "reason": reason,
            "issues": [_strip_internal_markers(i) for i in (artifact.issues or [])],
            "severity": artifact.severity,
            "prohibited_actions": artifact.prohibited_actions,
            # 下一步按**拦截原因**给，而不是写死一句。
            # 写死那版实测出过事：用户因计划用了一根他没有的 TRX 弹力带，
            # 被告知"去骨科或运动医学科评估"——因为缺根带子去看医生，
            # 既浪费对方时间，也让整套安全机制显得没在理解问题。
            # 措辞也刻意不提"等待审核员"：本版本没有人工审核台（见 5.9 节局限性），
            # 承诺一个不存在的角色会让用户一直等下去。
            "next_step": hold_guidance(result)[1],
            "hold_reason": classify_hold(result),
        },
    }
    # 库外动作单独列出：审核者需要直接看到"哪些动作名是模型编造的"，
    # 这比混在 issues 列表里更容易被跳过，而它恰恰是最该被核对的一项。
    unknown = result.get("unknown_exercises")
    if unknown:
        payload["review"]["unknown_exercises"] = list(unknown)
    if thread_id is not None:
        payload["thread_id"] = thread_id
    # 解释块只含检索统计与检查计数，不含被扣下的计划内容，
    # 因此可以安全地一并交给审核方——让审核者知道系统此前检查了几轮、依据是什么。
    if isinstance(result.get("explain"), dict):
        payload["explain"] = result["explain"]
    return payload


#: 急症信号命中时的交付状态。**刻意不复用** review_pending：
#: 审核路径的语义是"人工看过之后可能放行"，而急症是"此刻任何训练指导都有害"。
#: 把它塞进审核队列会让用户以为等一等就有计划可练，而正确的下一步是先就医。
EMERGENCY_STOP_STATUS = "emergency_stopped"

#: 急症终态给用户的处置话术。与问答路径共用同一套安全口径
#: （见 src/core/qa_safety.py 的 EMERGENCY_SYSTEM_MESSAGE）：
#: 不评估严重程度、不建议观察、不给任何训练动作或呼吸技巧。
EMERGENCY_STOP_MESSAGE = (
    "你描述的症状（如胸闷、心慌、头晕、眼前发黑、呼吸困难）可能指向心血管、"
    "神经或呼吸系统的急性问题，需要由医生评估，教练没有资格也没有能力判断它的性质。"
    "在医生明确说没问题之前，不建议继续训练，也不建议用调整动作或呼吸节奏的方式"
    "继续练。等待就医期间可以先就地休息，最好有人陪同。"
)

EMERGENCY_STOP_NEXT_STEP = (
    "先停止训练并尽快就医（症状明显或持续时拨打急救电话）。"
    "等医生确认可以运动之后，再回来生成计划。"
)


def emergency_signals_in(text: str) -> list[str]:
    """返回文本中命中的急症信号词。

    与问答路径共用同一张词表和同一套归一化（:func:`normalize_question`），
    零宽字符之类的绕过手法对计划入口同样失效——两条路径各写一份匹配
    正是本项目踩过的坑。
    """
    from src.core.qa_safety import EMERGENCY_KEYWORDS, normalize_question

    normalized = normalize_question(text or "")
    return [kw for kw in EMERGENCY_KEYWORDS if kw in normalized]


def emergency_signals_for(profile: dict | None, query: str | None) -> list[str]:
    """一次计划请求里的急症信号：query 与伤病史两处都要看。

    症状可能写在计划说明里（"训练时突然胸闷、头晕"），也可能写在档案的伤病
    字段。只看一处就会漏掉一半入口。

    这个函数是计划侧**唯一**的取信号入口。状态图交付节点、命令式编排的缓存
    快速路径、兜底交付都必须走它——各写一份就会出现"一个入口拦、另一个入口
    放行"，而这个项目已经在问答与计划两条路径之间踩过一次同样的坑。
    """
    profile = profile or {}
    injuries = profile.get("injuries") or []
    if isinstance(injuries, str):
        injuries = [injuries]
    return (emergency_signals_in(query or "")
            or emergency_signals_in(" ".join(map(str, injuries))))


def emergency_stop_payload(matched: list[str] | None = None) -> dict:
    """急症信号命中时的终态载荷：**不含任何训练内容**。

    ``days`` 显式给空列表而不是省略：前端与「我的计划」的收录接口都按
    "存在 days 即视为可执行计划"处理，省略键会让下游各自猜一个默认值。
    """
    return {
        "delivery_status": EMERGENCY_STOP_STATUS,
        "requires_review": False,
        "days": [],
        "weeks": 0,
        "sessions_per_week": 0,
        "plan_name": "已暂停生成训练计划",
        "goal": None,
        "emergency": {
            "title": "先停下来，尽快就医",
            "message": EMERGENCY_STOP_MESSAGE,
            "matched_signals": list(matched or []),
            "next_step": EMERGENCY_STOP_NEXT_STEP,
        },
    }


GENERATION_FAILED_STATUS = "generation_failed"


def generation_failed_payload(result: dict | None = None) -> dict:
    """交付闸门拒绝、但又不是安全问题的终态载荷。

    与 ``emergency_stop_payload`` 同一套理由：**不含任何训练内容**。结构校验
    没过、置信度缺失、目标对不上或生成过程降级时，``days`` 即使拼出来也不
    可信，放进去只会让下游（自动收录「我的计划」、训练日志预填）把它当成
    一份可以照着练的计划。

    为什么不转人工审核：审核员面对一份缺字段的计划，除了驳回也做不了别的，
    用户还得等一轮。这类问题是"这一次没生成好"，直接让用户重试最快。
    """
    result = result or {}
    reasons = [str(r) for r in (result.get("_delivery_block_reasons") or []) if str(r).strip()]
    payload = {
        "delivery_status": GENERATION_FAILED_STATUS,
        "requires_review": False,
        "days": [],
        "weeks": 0,
        "sessions_per_week": 0,
        "plan_name": "这次没能生成计划",
        "goal": None,
        # 已产出的提示照常带上：器械缺件这类信息对"重试时该改什么"有用
        "warnings": list(result.get("warnings") or []),
        "failure": {
            "title": "这次没能生成出一份合格的计划",
            "reasons": reasons,
            "message": "生成结果没有通过交付前的检查，可能是模型这一次的输出不完整。",
            "next_step": "直接再生成一次即可；如果连着两次都这样，检查一下档案有没有漏填。",
        },
    }
    # 诊断字段随载荷一并保留，与 safe_delivered 的处理一致：它们描述的是
    # 系统内部发生了什么（重写了几轮、两个闸门的判定），前端不读，但排查
    # 线上问题时没有它们就只能靠猜。
    for key in ("rewrite_count", "_persistence_allowed", "_delivery_allowed"):
        if key in result:
            payload[key] = result[key]
    return payload


def prune_conflicting_exercises(plan: dict, conflict_names: list[str]) -> tuple[dict, list[str]]:
    """把冲突动作从计划里摘掉，返回 (新计划, 实际摘掉的名字)。

    这是重写失败后的确定性兜底。实测：让模型"换个安全的动作"三轮之后仍有
    1~2 个冲突——它换的是同类变体（高脚杯深蹲→箱式深蹲、单臂划船→坐姿
    绳索划船），字符串规则照样命中。继续调提示词不可靠，而**整份拒绝**对
    用户是净损失：少两个动作的计划仍然可以练，空手而归不行。

    只在动作确实存在时摘除；某一天被摘空时保留该天但动作列表为空——
    调用方（``prune_and_recheck``）会据此判断是否还值得交付。
    """
    targets = {n for n in (conflict_names or []) if n}
    if not targets or not isinstance(plan, dict):
        return plan, []

    pruned = dict(plan)
    removed: list[str] = []
    new_days = []
    for day in plan.get("days") or []:
        if not isinstance(day, dict):
            new_days.append(day)
            continue
        kept = []
        for ex in day.get("exercises") or []:
            name = ex.get("name", ex.get("exercise", "")) if isinstance(ex, dict) else ""
            if name and name in targets:
                if name not in removed:
                    removed.append(name)
                continue
            kept.append(ex)
        new_day = dict(day)
        new_day["exercises"] = kept
        new_days.append(new_day)
    pruned["days"] = new_days
    return pruned, removed


def prune_conflicts_with_recheck(plan: dict, check: dict, recheck):
    """剪掉 ``check`` 报出的冲突动作并复检，最多两轮。

    返回 ``(计划, 最近一次检查结果, 被剪掉的动作名)``。

    两轮足够：第一轮摘掉本轮报出的全部冲突动作；复检若又报出新的
    （上一轮的检查对象是剪枝前的计划，理论上不会有），再摘一次。
    不做无限循环——真剪不干净说明规则表与计划结构互相打架，该走拒绝
    而不是死循环。
    """
    removed_all: list[str] = []
    for _ in range(2):
        names = check.get("conflict_exercises") or []
        if not names:
            break
        plan, removed = prune_conflicting_exercises(plan, names)
        if not removed:
            break
        for name in removed:
            if name not in removed_all:
                removed_all.append(name)
        check = recheck(plan)
    return plan, check, removed_all


SAFETY_BLOCKED_STATUS = "safety_blocked"


def safety_blocked_payload(result: dict | None = None) -> dict:
    """安全类拒绝：不给计划，但说清哪些动作不能做、下一步该找谁。

    与 ``generation_failed_payload`` 的区别在**责任归属**：这份计划本身有
    问题，不是模型这一次没写好。同样一句话重试，大概率还是同样的结果，
    所以下一步不是"再生成一次"，而是"改档案或先确认身体状况"。

    与旧的 ``review_pending`` 的区别在**有没有出路**：送审意味着等一个
    本项目里并不存在的审核人；这里明确告诉用户卡在哪、该去问谁。
    """
    result = result or {}
    block = result.get("_safety_block") or {}
    conflicts = block.get("conflicts") or []

    exercises: list[str] = []
    injuries: list[str] = []
    for item in conflicts:
        if not isinstance(item, dict):
            continue
        ex, inj = item.get("exercise"), item.get("injury")
        if ex and ex not in exercises:
            exercises.append(ex)
        if inj and inj not in injuries:
            injuries.append(inj)

    if exercises:
        message = (
            f"你填的「{'、'.join(injuries)}」与计划里的「{'、'.join(exercises)}」冲突。"
            "这些动作会给该部位额外施压，换成别的动作之后又没能凑出一份完整的计划，"
            "所以这次没有生成。"
        )
    else:
        message = (block.get("reason")
                   or "这份计划没有通过安全检查，所以这次没有生成。")

    # 禁止事项与下一步取自同一个分类函数，保证两者永远指向同一件事。
    prohibited, next_step = hold_guidance(result)

    return {
        "delivery_status": SAFETY_BLOCKED_STATUS,
        "requires_review": False,
        "days": [],
        "weeks": 0,
        "sessions_per_week": 0,
        "plan_name": "这次没有生成计划",
        "goal": None,
        "warnings": list(result.get("warnings") or []),
        "safety": {
            "title": "这些动作和你目前的情况有冲突",
            "message": message,
            "conflicts": conflicts,
            "prohibited_actions": prohibited,
            "next_step": next_step,
        },
    }


def review_pending_result(review_store, profile: dict, query: str, result: dict,
                          owner_key: str = "") -> dict:
    """交付判定：需要人工审核就扣下，否则交付。

    这里曾用 _persistence_allowed 作为交付闸门，但它是「能否缓存」的判据，额外要求
    issues_empty。而 LLM 检查器几乎总会给出若干条建议性提示（实测 4 轮检查分别为
    4/4/3/3 条），issues_empty 实际上永远为假——后果是没有 delivery_status，
    前端 `!== 'safe_delivered'` 直接 return，用户什么都看不到。

    交付与缓存是两件事，必须分开：
        requires_review → 交付闸门（已内含 is_safe 与「至少有一轮有效检查」）
        _persistence_allowed → 缓存闸门（继续要求 issues 清空，宁可少缓存）
    计划上带着的建议性提示会以 warnings 形式一并展示，不会静默丢掉。
    """
    # 急症优先于伤病处置。取信号走共用入口，与状态图和命令式编排一致。
    signals = emergency_signals_for(profile, query)
    if signals:
        return emergency_stop_payload(signals)

    # 安全类问题默认就地拒绝：说清哪些动作冲突、该去问谁。不送审——
    # 本项目没有审核人，等一个不存在的人放行等于让用户永远拿不到计划。
    if result.get("_safety_block") and not MANUAL_REVIEW_ENABLED:
        return safety_blocked_payload(result)

    # 手动模式（开发期核对规则误报）保留旧的送审分支。
    if result.get("requires_review") and MANUAL_REVIEW_ENABLED:
        artifact = create_review_artifact(review_store, profile, query, result,
                                          owner_key=owner_key)
        return build_review_pending_payload(result, artifact)
    # 剩余四种（结构/置信度/目标/降级）不该被当成可交付。
    # 只看 requires_review 会让这类计划被标成 safe_delivered——内部已经判定
    # 不允许交付，接口却告诉前端"可以安全交付"，两边口径相反。
    if result.get("_delivery_allowed") is not True:
        return generation_failed_payload(result)
    delivered = dict(result)
    delivered["delivery_status"] = "safe_delivered"
    return delivered


def make_user_key(profile: dict) -> int:
    """用身体数据组合生成伪用户 ID，无认证场景下的跨会话标识。

    将身高+体重+目标+伤病 MD5 hash 为固定整数。
    使用 hashlib.md5 而非 Python hash() —— 后者在 PYTHONHASHSEED 随机化
    下多进程间不稳定，会导致同一用户在不同 worker 中无法匹配缓存。
    注意：不同用户可能碰撞（1/1M），但在个人项目场景下可接受。
    """
    import hashlib
    raw = (
        f"{profile.get('height', 0)}|{profile.get('weight', 0)}|"
        f"{profile.get('goal', '')}|{','.join(sorted(profile.get('injuries', [])))}"
    )
    return int(hashlib.md5(raw.encode()).hexdigest()[:8], 16) % 1000000


def summarize_plan_for_context(plan: dict) -> str:
    """【私有方法】从训练计划提取摘要，供多轮对话的 plan_state 存储。

    输入：
        plan: dict — 完整的训练计划结果（含 days 列表）
    输出：
        str — "第1天(胸+三头): 杠铃卧推/哑铃飞鸟... 第2天(背+二头): ..." 格式的摘要
    """
    days = plan.get("days", [])
    if not days:
        return ""
    parts = []
    for d in days:
        day_num = d.get("day", "?")
        focus = d.get("focus", "")
        exercises = d.get("exercises", [])
        ex_names = [e.get("name", "?") for e in exercises[:6]]
        ex_str = "/".join(ex_names)
        label = f"第{day_num}天" + (f"({focus})" if focus else "")
        parts.append(f"{label}: {ex_str}")
    return " | ".join(parts)


def persist_if_safe(cache, conversation, long_term, profile: dict, query: str,
                    result: dict, session_id: str | None = None,
                    athlete_key: str | None = None, *, use_shared_cache: bool = True) -> bool:
    """Persist only a fully safe terminal result.

    【两类闸门，不要混淆】
    这里写三种东西，它们的准入条件本来就不同：

        - **缓存**：要求最严（``_persistence_allowed`` 还要求问题清单干净）。
          它是"同一份身体数据命中同一份计划"的去重产物，少命中无害，存了带
          瑕疵的版本反而会长期污染后续请求。
        - **用户画像**：只要求结果可以安全交付（``_delivery_allowed``）。
          画像记的是**用户是谁**（身高体重目标伤病习惯），这些是用户自己
          填的，与计划的完成度无关。
        - **会话状态**：随缓存一起走。

    合并成一道闸门曾造成一个隐蔽后果：LLM 检查器几乎从不返回空的问题清单
    （见 ``review_pending_result`` 的说明），于是 ``issues_empty`` 长期为假，
    **生成计划这条路上的用户画像几乎从不落盘**——而知识问答路径是直接写的。
    表现就是「问答记住了我，生成计划没记住」，同一件事两条路径行为不一致。

    注意身份键的解析：长期记忆用 ``athlete_key``（前端 localStorage 的稳定
    UUID），缺失时才退回 ``make_user_key(profile)`` 指纹。后者由身高体重哈希
    而成，而增肌减脂期体重必然变化，等于每换一次体重就换一个身份。

    语义缓存**仍然**按 profile 指纹（``cache.set(profile, ...)``）：缓存的
    语义是"同一份身体数据 + 同一目标命中同一份计划"，用指纹是对的。身份与
    缓存键是两件事。
    """
    if not isinstance(result, dict):
        return False
    # 急症信号：这里的"结果"不该被记住。
    # 缓存会被后续相同请求命中并把计划捞回来，等于绕开急症拦截；而画像与
    # 长期记忆记的是训练偏好，一段急症描述不是偏好，写进去只会污染后续计划。
    # 判定放在闸门之前：即便上游给了一个 _persistence_allowed 为真的结果，
    # 急症仍然一票否决。
    injuries = profile.get("injuries") or []
    if isinstance(injuries, str):
        injuries = [injuries]
    if emergency_signals_in(query) or emergency_signals_in(" ".join(map(str, injuries))):
        return False

    cache_ok = result.get("_persistence_allowed") is True
    delivery_ok = result.get("_delivery_allowed") is True
    if not (cache_ok or delivery_ok):
        return False

    if cache_ok and safe_cached_result(result, expected_goal=profile.get("goal")):
        if session_id:
            summary = summarize_plan_for_context(result)
            conversation.set_plan_state(session_id, summary)
            conversation.add_turn(session_id, "assistant", summary[:500])
        elif use_shared_cache:
            cache.set(profile, query, _without_training_reference(result))

    # 画像在交付闸门下写入，不受缓存闸门牵连。
    if delivery_ok:
        persist_long_term_profile(long_term, long_term_user_key(profile, athlete_key), profile)
    return True


def long_term_user_key(profile: dict, athlete_key: str | None = None):
    """长期记忆的身份键。集中一处，避免读写两侧各算各的而漂移。

    读写必须用同一个键：写用 athlete_key、读用 profile 指纹的话，
    用户永远读不回自己刚存的偏好。
    """
    return athlete_key or make_user_key(profile)


def persist_long_term_profile(long_term, user_key, profile: dict) -> None:
    """把用户画像写入长期记忆。写键集合在此单点定义。

    生成计划（``persist_if_safe``）与知识问答（``Orchestrator`` 问答流）
    两条路径都调用它。此前两条路径各写各的——计划写 3 个键、问答写 2 个，
    而问答那份还引用了未定义变量，实际从未落库。

    ``habits``（运动习惯/爱好）仅在非空时写入：它是可独立更新的记忆，
    若每轮都用空值覆盖，用户填过的习惯会在一次随手问答后被清掉。
    """
    long_term.save_preference(user_key, "profile", profile)
    long_term.save_preference(user_key, "goal", profile.get("goal", ""))
    long_term.save_preference(user_key, "equipment", profile.get("available_equipment", []))
    habits = profile.get("habits") or []
    if habits:
        long_term.save_preference(user_key, "habits", habits)
    # 饮食偏好（过敏/疾病/忌口）仅非空写入——与 habits 同理由：它是可独立更新的
    # 安全关键记忆，若每轮用空值覆盖，用户填过的过敏史会在一次随手生成后被清掉。
    # 调用方（diet_service）写入的是与存量取并集后的有效偏好，不是请求原值。
    diet_preferences = profile.get("diet_preferences") or {}
    if diet_preferences:
        long_term.save_preference(user_key, "diet_preferences", diet_preferences)
