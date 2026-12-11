"""交付提示的双文本契约：用户只看到最终结论，审查笔记留在内部。

源自一次真实用户屏幕（2026-12-11 截图）：「计划提示」面板直接展示审查器
内部笔记——第三人称"用户"、injuries 字段名、"仅提示/功能性上没问题但→"
推理链，以及同一天"23 组"与"21 组"两份矛盾口算。本文件锁住修复后的口径：

① issue 原文只进 active_issues（审计/重写/分类），user_tip 才上屏幕；
② 空 user_tip 与内部观察句（"无伤病记录/风险可控/仅提示"）不上屏幕；
③ 训练量由计划组数确定性算出：哪天、超多少、减哪几个动作几组，唯一口径；
④ 器械清单字面缺件确定性提示；档案没填器械不误报；
⑤ 既有确定性消息（摘除回执/caution/库外动作原文）不被组装过程丢掉。
"""

from src.core import plan_finalization as pf
from src.core import diet_finalization as df
from src.llm.prompts.fact_checker import FACTCHECKER_SYSTEM
from src.llm.prompts.diet_checker import DIET_CHECKER_SYSTEM


def _ex(name, sets, kind="复合", muscles=None, equipment="哑铃"):
    return {"name": name, "sets": sets, "reps": "8-12", "rest": "60s"}, {
        "equipment": equipment, "exercise_type": kind,
        "target_muscles": muscles or ["胸大肌"],
    }


def _plan_with_sets():
    """第 1 天 23 组（超上限 3 组），第 2 天 20 组（刚好不超）。"""
    pairs = [
        _ex("哑铃卧推", 4), _ex("俯身哑铃划船", 4),
        _ex("弹力带下压", 4, "孤立", ["肱三头肌"]),
        _ex("哑铃弯举", 4, "孤立", ["肱二头肌"]),
        _ex("哑铃侧平举", 4, "孤立", ["三角肌中束"]),
        _ex("卷腹", 3, "孤立", ["腹直肌"]),
    ]
    day2 = [_ex("哑铃深蹲", 5, muscles=["股四头肌"]),
            _ex("哑铃硬拉", 5, muscles=["腘绳肌"]),
            _ex("哑铃卧推", 5), _ex("哑铃划船", 5, muscles=["背阔肌"])]
    plan = {
        "plan_id": "p1", "user_id": 1, "goal": "增肌", "weeks": 4,
        "sessions_per_week": 2,
        "days": [
            {"day": 1, "focus": "全身", "exercises": [p[0] for p in pairs]},
            {"day": 2, "focus": "全身", "exercises": [p[0] for p in day2]},
        ],
    }
    meta = {}
    for p in pairs + day2:
        meta[p[0]["name"]] = p[1]
    return plan, meta


def _check(issues=None, **extra):
    check = {"is_safe": True, "issues": issues or [], "confidence": .9,
             "requires_human_review": False}
    check.update(extra)
    return check


class TestUserTipContract:
    def test_user_tip_is_the_only_user_visible_text(self):
        issue = {"issue": "用户有下背伤史，俯身划船轴向负荷大，必须替换为胸部支撑划船",
                 "user_tip": "你有下背伤史，第 1 天的俯身划船换成胸部有支撑的划船，腰背不承重",
                 "severity": "warning"}
        result = pf.finalize_result(_plan_with_sets()[0], [_check([issue])], 0)
        assert issue["user_tip"] in result["warnings"]
        assert not any("必须替换" in w for w in result["warnings"])
        # 内部审计笔记原样保留：重写回路、审核工件、分类都还要用它
        assert result["active_issues"][0]["issue"] == issue["issue"]

    def test_empty_user_tip_means_nothing_to_show(self):
        issue = {"issue": "内部观察：该动作风险可控", "user_tip": "", "severity": "info"}
        result = pf.finalize_result(_plan_with_sets()[0], [_check([issue])], 0)
        assert not any("风险可控" in w for w in result["warnings"])
        assert result["active_issues"] == [issue]

    def test_legacy_issue_without_user_tip_falls_back_scrubbed(self):
        issue = {"issue": "[规则引擎] 伤病：硬拉与腰椎间盘突出冲突（触发词: 腰），建议人工审核",
                 "severity": "danger"}
        result = pf.finalize_result(_plan_with_sets()[0], [_check([issue])], 0)
        assert result["warnings"][0] == "伤病：硬拉与腰椎间盘突出冲突"
        # 分类仍按原始标记分流，剥离只发生在交付载荷
        assert pf.classify_hold(result) == "injury"

    def test_internal_observation_never_reaches_user(self):
        """截图原句：没有行动信息的自言自语，任何一路都不上屏幕。"""
        issue = {"issue": "用户无伤病记录（injuries 为空），此两项为常规动作，风险可控。"
                          "仅提示：俯身接近水平时腰椎负荷较大", "severity": "info"}
        result = pf.finalize_result(_plan_with_sets()[0], [_check([issue])], 0)
        assert not any("无伤病记录" in w or "仅提示" in w for w in result["warnings"])

    def test_identical_tips_are_deduped(self):
        issue = {"issue": "x", "user_tip": "同一条结论", "severity": "info"}
        result = pf.finalize_result(_plan_with_sets()[0], [_check([issue, dict(issue)])], 0)
        assert result["warnings"].count("同一条结论") == 1


class TestDeterministicVolume:
    def test_session_over_cap_gives_day_anchored_cut_plan(self):
        plan, meta = _plan_with_sets()
        notices = pf.session_volume_notices(plan, meta)
        assert len(notices) == 1
        notice = notices[0]
        assert "第1天合计 23 组" in notice and "多 3 组" in notice
        # 先减孤立动作：弹力带下压 4→1 组，正好削掉 3 组
        assert "「弹力带下压」从 4 组减到 1 组" in notice
        assert "第2天" not in notice

    def test_session_at_cap_is_silent(self):
        plan, meta = _plan_with_sets()
        plan["days"] = plan["days"][1:]
        assert pf.session_volume_notices(plan, meta) == []

    def test_llm_volume_issue_is_dropped_for_deterministic_one(self):
        """23/21 矛盾屏幕的根因修复：训练量只认确定性计算这一份口径。"""
        plan, meta = _plan_with_sets()
        llm = {"issue": "合计 21 组，略超单次 20 组上限。→ 弹力带坐姿划船与俯身划船合并",
               "user_tip": "今天组数偏多，合并两个划船", "severity": "warning"}
        result = pf.finalize_result(plan, [_check([llm])], 0, exercise_meta=meta)
        assert not any("21 组" in w for w in result["warnings"])
        assert sum("合计 23 组" in w for w in result["warnings"]) == 1

    def test_weekly_muscle_over_cap_names_day_and_exercise(self):
        plan, meta = _plan_with_sets()
        # 腿部三天 9+9+8=26 组 > 25
        plan["days"] = [
            {"day": d, "focus": "腿", "exercises": [
                {"name": "哑铃深蹲", "sets": s, "reps": "8-12", "rest": "90s"}]}
            for d, s in ((1, 9), (3, 9), (5, 8))
        ]
        meta = {"哑铃深蹲": {"equipment": "哑铃", "exercise_type": "复合",
                            "target_muscles": ["股四头肌"]}}
        notices = pf.weekly_volume_notices(plan, meta)
        assert len(notices) == 1
        assert "一周「腿」合计 26 组" in notices[0]
        assert "第1天的「哑铃深蹲」减 1 组" in notices[0]

    def test_weekly_near_cap_is_silent(self):
        """截图里"24 组接近上限"那条属于噪音：没超就不提示。"""
        plan, meta = _plan_with_sets()
        plan["days"] = [
            {"day": d, "focus": "腿", "exercises": [
                {"name": "哑铃深蹲", "sets": s, "reps": "8-12", "rest": "90s"}]}
            for d, s in ((1, 8), (3, 8), (5, 8))
        ]
        meta = {"哑铃深蹲": {"equipment": "哑铃", "exercise_type": "复合",
                            "target_muscles": ["股四头肌"]}}
        assert pf.weekly_volume_notices(plan, meta) == []

    def test_weekly_skipped_without_library_meta(self):
        plan, _ = _plan_with_sets()
        assert pf.weekly_volume_notices(plan, None) == []


class TestDeterministicEquipment:
    def test_missing_equipment_names_exercises_and_two_ways_out(self):
        plan, meta = _plan_with_sets()
        meta["哑铃卧推"]["equipment"] = "杠铃"
        notices = pf.equipment_notices(
            plan, {"available_equipment": ["哑铃", "自重"], "equipment_confirmed": True}, meta)
        assert len(notices) == 1
        assert "「哑铃卧推」需要杠铃" in notices[0]
        assert "编辑资料" in notices[0] and "重新生成" in notices[0]

    def test_owned_or_compound_equipment_is_silent(self):
        plan, meta = _plan_with_sets()
        meta["哑铃卧推"]["equipment"] = "绳索或弹力带"
        assert pf.equipment_notices(plan, {"available_equipment": ["哑铃", "弹力带"]}, meta) == []

    def test_empty_profile_equipment_does_not_accuse(self):
        plan, meta = _plan_with_sets()
        meta["哑铃卧推"]["equipment"] = "杠铃"
        assert pf.equipment_notices(plan, {}, meta) == []
        assert pf.equipment_notices(plan, None, meta) == []


class TestCompositionKeepsDeterministicMessages:
    def test_pruned_receipt_survives_finalize(self):
        plan, meta = _plan_with_sets()
        plan["warnings"] = ["「硬拉」与你的伤病冲突，已从计划中移除"]
        result = pf.finalize_result(plan, [_check()], 0, exercise_meta=meta)
        assert "「硬拉」与你的伤病冲突，已从计划中移除" in result["warnings"]

    def test_cautions_and_unknown_exercise_raw_text_kept(self):
        plan, meta = _plan_with_sets()
        check = _check(review_cautions=["[调整] 「肩活动度不好」不算禁忌；建议降低幅度"])
        result = pf.finalize_result(plan, [check], 0, known_exercise_names={"哑铃卧推"},
                                    exercise_meta=meta)
        assert any(w.startswith("[调整]") for w in result["warnings"])
        assert any("不在动作库" in w for w in result["warnings"])


class TestPromptContract:
    def test_fact_checker_prompt_carries_two_text_contract(self):
        assert "user_tip" in FACTCHECKER_SYSTEM
        assert "你不要输出这两类 issue" in FACTCHECKER_SYSTEM
        assert "不要输出 issue" in FACTCHECKER_SYSTEM
        assert "空字符串" in FACTCHECKER_SYSTEM

    def test_diet_checker_prompt_carries_two_text_contract(self):
        assert "user_tip" in DIET_CHECKER_SYSTEM
        assert "空字符串" in DIET_CHECKER_SYSTEM


class TestDietMirror:
    def _diet_plan(self):
        return {"plan_name": "增肌饮食计划", "goal": "增肌", "days": [
            {"day_type": "训练日", "meals": [{"meal": "早餐", "foods": [
                {"name": "燕麦粥（煮）", "grams": 250, "kcal": 170, "protein_g": 6.0,
                 "fat_g": 3.5, "carbs_g": 30.0}]}]}]}

    def test_diet_warnings_use_user_tip(self):
        issue = {"issue": "用户自述进食困扰，内部备注：关注极端做法倾向",
                 "user_tip": "你提到最近吃饭压力大，这份计划不设热量缺口，先规律吃三餐",
                 "severity": "warning"}
        result = df.finalize_diet_result(self._diet_plan(), [_check([issue])], 0,
                                         expected_goal="增肌")
        assert result["warnings"] == [issue["user_tip"]]

    def test_diet_empty_tip_drops_issue(self):
        issue = {"issue": "内部观察：无过敏冲突", "user_tip": "", "severity": "info"}
        result = df.finalize_diet_result(self._diet_plan(), [_check([issue])], 0,
                                         expected_goal="增肌")
        assert result["warnings"] == []