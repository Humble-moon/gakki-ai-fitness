"""器械清单确认契约：系统不得把「按场景推的清单」当成用户的事实。

源自 2026-12-11 用户第二轮投诉：面板断言"用户器械清单只有哑铃、自重、弹力带"，
但用户从未填过器械清单——那是 getProfile 从训练场景（默认居家）偷偷推的。
用户看到一屏"自己被代表"的事实，不知道从何而来。

锁住的口径：
① 档案带 equipment_confirmed；未确认时一切器械提示假设口吻（"如果你没有…"），
   确认后才可以按清单断言缺件；
② 模型没给 user_tip 的回落路也不许投审计原文：器械类合成教练口吻结论
   （受控词表提取器械名词），其余把第三人称"用户"换成"你"；
③ 前端器械清单可见可勾选：勾选即确认；场景变化只刷新未确认的推断；
④ 提示词把确认状态传给审查器，并禁止未确认时断言用户有什么/没什么。
"""

import re
from pathlib import Path

from src.core import plan_finalization as pf
from src.llm.prompts.fact_checker import (
    FACTCHECKER_SYSTEM, build_fact_checker_messages,
)
from src.models.schemas import UserProfileInput

INDEX = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"


def _plan():
    return {"days": [{"day": 1, "focus": "胸", "exercises": [
        {"name": "上斜哑铃卧推", "sets": 4, "reps": "8-12", "rest": "90s"}]}]}


META = {"上斜哑铃卧推": {"equipment": "凳", "exercise_type": "复合",
                        "target_muscles": ["胸大肌"]}}


class TestConfirmedTone:
    def test_unconfirmed_equipment_notice_is_conditional(self):
        notices = pf.equipment_notices(_plan(), {"available_equipment": ["哑铃"]}, META)
        assert len(notices) == 1
        assert "如果你家里没有" in notices[0]
        assert "你的器械清单里没有" not in notices[0]

    def test_confirmed_equipment_notice_may_assert(self):
        notices = pf.equipment_notices(
            _plan(), {"available_equipment": ["哑铃"], "equipment_confirmed": True}, META)
        assert "你的器械清单里没有" in notices[0]

    def test_fallback_equipment_issue_conditional_when_unconfirmed(self):
        issue = {"exercise": "上斜哑铃卧推",
                 "issue": "这三个动作都需要可调训练凳，但用户器械清单只有哑铃、自重、弹力带",
                 "severity": "warning"}
        tip = pf.user_facing_issue_text(issue, {"equipment_confirmed": False})
        assert "如果你家里没有" in tip
        assert "训练凳" in tip and "上斜哑铃卧推" in tip
        assert "用户" not in tip

    def test_fallback_equipment_issue_asserts_only_when_confirmed(self):
        issue = {"exercise": "上斜哑铃卧推",
                 "issue": "需要可调训练凳，器械清单未列出", "severity": "warning"}
        tip = pf.user_facing_issue_text(issue, {"equipment_confirmed": True})
        assert "你的器械清单里没有" in tip

    def test_fallback_non_equipment_issue_swaps_third_person(self):
        issue = {"issue": "用户有下背伤史，建议改为高脚杯深蹲", "severity": "warning"}
        tip = pf.user_facing_issue_text(issue)
        assert tip == "你有下背伤史，建议改为高脚杯深蹲"

    def test_user_tip_still_wins_and_internal_observation_still_dropped(self):
        assert pf.user_facing_issue_text(
            {"issue": "x", "user_tip": "最终答案"}) == "最终答案"
        assert pf.user_facing_issue_text(
            {"issue": "用户无伤病记录，风险可控，仅提示"}) is None


class TestSchemaAndPrompt:
    def test_profile_schema_carries_confirmation_flag(self):
        assert UserProfileInput.model_fields["equipment_confirmed"].default is False
        p = UserProfileInput(height=180, weight=80, training_years=1, goal="增肌",
                             days_per_week=4, equipment_confirmed=True)
        assert p.equipment_confirmed is True

    def test_plan_request_carries_confirmation_flag(self):
        from app.server import PlanRequest
        assert "equipment_confirmed" in PlanRequest.model_fields

    def test_prompt_forbids_asserting_unconfirmed_equipment(self):
        assert "未确认" in FACTCHECKER_SYSTEM
        assert "如果你家里没有训练凳" in FACTCHECKER_SYSTEM
        assert "没有资格断言用户有什么/没什么" in FACTCHECKER_SYSTEM

    def test_messages_carry_confirmation_state(self):
        msgs = build_fact_checker_messages(_plan(), {"equipment_confirmed": False})
        assert "未确认" in msgs[1]["content"]
        msgs = build_fact_checker_messages(_plan(), {"equipment_confirmed": True})
        assert "已确认" in msgs[1]["content"]


class TestFrontendContract:
    @classmethod
    def setup_class(cls):
        cls.html = INDEX.read_text(encoding="utf-8")

    def test_equipment_field_visible_and_editable(self):
        assert 'id="equipment-tags"' in self.html
        assert 'data-for="equipment-tags" data-multi="1"' in self.html
        assert 'id="equipment-hint"' in self.html

    def test_getProfile_sends_confirmed_list_not_scene_inference(self):
        m = re.search(r"function getProfile\(\) \{.*?\n\}", self.html, re.S)
        body = m.group(0)
        assert "getTags('equipment-tags')" in body
        assert "equipment_confirmed: equipmentConfirmed" in body
        assert "SCENE_EQUIPMENT[s]" not in body

    def test_checking_equipment_marks_confirmed(self):
        assert "if (sel.dataset.for === 'equipment-tags') markEquipmentConfirmed();" in self.html

    def test_scene_change_only_refreshes_unconfirmed_list(self):
        assert "if (!equipmentConfirmed) syncEquipmentFromScenes();" in self.html

    def test_backfill_restores_confirmation_state(self):
        assert "equipmentConfirmed = !!profile.equipment_confirmed;" in self.html

    def test_notice_hint_no_longer_asserts_missing_equipment(self):
        assert "这些动作有器械要求，对照你的实际情况看" in self.html
        assert "计划里的动作需要你没有的器械" not in self.html