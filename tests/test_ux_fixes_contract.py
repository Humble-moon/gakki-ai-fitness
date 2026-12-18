"""体验修复批次的全局契约（计划等待出口 / 刷新恢复 / 食物补全接线）。

不属于饮食块也不属于训练块的改动落在这里，避免与在途改动的
test_web_frontend_contract.py 抢锚点。契约读源文件，行为正确性由
浏览器实测与接口测试覆盖。
"""
import re
from pathlib import Path

HTML = Path("app/static/index.html").read_text(encoding="utf-8")


def _fn_body(name):
    start = re.search(rf"^(?:async )?function {re.escape(name)}\(", HTML, re.M)
    assert start, f"找不到函数 {name}"
    nxt = re.search(r"^(?:async )?function ", HTML[start.end():], re.M)
    end = start.end() + nxt.start() if nxt else len(HTML)
    return HTML[start.start():end]


class TestPlanWaitExit:
    """47 秒的生成等待必须有出口：取消按钮 + 120 秒硬超时。"""

    def test_cancel_button_exists_and_wired(self):
        assert 'id="btn-cancel-plan"' in HTML
        assert "onclick=\"cancelPlanGeneration()\"" in HTML
        assert "activeRequests.plan?.abort();" in _fn_body("cancelPlanGeneration")

    def test_cancel_visible_only_while_loading(self):
        assert "cancel: 'btn-cancel-plan'" in HTML
        fn = _fn_body("setRequestState")
        assert "cancelBtn.hidden = !isLoading;" in fn

    def test_hard_timeout_120s_with_distinct_message(self):
        fn = _fn_body("generatePlan")
        assert "}, 120000);" in fn
        assert "timedOut = true; controller.abort();" in fn
        assert "等待已超过 120 秒" in fn
        assert "已停止等待。档案与要求都还在" in fn
        assert "window.clearTimeout(timeoutId);" in fn


class TestRefreshRestoresPlan:
    """刷新后不该对着空态失忆：最近一份已保存计划安静落回结果区。"""

    def test_restore_only_when_welcome_present(self):
        fn = _fn_body("restoreLatestPlanOnWelcome")
        assert fn.count(".welcome-area") >= 2  # 进门前与落位前各查一次
        assert "limit=1" in fn
        assert "renderPlanResult(area, plan)" in fn
        assert "showPlanSaveBarHidden()" in fn
        assert "activateTab" not in fn and "scrollIntoView" not in fn
        assert "最近保存 · " in fn

    def test_restore_runs_after_identity_and_migration(self):
        assert "migrateLocalHistory().then(() => {" in HTML
        init = HTML[HTML.index("migrateLocalHistory().then(() => {"):]
        init = init[:init.index("});")]
        assert "loadSavedPlans();" in init
        assert "restoreLatestPlanOnWelcome();" in init


class TestFoodAutocomplete:
    """食物名靠记忆拼写必然出错：目录补全 + 最近吃过 + 出错行标红。"""

    def test_datalist_wired_to_name_input(self):
        assert '<datalist id="diet-food-options"></datalist>' in HTML
        assert "name.setAttribute('list', 'diet-food-options');" in _fn_body("addDietFoodRow")

    def test_catalog_fetched_once_and_degrades(self):
        fn = _fn_body("ensureDietFoodCatalog")
        assert "/api/diet-foods" in fn
        assert "if (dietFoodCatalog) return dietFoodCatalog;" in fn
        assert "return null;" in fn  # 拉不到退回手填，不拦记录
        assert "ensureDietFoodCatalog();" in _fn_body("initDietTab")
        assert "ensureDietFoodCatalog();" in _fn_body("openDietDrawer")

    def test_recent_chips_from_history(self):
        assert 'id="diet-recent-foods"' in HTML
        collect = _fn_body("collectDietRecentFoods")
        assert "slice(0, 6)" in collect
        assert "collectDietRecentFoods(logs);" in _fn_body("loadDietLogHistory")
        render = _fn_body("renderDietRecentChips")
        assert "addDietFoodRow({ name: item.name, grams: item.grams || '' })" in render
        assert "renderDietRecentChips();" in _fn_body("openDietDrawer")

    def test_server_row_error_highlighted(self):
        post = _fn_body("postDietLog")
        assert "err.foodIndex = data?.error?.food_index;" in post
        hl = _fn_body("highlightDietRowError")
        assert "Number.isInteger(err?.foodIndex)" in hl
        assert "classList.add('is-invalid')" in hl
        assert "highlightDietRowError(e);" in _fn_body("submitDietLog")
        assert ".diet-log-food-row.is-invalid .diet-custom-toggle" in HTML


class TestMinorObservations:
    """次要观察批量修复：原生弹窗清零／焦点圈／进度条合成器化／可读文案。"""

    def test_no_native_confirm_left(self):
        assert "window.confirm" not in HTML
        fn = _fn_body("showConfirmDialog")
        assert "role', 'alertdialog'" in fn
        assert "Escape" in fn
        assert "cancel.focus();" in fn
        assert "e.target === backdrop" in fn
        for caller in ("discardWorkoutDraft", "copyLogToToday", "clearMemory", "openWorkout"):
            assert "showConfirmDialog" in _fn_body(caller), caller

    def test_focus_trapped_and_background_inert(self):
        assert "function trapOverlayFocus(" in HTML
        assert "trapOverlayFocus(overlay)" in _fn_body("openWorkout")
        assert "workoutState.releaseFocusTrap?.();" in _fn_body("closeWorkout")
        assert "setAttribute('inert', '')" in _fn_body("openWorkout")
        assert "removeAttribute('inert')" in _fn_body("closeWorkout")
        assert "dietDrawerFocusTrap = trapOverlayFocus(drawer);" in _fn_body("openDietDrawer")
        assert "dietDrawerFocusTrap?.();" in _fn_body("closeDietDrawer")

    def test_progress_bar_runs_on_compositor(self):
        assert "transition: width" not in HTML
        assert "transform: scaleX(0);" in HTML
        assert "barFill.style.transform = `scaleX(" in _fn_body("updateWorkoutProgress")

    def test_workout_inputs_have_names(self):
        fn = _fn_body("buildWorkoutSetRow")
        assert "组重量（公斤）" in fn and "组次数" in fn

    def test_start_button_quiet_secondary(self):
        # 高端化定稿：每屏只留一个主 CTA，日卡入口降次级（白底橙字 5.18 过 AA）。
        # 覆盖 12-14 早间同色决策；入口与业务逻辑保留。
        block = HTML[HTML.index(".plan-start-btn {"):HTML.index(".plan-start-btn:hover")]
        assert "background: var(--bg-elevated);" in block
        assert "color: var(--accent-ink);" in block
        assert "font-size: 16px;" in block

    def test_decorative_marks_hidden_from_readers(self):
        assert '<div class="ec-mark">' not in HTML
        assert "markNode.setAttribute('aria-hidden', 'true');" in _fn_body("composedEmpty")

    def test_heading_level_and_plain_labels(self):
        assert 'Ready to Forge' not in HTML  # 装饰英文随高端化定稿移除
        assert 'Motion Inspector' not in HTML
        assert '<h2 id="plan-desk-title">' in HTML
        assert "${exercises.length} 个动作" in HTML
        assert "} EX`" not in HTML
        assert "完成训练」会自动记录到这里" in HTML

    def test_sources_deduped_and_readable(self):
        fn = _fn_body("renderSourceList")
        assert "seen.has(key)" in fn
        assert "readableSourceTitle(source)" in fn
        title = _fn_body("readableSourceTitle")
        assert "replace(/^\\d+[-_]/, '')" in title

    def test_diet_result_anchor_chips(self):
        fn = _fn_body("renderDietResult")
        assert "diet-anchor-chips" in fn
        assert "role', 'navigation'" in fn
        assert "prefers-reduced-motion: reduce" in fn
        assert "'instant' : 'smooth'" in fn

    def test_smallest_fonts_raised(self):
        assert re.search(r"\.coach-byline \{ color: var\(--text-secondary\); font-size: 14px;", HTML)


class TestMemoryPanelReadable:
    """记忆面板不能把原始字段名和整份 JSON 甩给用户看。"""

    def test_diet_preferences_has_label_and_readable_fields(self):
        # 饮食偏好是后端会写入的第五个用户填写键，漏配标签就会裸奔键名＋JSON。
        assert "diet_preferences: '饮食偏好'" in HTML
        for field in ("allergies: '过敏'", "health: '健康状况'",
                      "diseases: '疾病'", "avoid_foods: '忌口'"):
            assert field in HTML, f"饮食偏好字段 {field} 应有中文标签"


class TestProfileOverlayUsable:
    """个人中心浮层不能裁掉自己的关闭按钮与底部行。"""

    def test_profile_sheet_uses_card_radius_not_capsule(self):
        # 999px 在高浮层上被等比压成巨椭圆：右上 × 与底部行落进裁掉角里，
        # 用户报「显示不全并且没有返回的按钮」。
        start = HTML.index(".profile-sheet {")
        block = HTML[start:HTML.index("}", start)]
        assert "border-radius: var(--radius-md)" in block
        assert not re.search(r"border-radius:\s*999px", block)


class TestSaveJumpButtonBlock:
    """「已存入·去看看」必须是看得见的按钮块，不是会被忽略的文字链接。"""

    def test_save_jump_uses_secondary_block_button(self):
        # 计划成功后的渲染在 streamFrom（generatePlan 委托流式处理）。
        fn = _fn_body("streamFrom")
        assert "el('button', 'plan-start-btn', '已存入「我的计划」 · 去看看')" in fn


class TestEditConditionsVisibleResponse:
    """「修改条件」点下去必须有可见响应：展开／定位／聚焦圈，不能静默 focus。"""

    def test_edit_conditions_opens_scrolls_and_focuses(self):
        fn = _fn_body("editPlanConditions")
        assert "toggleProfileEditor(toggle)" in fn
        assert "scrollIntoView" in fn
        assert "focus({ preventScroll: true })" in fn

    def test_edit_conditions_flashes_profile_once(self):
        # 只 focus 单个输入框提示太弱（用户曾报「无响应」），整组档案一次性高光；
        # 必须有限次数，且重播走 remove+回流，不留常驻动画。
        assert ".profile-editor.is-flash { animation: ed-flash 1s 1; }" in HTML
        assert "@keyframes ed-flash { from { background: rgba(var(--accent-rgb), .10); } }" in HTML
        fn = _fn_body("editPlanConditions")
        assert "classList.remove('is-flash')" in fn
        assert "classList.add('is-flash')" in fn