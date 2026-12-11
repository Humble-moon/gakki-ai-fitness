"""教练小人前端契约：源文本切片断言（沿用项目契约范式）。

教练包懒加载裁决（2026-12-11）：SVG/状态机/台词在 app/static/coach.js，
load 后 fetch＋textContent 注入（非 <script src= 标签）；index.html 只留
挂载槽、空桩（防早发挂钩 ReferenceError）与占位尺寸。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
COACH = (ROOT / "app" / "static" / "coach.js").read_text(encoding="utf-8")
CSS = COACH.split("/* ═══ COACH CHARACTERS ═══ */")[1].split("`")[0]
JS = COACH.split("// ═══ COACH CHARACTERS ═══")[1]


def test_coach_block_no_innerhtml_no_prompt():
    assert "innerHTML" not in JS and "prompt(" not in JS and ".sr-only" not in JS


def test_seven_states_have_css():
    for state in ("idle", "thinking", "talking", "happy", "concerned", "celebrate", "wave"):
        assert f'[data-state="{state}"]' in CSS


def test_thirteen_layers_present():
    for layer in ("c-body", "c-arm-l", "c-arm-r", "c-head", "c-hair", "c-band",
                  "c-eyes", "c-lids", "c-brows", "c-mouth", "c-blush", "c-neck",
                  "c-prop", "c-symbol"):
        assert layer in JS


def test_three_coaches_configured():
    for cid in ("tie", "man", "zhi"):
        assert re.search(rf"\b{cid}:\s*{{", JS)


def test_reduced_motion_fallback():
    assert "prefers-reduced-motion" in CSS


def test_sse_count_unchanged():
    assert HTML.count("consumeSse(") == 4
    assert "consumeSse(" not in COACH


def test_no_external_script():
    assert "<script src=" not in HTML
    assert "<script src=" not in COACH


def test_lazy_loader_and_stubs():
    assert "fetch('/static/coach.js')" in HTML
    assert "addEventListener('load'" in HTML
    assert "var coachHandles = [];" in HTML
    assert "function coachReact() {}" in HTML
    assert "s.textContent = code;" in HTML


def test_lines_six_buckets_per_coach():
    lines_src = JS.split("const COACH_LINES")[1].split("\n};")[0]
    for cid in ("tie", "man", "zhi"):
        block = lines_src.split(cid + ": {")[1].split("\n  },")[0]
        for key in ("idle_click", "thinking", "success", "blocked", "rest_end", "undo"):
            assert key + ":" in block


def test_no_jargon_in_lines():
    lines = JS.split("const COACH_LINES")[1].split("};")[0]
    for bad in ("API", "SSE", "LLM", "模型", "接口", "字段", "版本", "错误码", "JSON"):
        assert bad not in lines


def test_bubble_hidden_from_at():
    assert "aria-hidden" in JS.split("function showCoachBubble")[1].split("function ")[0]


def test_load_injection():
    assert "injectCoaches();" in JS


def test_click_hit_min44():
    assert "min-width: 44px" in CSS and "min-height: 44px" in CSS
    assert "[data-coach] { display: inline-block; min-width: 44px; min-height: 44px; }" in HTML


def test_seven_static_mounts():
    mounts = re.findall(r'data-coach="(tie|man|zhi)"', HTML)
    assert len(mounts) >= 7


def test_qa_turn_mount_in_js():
    assert "data-coach" in JS and "zhi" in JS


def test_hooks_present():
    for fn in ("askQuestion", "generatePlan", "generateDietPlan"):
        body = HTML.split("function " + fn)[1].split("\nfunction ")[0]
        assert "coachReact" in body or "coachTalk" in body or "setCoachState" in body


def test_workout_and_diet_hooks():
    for fn in ("toggleWorkoutSet", "stopWorkoutRest", "finishWorkout", "submitDietLog", "showDietOverwriteBar"):
        body = HTML.split("function " + fn)[1].split("\nfunction ")[0]
        assert "coachReact" in body or "setCoachState" in body


def test_talking_transition_on_first_chunk():
    assert "function coachTalk(handle)" in JS
    assert "if (handle.state !== 'talking') setCoachState(handle, 'talking');" in JS
    assert "coachTalk(coachHandles.find" in HTML


def test_corner_bubble_not_clipped():
    assert ".coach-corner .coach-bubble { bottom: auto; top: calc(100% + 6px); }" in CSS


def test_gzip_budget():
    import subprocess
    out = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), "-c",
         "import gzip,sys; sys.path.insert(0,'.'); from app.server import _stripped_index; "
         "html,_etag=_stripped_index(); print(len(gzip.compress(html.encode('utf-8'), 9)))"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    assert int(out.stdout.strip()) <= 124604
    assert len(__import__("gzip").compress(COACH.encode("utf-8"), 9)) <= 7168