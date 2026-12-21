"""核心用户流程 UI 自动化（Playwright，桌面＋移动双视口，隔离实例 8511）。

流程：游客门 → 生成计划(mock) → 自动存入提示 → 已保存列表 → 查看 →
⋯菜单删除（自定义确认弹窗）→ 训练进展 → 饮食页。收集 console/pageerror。
解释器：.tmpfiles/pwshot/venv/bin/python（含 playwright）。
用法：<pw-venv>/bin/python tests/perf/ui_flow.py --out reports/perf/metrics_ui.json
"""
import argparse
import json
import time

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8511"
CHROME = ("/Users/mt/Library/Caches/ms-playwright/chromium_headless_shell-1243/"
          "chrome-headless-shell-mac-arm64/chrome-headless-shell")
VIEWPORTS = {"desktop": (1280, 800), "mobile": (375, 812)}


def flow(page, vp, shots):
    steps = []
    errors = []
    page.on("console", lambda m: errors.append(m.text[:200])
            if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))

    def step(name, fn):
        t0 = time.monotonic()
        try:
            fn()
            ok = True
        except Exception as e:
            ok = False
            errors.append(f"{name}: {str(e)[:160]}")
        steps.append({"step": name, "ok": ok,
                      "ms": round((time.monotonic() - t0) * 1000, 1)})

    step("goto", lambda: page.goto(BASE, wait_until="domcontentloaded"))
    step("guest_gate", lambda: page.click("#gate-guest", timeout=15000))
    step("generate", lambda: page.click("#btn-generate", timeout=15000))
    step("plan_rendered", lambda: page.wait_for_selector(
        ".plan-day-column", timeout=60000))
    step("autosave_bar", lambda: page.wait_for_selector(
        ".plan-save-bar", timeout=15000))
    page.screenshot(path=f"{shots}/ui-{vp}-plan.png")
    step("saved_tab", lambda: page.click("#tab-saved"))
    step("saved_row", lambda: page.wait_for_selector(
        ".saved-plan-row", timeout=15000))
    step("open_saved", lambda: page.click(".saved-plan-row .saved-open"))
    step("opened_title", lambda: page.wait_for_selector(
        "#plan-result .plan-title", timeout=15000))
    step("saved_tab_again", lambda: page.click("#tab-saved"))
    # 列表异步重渲染会替换 details 节点；等渲染落定再开菜单
    step("settle", lambda: page.wait_for_timeout(800))
    step("menu_open", lambda: page.click(".saved-plan-row .row-menu > summary"))
    step("delete_arm", lambda: page.click(".row-menu-item.danger"))
    # 两步内联确认：同一按钮第二次点击才真删（confirmableDelete）
    step("delete_confirm", lambda: page.click(".row-menu-item.danger"))
    step("row_gone", lambda: page.wait_for_selector(
        ".saved-plan-row", state="detached", timeout=15000))
    step("progress_tab", lambda: page.click("#tab-progress"))
    step("progress_loaded", lambda: page.wait_for_selector(
        "#memory-list, .stats-grid, #training-stats", timeout=15000))
    step("diet_tab", lambda: page.click("#tab-diet"))
    step("diet_loaded", lambda: page.wait_for_selector(
        ".diet-subtabs, #diet-today-kcal", timeout=15000))
    page.screenshot(path=f"{shots}/ui-{vp}-diet.png")
    return {"viewport": vp, "steps": steps, "console_errors": errors[:10],
            "all_ok": all(s["ok"] for s in steps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/perf/metrics_ui.json")
    ap.add_argument("--shots", default="reports/perf")
    args = ap.parse_args()
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=CHROME)
        for vp, (w, h) in VIEWPORTS.items():
            ctx = browser.new_context(viewport={"width": w, "height": h})
            page = ctx.new_page()
            results.append(flow(page, vp, args.shots))
            ctx.close()
        browser.close()
    with open(args.out, "w") as f:
        json.dump({"base": BASE, "flows": results}, f, ensure_ascii=False, indent=1)
    for r in results:
        print(r["viewport"], "all_ok:", r["all_ok"],
              "errors:", len(r["console_errors"]), flush=True)


if __name__ == "__main__":
    main()