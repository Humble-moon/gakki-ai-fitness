"""前端首屏性能指标（CDP 实测，Lighthouse 不可用时的等价替代，见 assumptions D5）。

移动端 375×812 + CPU 4x 节流；桌面 1280×800 不节流。
指标：LCP / CLS / TBT（longtask 超 50ms 部分累加）/ FCP / DCL / load /
传输字节（navigation + 全部 resource encodedBodySize）/ 请求数。
解释器：.tmpfiles/pwshot/venv/bin/python。
"""
import argparse
import json

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8511"
CHROME = ("/Users/mt/Library/Caches/ms-playwright/chromium_headless_shell-1243/"
          "chrome-headless-shell-mac-arm64/chrome-headless-shell")

OBSERVERS = """
window.__perf = {lcp: 0, cls: 0, tbt: 0, fcp: 0};
new PerformanceObserver(l => {
  const e = l.getEntries(); window.__perf.lcp = e[e.length-1].startTime;
}).observe({type: 'largest-contentful-paint', buffered: true});
new PerformanceObserver(l => {
  for (const e of l.getEntries()) if (!e.hadRecentInput) window.__perf.cls += e.value;
}).observe({type: 'layout-shift', buffered: true});
new PerformanceObserver(l => {
  for (const e of l.getEntries()) window.__perf.tbt += Math.max(0, e.duration - 50);
}).observe({type: 'longtask', buffered: true});
new PerformanceObserver(l => {
  for (const e of l.getEntries()) if (e.name === 'first-contentful-paint')
    window.__perf.fcp = e.startTime;
}).observe({type: 'paint', buffered: true});
"""


def measure(p, vp, w, h, throttle):
    browser = p.chromium.launch(headless=True, executable_path=CHROME)
    ctx = browser.new_context(viewport={"width": w, "height": h})
    page = ctx.new_page()
    cdp = ctx.new_cdp_session(page)
    cdp.send("Performance.enable")
    if throttle > 1:
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": throttle})
    page.add_init_script(OBSERVERS)
    page.goto(BASE, wait_until="load")
    page.click("#gate-guest")
    page.wait_for_timeout(2500)
    perf = page.evaluate("window.__perf")
    timing = page.evaluate("""(() => {
      const n = performance.getEntriesByType('navigation')[0];
      const res = performance.getEntriesByType('resource');
      const bytes = n.encodedBodySize + res.reduce((s,r)=>s+r.encodedBodySize,0);
      return {dcl: n.domContentLoadedEventEnd, load: n.loadEventEnd,
              transfer_bytes: bytes, requests: res.length + 1,
              index_bytes: n.encodedBodySize,
              css_bytes: res.filter(r=>r.name.endsWith('.css'))
                            .reduce((s,r)=>s+r.encodedBodySize,0)};
    })()""")
    browser.close()
    return {"viewport": vp, "cpu_throttle": throttle,
            "lcp_ms": round(perf["lcp"], 1), "cls": round(perf["cls"], 4),
            "tbt_ms": round(perf["tbt"], 1), "fcp_ms": round(perf["fcp"], 1),
            **{k: round(v, 1) if isinstance(v, float) else v
               for k, v in timing.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/perf/metrics_frontend.json")
    args = ap.parse_args()
    with sync_playwright() as p:
        rows = [measure(p, "mobile", 375, 812, 4), measure(p, "desktop", 1280, 800, 1)]
    with open(args.out, "w") as f:
        json.dump({"base": BASE, "runs": rows}, f, ensure_ascii=False, indent=1)
    for r in rows:
        print(r["viewport"], "LCP", r["lcp_ms"], "CLS", r["cls"], "TBT", r["tbt_ms"],
              "transfer", r["transfer_bytes"], flush=True)


if __name__ == "__main__":
    main()