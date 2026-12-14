# IRON MIND 按钮导航 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development when executing this plan in a separate session.

**Goal:** 把主导航改为七个同级按钮，应用中的文字操作不用下划线。

**Architecture:** 保留原生 HTML、CSS 与既有 `activateTab()`。只调整一级导航布局、紧凑次级按钮和相关说明。

**Tech Stack:** HTML / CSS / 原生 JavaScript / pytest

## 约束

- 保留七项入口的名称、顺序、面板关联和键盘操作。饮食子导航、业务行为、教练素材不变。
- 桌面一行，中窄屏换成两行；无横向滚动，按钮高至少 44px。使用现有浅橙选中、深橙文字及焦点描边。
- 真链接保留链接语义，工作台的文字操作复用无下划线的小按钮。未获授权不提交、不推送。

---

### 任务：替换导航并验证操作

- [ ] 改写 `tests/test_workbench_flow.py` 导航契约：直接从 tablist 取七个 `button[@role="tab"]`，核对现有顺序、面板 ID、唯一初始选中和 tab 可达性；加禁止可见下划线声明的检查。先跑并确认旧版失败。
- [ ] `app/static/index.html` 移除三个 `.nav-group` 包裹，只留下原七个 tab 按钮；主导航用等宽 CSS grid（宽屏 7 列，窄屏 4 列），用浅色底和边框统一未选中态，沿用 `.tab-btn.active`。把 `.link-btn` 替换为 `.btn-action`，定义底色、描边、hover 及无下划线样式；扩展既有焦点规则到链接。
- [ ] 更新 `README.md` 中已取消的分组说法，清楚标记仍为旧导航的截图。
- [ ] 重跑工作台、网页、饮食、器械和教练体积契约；在本地隔离浏览器复核桌面与手机的按钮高度、首屏可见性、点击、方向键和紧凑按钮样式。
