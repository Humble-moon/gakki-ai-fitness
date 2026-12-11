"""计划质量的确定性修复 —— 交付前修掉，而不是交付后印出来自我批评。

实测缺陷（用户截图）：计划交付的同时附「脂肪偏低／补充剂占比偏高／加餐水果
份量过小／碳水差异过小」一类审查 warning，等于一边给计划一边说计划不对。
根因是审查 warning 被当展示文案、而质量缺陷没有修复回路。

职责划分：**审查只 gate 安全（danger）与置信度；计划质量由本模块在交付前
确定性修复**；展示给用户的 warning 只来自确定性层（用户上下文提醒／护栏／
替换与修正披露）。修复手段只用食物库内、禁忌已滤除的候选，数字修完重算。
"""

from __future__ import annotations

import math

from src.agents import diet_writer
from src.core import diet_safety
from src.rag import food_catalog

SUPPLEMENT_CAP = 0.30        # 补充剂蛋白占全天蛋白上限（审查口径 40% 更严一档）
SNACK_FRUIT_MIN_G = 100.0    # 加餐水果下限（审查建议 100–150g）
SNACK_FRUIT_MAX_G = 150.0
FAT_SOURCE_MIN_PER100 = 40.0  # 补脂肪候选的每 100g 脂肪门槛
FAT_TOPUP_MAX_G = 40.0       # 单次日补脂肪来源克数上限（坚果一类热量密集）


def _is_supplement(name: str) -> bool:
    return any(k in (name or "") for k in ("蛋白粉", "乳清", "增肌粉"))


def _conflict_free(entry: dict, prefs: dict) -> bool:
    return not diet_safety.check_food_conflicts([{"name": entry["name"], "grams": 1}], prefs)


def _day_protein(day: dict) -> float:
    return sum(f.get("protein_g") or 0 for m in day.get("meals") or []
               for f in m.get("foods") or [])


def _day_fat(day: dict) -> float:
    return sum(f.get("fat_g") or 0 for m in day.get("meals") or []
               for f in m.get("foods") or [])


def _repair_supplement(plan: dict, kept: list[dict], prefs: dict,
                       fixes: list[str]) -> dict:
    """补充剂蛋白占比超帽：削粉克数＋同餐补天然蛋白，占比压回帽内。"""
    candidates = [e for e in kept
                  if e.get("category") == "蛋白" and not _is_supplement(e["name"])
                  and (e.get("protein_g") or 0) >= 15 and _conflict_free(e, prefs)]
    whole = next((e for e in candidates
                  if any(k in e["name"] for k in ("煮", "蒸", "煎"))),
                 candidates[0] if candidates else None)
    if whole is None:
        return plan
    for day in plan.get("days") or []:
        total = _day_protein(day)
        if total <= 0:
            continue
        supp = [f for m in day.get("meals") or [] for f in m.get("foods") or []
                if _is_supplement(f.get("name"))]
        supp_protein = sum(f.get("protein_g") or 0 for f in supp)
        if supp_protein <= SUPPLEMENT_CAP * total:
            continue
        # 内部按帽减 1pp 削：重算把蛋白舍入到 0.1g（30.45→30.5），精确贴帽
        # 会在舍入后微超；留吸收余量保证交付占比严格 ≤ 帽。
        excess = supp_protein - (SUPPLEMENT_CAP - 0.01) * total
        removed_protein = 0.0
        for f in supp:
            entry = food_catalog.get_food(f.get("name"))
            per100 = (entry or {}).get("protein_g") or 0
            if per100 <= 0:
                continue
            # 向上取整到 0.1g：四舍五入会让占比微超帽（实测 0.3005 > 0.30）
            cut_g = min(f.get("grams") or 0,
                        math.ceil((excess - removed_protein) * 100.0 / per100 * 10) / 10)
            if cut_g <= 0:
                continue
            f["grams"] = round((f.get("grams") or 0) - cut_g, 1)
            removed_protein += cut_g * per100 / 100.0
            if removed_protein >= excess:
                break
        # 削掉的蛋白用天然食物补回同餐，保持蛋白总量不塌。
        # 注意：此时 protein_g 字段尚未重算，必须用累计削掉量而非旧字段反推。
        if removed_protein > 0:
            per100 = whole.get("protein_g") or 1
            add_g = min(200.0, math.ceil(removed_protein * 100.0 / per100 * 10) / 10)
            target_meal = (day.get("meals") or [None])[0]
            if target_meal is not None:
                target_meal.setdefault("foods", []).append(
                    {"name": whole["name"], "grams": round(add_g, 1)})
                fixes.append(f"补充剂占比超 {int(SUPPLEMENT_CAP * 100)}%，"
                             f"削蛋白粉并以{whole['name']}补回蛋白")
    return plan


def _repair_snack_fruit(plan: dict, fixes: list[str]) -> dict:
    """加餐水果低于下限抬到下限（上限内），避免「营养贡献有限」的自我批评。"""
    for day in plan.get("days") or []:
        for meal in day.get("meals") or []:
            if meal.get("meal") != "加餐":
                continue
            for f in meal.get("foods") or []:
                entry = food_catalog.get_food(f.get("name"))
                if not entry or entry.get("category") != "水果":
                    continue
                grams = f.get("grams") or 0
                if 0 < grams < SNACK_FRUIT_MIN_G:
                    f["grams"] = SNACK_FRUIT_MIN_G
                    fixes.append(f"加餐{entry['name']}抬至 {int(SNACK_FRUIT_MIN_G)}g")
                elif grams > SNACK_FRUIT_MAX_G:
                    f["grams"] = SNACK_FRUIT_MAX_G
    return plan


def _repair_fat(plan: dict, kept: list[dict], prefs: dict,
                weight_kg: float, goal: str, fixes: list[str]) -> dict:
    """脂肪低于 g/kg 下限：加库内脂肪来源并**等热量削主食碳水**补到下限。

    净加克数会破坏热量预算（审查另一条口径），所以做置换而非净加；主食削幅
    限单食物 60%，避免把一餐主食削没。审查口径减脂 0.8–1.0 g/kg。
    """
    if not weight_kg:
        return plan
    floor = (0.8 if goal == "减脂" else 0.6) * float(weight_kg)
    source = next((e for e in kept
                   if e.get("category") == "脂肪"
                   and (e.get("fat_g") or 0) >= FAT_SOURCE_MIN_PER100
                   and _conflict_free(e, prefs)), None)
    staple = next((e for e in kept if e.get("category") == "主食"), None)
    if source is None:
        return plan
    for day in plan.get("days") or []:
        deficit = floor - _day_fat(day)
        if deficit <= 0:
            continue
        per100f = source.get("fat_g") or 1
        add_g = min(FAT_TOPUP_MAX_G, deficit * 100.0 / per100f)
        if add_g <= 0:
            continue
        kcal_add = add_g * (source.get("kcal_per_100g") or 0) / 100.0
        cut_done = 0.0
        if staple is not None and kcal_add > 0:
            per100k = staple.get("kcal_per_100g") or 1
            for meal in day.get("meals") or []:
                for f in meal.get("foods") or []:
                    if f.get("name") != staple["name"]:
                        continue
                    grams = f.get("grams") or 0
                    cut = min(grams, (kcal_add - cut_done) * 100.0 / per100k, grams * 0.6)
                    if cut <= 0:
                        continue
                    f["grams"] = round(grams - cut, 1)
                    cut_done += cut * per100k / 100.0
                    if cut_done >= kcal_add:
                        break
                if cut_done >= kcal_add:
                    break
        meals = day.get("meals") or []
        target_meal = next((m for m in meals if m.get("meal") == "午餐"),
                           meals[0] if meals else None)
        if target_meal is None:
            continue
        target_meal.setdefault("foods", []).append(
            {"name": source["name"], "grams": round(add_g, 1)})
        fixes.append(f"{day.get('day_type')}脂肪补至下限：加{source['name']} "
                     f"{round(add_g)}g、等热量削主食")
    return plan


def repair_plan_quality(plan: dict, prefs: dict, kept: list[dict],
                        weight_kg: float, goal: str) -> tuple[dict, list[str]]:
    """交付前质量修复入口：返回修后计划（已重算）与修正披露清单。"""
    fixes: list[str] = []
    plan = _repair_supplement(plan, kept, prefs, fixes)
    plan = _repair_snack_fruit(plan, fixes)
    plan = _repair_fat(plan, kept, prefs, weight_kg, goal, fixes)
    return diet_writer.recompute_nutrition(plan), fixes