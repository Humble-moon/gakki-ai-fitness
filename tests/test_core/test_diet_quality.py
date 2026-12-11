"""计划质量确定性修复测试：交付前修掉缺陷，而不是交付后印自我批评。

对照用户截图的四类自我批评（脂肪偏低／补充剂占比高／加餐水果小／碳水差小），
前三类在此钉修复回路；碳水差由 service 的自适应 swing 钉（见 test_diet_service）。
"""

from src.agents import diet_writer
from src.core import diet_quality as q
from src.core import diet_safety
from src.rag import food_catalog


def _kept(prefs=None):
    return diet_writer.filter_catalog_for_prefs(list(food_catalog.load_foods()), prefs or {})


def _day_fat(day):
    return sum(f.get("fat_g") or 0 for m in day["meals"] for f in m["foods"])


def _day_protein(day):
    return sum(f.get("protein_g") or 0 for m in day["meals"] for f in m["foods"])


class TestSupplementCap:
    def test_supplement_share_capped_and_protein_compensated(self):
        plan = diet_writer.recompute_nutrition({"days": [{"day_type": "训练日", "meals": [
            {"meal": "早餐", "foods": [{"name": "乳清蛋白粉", "grams": 90},
                                       {"name": "燕麦粥（煮）", "grams": 250}]},
            {"meal": "午餐", "foods": [{"name": "鸡胸肉（煮）", "grams": 100}]},
        ]}]})
        before = _day_protein(plan["days"][0])
        out, fixes = q.repair_plan_quality(plan, {}, _kept(), 70, "增肌")
        day = out["days"][0]
        total = _day_protein(day)
        supp = sum(f["protein_g"] for m in day["meals"] for f in m["foods"]
                   if q._is_supplement(f["name"]))
        assert supp <= q.SUPPLEMENT_CAP * total + 1e-6
        assert total >= before * 0.9  # 削粉后蛋白用天然食物补回，不塌
        assert fixes


class TestSnackFruit:
    def test_small_snack_fruit_raised_to_floor(self):
        plan = diet_writer.recompute_nutrition({"days": [{"day_type": "休息日", "meals": [
            {"meal": "加餐", "foods": [{"name": "苹果", "grams": 20}]},
        ]}]})
        out, fixes = q.repair_plan_quality(plan, {}, _kept(), 70, "增肌")
        grams = out["days"][0]["meals"][0]["foods"][0]["grams"]
        assert grams == q.SNACK_FRUIT_MIN_G
        assert fixes


class TestFatFloor:
    def test_fat_reached_by_isoenergetic_swap(self):
        plan = diet_writer.recompute_nutrition({"days": [{"day_type": "训练日", "meals": [
            {"meal": "早餐", "foods": [{"name": "燕麦粥（煮）", "grams": 250},
                                       {"name": "鸡蛋（煎）", "grams": 100}]},
            {"meal": "午餐", "foods": [{"name": "米饭（蒸）", "grams": 300},
                                       {"name": "鸡胸肉（煮）", "grams": 150},
                                       {"name": "橄榄油", "grams": 15}]},
        ]}]})
        kcal_before = sum(f["kcal"] for m in plan["days"][0]["meals"] for f in m["foods"])
        out, fixes = q.repair_plan_quality(plan, {}, _kept(), 70, "减脂")
        day = out["days"][0]
        assert _day_fat(day) >= 0.8 * 70 - 1.0
        kcal_after = sum(f["kcal"] for m in day["meals"] for f in m["foods"])
        assert abs(kcal_after - kcal_before) <= kcal_before * 0.1  # 等热量置换不漂移
        assert fixes


class TestAvoidFamily:
    def test_avoid_milk_flags_low_fat_variant(self):
        conflicts = diet_safety.check_food_conflicts(
            [{"name": "牛奶（低脂）", "grams": 250}], {"avoid_foods": ["牛奶"]})
        assert any(c["kind"] == "avoid" for c in conflicts)

    def test_avoid_yogurt_flags_greek_variant(self):
        conflicts = diet_safety.check_food_conflicts(
            [{"name": "希腊酸奶（无糖）", "grams": 150}], {"avoid_foods": ["酸奶"]})
        assert any(c["kind"] == "avoid" for c in conflicts)

    def test_filter_catalog_excludes_whole_milk_family(self):
        kept = _kept({"avoid_foods": ["牛奶"]})
        assert not any("牛奶" in e["name"] for e in kept)

    def test_non_avoided_food_still_kept(self):
        kept = _kept({"avoid_foods": ["牛奶"]})
        assert any(e["name"] == "鸡胸肉（煮）" for e in kept)

    def test_avoid_milk_covers_whey_derivative(self):
        # 乳清蛋白粉名字不含「牛奶」但属乳源：忌奶必须整族滤掉（实测模型会选它）
        conflicts = diet_safety.check_food_conflicts(
            [{"name": "乳清蛋白粉", "grams": 30}], {"avoid_foods": ["牛奶"]})
        assert any(c["kind"] == "avoid" for c in conflicts)
        kept = _kept({"avoid_foods": ["牛奶"]})
        assert not any("乳清" in e["name"] for e in kept)