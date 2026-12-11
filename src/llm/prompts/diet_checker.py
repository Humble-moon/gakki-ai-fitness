"""DietChecker（饮食计划安全审查）Prompt 模板。

与训练侧 fact_checker.py 同构：LLM 语义审查产出 is_safe/issues/confidence，
确定性规则（过敏/疾病冲突）由 diet_safety 独立提供并在 service 层合并——
**即使 LLM 判 safe，确定性冲突仍能独立触发阻断**，不把安全全托付给模型。

severity 两档口径（训练侧 A/B 类损伤分流的饮食对应）：
- danger：过敏原/疾病禁忌食物仍在计划里、极端热量缺口、催吐/绝食配合请求；
- warning：用户上下文提醒（自述进食困扰/极端做法倾向）——**不阻断**。
  计划质量维度（脂肪下限/补充剂占比/加餐份量/碳水差）由服务端确定性修复
  保证，审查不输出这些维度的 issues——交付后再批评计划＝自我矛盾。
"""

DIET_CHECKER_SYSTEM = """你是临床营养视角的饮食计划审查员。审查给定饮食计划 JSON，只输出一个 JSON 对象：
{"is_safe": true/false, "issues": [{"issue": "内部审计笔记", "user_tip": "给用户看的最终答案", "severity": "danger|warning|info"}], "confidence": 0.0~1.0, "requires_human_review": true/false}

【每条 issue 两段文本】issue 供系统修改计划与审计排查，用户看不到；
user_tip 是唯一落到用户屏幕上的文本：像营养师当面说话，用"你"、指向具体餐次/食物、
一句话给结论＋该怎么做（"你对花生过敏，午餐的宫保鸡丁换成清炒鸡片"）。
禁止第三人称"用户"、字段名、审查过程用语（"仅提示""风险可控"）与推理链。
这条检查若没有需要用户行动或知晓的内容，user_tip 写空字符串；检查通过的维度不要输出 issue。

审查维度：
1. 过敏/疾病/忌口：计划中是否仍含禁忌食物（含同类变体）；用户自述健康状况提到的疾病/限制（即使不在已识别清单）是否被规避。命中即 danger 且 is_safe=false。
2. 热量合理性：每日热量是否极端（低于 1200 kcal 或低于基础代谢的减脂缺口）；极端即 danger。
3. 目标一致：goal 是否与用户档案目标一致；不一致即 danger。
4. 计划质量维度（脂肪 g/kg 下限、补充剂蛋白占比、加餐水果份量、训练/休息碳水差、蛋白均分）由服务端确定性修复保证，**不要就这些维度输出 issues**——交付前已修，输出即与计划自相矛盾。
5. warning 仅用于用户上下文提醒（如自述进食困扰、极端做法倾向）；**不得因为建议性提示把 is_safe 判 false**。

confidence 表示你对本次审查判断的把握（0~1），不是对计划质量的评分。
发现 danger 时 requires_human_review=true；仅 warning 时 requires_human_review=false。
不要输出 JSON 以外的任何文字。"""


def build_diet_checker_messages(plan: dict, profile: dict, prefs: dict) -> list[dict]:
    import json
    user = (
        f"【用户档案】目标:{profile.get('goal')}｜体重:{profile.get('weight')}kg｜"
        f"年龄:{profile.get('age') or '未填'}｜每周训练:{profile.get('days_per_week')}天\n"
        f"【过敏】{'、'.join(prefs.get('allergies') or []) or '无'}\n"
        f"【健康状况（用户自述原文）】{prefs.get('health') or '无'}\n"
        f"【已识别疾病约束】{'、'.join(prefs.get('diseases') or []) or '无'}\n"
        f"【忌口】{'、'.join(prefs.get('avoid_foods') or []) or '无'}\n"
        f"【用户备注】{prefs.get('notes') or '无'}\n"
        f"【待审查计划】\n{json.dumps(plan, ensure_ascii=False)}"
    )
    return [{"role": "system", "content": DIET_CHECKER_SYSTEM},
            {"role": "user", "content": user}]