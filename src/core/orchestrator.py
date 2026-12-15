"""
===========================================================================
文件角色：总调度器 (Orchestrator) —— 整个 AI 健身教练系统的"大脑"
===========================================================================
- 被谁调用：FastAPI 路由层 (app/ 目录) 通过 Orchestrator 实例调用其公开方法
- 调用谁：
    PlannerAgent   → 将用户输入拆解为子任务，匹配技能模板
    RetrieverAgent → 根据子任务检索动作库和知识图谱
    WriterAgent    → 用 LLM 生成训练计划 / 动作分析文本
    FactCheckerAgent → 对生成结果进行安全审查 + HITL 升级判定
    SemanticCache  → 语义缓存，避免相同输入重复调用 LLM
    KnowledgeSearch → 知识库搜索（向量 + 关键词 → RRF 融合 → 重排序）
    ConversationManager → 多轮对话上下文管理（滑动窗口 + 摘要）
    SkillRegistry  → 根据用户输入匹配合适的训练技能模板
    MessageBus     → A2A (Agent-to-Agent) 消息总线，记录任务流转
- 核心职责：
    1. 编排完整的"用户输入 → 规划 → 检索 → 生成 → 核查 → 缓存"流水线
    2. 提供同步版和流式版两种接口，分别适配轮询和 SSE 场景
    3. 归一化 LLM 输出格式（兼容不同模型返回的键名差异）
    4. 协调多轮问答的上下文注入与引用来源构建
===========================================================================
"""

import logging
import re
from src.agents.planner import PlannerAgent
from src.agents.retriever import RetrieverAgent
from src.agents.writer import WriterAgent
from src.agents.fact_checker import FactCheckerAgent
from src.rag.semantic_cache import SemanticCache
from src.rag.knowledge_search import KnowledgeSearch
from src.memory.conversation import ConversationManager
from src.memory.long_term import LongTermMemory
from src.skills.registry import SkillRegistry
from src.a2a.messaging import MessageBus, Task, Artifact
from src.models.schemas import UserProfileInput
from src.storage.document_store import DocumentStore
from src.core import plan_finalization
from src.core.goal_contract import GoalConsistencyError, plan_goal_matches, validate_requested_goal
from src.core.plan_explanation import build_explanation
from src.llm.prompts.advice import build_advice_messages
from src.core.qa_agent import answer_with_agent_loop
from src.core.qa_safety import (
    EMERGENCY_NOTE,
    SAFETY_NOTE,
    build_emergency_messages,
    build_safety_messages,
    detect_emergency,
    detect_safety_concern,
)
from src.harness.loop import agent_loop_enabled
from src.hitl.review_store import InMemoryReviewArtifactStore

logger = logging.getLogger(__name__)


def _plain(content: str) -> str:
    """剥 markdown 标题行、归一空白：展开摘录给读者的是 prose，不是源格式。"""
    lines = [ln.strip() for ln in (content or "").splitlines()]
    return re.sub(r"\s+", " ", " ".join(ln for ln in lines if ln and not ln.startswith("#")))


def _key_excerpt(content: str, query: str, limit: int = 120) -> str:
    """引用展开用的关键文案：按与提问的字二元重叠挑最相关的最多两句。

    确定性抽取、不过 LLM：展开即见原文关键句，不引入改写幻觉；
    无重叠时回落首句，保证每条引用都有可展开内容。
    """
    sentences = [s.strip() for s in re.split(r"(?<=[。！？；])", _plain(content)) if s.strip()]
    if not sentences:
        return ""
    grams = {query[i:i + 2] for i in range(len(query) - 1)}

    def hits(s):
        return sum(1 for g in grams if g in s)

    picked = [s for s in sorted(sentences, key=hits, reverse=True)[:2] if hits(s) > 0]
    text = "".join(picked or sentences[:1])
    return text[:limit] + ("…" if len(text) > limit else "")


class Orchestrator:
    """总调度器：串联 Planner → Retriever → Writer → FactChecker 的流水线。
    在项目流程中的位置：HTTP 请求 → Orchestrator → 各 Agent → 返回结果。
    提供同步版 (generate_plan) 和流式版 (generate_plan_stream / answer_question_stream) 两种接口。"""

    def __init__(self):
        """初始化所有子模块。
        在应用启动时创建一次 Orchestrator 实例（单例模式），
        后续每个请求复用同一实例中的各 Agent 和缓存/搜索组件。
        各子模块职责：
        - planner:      拆解用户需求为子任务 + 匹配训练技能模板
        - retriever:    从动作库/知识图谱检索相关数据
        - writer:       调用 LLM 生成训练计划或动作分析
        - fact_checker: 安全审查 + HITL 人工复核升级
        - cache:        语义缓存，避免相同输入重复调用 LLM，降低延迟和成本
        - skills:       技能注册表，根据用户输入自动匹配训练模板
        - bus:          A2A 消息总线，记录任务在 Agent 间的流转日志
        - knowledge:    知识库搜索器（向量检索 + BM25 关键词检索 → RRF 融合 → LLM 重排序）
        - conversation: 多轮对话管理器（滑动窗口 + LLM 摘要压缩历史）"""
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent()
        self.writer = WriterAgent()
        self.fact_checker = FactCheckerAgent()
        self.cache = SemanticCache()
        self.skills = SkillRegistry()
        self.bus = MessageBus()
        self.knowledge = KnowledgeSearch()
        self.conversation = ConversationManager()
        self.long_term = LongTermMemory()
        self.documents = DocumentStore()
        self.review_store = InMemoryReviewArtifactStore()
        #: 动作库名单缓存（进程级）。None 表示尚未查询；空集合表示查询失败，
        #: 失败后不再重试，避免每次生成都白等一次库超时。
        self._library_names: set[str] | None = None

    def _library_exercise_names(self) -> set[str]:
        """动作库全部动作名，用于校验计划中的动作是否真实存在。

        为什么需要：重写回路只做键名归一，不校验动作名是否存在，
        实测中出现过重写后动作名变成库中不存在的词素重组名
        （如「俯卧地板单臂哑铃划船」）。

        **查库失败时返回空集合**，``collect_unknown_exercises`` 对空集合返回
        空列表即跳过校验——新增的安全校验不应变成本身成为新的单点故障。
        """
        # 用 getattr 而非直接取属性：单元测试会绕过 __init__ 直接构造实例
        # （见 tests/test_core/test_plan_explanation_wiring.py 的 _orchestrator），
        # 那种构造下实例字段并不存在。
        cached = getattr(self, "_library_names", None)
        if cached is None:
            try:
                # 延迟导入：避免 core 与 mcp 层在模块加载期相互引用。
                from src.mcp.exercise_server import list_all_exercises

                cached = {
                    item["name"]
                    for item in list_all_exercises(limit=2000)
                    if isinstance(item, dict) and item.get("name")
                }
            except Exception as exc:  # noqa: BLE001 - 增强校验失败不应中断生成
                logger.warning("[orchestrator] 动作库名单获取失败，跳过动作名校验：%s", exc)
                cached = set()
            if not cached:
                logger.warning("[orchestrator] 动作库名单为空，跳过动作名校验")
            self._library_names = cached
        return cached

    @staticmethod
    def _safe_cached_result(result: dict | None, expected_goal: str | None = None,
                            profile: dict | None = None) -> dict | None:
        """Accept only cache entries that already passed the final gate and goal contract."""
        return plan_finalization.safe_cached_result(result, expected_goal, profile)

    @staticmethod
    def _check_with_goal_issue(result: dict, check: dict, expected_goal: str) -> dict:
        """Add the deterministic goal issue to a FactChecker result when needed."""
        return plan_finalization.check_with_goal_issue(result, check, expected_goal)

    def _finalize_result(self, result: dict, checks: list[dict], rewrite_count: int,
                         *, provider_degraded: bool = False,
                         expected_goal: str | None = None,
                         profile: dict | None = None) -> dict:
        """Normalize one terminal state and decide whether persistence is allowed.

        一并注入动作库名单：重写可能引入库中不存在的动作名，
        该类计划即使 LLM 判 safe 也必须送审。
        档案与动作库 metadata 一并注入：交付提示里的训练量/器械结论由确定性
        计算产出——用户看到最终结论，审查笔记留在内部。
        """
        return plan_finalization.finalize_result(
            result, checks, rewrite_count,
            provider_degraded=provider_degraded, expected_goal=expected_goal,
            known_exercise_names=self._library_exercise_names(),
            profile=profile, exercise_meta=self._library_exercise_meta())

    def _library_exercise_meta(self) -> dict:
        """动作库 metadata（name → equipment/target_muscles/exercise_type）。

        与 _library_exercise_names 同一取数通道、同一失败口径：查库失败返回
        空 dict，确定性提示跳过缺依据的维度，而不是让生成流程失败。
        """
        cached = getattr(self, "_library_meta", None)
        if cached is None:
            try:
                # 延迟导入：避免 core 与 mcp 层在模块加载期相互引用。
                from src.mcp.exercise_server import list_all_exercises

                cached = {
                    item["name"]: {key: item.get(key) for key in
                                   ("equipment", "target_muscles", "exercise_type")}
                    for item in list_all_exercises(limit=2000)
                    if isinstance(item, dict) and item.get("name")
                }
            except Exception as exc:  # noqa: BLE001 - 增强校验失败不应中断生成
                logger.warning("[orchestrator] 动作库 metadata 获取失败，跳过器械/部位提示：%s", exc)
                cached = {}
            self._library_meta = cached
        return cached

    def _review_pending_result(self, profile: dict, query: str, result: dict,
                               athlete_key: str | None = None) -> dict:
        """Deliver only a review summary when the final gate requires human review.

        owner_key 记录工件归属，供审核接口校验——否则任何登录用户只要拿到
        review_id 就能查看或解除他人的审核。
        """
        owner_key = plan_finalization.long_term_user_key(profile, athlete_key)
        return plan_finalization.review_pending_result(
            self.review_store, profile, query, result, owner_key=owner_key)

    def _persist_if_safe(self, profile: dict, query: str, result: dict,
                         session_id: str | None = None,
                         athlete_key: str | None = None, *, use_shared_cache: bool = True) -> bool:
        """Persist only a fully safe terminal result."""
        return plan_finalization.persist_if_safe(
            self.cache, self.conversation, self.long_term,
            profile, query, result, session_id, athlete_key, use_shared_cache=use_shared_cache)

    def generate_plan(self, profile: UserProfileInput, query: str = "",
                      athlete_key: str | None = None) -> dict:
        """Generate and finalize a training plan synchronously."""
        profile_dict = profile.model_dump()
        expected_goal = validate_requested_goal(profile_dict.get("goal"))
        # 急症必须先于缓存。缓存里存的是一份训练计划——只要用户此刻描述的
        # 是胸闷、头晕、眼前发黑，命中缓存就等于把一份训练安排递到手上，
        # 与状态图路径（route_after_cache 先判急症）口径不一致。缓存只是
        # 省时间的手段，不能变成绕过安全判定的一条近路。
        signals = plan_finalization.emergency_signals_for(profile_dict, query)
        if signals:
            return plan_finalization.emergency_stop_payload(signals)
        training_context, training_reference, long_term_context, use_shared_cache = (
            self._plan_inputs(profile_dict, athlete_key))
        if use_shared_cache:
            cached = self._safe_cached_result(self.cache.get(profile_dict, query),
                                              expected_goal=expected_goal, profile=profile_dict)
            if cached:
                logger.info("Cache hit for plan generation")
                return cached

        # 2. 规划器 —— 如果没有 query，用用户目标构造默认查询
        plan = self.planner.plan(query or f"为{profile.goal}目标生成训练计划", profile_dict,
                                 training_context=training_context,
                                 long_term_context=long_term_context)
        provider_degraded = False

        # 3. 检索器 —— 根据 Planner 产出的子任务逐条检索动作数据
        retrieved = self.retriever.retrieve(plan)

        # 4. Writer（首次生成）→ 归一化
        task = Task(
            task_id=f"write_{profile_dict.get('id', 0)}",
            from_agent="orchestrator", to_agent="writer",
            task_type="generate_plan", payload={
                "retrieved": retrieved, "profile": profile_dict,
                "plan_config": plan.get("skill_config", {})
            }
        )
        self.bus.send(task)
        result = self.writer.write_plan(
            retrieved, profile_dict, plan.get("skill_config", {}),
            training_context=training_context,
            long_term_context=long_term_context,
        )
        result = self._normalize_plan(
            result, profile=profile_dict, plan_config=plan.get("skill_config", {})
        )
        provider_degraded = bool(result.get("_degraded"))
        task.add_artifact(Artifact(
            artifact_id=task.task_id, artifact_type="training_plan", content=result
        ))

        # 5. FactChecker 审查 + Writer 修正回路
        MAX_RETRIES = 3
        rewrite_count = 0
        all_checks = []

        check = self._check_with_goal_issue(
            result, self.fact_checker.check(result, profile_dict), expected_goal
        )
        provider_degraded = provider_degraded or bool(check.get("_degraded"))
        all_checks.append(check)

        while (not check.get("is_safe", True) or check.get("issues")) and rewrite_count < MAX_RETRIES:
            logger.info(
                f"FactChecker found {len(check.get('issues', []))} issue(s), "
                f"rewrite attempt {rewrite_count + 1}/{MAX_RETRIES}"
            )
            result = self.writer.rewrite_plan(
                result, check.get("issues", []), retrieved, profile_dict
            )
            result = self._normalize_plan(
                result, profile=profile_dict, plan_config=plan.get("skill_config", {})
            )
            provider_degraded = provider_degraded or bool(result.get("_degraded"))
            rewrite_count += 1
            check = self._check_with_goal_issue(
                result, self.fact_checker.check(result, profile_dict), expected_goal
            )
            provider_degraded = provider_degraded or bool(check.get("_degraded"))
            all_checks.append(check)

        # 重写预算用尽仍在冲突 → 直接摘掉这些动作，而不是整份拒绝。
        # 实测三轮重写后总能剩下 1~2 个冲突（模型换的是同类变体），而少两个
        # 动作的计划仍然能练。摘完之后某一天被摘空，说明这份计划的骨架本来
        # 就踩在禁忌动作上，那时才拒绝。
        result, check, pruned = plan_finalization.prune_conflicts_with_recheck(
            result, check,
            lambda p: self._check_with_goal_issue(
                p, self.fact_checker.check(p, profile_dict), expected_goal))
        if pruned:
            all_checks.append(check)
            result["pruned_exercises"] = pruned
            result.setdefault("warnings", []).extend(
                f"「{name}」与你的伤病冲突，已从计划中移除" for name in pruned)
        non_empty_days = [d for d in (result.get("days") or [])
                          if (d or {}).get("exercises")]
        if pruned and not non_empty_days:
            # 全摘空了：这份计划的骨架就是禁忌动作，没有可交付的内容
            result["is_safe"] = False
            result["requires_human_review"] = True

        result = self._finalize_result(result, all_checks, rewrite_count,
                                       provider_degraded=provider_degraded,
                                       expected_goal=expected_goal,
                                       profile=profile_dict)
        if not plan_goal_matches(result, expected_goal):
            raise GoalConsistencyError("训练计划目标与用户目标不一致")
        result["explain"] = build_explanation(
            plan, retrieved, result, profile=profile_dict, training_reference=training_reference)
        self._persist_if_safe(profile_dict, query, result, athlete_key=athlete_key,
                              use_shared_cache=use_shared_cache)
        task.complete()
        return self._review_pending_result(profile_dict, query, result,
                                           athlete_key=athlete_key)

    def generate_plan_stream(self, profile: UserProfileInput, query: str = "",
                             session_id: str = None, athlete_key: str | None = None):
        """Stream a plan and persist only after final validation."""

        profile_dict = profile.model_dump()
        expected_goal = validate_requested_goal(profile_dict.get("goal"))
        conv_context = ""
        plan_context = ""
        if session_id:
            user_turn_preview = query[:200] if query else "生成训练计划"
            self.conversation.add_turn(session_id, "user", user_turn_preview)
            conv_context = self.conversation.build_context_for_prompt(session_id, query or "")
            plan_context = self.conversation.get_plan_state(session_id) or ""

        if not session_id:
            # 同 generate_plan：急症检查排在缓存之前。
            signals = plan_finalization.emergency_signals_for(profile_dict, query)
            if signals:
                yield ("done", plan_finalization.emergency_stop_payload(signals))
                return
        training_context, training_reference, long_term_context, use_shared_cache = (
            self._plan_inputs(profile_dict, athlete_key))
        if not session_id and use_shared_cache:
            cached = self._safe_cached_result(self.cache.get(profile_dict, query),
                                              expected_goal=expected_goal, profile=profile_dict)
            if cached:
                yield ("cache_hit", cached)
                yield ("done", cached)
                return

        yield ("stage", "[分析] 正在分析你的情况...")
        # 提示词与上下文拼装抽到了 src/llm/prompts/advice.py，状态图那一侧共用同一份，
        # 两条编排路径的暖场话术因此不会各自漂移。
        provider_degraded = False
        advice_text = ""
        advice_stream = self.writer.llm.chat_stream(
            build_advice_messages(profile_dict, query,
                                  long_term_context=long_term_context,
                                  plan_context=plan_context),
            temperature=0.5,
        )
        provider_degraded = bool(getattr(advice_stream, "metadata", None) and advice_stream.metadata.degraded)
        for chunk in advice_stream:
            advice_text += chunk
            yield ("advice_chunk", chunk)
        provider_degraded = provider_degraded or bool(
            getattr(advice_stream, "metadata", None) and advice_stream.metadata.degraded
        )
        yield ("advice_done", advice_text)

        yield ("stage", "[规划] Planner 正在拆解任务...")
        plan = self.planner.plan(query or f"为{profile.goal}目标生成训练计划", profile_dict,
                                 conv_context=conv_context, plan_context=plan_context,
                                 training_context=training_context,
                                 long_term_context=long_term_context)
        yield ("planner_done", {"skill": plan.get("skill", "unknown"), "subtasks": plan.get("subtasks", [])})
        yield ("stage", "[检索] Retriever 正在检索动作库...")
        retrieved = self.retriever.retrieve(plan)
        exercises = retrieved.get("exercises", [])
        yield ("retriever_done", {"count": len(exercises), "names": [e.get("name", "?") for e in exercises[:8]]})
        yield ("stage", "[生成] Writer 正在生成训练计划...")
        full_text = ""
        result = {}
        for event, data in self.writer.write_plan_stream(
            retrieved, profile_dict, plan.get("skill_config", {}),
            plan_context=plan_context, user_query=query,
            training_context=training_context,
            long_term_context=long_term_context,
        ):
            if event == "chunk":
                full_text += data
                yield ("writer_chunk", data)
            elif event == "done":
                result = data
                provider_degraded = provider_degraded or bool(data.get("_degraded"))
        yield ("writer_done_raw", full_text)
        result = self._normalize_plan(
            result, profile=profile_dict, plan_config=plan.get("skill_config", {})
        )

        rewrite_count = 0
        all_checks = []
        check = self._check_with_goal_issue(
            result, self.fact_checker.check(result, profile_dict), expected_goal
        )
        provider_degraded = provider_degraded or bool(check.get("_degraded"))
        all_checks.append(check)
        yield ("factcheck_done", {"safe": check.get("is_safe", True), "issues": len(check.get("issues", [])), "confidence": check.get("confidence", 0)})
        # 循环条件只看 is_safe，不再看 issues 是否为空。
        #
        # 原条件是 `not is_safe or issues`，但 LLM 检查器几乎总会给出若干条
        # **建议性**提示（实测四轮为 3/4/2/2 条），issues 极少为空，于是几乎
        # 每次都跑满 3 轮。实测一轮重写要 20~58s，白跑的轮次直接拖长等待。
        #
        # 只看 is_safe 是与**交付闸门对齐**的：finalize_result 里决定
        # requires_review 的是 is_safe，issues 只作为 warnings 展示给用户、
        # 或参与缓存判据（_persistence_allowed 要求 issues 清空），
        # 本身并不阻断交付。所以"安全性已通过但仍有建议"时继续重写，
        # 换不来交付上的任何差别。
        while not check.get("is_safe", True) and rewrite_count < 3:
            yield ("stage", f"[修正] 安全检查发现 {len(check.get('issues', []))} 个问题，第 {rewrite_count + 1} 次重写...")
            result = self._normalize_plan(
                self.writer.rewrite_plan(result, check.get("issues", []), retrieved, profile_dict),
                profile=profile_dict,
                plan_config=plan.get("skill_config", {}),
            )
            provider_degraded = provider_degraded or bool(result.get("_degraded"))
            rewrite_count += 1
            check = self._check_with_goal_issue(
                result, self.fact_checker.check(result, profile_dict), expected_goal
            )
            provider_degraded = provider_degraded or bool(check.get("_degraded"))
            all_checks.append(check)
            yield ("factcheck_done", {"safe": check.get("is_safe", True), "issues": len(check.get("issues", [])), "confidence": check.get("confidence", 0)})
        result = self._finalize_result(result, all_checks, rewrite_count,
                                       provider_degraded=provider_degraded,
                                       expected_goal=expected_goal,
                                       profile=profile_dict)
        if not plan_goal_matches(result, expected_goal):
            yield ("error", {"code": GoalConsistencyError.code, "message": "生成结果与目标不符，请重试"})
            return
        result["explain"] = build_explanation(
            plan, retrieved, result, profile=profile_dict, training_reference=training_reference)
        self._persist_if_safe(profile_dict, query, result, session_id=session_id,
                              athlete_key=athlete_key, use_shared_cache=use_shared_cache)
        yield ("done", self._review_pending_result(profile_dict, query, result,
                                                   athlete_key=athlete_key))

    def _normalize_plan(self, result: dict, *, profile: dict | None = None,
                        plan_config: dict | None = None) -> dict:
        """Normalize model keys and add only deterministic request metadata."""
        return plan_finalization.normalize_plan(result, profile=profile, plan_config=plan_config)

    def _retrieve_analysis_context(self, exercise_name: str, user_desc: str) -> dict:
        """动作分析的双路检索上下文：动作库 + 知识库。

        为什么必须两路：
            动作库给的是「这个动作是什么」——一句话描述加三个常见错误词；
            知识库给的是「这个动作该怎么做、出问题了怎么办」——技术文档与 FAQ。
            此前动作分析只走动作库，`knowledge` 恒为空列表，于是 `data/knowledge/`
            里的「深蹲技术」「膝关节健康」「下背痛管理」这些文档明明在库，
            一条都进不了 prompt，LLM 手里只剩三个错误词，只能给放之四海皆准的建议。

        为什么兜底：知识检索是增强项。向量库未就绪或 embedding 服务抖动时，
        它失败不该让整个动作分析挂掉——降级为仅动作库，比整个接口 500 好。
        """
        retrieved = self.retriever.retrieve({"subtasks": [exercise_name], "skill_config": {}})
        if not isinstance(retrieved, dict):
            return {"exercises": [], "knowledge": []}
        try:
            retrieved["knowledge"] = self.knowledge.search_with_fallback(
                f"{exercise_name} {user_desc}"
            )
        except Exception as exc:
            logger.warning(f"[analysis] 知识库检索失败，降级为仅动作库: {exc}")
            retrieved["knowledge"] = []
        return retrieved

    def analyze_exercise(self, exercise_name: str, user_desc: str,
                         profile: UserProfileInput) -> dict:
        """【同步版】分析单个动作的规范性和问题。

        输入：
            exercise_name: str — 动作名称，如 "深蹲"、"卧推"
            user_desc: str — 用户对自己做这个动作时的描述（可能包含问题描述）
            profile: UserProfileInput — 用户画像
        输出：
            dict — 包含 "exercise_name"、"issues_found"、"severity"、"suggestions"、"confidence"
        流程：Retriever 检索动作标准规范 → Writer 对比分析 → 返回诊断结果
        """
        profile_dict = profile.model_dump()
        retrieved = self._retrieve_analysis_context(exercise_name, user_desc)
        return self.writer.write_analysis(exercise_name, user_desc, retrieved, profile_dict)

    def analyze_exercise_stream(self, exercise_name: str, user_desc: str,
                                profile: UserProfileInput, session_id: str = None):
        """【流式版】动作分析 —— 逐阶段产出进度事件，供前端 SSE 实时渲染。
        产出 (event_type, data) 元组，与 generate_plan_stream 模式一致。"""
        profile_dict = profile.model_dump()

        # === 多轮对话：注入历史上下文 ===
        conv_context = ""
        if session_id:
            self.conversation.add_turn(session_id, "user",
                                       f"分析动作：{exercise_name} — {user_desc}"[:200])
            conv_context = self.conversation.build_context_for_prompt(
                session_id, f"分析{exercise_name}：{user_desc}"
            )

        yield ("stage", "[检索] 正在检索动作标准规范...")
        retrieved = self._retrieve_analysis_context(exercise_name, user_desc)
        yield ("retriever_done", {"count": len(retrieved.get("exercises", []))})
        yield ("knowledge_done", {"count": len(retrieved.get("knowledge", []))})

        yield ("stage", "[分析] 正在分析动作问题...")
        full_text = ""
        for event, data in self.writer.write_analysis_stream(
            exercise_name, user_desc, retrieved, profile_dict,
            conv_context=conv_context,
        ):
            if event == "chunk":
                full_text += data
                yield ("writer_chunk", data)
            elif event == "done":
                result = data
        # 参考动作名由 writer 填——只有它知道 prompt 里实际喂了哪几条。
        # 此前这里是"取检索结果前 5 条"，而检索返回的是排课用的候选清单，
        # 前 5 条未必是真正参与对比的那条，前端展示的出处因此可能是错的。
        # writer 若因异常没填上，用精确匹配兜底，避免前端出现 undefined。
        if not result.get("reference_exercises"):
            result["reference_exercises"] = [
                e.get("name", "") for e in retrieved.get("exercises", [])
                if isinstance(e, dict) and e.get("name") == exercise_name
            ] or [exercise_name]

        # === 多轮对话：保存助手回复 ===
        if session_id:
            self.conversation.add_turn(session_id, "assistant", full_text[:500])

        yield ("done", result)

    def answer_question_stream(self, question: str, profile: UserProfileInput,
                               session_id: str = None,
                               athlete_key: str | None = None):
        """多源融合问答的统一入口。

        默认走 `_answer_question_fixed_stream`（固定五步流水线）。
        当 `HARNESS_AGENT_LOOP` 打开时，先尝试自主循环路径；**若它没能
        产出答案（预算触顶 / 调用异常），自动回退到固定流水线**。

        为什么回退而不是报错：自主循环是实验性路径，它失败不代表这次
        问答没救——固定流水线是已被论文基线验证的成熟路径。把用户的
        一次提问赌在实验路径上是不负责任的。
        """
        if agent_loop_enabled():
            events, ok = self._run_agent_qa(question, profile)
            if ok:
                yield from events
                return
            logger.warning("[qa] 自主循环未产出答案，回退固定流水线")
            yield ("stage", "[回退] 自主检索未收敛，改用固定检索流程...")
        yield from self._answer_question_fixed_stream(question, profile, session_id,
                                                      athlete_key=athlete_key)

    def _run_agent_qa(self, question: str, profile: UserProfileInput):
        """跑一次自主循环问答。

        Returns:
            ``(events, ok)``。循环本身是同步的（要等模型给出最终答案才能
            知道成没成），因此这里先跑完再产出事件列表。``ok=False`` 表示
            调用方应当回退——**不会**返回"成功但空答案"这种状态。
        """
        from src.harness.qa_tools import QAToolKit

        profile_dict = profile.model_dump()
        toolkit = QAToolKit(self.knowledge, self.retriever, self.retriever.tools)
        steps: list = []

        try:
            answer, result = answer_with_agent_loop(
                self.writer.llm, toolkit, question, profile_dict,
                on_step=steps.append,
            )
        except Exception as exc:  # noqa: BLE001 - 实验路径失败应回退而非中断
            logger.warning("[qa] 自主循环异常，将回退：%s", exc)
            return [], False

        if not result.completed:
            return [], False

        events: list = [("stage", "[解答] 自主检索完成，正在生成回答...")]
        for record in steps:
            events.append(("stage", f"[工具] {record.tool} → "
                                    f"{'成功' if record.ok else '失败'}"))
        # 逐块吐出，保持与固定流水线一致的 SSE 形状（前端无需区分两条路径）
        chunk_size = 24
        for i in range(0, len(answer), chunk_size):
            events.append(("answer_chunk", answer[i:i + chunk_size]))
        events.append(("agent_result", {
            "steps": result.steps,
            "tokens": result.tokens_used,
            "tool_errors": result.tool_errors,
            "tools": [r.tool for r in steps],
        }))
        return events, True


    def _answer_question_fixed_stream(self, question: str, profile: UserProfileInput,
                                      session_id: str = None,
                                      athlete_key: str | None = None):
        """【流式版】多源融合问答 —— 结合知识库 + 动作数据库 + 知识图谱回答用户问题。

        输入：
            question: str — 用户自由文本问题，如 "深蹲膝盖疼怎么办？"
            profile: UserProfileInput — 用户画像（提供身体数据和伤病背景）
            session_id: str | None — 会话 ID，非 None 时启用多轮对话上下文管理

        产出（Generator）：
            ("stage", str) / ("answer_chunk", str) / ("graph_done", dict) /
            ("knowledge_done", dict) / ("retriever_done", dict) / ("done", dict)

        检索流水线（5 步）：
            1. 伤病关键词检测 → 命中则启用 GraphRAG 知识图谱多跳推理
            2. 知识库搜索 → 向量 + 关键词检索 → RRF 融合 → LLM 重排序
            3. 动作数据库检索 → 查找与问题相关的训练动作
            4. 多轮对话上下文注入 → 滑动窗口 + 摘要压缩历史
            5. LLM 流式生成回答 + 构建引用来源列表 + 保存本轮对话

        设计要点：
            - GraphRAG 仅对伤病/疼痛类问题启用，因为知识图谱存储的是"动作-肌肉-伤病"关系，
              对通用健身问答（如"怎么增肌"）无帮助，启用反而浪费资源
            - 知识库搜索使用 search_with_fallback：
              向量检索 → 结果不够时降级到关键词检索 → RRF 融合 → 重排序，确保召回率
            - 多轮对话使用 sliding window + LLM 摘要，既保留近期细节又压缩远期历史
        """
        profile_dict = profile.model_dump()

        # === 预思考：即时反馈 LLM 分析方向 ===
        # 用户提问后第一件事不是闷头检索，而是让 LLM 快速"说出"它在分析什么、
        # 需要查哪些方面。这几秒的流式输出让用户知道"AI 在思考"，而不是卡住了。
        yield ("stage", "[思考] 正在分析你的问题...")
        think_prompt = f"""你是资深健身教练。用户刚问了一个问题，你需要快速判断需要从哪些方面来回答。
用 1-2 句话简要说出你的分析方向（如"需要查胸肌训练动作+肩关节保护"或"需要从解剖角度解释+给出替代动作建议"）。
不要回答用户的问题本身，只说你打算从哪些角度来分析。

用户情况：{profile_dict.get('height')}cm, {profile_dict.get('weight')}kg, 训练{profile_dict.get('training_years', 1)}年
伤病：{profile_dict.get('injuries', [])}
用户问题：{question}

简要分析方向（1-2句话）："""

        think_text = ""
        for chunk in self.writer.llm.chat_stream([{"role": "user", "content": think_prompt}], temperature=0.3):
            think_text += chunk
            yield ("think_chunk", chunk)
        yield ("think_done", think_text.strip())

        # === 检测是否为伤病/疼痛类问题 → 启用 GraphRAG ===
        # 知识图谱中存储了"动作→肌肉→伤病"的关系链，适合多跳推理。
        # 仅当问题包含疼痛相关关键词时才触发，避免无意义的图谱查询开销。
        pain_keywords = ["疼", "痛", "伤", "酸", "不舒服", "拉伤", "扭伤", "炎症", "恢复"]
        is_pain_q = any(kw in question for kw in pain_keywords)

        graph_data = None
        if is_pain_q:
            yield ("stage", "[图谱] 正在用知识图谱推理伤病关联...")
            exercise_name = self._extract_exercise_from_question(question)
            if exercise_name:
                # 调用 MCP 工具进行图谱推理：给定动作+症状，找出可能的伤病原因链
                pain_result = self.retriever.tools.call("graph_reason_pain", {
                    "exercise": exercise_name, "symptom": question
                })
                graph_data = {"exercise": exercise_name, "pain_data": pain_result}
                yield ("graph_done", graph_data)

        # === 知识库搜索 ===
        yield ("stage", "[知识库] 正在检索健身知识库...")
        knowledge_chunks = self.knowledge.search_with_fallback(question)
        yield ("knowledge_done", {"count": len(knowledge_chunks)})

        # === 用户文档搜索（如果 session 中有上传文件）===
        doc_chunks = []
        doc_list = []
        if session_id:
            doc_chunks = self.documents.search(question, session_id, top_k=5)
            doc_list = self.documents.get_documents_for_session(session_id)
            if doc_chunks:
                yield ("knowledge_done", {"count": len(knowledge_chunks),
                                          "doc_chunks": len(doc_chunks),
                                          "doc_files": len(doc_list)})

        # === 动作数据库检索 ===
        # 即使是一般性问题，也检索相关动作作为回答的参考素材
        retrieved = self.retriever.retrieve({"subtasks": [question], "skill_config": {}})
        exercises = retrieved.get("exercises", [])
        yield ("retriever_done", {"count": len(exercises),
                                   "names": [e.get("name", "?") for e in exercises[:6]]})

        # === 安全检测：伤病/疼痛关键词 → 注入安全 Prompt ===
        # 检测逻辑与安全提示词已抽到 src/core/qa_safety.py，供自主循环路径共用。
        # 抽出的动因：若两条问答路径各存一份安全实现，它们会各自漂移，
        # 而这是伤病相关系统——"其中一条路径的约束悄悄松了"是不可接受的失败模式。
        # 急症优先：命中急症时不叠加普通安全话术，两种规则对"能否给训练建议"
        # 的要求相反（详见 src/core/qa_safety.py 的 EMERGENCY_SYSTEM_MESSAGE）。
        is_emergency = detect_emergency(question)
        has_safety_concern = detect_safety_concern(
            question,
            injuries=profile_dict.get("injuries", []),
            semantic_matcher=self._semantic_safety_matcher,
        )

        # === 构建带引用来源和对话上下文的回答提示词 ===
        yield ("stage", "[解答] 正在为你解答...")
        sources_text = ""
        # 过滤低相关性 chunk：LLM 重排序分数 >= 6/10 的才纳入上下文
        RELEVANCE_THRESHOLD = 6
        relevant_sources = [
            c for c in knowledge_chunks
            if (c.get("rerank_score") or c.get("rrf_score") or 0) >= RELEVANCE_THRESHOLD
        ]
        if not relevant_sources:
            relevant_sources = knowledge_chunks[:2]  # 兜底：至少保留 2 条
            sources_text = "（以下知识库内容仅供参考，相关性可能不高）\n"
        for i, chunk in enumerate(relevant_sources, 1):
            snippet = chunk["content"][:400].replace("\n", " ")
            sources_text += f"\n[来源{i}] 《{chunk['title']}》：{snippet}\n"

        # === 用户上传文档的 chunk 注入 ===
        doc_sources_text = ""
        if doc_chunks:
            for i, chunk in enumerate(doc_chunks, 1):
                snippet = chunk["content"][:400].replace("\n", " ")
                doc_sources_text += f"\n[你的文件-{i}] {snippet}\n"

        # === 多轮对话：注入历史上下文 ===
        # 先记录本轮用户输入，再获取历史摘要。
        # build_context_for_prompt 内部：滑动窗口取最近 N 轮 + 超出窗口的轮次做 LLM 摘要压缩
        conv_context = ""
        if session_id:
            user_turn_preview = question[:200]
            self.conversation.add_turn(session_id, "user", user_turn_preview)
            conv_context = self.conversation.build_context_for_prompt(session_id, question)

        # === 长期记忆：读取跨会话的用户画像 ===
        # 身份键与写入侧一致（见 plan_finalization.long_term_user_key）
        long_term_key = plan_finalization.long_term_user_key(profile_dict, athlete_key)
        long_term_context = self.long_term.build_context_for_prompt(long_term_key)

        # 安全提示模板：检测到伤病关键词或有伤病史时注入

        prompt = f"""你是资深健身教练和运动康复专家。请基于提供的知识库文档回答用户的问题。
如果知识库中没有足够信息，可以结合你的专业知识补充，但需要明确指出哪些来自文档、哪些是专业推断。

{f'[跨会话记忆] {long_term_context}' if long_term_context else ''}

用户情况：{profile_dict.get('height')}cm, {profile_dict.get('weight')}kg, 训练{profile_dict.get('training_years')}年
伤病：{profile_dict.get('injuries', [])}

{conv_context}

知识库相关文档：
{sources_text if sources_text else '（未找到直接相关的知识库文档，请基于专业知识回答）'}

{"【用户上传的文件内容】" if doc_sources_text else ""}
{doc_sources_text if doc_sources_text else ""}

相关动作参考：
{exercises[:5] if exercises else '无特定动作关联'}

要求：
1. 先直接回答问题，给出明确结论
2. 解释原因（解剖/生理层面，但用大白话说）
3. 给出 2-3 条可执行的建议
4. 如果涉及危险信号，明确建议就医
5. 用自己的话自然回答，不要在正文里写 [来源N] 或类似标记（来源信息会单独展示给用户）
6. 200-350 字，口语化，像教练在聊天
7. 纯文字段落，不用 markdown
{"8. 如果用户使用了'改一下''换一个''刚才说的'等指代，请结合对话历史中的上下文理解用户的真正意图。" if conv_context else ""}
{EMERGENCY_NOTE if is_emergency else (SAFETY_NOTE if has_safety_concern else "")}"""

        # 安全规则注入: system 级消息比 user prompt 更难被 prompt injection 覆盖。
        # 文案由 src/core/qa_safety.py 提供，与自主循环路径共用同一份。
        # 急症话术互斥：急症禁止任何训练建议，不能与普通安全话术叠加注入。
        if is_emergency:
            messages = build_emergency_messages()
        elif has_safety_concern:
            messages = build_safety_messages()
        else:
            messages = []
        messages.append({"role": "user", "content": prompt})
        full_text = ""
        for chunk in self.writer.llm.chat_stream(messages, temperature=0.5):
            full_text += chunk
            yield ("answer_chunk", chunk)

        # === 保存助手本轮回复到对话历史 ===
        # 截取前 500 字符存储，避免过长文本撑爆上下文窗口
        if session_id:
            self.conversation.add_turn(session_id, "assistant", full_text[:500])

        # === 构建引用来源列表 ===
        # 只返回实际在回答中可能被引用的高相关性来源
        source_citations = [
            {"title": c["title"], "source_file": c.get("source_file", ""),
             "score": c.get("rerank_score") or c.get("rrf_score", 0),
             "excerpt": _key_excerpt(c.get("content", ""), question)}
            for c in relevant_sources
        ]

        # === 长期记忆：保存用户画像，跨会话复用 ===
        # 身份键复用上方读取侧的 long_term_key（同为 long_term_user_key 的结果），
        # 写键集合与计划生成路径共用同一份实现，两条路径不会各写各的。
        plan_finalization.persist_long_term_profile(
            self.long_term, long_term_key, profile_dict)

        yield ("done", {
            "answer": full_text,
            "sources": source_citations,
            "knowledge_count": len(relevant_sources),
            "exercise_count": len(exercises),
            "graph_data": graph_data,
            "session_id": session_id,
            "doc_chunks": len(doc_chunks),
            "doc_files": len(doc_list),
        })

    def _extract_exercise_from_question(self, question: str) -> str | None:
        """【私有方法】从用户问题文本中提取动作名称。

        输入：
            question: str — 用户原始问题文本
        输出：
            str | None — 匹配到的动作名称，无匹配则返回 None

        用途：为 GraphRAG 伤病推理提供动作锚点。
        实现：动作名清单由 src.rag.exercise_catalog 数据驱动加载
        （PG 动作库 → 种子语料 → 内置兜底），按最长优先匹配，
        不再依赖硬编码列表；覆盖率随动作库扩展自动提升。"""
        from src.rag.exercise_catalog import extract_exercise_name
        return extract_exercise_name(question)

    @staticmethod
    def _semantic_safety_matcher(question: str):
        """【私有方法】第三层安全检测：embedding 语义匹配。

        关键词表只能覆盖显式表达（"膝盖疼"），抓不到口语化说法
        （"膝盖咔咔响"）。这一层用 embedding 相似度补齐。

        返回原始匹配列表，由 `qa_safety.detect_safety_concern` 判定真假。
        **embedding 不可用时返回 None**——HITLReview 初始化或检索失败
        不应阻塞问答，关键词层已提供基础保护。
        """
        try:
            from src.hitl.review import HITLReview
            return HITLReview()._match_semantic(question)
        except Exception as exc:  # noqa: BLE001 - 语义层是增强而非必需
            logger.debug("[orchestrator] 语义安全检测跳过：%s", exc)
            return None

    @staticmethod
    def _make_user_key(profile: dict) -> int:
        """用身体数据组合生成伪用户 ID，无认证场景下的跨会话标识。"""
        return plan_finalization.make_user_key(profile)

    def _plan_inputs(self, profile: dict, athlete_key: str | None) -> tuple[str, dict, str, bool]:
        """Use only the resolved owner for historical generation inputs."""
        from src.core.training_history import build_training_inputs, can_use_shared_plan_cache

        text, reference = build_training_inputs(athlete_key, long_term=self.long_term)
        profile_context = ""
        if athlete_key:
            try:
                profile_context = self.long_term.build_context_for_prompt(
                    plan_finalization.long_term_user_key(profile, athlete_key)) or ""
            except Exception as exc:
                logger.debug("长期记忆读取跳过：%s", type(exc).__name__)
                return text, reference, "", False
        return text, reference, profile_context, can_use_shared_plan_cache(text, reference, profile_context)

    def _summarize_plan_for_context(self, plan: dict) -> str:
        """【私有方法】从训练计划提取摘要，供多轮对话的 plan_state 存储。"""
        return plan_finalization.summarize_plan_for_context(plan)
