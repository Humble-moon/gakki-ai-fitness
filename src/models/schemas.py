"""
schemas.py - API 数据模型 / Pydantic Schema 定义

角色：使用 Pydantic 定义 API 层（CLI 和 FastAPI）的请求和响应数据结构。
      这些 Schema 负责数据校验、序列化/反序列化、类型提示和自动文档生成。
被调用者：
    - src/main.py（CLI 入口，用 UserProfileInput 校验命令行参数）
    - app/server.py（FastAPI 路由，用 Pydantic 模型校验 HTTP 请求体）
    - core.orchestrator（编排器，接收和返回这些模型的实例）
调用者：Pydantic v2 运行时。
"""
from pydantic import BaseModel, Field, model_validator
from typing import List, Optional, Literal


TrainingGoal = Literal["增肌", "减脂"]

# 性别。**只服务于热量公式**（Mifflin-St Jeor 的性别常数项男女相差 166 kcal），
# 不参与训练编排——那方面的证据很弱，假装有区分度是过度设计。
# 「不填」是合法值而不是缺省占位：不填时按两性中值估算，误差约 ±83 kcal，
# 小于活动系数分档之间的跨度，界面会如实标注。
SexInput = Literal["男", "女", "不填"]


# ============================================================
# 用户输入模型
# ============================================================
class UserProfileInput(BaseModel):
    """
    用户健身档案的输入 Schema

    职责：校验用户提交的身体参数和训练偏好，确保数据在合法范围内。
    使用场景：CLI 命令行参数校验、FastAPI POST 请求体校验。
    """

    height: float = Field(..., ge=100, le=250, description="身高(cm)")
    # 身高（厘米），合法范围 100~250cm

    weight: float = Field(..., ge=30, le=200, description="体重(kg)")
    # 体重（公斤），合法范围 30~200kg

    age: Optional[int] = Field(None, ge=10, le=100, description="年龄")
    # 年龄，合法范围 10~100。可选：它只影响热量估算，不该成为生成计划的硬前提——
    # 没填就退回按体重粗估并在界面标明，而不是把整个请求拒掉。

    sex: SexInput = Field("不填", description="性别（仅用于热量估算）")
    # 性别，默认「不填」。见上面 SexInput 的说明。

    training_years: float = Field(..., ge=0, le=100, description="训练年限")
    # 训练年限，合法范围 0~100 年。上限从 30 放宽：用户自报值，练了三十几年的人
    # 真实存在，卡在 30 属于无谓限制。改这里必须同步 app/server.py 的三个请求模型
    # 与前端 PROFILE_FIELD_RULES——三处是有意重复的，漂移会退化成"前端放行、
    # 后端 422、用户只看到一句笼统失败"。

    goal: TrainingGoal
    # 训练目标，正则约束只能为 "增肌" 或 "减脂"

    available_equipment: List[str] = Field(default=[])
    # 可用器械列表，如 ["哑铃", "杠铃"]。
    #
    # 允许为空：徒手/零器械训练是真实场景，前端也确实允许一个器械都不选。
    # 这里曾经要求 min_length=1，后果是**徒手用户生成计划直接 500**——
    # 入口的 PlanRequest（app/server.py）放行了空列表，转成 UserProfileInput
    # 时才在这里炸掉，异常还没人接。校验要松就松在入口，不能靠下游兜底。

    equipment_confirmed: bool = False
    # 器械清单是否经用户本人核对确认。False 表示清单只是按训练场景推的
    # （居家→哑铃/自重/弹力带），用户没见过也没认过——此时一切器械相关
    # 提示必须用假设口吻（"如果你没有…"），不得断言用户有什么/没什么。
    # 实测事故：系统拿默认场景推断的清单断言"你的器械清单只有哑铃…"，
    # 用户从未填过清单，看到一屏自己被代表的事实，完全不知道从何而来。

    days_per_week: int = Field(..., ge=1, le=7)
    # 每周训练天数，合法范围 1~7

    injuries: List[str] = Field(default=[])
    # 伤病史列表，默认空列表，如 ["腰椎间盘突出"]

    habits: List[str] = Field(default=[])
    # 运动习惯/爱好列表，默认空列表，如 ["晨练", "跑步", "瑜伽"]
    # 与 injuries 一样属于用户属性：随画像落盘进长期记忆，并注入提示词。

    preferences: dict = Field(default={})
    # 用户偏好，灵活的键值对字典


# ============================================================
# 训练计划相关模型
# ============================================================
class ExerciseItem(BaseModel):
    """
    训练计划中的单个动作项

    职责：描述一个具体训练动作的执行参数（组数、次数、休息等）。
    使用场景：嵌套在 TrainingDay.exercises 列表中，组成一天的训练内容。
    """

    name: str
    # 动作名称，如 "杠铃卧推"

    sets: int = Field(..., ge=1, le=10)
    # 组数，合法范围 1~10 组

    reps: str
    # 次数范围（字符串格式），如 "8-12"、"12-15"

    rest: str
    # 组间休息时间，如 "60秒"、"90秒"

    notes: str = ""
    # 动作注意事项/提示，如 "注意顶峰收缩，离心阶段控制速度"


class TrainingDay(BaseModel):
    """
    训练计划中的某一天

    职责：描述一个训练日的内容（训练部位 + 动作列表）。
    使用场景：嵌套在 TrainingPlanOutput.days 列表中。
    """

    day: int
    # 训练日序号（1-based），如第 1 天、第 2 天

    focus: str
    # 该日训练重点/部位，如 "胸+三头"、"背+二头"、"腿"

    exercises: List[ExerciseItem]
    # 该日的动作列表


class TrainingPlanOutput(BaseModel):
    """
    训练计划的完整输出 Schema

    职责：定义 AI 生成的训练计划的完整结构，包含元信息、日程安排和警告。
    使用场景：LLM 生成 JSON 后由 Pydantic 校验结构完整性，再返回给前端/CLI。
    """

    plan_id: str
    # 计划唯一标识符，如 "plan_20240702_abc123"

    user_id: int
    # 关联的用户 ID

    goal: TrainingGoal
    # 训练目标（"增肌" 或 "减脂"）

    weeks: int | None = None
    # 计划总周数；仅在用户画像或计划配置给出确定值时填写

    sessions_per_week: int
    # 每周训练次数

    days: List[TrainingDay]
    # 训练日程列表，每个元素是一天的训练内容

    warnings: List[str] = []
    # 警告信息列表，如 ["注意：你的伤病史中包含'腰椎间盘突出'，已自动排除大重量硬拉"]


# ============================================================
# 饮食计划相关模型
# ============================================================
class DietFoodItem(BaseModel):
    """饮食计划中的单个食物项。

    LLM 只允许输出 name + grams：热量与宏量由服务端按食物库确定性重算
    （「数字结论不交给模型」）。这里不收任何营养数字字段，模型多写的数字
    会在重算阶段被剥掉。
    """

    name: str = Field(..., min_length=1, max_length=60)
    grams: float = Field(..., gt=0, le=2000, allow_inf_nan=False)


class DietMeal(BaseModel):
    """一餐：食物列表 + 可选说明。meal 取值与 nutrition.allocate_meals 的餐次对齐。"""

    meal: Literal["早餐", "午餐", "晚餐", "加餐"]
    foods: List[DietFoodItem] = Field(..., min_length=1, max_length=8)
    note: str = ""


class DietDay(BaseModel):
    """一日型：训练日 / 休息日两套之一。"""

    day_type: Literal["训练日", "休息日"]
    meals: List[DietMeal] = Field(..., min_length=3, max_length=4)


class DietPlanOutput(BaseModel):
    """饮食计划的 LLM 输出 Schema（fail-closed 校验用）。

    服务端随后附加 plan_id / daily_targets / 重算营养 / warnings / explain /
    delivery_status 等字段；那些不属于 LLM 输出契约，故不在此模型里。
    """

    plan_name: str = Field(..., min_length=1, max_length=40)
    goal: TrainingGoal
    days: List[DietDay] = Field(..., min_length=2, max_length=2)
    notes: str = ""
    shopping_list: List[str] = Field(default=[])

    @model_validator(mode="after")
    def _two_day_types_and_unique_meals(self):
        types = [d.day_type for d in self.days]
        if sorted(types) != ["休息日", "训练日"]:
            raise ValueError("days 必须恰好包含训练日与休息日各一套")
        for day in self.days:
            names = [m.meal for m in day.meals]
            if len(names) != len(set(names)):
                raise ValueError("同一日型内餐次不得重复")
        return self


# ============================================================
# 动作分析相关模型
# ============================================================
class ExerciseAnalysisInput(BaseModel):
    """
    动作分析请求的输入 Schema

    职责：接收用户对自己做动作的感受描述，由 LLM 分析动作问题。
    使用场景：/api/analyze-exercise 端点的请求体。
    """

    exercise_name: str
    # 要分析的动作名称，如 "杠铃深蹲"

    user_description: str
    # 用户对自己做动作时的感受描述
    # 如 "深蹲时膝盖会内扣，腰部有酸痛感"

    user_level: str = "中级"
    # 用户自评水平，"初级"/"中级"/"高级"，默认 "中级"


class ExerciseAnalysisOutput(BaseModel):
    """
    动作分析结果的输出 Schema

    职责：封装 LLM 对用户动作的分析结果，包括问题、严重程度和建议。
    使用场景：/api/analyze-exercise 端点的响应体。
    """

    exercise_name: str
    # 被分析的动作名称（回显）

    issues_found: List[str]
    # 发现的问题列表，如 ["膝盖内扣", "核心未收紧"]

    severity: str
    # 严重程度等级，如 "低"、"中"、"高"

    suggestions: List[str]
    # 改进建议列表，如 ["做箱式深蹲练习膝外展意识", "降低负重至自重先矫正姿势"]

    confidence: float
    # LLM 对分析结果的置信度（0.0~1.0）


# ============================================================
# API 请求/响应包装模型
# ============================================================
class PlanRequest(BaseModel):
    """
    训练计划生成请求（schemas.py 中的版本）

    职责：包装用户档案和自然语言查询为一个完整请求。
    注意：app/server.py 中有一个独立定义的 PlanRequest，两者字段略有不同。
    """

    user_profile: UserProfileInput
    # 用户健身档案

    query: str = ""
    # 自然语言查询，如 "我想重点练胸部和肩部"
    # 为空时系统使用默认查询模板生成计划


class AnalysisRequest(BaseModel):
    """
    动作分析请求（schemas.py 中的版本）

    职责：包装动作分析输入。
    """

    analysis: ExerciseAnalysisInput
    # 动作分析输入数据


class SearchResult(BaseModel):
    """
    RAG 检索结果的数据模型

    职责：封装向量检索返回的单个结果（知识块），包含内容和相关性信息。
    使用场景：RAG 检索流程中，将 pgvector 查询结果转换为结构化对象。
    """

    content: str
    # 检索到的知识内容/文本片段

    score: float
    # 相似度分数（余弦相似度），范围通常是 0.0~1.0
    # 越高表示与查询越相关

    source: str
    # 来源标识，如文件名或知识库名称

    metadata: dict = {}
    # 额外的元数据，如 {"chunk_index": 3, "category": "营养"}
