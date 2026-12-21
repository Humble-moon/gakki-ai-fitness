"""
config.py - 全局配置中心

角色：集中管理项目中所有环境相关的配置项（API Key、数据库连接、模型参数等）。
      这是整个项目最底层的配置模块，所有其他模块通过 import 本文件获取配置。
被调用者：所有需要配置的模块（storage、models、rag、core 等）。
调用者：python-dotenv（.env 文件读取）+ os.getenv（环境变量读取）。

说明：每个配置项均优先从环境变量读取，未设置时使用开发环境的默认值。
"""
import os
from dotenv import load_dotenv

# 加载项目根目录下的 .env 文件，将变量注入 os.environ
# 这样 os.getenv() 就能读取到 .env 中定义的值
load_dotenv()

# ============================================================
# LLM 多模型配置
# 支持多个模型提供商，通过 OpenAI 兼容 API 统一调用。
# 使用方式：
#   llm.chat(messages)                  → 使用默认模型
#   llm.chat(messages, model="fast")    → 使用 fast 模型
#   llm.chat(messages, model="deepseek-reasoner") → 使用指定模型名
#
# 模型配置在 .env 中定义，命名规则：LLM_<别名>_<属性>
#   例: LLM_FAST_MODEL=qwen-turbo → 别名 "fast" 的模型标识
#
# 默认模型（别名 "default"）必须有；其他别名可选。
# ============================================================
def _load_llm_configs() -> dict[str, dict]:
    """从环境变量加载所有 LLM 模型配置。

    .env 中的配置示例：
        # 默认模型（必配）
        LLM_DEFAULT_MODEL=deepseek-chat
        LLM_DEFAULT_BASE_URL=https://api.deepseek.com
        LLM_DEFAULT_API_KEY=sk-xxx

        # 推理模型（可选，同一 API 端点）
        LLM_REASONER_MODEL=deepseek-reasoner
        LLM_REASONER_BASE_URL=https://api.deepseek.com
        LLM_REASONER_API_KEY=sk-xxx

        # 快速模型（可选，不同提供商）
        LLM_FAST_MODEL=qwen-turbo
        LLM_FAST_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
        LLM_FAST_API_KEY=sk-yyy

    返回: {"default": {"model": "deepseek-chat", "base_url": "...", "api_key": "..."}, ...}
    """
    configs = {}
    for alias in _discover_llm_aliases():
        prefix = f"LLM_{alias.upper()}_"
        cfg = {
            "model": os.getenv(f"{prefix}MODEL", ""),
            "base_url": os.getenv(f"{prefix}BASE_URL", ""),
            "api_key": os.getenv(f"{prefix}API_KEY", ""),
        }
        if cfg["model"] and cfg["base_url"] and cfg["api_key"]:
            configs[alias] = cfg
    return configs


def _discover_llm_aliases() -> list[str]:
    """扫描环境变量，发现所有 LLM_<别名>_MODEL 配置的别名。"""
    aliases = set()
    for key in os.environ:
        if key.startswith("LLM_") and key.endswith("_MODEL"):
            # LLM_DEFAULT_MODEL → default, LLM_FAST_MODEL → fast
            alias = key[4:-6].lower()
            aliases.add(alias)
    return aliases


# 兼容旧配置：如果设置了 DEEPSEEK_API_KEY 但没有 LLM_DEFAULT_*，
# 自动构造 default 配置
_DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
_DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

LLM_CONFIGS = _load_llm_configs()

if not LLM_CONFIGS.get("default") and _DEEPSEEK_API_KEY:
    LLM_CONFIGS["default"] = {
        "model": "deepseek-chat",
        "base_url": _DEEPSEEK_BASE_URL,
        "api_key": _DEEPSEEK_API_KEY,
    }

# 向后兼容：保留旧变量名
DEEPSEEK_API_KEY = LLM_CONFIGS.get("default", {}).get("api_key",
                _DEEPSEEK_API_KEY)
DEEPSEEK_BASE_URL = LLM_CONFIGS.get("default", {}).get("base_url",
                _DEEPSEEK_BASE_URL)

# 默认模型名
LLM_DEFAULT_MODEL = LLM_CONFIGS.get("default", {}).get("model", "deepseek-chat")

# ============================================================
# PostgreSQL + pgvector 配置
# 关系型数据库：存储用户档案、训练计划、知识块等结构化数据
# pgvector 扩展：存储和检索向量嵌入（embedding）
# ============================================================
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")          # 数据库主机地址
# 默认 5433：docker-compose 把容器内 5432 映射到宿主机 5433（见 docker-compose.yml）。
# 这里曾经默认 5432，没有 .env 时本机连不上库，而报错只表现为「数据库连接失败」，
# 很难看出是端口对不上。
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5433"))          # 数据库端口
POSTGRES_USER = os.getenv("POSTGRES_USER", "ai_fitness")         # 数据库用户名
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "fitness123") # 数据库密码
POSTGRES_DB = os.getenv("POSTGRES_DB", "fitness_assistant")      # 数据库名称

# 拼接 SQLAlchemy 连接字符串
# 格式：postgresql://用户名:密码@主机:端口/数据库名
DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
# DB 故障快速失败：连接 3s、单语句 5s 上限（perf P2-5）。seed/迁移的批量语句
# 均为短 INSERT/DDL，不受影响；长任务脚本可自行 SET statement_timeout 豁免。
PG_CONNECT_TIMEOUT_S = int(os.getenv("PG_CONNECT_TIMEOUT_S", "3"))
PG_STATEMENT_TIMEOUT_MS = int(os.getenv("PG_STATEMENT_TIMEOUT_MS", "5000"))
# 客户端查询 deadline 毫秒；0＝关闭线程池包装（kill-switch，直连同步执行）
# 默认 0＝关闭：线程池包装在 HTTP 并发下实测吞吐减半（216→~65 RPS，
# 线程交接＋调度开销），容量优先；需要冻结 DB 快速失败的环境显式开启。
PG_CLIENT_DEADLINE_MS = int(os.getenv("PG_CLIENT_DEADLINE_MS", "0"))

# ============================================================
# Neo4j 图数据库配置
# 图数据库：存储运动知识图谱（如动作-肌肉-器械之间的关系）
# ============================================================
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")  # Neo4j Bolt 协议连接地址
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")                # Neo4j 用户名
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "fitness123")   # Neo4j 密码

# ============================================================
# Redis 缓存配置
# 内存缓存：缓存 LLM 调用结果、相似查询结果，加速重复请求
# ============================================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")  # Redis 服务器地址
REDIS_PORT = int(os.getenv("REDIS_PORT", "6380"))  # Redis 端口（使用 6380 避免和默认 6379 冲突）

# 限流与熔断状态后端：
#   auto   —— 有 Redis 就用共享状态，连不上自动回退进程内（默认）
#   redis  —— 强制共享；启动时连不上直接失败，避免多副本悄悄各算各的
#   memory —— 只用进程内状态，适合单机开发与测试
SHARED_STATE_BACKEND = os.getenv("SHARED_STATE_BACKEND", "auto").strip().lower()

# ============================================================
# MinIO 对象存储配置
# 对象存储：存储生成的训练计划 JSON 文件，类似 AWS S3 的本地替代
# ============================================================
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")   # MinIO 服务地址
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")   # MinIO 访问密钥
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")   # MinIO 秘密密钥

# ============================================================
# 文档解析后端配置（文件上传 RAG 的第一跳）
#
# pdfplumber 依赖 PDF 里的显式表格线框，而体检报告恰好是它的三个盲区叠加：
# 扫描件（无文本层）、无框线表格、跨页表格。MinerU（OpenDataLab 开源）做的是
# 版面分析 + OCR + 表格重建 + 阅读顺序恢复，正好补这一块。
#
# 接入方式是 CLI 子进程而非常驻服务或装进主 venv：本机 16GB 内存还要同时跑
# PG / Neo4j / Redis / MinIO 四个容器，常驻的版面分析模型会与之争资源；
# 子进程用时才起、用完即释放，且主环境零新增依赖。
# ============================================================
DOC_PARSER_BACKEND = os.getenv("DOC_PARSER_BACKEND", "pdfplumber").lower()
# pdfplumber（默认，零额外依赖）| mineru（本地 MinerU CLI，失败自动回落 pdfplumber）

MINERU_CLI = os.getenv("MINERU_CLI", "mineru")
# mineru 可执行文件名或绝对路径。装法见 https://github.com/opendatalab/MinerU
#   pip install -U "mineru[all]"        # 装在项目外的独立环境，不要装进本仓库 .venv
#   export MINERU_MODEL_SOURCE=modelscope   # 国内模型源，避免 HuggingFace 超时

MINERU_BACKEND = os.getenv("MINERU_BACKEND", "pipeline")
# pipeline — 传统多模型流水线，纯 CPU 可跑（无 GPU 的开发机用这个）
# vlm-*    — MinerU2.5-1.2B 视觉语言模型后端，需要 GPU，速度快一个量级

MINERU_TIMEOUT = int(os.getenv("MINERU_TIMEOUT", "300"))
# 单次解析超时（秒）。纯 CPU 的 pipeline 后端约 2~3 秒/页，
# 另有模型冷启动开销；体检报告通常 3~10 页，300s 是宽松上限。

MINERU_MODEL_SOURCE = os.getenv("MINERU_MODEL_SOURCE", "modelscope")
# 传给子进程的模型源。留空则沿用 MinerU 自身默认（HuggingFace）。

# ============================================================
# Embedding（向量嵌入）配置
# 使用阿里云 DashScope Embedding API（OpenAI 兼容，国内直连稳定）
# 替换了原来的 BGE 本地模型（解决了 HuggingFace 下载超时问题）
# ============================================================
EMBEDDING_API_KEY = os.getenv("DASHSCOPE_API_KEY", DEEPSEEK_API_KEY)
EMBEDDING_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
# text-embedding-v4: 1024 维，中英文优化，DashScope 最新模型

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
# text-embedding-v4 的向量维度。注意：更换 embedding 模型后需重新摄入所有数据，
# 因为不同模型的向量空间不兼容。

# ------------------------------------------------------------
# Embedding 调用模式与检索增强参数
#
# 阿里云对 text-embedding-v4 提供两套接口，能力并不对等：
#   compatible — OpenAI 兼容端点（/compatible-mode/v1/embeddings）。
#                只接受 model / input / dimensions / encoding_format，
#                拿不到 text_type、instruct、稀疏向量。项目默认走这条，
#                因为它与 openai SDK 复用同一套客户端与错误语义。
#   native     — DashScope 原生端点（/api/v1/services/embeddings/...）。
#                官方文档明确：稠密/稀疏向量、text_type、instruct
#                「仅支持通过 DashScope SDK 及 API 启用」。
#
# 因此下面三项能力全部挂在 native 模式下；切到 native 会改变向量取值，
# 属于会影响检索指标的变更，必须重新摄入知识库并重跑消融后再对比数字。
# ------------------------------------------------------------
EMBEDDING_API_MODE = os.getenv("EMBEDDING_API_MODE", "compatible").lower()
# compatible（默认，行为与历史一致）| native（启用下面三项增强）

EMBEDDING_NATIVE_URL = os.getenv(
    "EMBEDDING_NATIVE_URL",
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding",
)

EMBEDDING_INSTRUCT_QUERY = os.getenv("EMBEDDING_INSTRUCT_QUERY", "")
EMBEDDING_INSTRUCT_DOCUMENT = os.getenv("EMBEDDING_INSTRUCT_DOCUMENT", "")
# 任务指令（instruct）。官方称通常带来 1%~5% 的效果提升，建议用英文撰写。
# 例：EMBEDDING_INSTRUCT_QUERY="Given a fitness question, retrieve knowledge
#     chunks that answer it"
# 留空则不下发该参数。查询侧与文档侧可分别配置，配合 text_type 形成非对称编码。

EMBEDDING_OUTPUT_TYPE = os.getenv("EMBEDDING_OUTPUT_TYPE", "dense").lower()
# dense（默认）| sparse | dense&sparse
# 取 dense&sparse 时，同一次调用同时返回稠密向量与类 SPLADE 的稀疏向量，
# 稀疏路可替代 pg_trgm 三元组匹配（中文 trigram 噪音大，见 EVAL_REPORT）。

SPARSE_RETRIEVAL = os.getenv("SPARSE_RETRIEVAL", "off").lower()
# 稀疏检索路开关：off（默认，检索行为与历史完全一致）| on
# on 时知识库检索从「向量 + 关键词」双路变为「向量 + 关键词 + 稀疏」三路，
# 三路仍走 src/rag/fusion.py 的同一套 RRF 语义。
# 依赖 EMBEDDING_API_MODE=native 且 EMBEDDING_OUTPUT_TYPE 含 sparse；
# 依赖不满足时自动按 off 处理，绝不让检索链路因此中断。

# ============================================================
# LLM 降级链（Resilience）
# 主模型不可用时，按此顺序尝试备用模型。逗号分隔的别名列表。
# 例: LLM_FALLBACK_CHAIN=default,fast  → 先试 default，失败后试 fast
# 不配置则只使用当前活跃模型，不做自动降级。
# ============================================================
_RAW_FALLBACK = os.getenv("LLM_FALLBACK_CHAIN", "")
LLM_FALLBACK_CHAIN = [a.strip() for a in _RAW_FALLBACK.split(",") if a.strip()] if _RAW_FALLBACK else []

# ============================================================
# 业务逻辑参数
# ============================================================
CACHE_SIMILARITY_THRESHOLD = 0.92
# 缓存命中阈值：当用户新查询和缓存查询的向量相似度 >= 0.92 时，
# 直接返回缓存结果，避免重复调用 LLM，节省 API 费用和响应时间

CACHE_SCAN_BACKEND = os.getenv("CACHE_SCAN_BACKEND", "linear").lower()
# 语义缓存相似度扫描后端：
#   linear — Redis 键空间线性扫描（默认，单机演示口径，上限 200 键）
#   ann    — pgvector HNSW 近邻索引（生产口径，突破线性扫描规模瓶颈；
#            需要 PostgreSQL，索引表 semantic_cache_index 自动创建）

AGENTIC_RAG_MAX_RETRIES = 3
# Agentic RAG 最大重试次数：当检索结果质量不足时，
# 系统自动改写查询重新检索，最多重试 3 次

EXERCISE_FUSION = os.getenv("EXERCISE_FUSION", "rrf").lower()
# 动作检索双路融合策略：
#   rrf    — 倒数排名融合（默认），向量/关键词两路按排名融合，与知识库检索同一语义
#   concat — 旧行为（向量结果在前、关键词追加），仅供消融对照使用

HITL_CONFIDENCE_THRESHOLD = 0.7
# 人工介入（Human-in-the-Loop）阈值：
# 当 AI 对分析结果的置信度 < 0.7 时，标记为需要人工审核

# ============================================================
# 人工审核模式
#
# 默认 auto：安全检查发现的问题就地处置——能定位到具体动作的冲突交给重写
# 循环替换，替换之后仍冲突或问题本身无法定点修复，就直接告诉用户卡在哪、
# 该去问谁。**不产生"等待审核"状态**。
#
# 原因很直接：这个项目里没有"审核人"这个角色。把计划扣下等一个不存在的人
# 放行，用户拿到的只有一张空头支票。
#
# 设为 manual 恢复旧的"送审 → 等人放行"流程，只用于开发期核对规则引擎
# 有没有误报——那是工具，不是面向用户的流程。
# ============================================================
REVIEW_MODE = os.getenv("COACH_REVIEW_MODE", "auto").strip().lower()
MANUAL_REVIEW_ENABLED = REVIEW_MODE == "manual"

# ============================================================
# 出网文本脱敏（直接标识符剥离）
#
# 用户伤病描述会随 prompt 发往外部 LLM API、随查询发往 embedding API。
# 真正的隐私风险不是「腰椎间盘」这个诊断，而是能把记录关联到具体自然人的
# 直接标识符：姓名、手机号、精确就诊日期、病历号、证件号。
#
# 采用「最小必要披露」而不是全遮蔽：把伤病整体替换成 INJURY_TYPE_BACK_003
# 这类不透明 ID，会让 FactChecker 的 LLM 语义审查失去判断依据、让 HITL 的
# 语义匹配（15 个伤病档案、余弦阈值 0.68）整体失效——等于用隐私收益换掉
# 安全能力。因此只剥离标识符，完整保留医学语义。
#
# 脱敏点放在 LLMProvider 出口（文本离开本机的最后一跳）：hitl/review.py 的
# 规则引擎与语义匹配都是本地逻辑、不出网，需要看到完整原文。
# ============================================================
LLM_INJURY_REDACTION = os.getenv("LLM_INJURY_REDACTION", "off").lower()
# off（默认，出网文本与历史行为一致）| on
# 开启会改变送给 LLM 的 prompt，属于影响生成质量与评测指标的变更，
# 启用后应重跑相关评测再与论文基线对比。

REWRITE_MODEL = os.getenv("REWRITE_MODEL", "deepseek-chat")
# 查询改写专用模型。Agentic RAG 的检索评估 + 查询改写环节使用此模型。
# 设计意图：改写是高频低成本操作，不需要大模型，用小的便宜模型即可。
# 默认 deepseek-chat（DeepSeek 目前最小可用模型），后续可换为更便宜的模型。
# 用法：配置独立的 LLM_REWRITE_* 或在 .env 设 REWRITE_MODEL=deepseek-chat

# ============================================================
# 调用超时与预算
# 没有上界的对外调用是最隐蔽的可用性风险：上游不返回时请求会一直挂住，
# 单进程部署下几个卡住的请求就能把服务堵死。下面的值都比实测慢路径留出
# 一倍以上余量（计划生成端到端 47s，单次调用最慢约 30–40s），平时不会
# 触发；一旦触发说明上游确实异常，应当快速失败而不是无限等待。
# ============================================================
LLM_REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT", "60"))
# 单次 HTTP 请求的连接/读取超时（秒）。流式请求的 read 语义是
# "两个数据块之间的最大间隔"，不是整个响应的总时长。

LLM_TOTAL_BUDGET = float(os.getenv("LLM_TOTAL_BUDGET", "180"))
# 一次 chat() 调用（含全部重试与降级模型）的总时长上限（秒）。
# 设这个上限，是为了让"重试 3 次 + 切换到备用模型"不会叠加成数分钟。

EMBEDDING_REQUEST_TIMEOUT = float(os.getenv("EMBEDDING_REQUEST_TIMEOUT", "30"))
# embedding 兼容模式客户端的超时（秒）。native 模式另有独立的 30s 常量。

REVIEW_ARTIFACT_TTL_SECONDS = int(os.getenv("REVIEW_ARTIFACT_TTL_SECONDS", "86400"))
# 人工审核工件的有效期（秒），默认 24 小时。过期后不再允许解除恢复，
# 避免 manual 模式下留下永久挂起的待审请求。

GUEST_TOKEN_TTL_SECONDS = int(os.getenv(
    "GUEST_TOKEN_TTL_SECONDS", str(365 * 24 * 3600)))
# 游客身份令牌有效期（秒），默认一年。游客数据按 owner_key 留在库里，
# 令牌过期只是不能再访问，不会删除数据。

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# 发布版本号：镜像构建时由 CI 以 --build-arg APP_VERSION=<git tag> 注入。
# 本地运行为 dev，用于区分"开发中的进程"与"某个已发布版本"。
APP_VERSION = os.getenv("APP_VERSION", "dev")
# 应用与 uvicorn 的统一日志级别。

LOG_JSON = os.getenv("LOG_JSON", "0").lower() in ("1", "true", "yes")
# 输出结构化 JSON 日志。本地开发默认人读文本；部署到有日志采集的
# 环境时设 1，才能按 request_id / level 过滤。

AUTO_MIGRATE = os.getenv("AUTO_MIGRATE", "1").lower() in ("1", "true", "yes")
# 启动时执行 alembic upgrade head。生产应为 1：代码版本与库结构
# 必须同步，否则新代码会撞上旧表。离线测试设为 0。

HEALTH_PROBE_DEPENDENCIES = os.getenv(
    "HEALTH_PROBE_DEPENDENCIES", "1").lower() in ("1", "true", "yes")
# /health/ready 是否真的连接 PostgreSQL 与 Redis。生产应为 1：只检查
# "配置里有没有模型"说明不了服务能不能用。离线测试或本地无依赖时设 0。

ALLOW_LEGACY_GUEST_KEY = os.getenv(
    "ALLOW_LEGACY_GUEST_KEY", "0").lower() in ("1", "true", "yes")
# 是否继续接受未签名的游客 athlete_key。默认关闭：游客身份必须由
# POST /api/auth/guest 签发，客户端不能自己编一个 key 来读写数据。
# 只在一次性迁移窗口内临时打开；打开期间任何知道旧 key 的人都能认领它。

# ============================================================
# HTTP 安全加固（认证 / 限流 / CORS）
# 全部可选配置：不设置时保持本地单用户演示的默认行为，
# 其中 /admin/* 端点在未配置任何令牌时按失败关闭原则拒绝访问。
# ============================================================
API_AUTH_TOKEN = os.getenv("API_AUTH_TOKEN", "")
# /api/* 业务接口的 Bearer 令牌。设置后所有 /api/* 请求须携带
# Authorization: Bearer <token>、X-API-Key 头部或 ?api_key=<token>
# （SSE 浏览器客户端无法设置自定义头部）。

LOCAL_OPEN_MODE = os.getenv(
    "LOCAL_OPEN_MODE", "0").lower() in ("1", "true", "yes")
# 未配置 API_AUTH_TOKEN 时是否允许 /api/* 直接放行。默认关闭——忘配令牌
# 不应该悄悄降级成无认证服务，那是最容易被漏掉的上线事故。本地开发
# 不想每次带令牌时显式设置 LOCAL_OPEN_MODE=1。

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
# /admin/* 管理端点的专用令牌（X-Admin-Token 头部）。
# ADMIN_TOKEN 与 API_AUTH_TOKEN 都未设置时，管理端点一律 403 拒绝。

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
# 每客户端 IP 每分钟请求上限（滑动窗口）。/health/* 探针不受限。

COST_DAILY_LIMIT_YUAN = float(os.getenv("COST_DAILY_LIMIT_YUAN", "10"))
# 当日 LLM 成本上限（元），跨进程生效（计数存 Redis）。
# 限流管的是"请求太频繁"，本限额管的是"今天已经花超了"——两者互补：
# 前者防瞬时冲击，后者防成本在一天内无感累积。
# 实测单份计划约 ¥0.32，¥10 相当于每天约 30 份，够小范围封闭测试。
# 设为 0 或负数表示不限制。

# CORS 白名单在 src/security/api_guard.py 的 cors_allow_origins() 中读取
# （CORS_ALLOW_ORIGINS，逗号分隔；默认仅本机前端来源）。

# ============================================================
# 模型定价（元/1K tokens），用于开发侧成本追踪
# 说明：这些价格仅用于内部开发日志，不暴露给前端用户。
#       价格来源为各模型官网公开定价，请以实际账单为准。
#       input 价格 + output 价格，这里取加权均值简化计算。
# ============================================================
MODEL_PRICE_PER_1K = {
    # DeepSeek 官方定价（2026.07）
    "deepseek-chat":     0.002,   # ¥0.002/1K tokens（均值）
    "deepseek-reasoner": 0.004,   # ¥0.004/1K tokens（推理模型略贵）
    # 阿里云 DashScope 定价（2026.07）
    "qwen-turbo":        0.0008,  # ¥0.0008/1K tokens（轻量模型）
    "qwen-plus":         0.002,   # ¥0.002/1K tokens
    "qwen-max":          0.02,    # ¥0.02/1K tokens（最强模型）
    # Embedding 模型
    "text-embedding-v4": 0.0005,  # ¥0.0005/1K tokens
}
