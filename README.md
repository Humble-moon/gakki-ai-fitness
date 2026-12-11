# IRON MIND · AI 健身私教

[![CI](https://github.com/Humble-moon/gakki-ai-fitness/actions/workflows/ci.yml/badge.svg)](https://github.com/Humble-moon/gakki-ai-fitness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C)

Multi-Agent 协作生成个性化训练计划，GraphRAG 做伤病推理，混合检索的知识问答带来源引用。训练日志记录执行结果，分析给出调整建议并回写到下一次计划。本地运行，浏览器打开就能用。

![IRON MIND 训练工作台](docs/screenshots/overview.png)

## 核心功能

共七个功能：前四个负责生成与答疑，两个把训练执行记录下来、再反馈回计划，最后一个管「吃」——饮食计划、饮食记录与摄入统计，和训练目标自动联动。

### 智能计划生成

输入身高体重、目标与训练场景，AI 先给出针对你现状的分析，再由 Multi-Agent 流水线生成周训练计划。FactChecker 独立做安全审查，发现冲突就触发修正回路——上图那条「安全检查发现 5 个问题，第 1 次重写」就是这条回路在工作。

计划里的每个动作可展开起止位图示。

**图示来源与覆盖**：图片取自 [yuhonas/free-exercise-db](https://github.com/yuhonas/free-exercise-db)（公共领域，876 个动作 / 873 个带图）。动作库 338 个动作中 240 个有图（71%），映射表与清单在 `data/exercise_images.json`。剩下的 29% 是数据集本身没有的：瑜伽体式、普拉提、波比跳、以及若干中文习惯叫法（如「原地分腿蹲」，数据集只收变式不收通用名）。

**只收录逐张目视核对过的条目**。健身场景里照着错的图练会受伤，宁可没有。核对时踩过的坑：数据集里 `Air Bike` 指的是仰卧自行车卷腹而不是风阻单车，`Middle Back Stretch` 是站姿拉伸不是泡沫轴——光看名字对得上不算数，必须看图。未收录的动作前端**什么都不显示**：缺图是常态，为它加一行「暂无图示」只会让卡片更满。

### 动作分析

输入动作名与训练感受，诊断问题并给出可执行的改进方案。走两路检索：动作库定位该动作的要领与常见错误，知识库取对应的技术文档与伤病资料——用户说「深蹲膝盖内侧疼」，髋活动度不足、膝关节保护这几篇会被一并带进上下文，而不是只拿着动作库里三个错误词硬猜。输出含问题、原因、改进建议与替代动作四段；没有合适替代动作时该段不显示。

![动作分析](docs/screenshots/analysis.png)

### 知识问答

自然语言提问，向量检索 + 关键词检索 → RRF 融合 → LLM Re-rank 精排，回答尽量标注依据，涉及伤病时主动提醒。

![知识问答](docs/screenshots/qa.png)

知识库三种来源（按 `data/knowledge/` 文件系统实测）：

| 来源 | 篇数 | 可追溯性 |
|------|------|---------|
| 手写 | 19（编号 001-018 + 63-HRV） | 逐句可解释；**4 篇伤病安全文档全部在此** |
| PubMed 爬取翻译 | 62（`pubmed_*`） | 每篇带 PMID，同行评审来源 |
| LLM 批量扩展 | 81（编号 019-100，由 `scripts/expand_knowledge.py` 生成） | 主题清单与生成脚本可复现；**`validate_doc()` 仅校验结构（字数/标题/核心要点/列表），不校验内容安全或事实准确性** |

安全关键内容不走生成路径，且安全判定不依赖知识库——FactChecker 的规则引擎是独立的伤病冲突表（47 关键词 → 200 禁止对）+ 15 份语义档案，删掉整个知识库它仍能拦截高危组合。块数 **557 chunks** 取自 2026-08-30 摄入输出、与评测 manifest 同源，但静态清单无法核验（数据在 PostgreSQL，需重跑摄入才能复测）。

### 安全门与交付闸门

计划生成时安全审查是**分流**的，不是一律放行也不是一律拦截。核心原则：**能定位到具体动作的冲突就替换掉，替换不掉才拒绝**——不存在"等着某人审核"这个中间态。

| 命中 | 处置 |
|---|---|
| 伤病-动作冲突（规则引擎，确定性） | **自动重写**：把冲突动作换成不对该部位施压的；重写后仍冲突 → **拒绝交付**并说明是哪个动作、该找谁确认 |
| embedding 语义匹配到伤病档案，**且计划含该档案的禁忌动作** | 同上（自动替换 → 仍冲突则拒绝） |
| embedding 语义匹配到伤病档案，但计划**不含**禁忌动作 | **照常交付**，附一条调整提示 |
| LLM 审查报 danger，或置信度 < 0.7 | **拒绝交付**，说明卡在哪、下一步做什么 |
| **急症信号**（胸闷/头晕/晕厥/心悸/呼吸困难） | 走**独立于伤病**的急症话术，**禁止任何训练建议**，要求立即停止并就医 |
| 仅 warning 级建议（"新手注意恢复"这类） | **照常交付**，同时作为警告展示给用户 |
| 计划含动作库中不存在的动作名 | **照常交付**，**不向用户展示**（词表覆盖缺口，见下） |
| 饮食：过敏/疾病/忌口与食物冲突（食物库标签，确定性） | **确定性替换优先**（同类 + 无禁忌 + 宏量接近）→ 仍冲突交 LLM 重写（≤2 轮）→ 仍不可解才**拒绝交付**并点名食物与原因。**过敏是硬阻断，永不降级为 warning**——过敏性休克是即刻人身伤害，不同于库外动作的覆盖缺口 |
| 饮食：危机信号（请求式极端限制/催吐等） | **拒绝生成**（`diet_crisis_stopped`），关怀话术 + 专业支持方向，载荷不含任何食物内容；提及暴食/节食反弹但**无极端请求** → 强制无热量缺口 + 关怀提示，计划**照常交付**（最该帮的用户不能拒之门外）；断食/生酮只 warning |
| 饮食：食物库外的食物名 | **摘除 + 重算**，绝不交付无宏量依据的食物行（与训练侧库外动作处置不同：饮食的数字无处重算，留着就是编造） |

为什么没有"送审"这一档：这个项目没有"审核人"这个角色。把计划扣下等一个不存在的人放行，用户拿到的只有空头支票，而且实测中最常见的冲突（硬拉 vs 腰椎间盘突出）本来就能靠换动作解决。旧的送审流程仍保留在 `COACH_REVIEW_MODE=manual` 下，只用于开发期核对规则引擎有没有误报。

最后两行是实测教训：LLM 检查器几乎从不返回空 issue 列表，若把 warning 也当作拦截判据，**所有计划都会被拒绝**；而动作库外动作里混着大量命名变体（`保加利亚分腿蹲（扶支撑）`）与真实但库未收录的动作，一律拦截等于让正常计划交付不出去。两者都会让用户拿不到任何计划。

**库外动作名为什么不给用户看**：它反映的是**我们词表的覆盖缺口**，不是用户写错了名字。动作库收了 8 个俯卧撑变式（窄距/上斜/俄式…）却没有通用的「标准俯卧撑」，收了 3 个分腿蹲变式却没有「原地分腿蹲」——精确匹配必然落空。把「标准俯卧撑」说成"不在动作库中，请确认动作名称是否正确"，用户既无从确认，也只会觉得这个产品不认识俯卧撑。字段仍然保留在 `warnings` 与 `unknown_exercises` 里供自查覆盖率，只是不渲染（前端 `splitWarnings` 过滤）。

**急症词表单独成表**的原因：伤病词表全是"疼/痛/伤"一类亚急性描述，而"胸闷"连"痛"字都没有——实测输入「训练时突然胸闷、头晕，眼前发黑」时，安全话术根本不会注入。两者的处置也不同：伤病允许给运动康复建议，急症必须禁止任何训练指导，因此**不能叠加注入**。

### 上传资料问答

体检报告、既往伤病史这类私有文件可以直接拖进知识问答窗口（PDF / Word / MD / TXT，单个不超过 20MB）。解析用 pdfplumber 与 python-docx，表格转 Markdown，按字号与样式还原标题层级；切块时把文档名、章节路径、页码一并注入，检索到的片段自己能说清出自哪一页。提问时双路检索——公共知识库与本次会话文档各查一遍 → RRF 融合。

PDF 另有一个可选的 MinerU 后端（`DOC_PARSER_BACKEND=mineru`，默认关闭）。体检报告恰好踩中 pdfplumber 的三个盲区——扫描件没有文本层、表格没有框线、表格还跨页——MinerU 靠版面分析加 OCR 把内容重建出来。它走 CLI 子进程而不是装进项目环境，用完即释放，不把 torch 这类重依赖拖进主环境；未安装、超时或解析失败一律回落 pdfplumber，不影响上传本身。全程本地，不接官方云端 SDK——体检报告属于敏感个人信息。

文件只属于当前会话，不进公共知识库，关掉页面就不可回溯。已知局限：Word 内嵌图片不处理；扫描件在默认后端下会如实返回「无可提取文字」，不假装解析成功。

### 训练执行与中断恢复

计划不是用来看的。每个训练日卡片上的「开始训练」打开执行面板：逐组填重量与次数、点组号记完成，完成一组自动开始休息倒计时；上一次同动作的日志会预填进输入框（用户改过的值不会被异步回填覆盖），练完一键写进训练日志并挂到对应计划与训练日。

![训练执行面板](docs/screenshots/workout.png)

**切走应用不丢进度。** 训练时用户不会一直盯着屏幕——回消息、换歌、锁屏都可能让浏览器回收页面。执行面板的进度实时写进本机草稿：输入防抖落盘、完成一组立即落盘、页面切后台与关闭的瞬间强制落盘。回到应用时，工作台顶部出现续练横幅（任何页签可见），原计划日卡的按钮也变成「继续训练」；关闭面板等于暂停，不再弹确认框——误关不再是事故。

![续练横幅与计划日卡](docs/screenshots/workout-resume.png)

计时按墙钟而不是定时器跳数：后台节流不会让休息倒计时越走越慢，回前台立即补算。离开不超过 2 小时，训练时长继续累计（组间休息与切应用本来就是训练的一部分）；超过 2 小时视为中断，计时冻结在离开前的值——不该把睡觉算成训练。草稿绑定当前身份、48 小时过期，保存成功即清除；开始另一场训练前会明确提示将覆盖旧进度。

### 训练日志

记录每次训练的真实完成情况：日期、训练重点、整体 RPE、时长，以及逐动作的组数、次数、重量与完成与否。主表与动作明细在同一事务里写入——明细写一半失败会留下一条没有动作的空日志，统计时把完成率的分母撑大、稀释掉真实完成度，这个代价比写入失败本身更隐蔽。

![训练日志](docs/screenshots/training-log.png)

训练记录挂在运动员标识上而不是会话上，换浏览器、重开页面，历史都还在。

### 训练分析

把日志变成三张图：周容量趋势、力量进步曲线、计划完成率。

![训练分析](docs/screenshots/training-analysis.png)

训练的进步和身体的变化不一定同步，所以体测单独记一份：体重、体脂率、肌肉量，加胸、腰、臀、臂、大腿五处围度。训练日志回答「练了什么」，体测回答「身体变成了什么样」——力量涨了但体重没动，和两个一起涨，是两回事。

![体测记录](docs/screenshots/body-measurement.png)

调整建议由确定性规则引擎推导——纯函数、无 IO、不经过 LLM，模型全线不可用时照样产出。四类规则按优先级命中，同一动作只取第一条，避免自相矛盾：估算 1RM 连续下滑且 RPE 偏高 → 减载（两个条件都成立才触发，只看 RPE 会把「今天心情差」误判成该减载）；完成率过低 → 减组；完成率和 RPE 都有余力 → 按步进加重；近期几乎不出现的动作 → 换同肌群替代。

建议**只生成、不生效**。用户勾选确认后才写入长期记忆，在下次生成计划时注入上下文。确认不等于安全审查通过——若调整与伤病冲突，FactChecker 仍会拦下：冲突动作交给重写替换，替换不掉就拒绝交付并说明原因。

### 饮食计划与记录

练得对也要吃对。饮食页签生成**训练日/休息日两套餐单**：具体食物、克数、热量与三大宏量，早/午/晚/加餐逐餐列出，附买菜清单与四段可解释（目标依据/热量公式/食物选择/安全检查）。身体数据与目标沿用左侧训练档案——增肌训练配减脂饮食这种矛盾从输入侧就不存在：热量目标由 goal 与每周训练天数直接推导。

![饮食计划：两日型餐单与逐餐宏量](docs/screenshots/diet-plan.png)

**数字不交给模型**。热量走 Mifflin-St Jeor → TDEE → 目标偏移；蛋白质按目标 g/kg，脂肪占剩余热量 25%，碳水补齐；训练日/休息日按周加权守恒拆分（周均值恰等于每日目标）。LLM 只负责在食物库里选食物和克数，服务端按食物库**逐行重算营养并覆盖模型报的任何数字**。重算之后还有一道**确定性克数校准**：模型选的量常常蛋白达标、热量却短三成，校准按「蛋白先调、热量后补」把各餐拉回目标，并按类别给单食物设合理份量上限（纯油 15g、坚果 30g、熟主食 400g、水果 250g……），缺口在多种碳水间分摊而不是堆到一种食物上；现有食物都到上限仍不足时，从禁忌已滤除的食物库补主食凑足热量；校准后仍低于目标一成以上则如实披露缺口，不假装达标。餐次热量比例（早 28%/午 37%/晚 30%/加 5%）是设计常数，可解释面板里如实标注，不伪称知识出处。护栏确定性生效：每日热量不低于 BMR 与 1200 kcal；未成年或 BMI<18.5 禁热量缺口；肾病蛋白上限 0.8 g/kg；孕期/哺乳期禁缺口并排除生食高汞。

**食物库 121 条**（`data/seed_foods.json`），名字带生熟状态（米饭蒸 116 vs 大米生 346 kcal/100g，差三倍）、别名归一、封闭过敏原词表（麸质/花生/坚果/大豆/蛋/乳/鱼/虾蟹/贝类/芝麻），每条过 Atwater 一致性 CI 测试（|kcal−(4P+9F+4C−2×纤维)|/kcal≤10%）。过敏/疾病冲突走「确定性替换 → LLM 重写 → 摘除兜底 → 拒绝」四级分流（见安全门表）；饮食偏好写入长期记忆时**与请求取并集、仅非空写入**——请求没带过敏史不等于没有，空值覆盖会清掉安全边界。

**健康状况是手工自由文本**（不再限定多选）：服务端先按封闭词表确定性识别已知疾病（糖尿病/痛风/高血压/肾病/孕期/哺乳期/乳糖不耐/乳糜泻及其同义表述），分句 + 否定感知——「有痛风，没有高血压」只识别痛风——识别出的疾病照走硬阻断安全网；自述原文同时交给配餐与审查模型，词表外的身体限制（如脂肪肝、胃病）由模型主动判断规避。这样既放开输入，又不把「糖尿病人不能配高 GI 餐」这类即刻人身伤害的约束完全托付给模型偶发的注意力。**备注与补充说明合并为单一「备注说明」**（≤2000 字），既进配餐/审查模型上下文（口味、做饭条件、具体要求），也写入长期记忆。

饮食走**独立 JSON 端点**（`/api/diet-plans/*`、`/api/diet-logs`、`/api/diet-stats`），不进 LangGraph、不加 SSE——单轮约束选择任务用不上图的 checkpoint，先例是训练日志/统计/建议那条 JSON 闭环。

记录以**餐为原子单位**：同一天同一餐重复记＝覆盖（用户直觉是「改」不是「加」）；外卖食堂查不到的食物可手动估算热量与蛋白（`source: custom`，单食物 ≤2000 kcal、单餐 ≤3000 kcal 钳制，统计单列估算占比）。计划里每餐旁有「吃了这餐」一键按克数记入当天。摄入统计把记录变成「摄入 vs 目标」对照：日类型按**实际训练日志日期**判定（计划模板用 days_per_week 回答「打算怎么吃」，统计回答「实际练了没」，两问两答不混）；没记录的天折线断开不跨过，当天标「未结束」。数据导出与删除覆盖饮食计划与饮食记录两表。

![饮食记录：今日汇总与逐餐明细](docs/screenshots/diet-today.png)

### 移动端与界面质感

≤768px 侧栏压成紧凑档案条、七个页签改 4×2 网格，首屏直接看见功能内容而不是壳；375px 再收一档列宽与字号。动效优先传达状态：今日热量 count-up、宏量 donut 按供能比生长、生成期 skeleton 与进度光带、空态圆环 line-draw；登录 logotype 的一次性金属扫光是唯一纯装饰例外。装饰层（环境光/指针聚光/颗粒）仅桌面运行，移动端静态降级；`prefers-reduced-motion` 全局兜底。

![移动端饮食记录](docs/screenshots/mobile.png)

首屏体积有硬线：Slow-3G（400kbps、400ms RTT、禁缓存）DOMContentLoaded ≤3s。首屏单文件 HTML 走 gzip＋传输层剥注释（源文件注释保留，契约测试读源文件），webfont 与教练包都延后到 load 事件注入、不与首屏抢带宽——实测 2.85–2.96s，余量约 0.1s；再往首屏加字节前必须先复测。

### 教练团陪伴

三位 Q 版教练把 AI 的状态演出来：**阿铁**（训练：计划生成/执行/日志）、**小满**（营养：饮食计划/记录/统计）、**小知**（知识问答）。分层内联 SVG（13 图层共用骨架＋每人发型/道具/配色增量），7 态状态机只切 `data-state`：待机呼吸眨眼、思考托腮冒问号、流式回答嘴型随 chunk 开合、安全拦截皱眉汗滴、交付/保存成功举臂星星、点击挥手跳一下＋人设台词气泡（5 秒收，预写文案库轮转，零 LLM 成本）。8 个挂载点按地盘换人；台词与气泡不重复播报（真实答案仍在 aria-live 区）。

![教练团](docs/screenshots/coach-team.png)

教练包（SVG/状态机/台词，`app/static/coach.js`）在 load 后 fetch＋textContent 注入——不是 `<script src=` 标签，零外部脚本契约照守；首屏只留挂载槽、空桩与占位尺寸，教练登场自带入场动画。`prefers-reduced-motion` 关循环动画但保留即时表情切换；移动端尺寸降档、命中区 ≥44px。

## 架构

```
用户 → FastAPI (SSE 流式)
         │
    LangGraph 状态图编排 (src/graph)
         │
    ┌────┼────┬──────────┐
    ▼    ▼     ▼          ▼
 Planner  Retriever  Writer  FactChecker
(任务拆解) (多源检索) (计划生成) (安全审查+冲突替换)
    │    │  │
    │    │  └── GraphRAG (Neo4j 知识图谱 338 动作节点多跳推理)
    │    └───── Agentic RAG (自评 + 改写 + 3 轮迭代)
    └────────── Skill 系统 (v3 插件化目录 + Planner v4 安全闸门)
         │
    ┌────┼────┬──────────┐
    ▼    ▼     ▼          ▼
 PostgreSQL  Neo4j   Redis   MinIO
 (pgvector)         (缓存+记忆)
```

上图是计划生成的主干链路。训练闭环（日志 → 统计 → 规则引擎 → 人工确认 → 写回长期记忆）复用同一套 FactChecker 与记忆模块，不另起一套编排。

## 技术栈

| 层级 | 技术 |
|------|------|
| Agent 编排 | LangGraph 状态图（主路径，含 checkpointer；`COACH_REVIEW_MODE=manual` 时启用 HITL `interrupt()` 送审）；命令式 Orchestrator 作为对照与降级保留，两套共享 `plan_finalization.py` 终态逻辑 |
| 协议 | FastMCP 完整协议实现（Tools + Resources + JSON-RPC 错误码） |
| 模型 | deepseek-chat + deepseek-reasoner 双模型架构 + 熔断器 |
| RAG | 向量检索（HNSW）+ 关键词检索 → RRF 融合 → LLM Re-rank |
| 知识图谱 | Neo4j + Cypher（动作→肌肉→器械→伤病 四类实体） |
| 向量化 | DashScope text-embedding-v4（1024 维，API 调用） |
| 缓存 | Redis 语义缓存（二级命中：精确 + 余弦相似度扫描） |
| 安全 | 三层安全门（伤病规则引擎 + embedding 语义匹配 + LLM 审查）+ **急症词表**（独立于伤病词表，命中即禁止给训练建议）+ **动作库校验**（库外动作名记入 warnings 供自查，**不阻断交付**，理由见上表）+ **冲突自动替换**（冲突动作交给重写循环换掉，换不掉才拒绝） |
| 成本与数据 | 当日 LLM 成本上限（Redis 计数，跨进程有效）；个人数据导出与删除 |
| 记忆 | 短期滑动窗口 + 长期记忆（带时间戳） |
| 评测 | 206 条 Golden Dataset + 三组消融实验 + E2E/RAGAS + Serving 压测 |
| 前端 | 单文件 HTML/CSS/JS（`app/static/index.html`，无构建步骤，无前端框架）+ SSE 流式；苹果式浅色主题，系统字体栈 + 单一强调色；移动端 ≤768/375 两档适配；动效签名只跑 compositor 属性（reduced-motion 与移动端降级）；训练执行面板进度落本机草稿、切走/刷新可续练；Slow-3G 首屏 ≤3s 硬线 |
| 部署 | Docker Compose（应用 + PostgreSQL + Neo4j + Redis + MinIO），带健康检查与重启策略 |

## 快速开始

```bash
# 1. 安装依赖（锁定版本，保证换机器也能构建出同一套依赖）
pip install -r requirements.lock

# 1b. 可选：跑 RAGAS 评测才需要
# pip install -r requirements-eval.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DeepSeek API Key 和 DashScope API Key
# 本地开发不想每次带 API 令牌时，显式设置 LOCAL_OPEN_MODE=1；
# 不设置时业务接口按失败关闭原则拒绝访问。

# 3. 启动全部服务（应用 + 四个依赖）
docker compose up -d

# 或只启动依赖、在宿主机跑应用：
# docker compose up -d postgres neo4j redis minio

# 4. 灌入种子数据（338 个动作 → PG + Neo4j）
python -m src.main --seed

# 5. 摄入知识库（162 篇文档；chunk 数量以实际摄入输出为准 → pgvector）
python -m src.rag.knowledge_ingestion --dir data/knowledge

# 6. 宿主机方式启动服务（容器方式已由第 3 步完成）
python app/server.py
# → 浏览器打开 http://localhost:8503
# → 接口文档（Swagger UI）http://localhost:8503/docs

# 日常运维
make backup                              # pg_dump → backups/*.sql.gz，默认留 7 份
make restore FILE=backups/xxx.sql.gz     # 覆盖式恢复，需交互确认
make migrate                             # 手动执行 alembic upgrade head
make verify-shared                       # 限流/熔断在实例间共享（需 Redis）
make verify-replicas                     # 两个真实进程共用一份配额
make audit                               # 锁定依赖的已知漏洞扫描
```

发布与回滚见 [docs/release.md](docs/release.md)；三个 SLI、Prometheus 抓取与告警规则见 [docs/observability.md](docs/observability.md)。

## 参与开发

静态检查、测试与事实基线的跑法见 [CONTRIBUTING.md](CONTRIBUTING.md)。系统**明确不做什么、做不到什么**见 [docs/known-limitations.md](docs/known-limitations.md)——那份文档比这份 README 更适合在被追问边界时引用。

## 执行脚手架（Harness）

模型之外的那层执行设施。它不是一个新模块，而是把原本散落在各处的执行能力登记到一起，让「脚手架」成为一个可讨论、可评测、可替换的层。

| 能力 | 承载模块 |
|------|---------|
| 编排与状态 | `src/graph/`（LangGraph 状态图 + checkpointer） |
| Agent 自主循环 | `src/harness/loop.py` |
| 工具注册 | `src/mcp/tool_registry.py` |
| 上下文管理 | `src/memory/conversation.py`（滑窗 + 异步摘要） |
| 人工闸门 | `src/hitl/` |
| 输出约束 | `src/core/goal_contract.py`、`src/agents/output_validation.py` |
| 失败恢复 | `src/llm/provider.py`（重试）、`src/harness/resilience.py`（墙钟超时） |
| 预算配置 | `src/harness/config.py`（唯一事实源） |

`src/harness/config.py` 集中所有执行预算（重试次数、重写轮次、循环步数、token 上限）。`tests/test_harness_contract.py` 会断言这些取值与各消费模块实际使用的常量一致，任何一处改了而另一处没跟上都会让测试失败。

**Agent 自主循环**（`src/harness/loop.py`）是 ReAct 式的可选路径：让模型自己决定调哪个工具、调几次。默认**关闭**——现有确定性流水线对训练计划生成这类任务是更合适的选择（路径可预测、可评测、延迟低）。自主循环面向知识问答这类步骤数事先未知的开放式任务。

```bash
# 启用自主循环（实验性）
HARNESS_AGENT_LOOP=1 python app/server.py
```

循环的三个要点：预算硬上限（`max_steps` + `token_budget`，没有刹车的 agent loop 等于失控的账单）；工具报错回喂模型而非中断流程，让它自己换策略；每步可挂 checkpoint 回调以支持续跑。

### 知识问答的两条路径

`Orchestrator.answer_question_stream` 是统一入口，按开关分发：

| | 固定流水线（默认） | 自主循环（`HARNESS_AGENT_LOOP=1`） |
|---|---|---|
| 检索 | 每次必查知识库 + 动作库，伤病题再查图谱 | 由模型决定查什么、查几次 |
| 延迟 | 可预测 | 波动 |
| 代码 | `_answer_question_fixed_stream` | `src/core/qa_agent.py` + `src/harness/qa_tools.py` |

**自主循环失败会自动回退到固定流水线**（预算触顶或调用异常时），并在事件流里明确告知用户——把一次提问赌在实验路径上是不负责任的。

两条路径**共用同一份安全实现**（`src/core/qa_safety.py`）：伤病相关的安全检测与硬约束若各存一份，迟早会漂移，而用户看不出自己走的是哪条路。`tests/test_qa_dispatch.py` 会断言这个共用关系。

```bash
# 对比两条路径的过程开销
python -m eval.compare_qa_paths --limit 5 --output eval/qa_path_compare.json
```

自主循环路径通过提示词协议（`src/harness/tool_calling.py`）驱动模型返回结构化 JSON，因为 `src/llm/provider.py` 尚不支持原生 function calling；解析失败会降级为「当作最终答案」并告警，宁可提前结束也不在解析错误上空转到预算耗尽。**该路径尚未在真实模型上端到端跑过**，其正确性由离线假模型测试保证（`tests/test_qa_agent.py`），不等同于真实链路的成功率。过程指标见 `eval/metrics/harness_metrics.py`（成功率、预算触顶率、工具调用有效率、错误恢复率、checkpoint 续跑正确性）。

## 性能与成本

下面这些数字来自本机重复执行的实测，口径与证据路径见 [项目事实基线](docs/project-fact-baseline.md)。**它们是特定模型、特定数据量下的观察值，不是 SLA 承诺**——模型单价、网络与服务商限流都会让实际值偏离。

| 指标 | 实测值 | 说明 |
|---|---|---|
| 计划生成端到端 | **226s → 47s** | 固定输入重复执行。三项优化叠加：子任务并发（检索 22.8s→3.9s）、重写单独使用轻量模型（单次 42~58s→5~8s）、重写循环收敛即停 |
| 单份计划成本 | **≈ ¥0.32** | 约 36 次模型调用，其中推理模型占约 91% 的开销。重写环节是成本大头 |
| 单次知识问答成本 | **≈ ¥0.01** | 检索 + 一次生成 |
| 并发 5 路问答 | **12.2s**（并行度 4.7×） | 墙钟耗时，非单次延迟累加 |
| 语义缓存命中 | **≈ 0s** | 同一份身体数据 + 同一目标命中同一份计划时直接返回 |

当日模型开销上限默认为 10 元，在 API 入口按请求方法拦截（见「技术栈」表的成本与数据一行）。上表是**做优化决策时的依据**，接口本身不承诺任何延迟。

## 评测与验证

```bash
make facts   # 只读统计动作、知识文档、评测样本与测试文件
make eval    # 评测
make test    # 默认测试
make e2e     # 离线/核心 E2E 检查
```

默认 `pytest` 通过 `pytest.ini` 排除 `integration/live`；这两类测试必须显式 opt-in，不代表默认离线测试覆盖真实外部服务。`make e2e` 仅运行当前仓库可用的离线/核心 E2E 检查，缺少真实依赖时必须明确失败或跳过，不伪造成功。评测数据集、历史状态、可比性和限制见 [评测索引](eval/README.md)。

演示与离线验证入口（不泄露密钥，也不需要真实 key）：

```bash
# 不需要真实 key；启动本地服务（业务依赖仍按现有配置工作）
python scripts/run_demo.py --mode demo --host 127.0.0.1 --port 8503

# 仅检查 full 配置，不安装或自动启动 PostgreSQL/Neo4j/Redis/MinIO
python scripts/run_demo.py --mode full --check

# 检查 demo 配置，不输出 .env 或任何 key
python scripts/run_demo.py --check

# 三条业务 SSE 离线验证；必须收到显式 done/error/cancelled terminal 事件
python scripts/run_e2e.py --json
```

`full` 模式只检查配置并要求 provider 已配置，不处理密钥，也不自动安装或启动外部服务。SSE 流在没有明确 terminal 事件时视为失败，EOF 不代表成功。当前项目未声明或安装 Playwright，因此不覆盖浏览器 E2E；现有前端契约测试仍属于静态/接口级验证。

```bash
python scripts/verify_project_facts.py --json
```

该命令只读统计当前仓库的动作、知识文档、评测样本和测试文件；输出中的 `warnings` 会报告 README 当前声称的块数并说明它为何无法被静态核验（块数据在 PostgreSQL，不在磁盘 JSON 里）。

## 项目结构

```
├── app/                          # FastAPI 后端 + 前端
│   ├── server.py                 # API 入口（SSE 流式）
│   └── static/index.html         # IRONMIND UI（整站唯一前端文件，样式与脚本内联）
├── src/
│   ├── agents/                   # 四 Agent（Planner/Retriever/Writer/FactChecker）
│   ├── harness/                  # 执行脚手架（预算配置/自主循环/超时）
│   │   ├── config.py             # 执行预算的唯一事实源
│   │   ├── loop.py               # ReAct 自主循环（可选路径）
│   │   ├── qa_tools.py           # 问答工具门面（知识库/动作库/图谱）
│   │   ├── tool_calling.py       # 提示词工具调用适配器
│   │   └── resilience.py         # 墙钟超时
│   ├── core/                     # Orchestrator 编排引擎
│   │   ├── qa_agent.py           # 问答自主循环路径（可选）
│   │   ├── qa_safety.py          # 问答安全检测与硬约束（两条路径共用）
│   │   ├── training_analytics.py # 训练统计 + 调整规则引擎（纯函数、无 LLM）
│   │   ├── training_advice.py    # 调整建议工件与采纳落库
│   │   ├── training_history.py   # 训练历史 → 生成 Prompt（输入侧单点真相）
│   │   ├── nutrition.py          # 热量/宏量/护栏/日拆分/餐分配（零依赖纯函数）
│   │   ├── diet_safety.py        # 饮食过敏/疾病/危机词表与冲突检测
│   │   ├── diet_service.py       # 饮食生成胶水（独立 JSON 链路，不进图）
│   │   ├── diet_finalization.py  # 饮食终态闸门（镜像训练侧六条件）
│   │   └── diet_analytics.py     # 摄入统计（纯函数、无 LLM）
│   ├── mcp/                      # FastMCP 完整协议实现
│   │   ├── exercise_server.py    # MCP 工具（接 PG 数据库）
│   │   └── tool_registry.py      # 工具注册门面
│   ├── parsers/                  # 上传文档解析（PDF/Word/MD/TXT；PDF 另有可选 MinerU 后端）
│   ├── rag/                      # RAG 五层检索体系
│   │   ├── agentic_rag.py        # 自评改写迭代检索
│   │   ├── knowledge_search.py   # RRF 融合 + LLM Re-rank
│   │   ├── food_catalog.py       # 食物库（生熟状态/别名/过敏标签/替代候选）
│   │   └── semantic_cache.py     # Redis 语义缓存（二级命中）
│   ├── graphrag/                 # Neo4j 知识图谱检索
│   ├── llm/                      # LLMProvider 多模型管理 + 熔断器
│   │   └── provider.py           # chat + chat_stream + JSON mode
│   ├── memory/                   # 多轮对话 + 长期记忆（带时间戳）
│   ├── storage/                  # PG/Neo4j/Redis/MinIO 客户端
│   │   ├── training_log_store.py # 训练日志存储（主表 + 明细同事务写入）
│   │   ├── diet_plan_store.py    # 饮食计划存储（保存闸门同训练侧）
│   │   ├── diet_log_store.py     # 饮食记录（餐为原子单位，upsert 覆盖 + custom 钳制）
│   │   └── document_store.py     # 会话级文档库（上传资料）
│   ├── skills/                   # Skill 系统（SkillLoader 自动发现）
│   ├── a2a/                      # A2A 消息总线（Task/Artifact）
│   ├── hitl/                     # 安全规则引擎（关键词 + embedding 语义 + 冲突定位）
│   ├── security/                 # API 守卫 + 出网文本标识符剥离
│   └── models/                   # Pydantic 数据模型
├── skills/                       # Skill 插件目录（SKILL.md + references + scripts）
│   ├── muscle_building/
│   ├── fat_loss/
│   └── exercise_analysis/
├── tests/                        # 测试用例（数量以 pytest 实际收集为准）
├── scripts/                      # 数据工具
│   ├── fetch_knowledge.py        # PubMed 爬取
│   ├── translate_knowledge.py    # LLM 翻译改写
│   ├── expand_exercises.py       # LLM 扩展动作库
│   ├── expand_knowledge.py       # LLM 扩展知识库
│   └── create_hnsw_indexes.sql   # HNSW 索引迁移
├── eval/                         # 评测框架（206 条 Golden Dataset + 消融/E2E/RAGAS/压测）
├── docs/screenshots/             # 界面截图（README 用）
├── data/knowledge/               # 健身知识库（162 篇文档；chunk 数量以实际摄入输出为准）
├── run_mcp_server.py             # MCP 独立服务器（stdio/SSE/HTTP）
├── docker-compose.yml
├── requirements.txt              # 运行时依赖（API 版向量化，不含 torch）
└── requirements-eval.txt         # 可选：RAGAS 评测依赖
```

## 扩展知识库（可选）

```bash
# 从 PubMed 爬取运动科学文献
python scripts/fetch_knowledge.py

# 翻译改写为中文健身科普文章
python scripts/translate_knowledge.py

# LLM 批量扩展动作库 / 知识库
python scripts/expand_exercises.py
python scripts/expand_knowledge.py

# 增量摄入（只处理变更文件）
python -m src.rag.knowledge_ingestion --dir data/knowledge --incremental
```

## 边界与说明

当前版本定位为 **localhost 本地部署：游客可直接使用，也可注册本地账号**。账号解决的是「同一台机器上谁是谁」——登录后训练档案、长期记忆与训练日志归到账号名下，换设备或清缓存不会丢；不登录则以本机浏览器标识为身份，功能完整可用。

账号为**本地演示级**：密码经 scrypt 加盐哈希存储（强度参数写在哈希串里，便于日后调整时仍能验证旧记录），会话走 HttpOnly Cookie、服务端只保存令牌的摘要。它**不是**公网多租户服务——没有注册审核、邮件找回、密码策略与权限分级，请勿使用真实密码。登录、审核创建与解除、数据导出与删除会写入只追加的审计表，可通过 `/admin/audit-events` 查询。安全审查本身是完整的（拦截、自动替换、拒绝三条路都实测过），但这个项目**没有"人工审核员"这个角色**：需要专业判断的情形一律走「拒绝 + 指路」，不排队等人放行。整体也不承诺生产服务等级。

可复核数字、证据路径、未核验口径与推荐边界话术，见 [项目事实基线](docs/project-fact-baseline.md)。

项目自 **2026-04** 起在本地开发，**2026-07-01 初始化 Git 仓库**并开始产生提交历史，因此 `git log` 的最早提交晚于实际开工时间。详见 [项目事实基线](docs/project-fact-baseline.md) 的「未核验与历史结果」一节。

---

作者：gakki
