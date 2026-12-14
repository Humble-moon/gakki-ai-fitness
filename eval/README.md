# 评测索引与使用边界

本目录保存历史评测结果及其可解释的元数据。`evaluation_manifest.json` 是结果索引，不覆盖或改写原始 JSON。

## 数据集与类型

- Golden Query **母集 206 条**（`golden_dataset/queries.json`）。2026-09-03 动作检索消融各组**实跑 170 条**：排除 `category=injury` 的 36 条（依赖医学知识库）。`results.json::ablation` 记录 `A-VectorOnly`（纯向量）、`B-AgenticRAG`（双路与自评/改写）、`D-HybridRRF`（单轮双路 RRF，无自评/改写），没有 C 组。详见[动作检索消融报告](EVAL_REPORT.md)。
- 知识检索子集：54 条自动生成并人工复核的问题（`retrieval`）。该子集的多标签 Recall 可能按相关文档数累计，必须以 manifest 的 `metric_definition` 解读，不能与普通单标签 Recall 直接比较。
- 条件上下文生成集：10 条（`generation_conditioned`），给定正确上下文后评估生成质量，不是完整检索 E2E。
- RAGAS 子集：68 条（`ragas_subset`），不是 206 条全量。
- 本地负载结果：`load_local`；不等同于生产 SLA。

## 指标约定

普通 `precision`、`recall`、`ndcg`、`mrr` 以及其 `@K` 变体必须位于 `[0, 1]`。若指标采用多标签、累计覆盖或其他特殊定义，必须在对应条目写明 `metric_definition`，并保留 `known_limits`。

运行校验：

```bash
python eval/scripts/validate_metrics.py --manifest eval/evaluation_manifest.json
```

## 历史结果与离线演示

- `results_pre_hybrid_rerun_20260903.json` 只有 A 组（170 条）；`results_historical_20260717.json` 是早期 A/B/C 消融（每组 59 条）。缺失结果不能补成 0，历史或小样本不能外推，也不能和现行 A/B/D 直接横比。
- [`thesis_demo/`](thesis_demo/) 是历史检查点证据。旧记录展示了当时的正常交付、暂停待审和跨进程恢复。旧脚本说明记载部分节点调用真实模型，规划、检索和缓存用了替身；不是完整真实链路，也不是当前默认审核模式的验收。复核时只读归档 JSON，不运行旧脚本（它会读本地配置并覆盖检查点证据）。
- [答辩离线演示](../docs/defense-demo.md) 用真实路由与状态图、替身模型和隔离合成存储。`scripts/run_e2e.py` 则用替身编排器检查 SSE 协议。这两者都不是检索质量或在线模型实验。库外动作名提示只反映覆盖，不能当作安全判定或模型幻觉率。
- `validate_metrics.py` 读取已有结果与 manifest，检查清单和指标，不运行模型、检索或读取 `.env`。若另做评测，先确认语料、题集、组配置、模型和计分口径一致；真实依赖、真实模型和 mock 回归各自登记。
