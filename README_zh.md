<div align="center">
  <h1>Infiniflow Benchmarks</h1>
  <p><strong>面向 <a href="https://github.com/infiniflow/ragflow">RAGFlow</a> 的开放、可验证评测结果、参数配置与提示词仓库。</strong></p>
  <p>
    <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/English-DFE0E5"></a>
    <a href="./README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/简体中文-DBEDFA"></a>
    <a href="./LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-2e6cc4"></a>
  </p>
</div>

本仓库收纳 RAGFlow 公开评测的运行脚本、参数配置、提示词与可核验结果归档：

- **分赛道评测（Benchmarks）**：按能力赛道组织端到端评测（当前已发布 Memory 赛道的 BEAM-100K，结构上可直接扩展其他切分、Memory 模式以及 RAG 检索等赛道）。
- **锁定基线与 Profile（Pinned Baselines & Profiles）**：明确锁定 RAGFlow 与评测器的 commit、不可变版本化提示词（`prompts/`），以及支持 `extends:` 继承的 YAML Profile（`benchmark-runner/profiles/`）。
- **可核验归档（Verifiable Archives）**：每条公开成绩均对应 `results/` 下的不可变实验目录，包含完整逐题作答与判分记录（`questions.jsonl.gz`），由 CI 离线重算并做脱敏扫描（`ragflow-bench verify`）。

## 评测总览（当前基线）

| 赛道 | 评测集 | 模式 | 分数 | RAGFlow 版本 | 抽取与巩固 | 作答模型 | 裁判模型 | 详情 |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| Memory | [BEAM-100K](results/memory/beam/README.md) | `facts` | **76.99%**（Rubric 均分） | [`7505466f7`](https://github.com/infiniflow/ragflow/commit/7505466f705b77d18ec2488adee1dd67ae1ae059) | DeepSeek V4.1 Flash (1214) | DeepSeek V4.1 Flash (1017) | DeepSeek V4.1 Flash (1017) | [榜单与复现指南](results/memory/beam/README.md) · [报告卡](results/memory/beam/100k/20261221-ragflow-facts-7505466f7/README.md) |

> 各评测集的完整历史跑分、外部参考对比、能力细项分解与详细复现步骤，均维护在对应的 `results/<track>/<dataset>/README.md` 页面中。

## 目录结构

```text
results/              各评测集榜单与指南页、不可变实验归档、外部参考、基线指针
prompts/              不可变版本化的评测侧作答提示词
benchmark-runner/     CLI (`ragflow-bench`)、锁定基线、数据集与 Profile 配置、Schema、单测
METHODOLOGY.md        数据集哈希、评分细则与 RAGFlow 主仓服务端提示词链接
```

## 快速开始

环境要求：**Python 3.11+** 与 [`uv`](https://docs.astral.sh/uv/)。

```bash
cd benchmark-runner
uv sync                    # 离线核验与第三方重判所需依赖
uv sync --extra parquet    # 可选：端到端重跑时自动下载 Hugging Face parquet 数据集
test -f .env || cp .env.example .env       # 执行 rejudge / run-beam 时填入接口地址与 API Key
```

### 常用命令（`ragflow-bench`）

```bash
# 1. 离线核验 —— 从 questions.jsonl.gz 重算分数，校验哈希、Schema 与脱敏（无需 API Key）
uv run ragflow-bench verify

# 2. 第三方独立重判 —— 用任意 OpenAI 兼容模型重判归档答案（无需部署 RAGFlow）
uv run ragflow-bench rejudge \
  --run ../results/memory/beam/100k/20261221-ragflow-facts-7505466f7 \
  --judge-model gpt-4.1-mini --limit 40

# 3. 端到端评测 —— 入库 -> 巩固 -> 召回 -> 作答 -> 裁判（1 题快速冒烟，仅入库 1 段对话）
uv run --extra parquet ragflow-bench run-beam \
  --profile profiles/ragflow/memory/beam-100k-facts.yaml \
  --limit 1 --output ./runs/beam-smoke

# 4. 独立执行脱敏扫描（`verify` 中也会自动运行）
uv run ragflow-bench sanitize
```

复现公开成绩时，请将 `RAGFLOW_RERANK_ID` 设为当前 RAGFlow 实例中 Qwen3 重排模型的完整 ID。完整的 RAGFlow 启动准备、模型 ID 配置、换自定义模型、断点续跑（`--resume`）与复用已有 Memory（`--reuse-memory`）教程，请见 [BEAM 详细复现指南](results/memory/beam/README.md#step-by-step-guide)。

### 配置与归档约定

- **配置优先级**：`CLI 显式参数 > 环境变量（自动读取 .env）> --profile YAML（支持 extends: 继承）> 通用安全默认值`。`thinking` / `reasoning_effort` 等扩展字段仅在 Profile 或 CLI 显式指定时发送。
- **跨供应商密钥隔离**：仅当 `JUDGE_BASE_URL` 与 `ANSWER_BASE_URL` 指向同一服务地址时，才允许 `JUDGE_API_KEY` 自动复用 `ANSWER_API_KEY`；跨服务地址必须分别配置。
- **分阶段断点续跑**：`run-beam` 会将入库、召回、作答、判分四个阶段实时写入本地 `checkpoints.sqlite3`（已 gitignore）；中断后传入 `--resume --output <原目录>` 即可跳过已完成阶段继续执行。
- **归档目录规范**：每个正式实验目录包含 `manifest.json`、`summary.json`、`questions.jsonl.gz` 以及手写维护的 `README.md` 报告卡。

## 发布新跑分流程

1. 将完成的实验归档放入 `results/<track>/<dataset>/<split>/<run_id>/`（含 `manifest.json`、`summary.json`、`questions.jsonl.gz` 和 `README.md` 报告卡）。
2. 在 `benchmark-runner/` 下运行 `uv run ragflow-bench verify` 与 `uv run pytest -v`，确认离线重算、哈希、Schema 和脱敏全部通过。
3. 手动更新对应评测集页面（`results/<track>/<dataset>/README.md`）；若更新当前官方基线，同步更新 `results/baselines.json` 与本页顶部总览表。
4. 提交 PR，GitHub Actions 会自动执行 `pytest` 与 `ragflow-bench verify`。
