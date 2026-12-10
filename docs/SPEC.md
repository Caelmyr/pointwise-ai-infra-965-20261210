# 接口规格

## 数据导入

`import-ndjson NAME PATH` 等价于在 `ingest` 动作传入 `name` 与 `raw`。样本字段为 `id`、`partition`、`signal`、`label`、`content`。`partition` 取 `train` 或 `eval`，标签是整数 0 或 1。`signal` 是离散特征编号，取 0–65535。每个快照中一条样本只能出现一次，且两个分区均须有数据。

`attach` 接收 `dataset_ref`、`raw` 和可选 `name`。`raw` 为凭证数组，字段为 `left`、`right`、`relation`、`receipt`。关系可为 `variant`、`crop`、`translation`、`release-copy`，统一视为无向的人工确认记录。凭证编号在当前快照内唯一，凭证两端必须是该快照的样本 ID。不同凭证可以佐证同一对样本。

```bash
PYTHONPATH=src python3 -m quarrybench --root /tmp/quarrybench-dev import-ndjson corpus fixtures/samples.ndjson
```

`fixtures/receipts-control.json` 和 `fixtures/receipts-revision.json` 是 `attach` 中 `raw` 的两个样例，可分别用不同 `name` 发布。查询 `dataset`、`lineage` 使用形参 `reference` 或 `dataset_ref` 与 `evidence_ref`。名称和对象摘要均可作引用。

## 来源独立性

凭证是无向的人工确认记录，同一来源可经多张凭证串联，样本 ID 与原文可以不同。`independence-audit` 接收 `dataset_ref`、`evidence_ref` 与可选的 `train`、`eval` 成员数组（缺省取整个分区），对凭证做并查集传递闭包，返回：

- `components`：每个确认来源的成员、分区分布和可核查的凭证链；
- `eval_rows`：每条评估样本的来源、共享的训练成员、命中凭证及 `affected` 标志；
- `affected_eval` 与 `affected_ratio`：受影响评估样本及其占原评估范围的比例（有理数字符串）；
- `undocumented_eval`：没有任何凭证、须独立看待的评估样本；
- `independent_eval_sources` 与 `eval_source_groups`：独立评估来源数及分组，无凭证样本各自成为一个单例来源。

直接跨分区普查（`attach`/`lineage` 的 `crossing_pairs`、`direct_eval_rows`）只枚举直接凭证对，会漏判经凭证链间接同源的样本；`independence-audit` 因此是判断训练/评估来源独立性的可重复入口。

## 清单和模型

`issue` 接收 `dataset`、`lineage`、`fields` 和可选 `name`。`fields` 接受 `train` 和 `eval` 样本 ID 数组，以及 `scope` 与 `note`。省略样本 ID 数组时使用整个分区。`fixed-benchmark` 要求包含原评估集合。`reissued-evaluation` 要求不同的评估集合和审批说明。`fields.require_independence` 为 `true` 时，发布前会按传递闭包强制校验实际参与成员之间不存在确认同源；存在跨分区来源即返回 400。严格清单内嵌 `independence` 保证块（受影响样本、独立来源数、无凭证样本），重开时重新计算并校验。省略该字段的历史清单仍可正常读取。`preview` 使用 `dataset_ref`、`lineage_ref` 与 `fields`，可事先检查成员、标签数量和来源独立性审计，且不写入对象。

`run` 使用 `reference` 与 `width`，可选 `name`。模型只用训练样本拟合，以特征内标签票数分类。票数打平时取 1。未见特征按训练集总体票数预测。`model` 输出训练成员、全局回退值和每个信号的票数。`predict` 接收 `reference` 与 `signals`，从已发布模型推断。

## 评分记录

`score` 接收 `reference`，返回清单及模型摘要、预测表摘要、评分范围、计划行数、计数槽数和混淆矩阵 `[TN, FP, FN, TP]`。准确率以可无损读取的有理数字符串表示。`outcomes` 可选 `start`、`limit`，返回 ID、预测、真值、批次、槽位和载体的 `active` 标志。装载器在末批复制最后一个有效槽作为补位以保持固定张量形状，补位槽 `active=false`，既不进入预测表也不计入混淆矩阵，因此批宽不改变有效支持、预测明细或发布范围。`score-diff` 的 `before_ref`、`after_ref` 必须拥有同一比较键。

`source-score` 接收评分记录 `reference`，在已发布预测之上按独立评估来源等权评分：每个确认来源（无凭证样本为单例来源）权重相同，来源内每条有效样本仍保留各自的预测和评分记录，不靠单条样本代表整个来源。返回每个来源的成员、支持数、来源内准确率与逐条记录，以及 `row_accuracy`、`source_equal_accuracy`（有理数与六位小数）和独立来源数。

## 处置流程

`ops/remediate.py` 只通过产品入口驱动完整处置链，可用于任意样本和凭证：录入样本与各版凭证、对每版凭证运行 `independence-audit`、发布处置前后清单、按给定批宽真实执行训练评估并产出 `source-score`，最后写出发放报告。两种承诺：

- `--mode fixed-benchmark`（默认）：保留固定基准的全部评估成员，收缩训练成员直到两边无确认同源；评估比较键不变，原范围与重发范围可直接 `score-diff`。
- `--mode reissued-evaluation`：保留全部训练成员，把受影响来源移出评估并签发带审批说明的新评估范围，比较键随之改变。

`ops/run_tests.py` 用 Python 3.11 标准库从干净工作目录运行全部回归测试。两者都以 `python3 -I` 调用，包路径按脚本自身位置锚定，不依赖当前目录或环境变量。

HTTP GET 通过查询参数传入动作参数，POST 接收相同参数组成的 JSON 对象。未知记录返回 404，已占用名称返回 409，参数错误返回 400。`GET /routes` 是动作目录。
