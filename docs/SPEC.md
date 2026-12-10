# 接口规格

## 数据导入

`import-ndjson NAME PATH` 等价于在 `ingest` 动作传入 `name` 与 `raw`。样本字段为 `id`、`partition`、`signal`、`label`、`content`。`partition` 取 `train` 或 `eval`，标签是整数 0 或 1。`signal` 是离散特征编号，取 0–65535。每个快照中一条样本只能出现一次，且两个分区均须有数据。

`attach` 接收 `dataset_ref`、`raw` 和可选 `name`。`raw` 为凭证数组，字段为 `left`、`right`、`relation`、`receipt`。关系可为 `variant`、`crop`、`translation`、`release-copy`，统一视为无向的人工确认记录。凭证编号在当前快照内唯一，凭证两端必须是该快照的样本 ID。不同凭证可以佐证同一对样本。

```bash
PYTHONPATH=src python3 -m quarrybench --root /tmp/quarrybench-dev import-ndjson corpus fixtures/samples.ndjson
```

`fixtures/receipts-control.json` 和 `fixtures/receipts-revision.json` 是 `attach` 中 `raw` 的两个样例，可分别用不同 `name` 发布。查询 `dataset`、`lineage` 使用形参 `reference` 或 `dataset_ref` 与 `evidence_ref`。名称和对象摘要均可作引用。

## 清单和模型

`issue` 接收 `dataset`、`lineage`、`fields` 和可选 `name`。`fields` 接受 `train` 和 `eval` 样本 ID 数组，以及 `scope` 与 `note`。省略样本 ID 数组时使用整个分区。`fixed-benchmark` 要求包含原评估集合。`reissued-evaluation` 要求不同的评估集合和审批说明。`preview` 使用 `dataset_ref`、`lineage_ref` 与 `fields`，可事先检查成员和标签数量。

`run` 使用 `reference` 与 `width`，可选 `name`。模型只用训练样本拟合，以特征内标签票数分类。票数打平时取 1。未见特征按训练集总体票数预测。`model` 输出训练成员、全局回退值和每个信号的票数。`predict` 接收 `reference` 与 `signals`，从已发布模型推断。

## 评分记录

`score` 接收 `reference`，返回清单及模型摘要、预测表摘要、评分范围、计划行数、计数槽数和混淆矩阵 `[TN, FP, FN, TP]`。准确率以可无损读取的有理数字符串表示。`outcomes` 可选 `start`、`limit`，返回 ID、预测、真值、批次、槽位和载体的 `active` 标志。`score-diff` 的 `before_ref`、`after_ref` 必须拥有同一比较键。

HTTP GET 通过查询参数传入动作参数，POST 接收相同参数组成的 JSON 对象。未知记录返回 404，已占用名称返回 409，参数错误返回 400。`GET /routes` 是动作目录。
