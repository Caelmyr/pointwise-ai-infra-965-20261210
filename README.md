# QuarryBench · 模型评估发布台

Python 3.11，纯标准库。进入工程根目录后可直接运行。

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -I ops/run_tests.py
PYTHONPATH=src python3 -m quarrybench --root /tmp/quarrybench-demo demo
PYTHONPATH=src python3 -m quarrybench bench --samples 1500 --repeats 5
PYTHONPATH=src python3 -m quarrybench fuzz --cases 35 --seed 1384
```

来源独立性处置（任意样本与凭证可复用，固定基准收缩训练为默认承诺）：

```bash
python3 -I ops/remediate.py --root /tmp/qb-release \
  --samples fixtures/samples.ndjson \
  --receipt control fixtures/receipts-control.json \
  --receipt revision fixtures/receipts-revision.json \
  --mode fixed-benchmark --width 1 5 --out deliverables
```

`ops/` 下脚本只调用产品入口，并按脚本自身位置锚定 `src/`，因此可从干净工作目录以 `python3 -I` 运行，不依赖当前目录或 `PYTHONPATH`。

QuarryBench 为离线文本模型团队保管训练和评估样本、来源凭证以及发布记录。研究员用清单选择两边的样本。Runner 训练一个可重复的投票模型，装载评估批次，将逐槽预测、混淆矩阵、行准确率与评估范围一起交付。相同记录可多次写入，结果可在另一进程中重读。`independence-audit` 按凭证传递闭包识别跨分区同源样本，`issue` 可强制来源独立性，`source-score` 让每个独立评估来源等权贡献且保留来源内每条样本的预测。

## 读取运行结果

```bash
export PYTHONPATH=src
python3 -m quarrybench --root /tmp/quarrybench-demo call score --json '{"reference":"demo-report"}'
python3 -m quarrybench --root /tmp/quarrybench-demo call outcomes --json '{"reference":"demo-report","limit":3}'
python3 -m quarrybench --root /tmp/quarrybench-demo call trace --json '{"manifest":"demo-manifest","part":"eval","width":5}'
```

`import-ndjson NAME PATH` 接收样本文件。`call` 接受 `--json` 或 `--input`，用于录入凭证、检查范围、发布清单、查阅结果。`run MANIFEST --width 1 --name REPORT` 执行训练和评估。每个命令输出 JSON。评估载体支持固定批宽，`trace` 会显示槽位及有效位。行报表的默认运行宽度为 1。

```bash
python3 -m quarrybench --root /tmp/quarrybench-demo serve --host 127.0.0.1 --port 20550
```

访问 `GET /healthz` 查看服务状态，`GET /routes` 查看 HTTP 动作与方法。请求字段及结果含义见 [接口规格](docs/SPEC.md)。对象关系和持久化待机行为见 [设计文档](docs/DESIGN.md)。

## 可选容器运行

```bash
docker compose up --build
```
