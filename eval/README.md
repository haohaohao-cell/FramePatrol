# 帧巡事件级评测 · 验收入口

在含 `requirements.txt` 的项目根目录装好依赖后，运行 `python -m zhunxun.evaluate`。默认读取 `eval/standard` 的 11 段标注及已有预测，离线复算两次，不用原片，不重新推理。`eval/replay` 是严格主结果，`eval/replay/overlap` 是宽松对照。历史工作区 `eval` 根层的两段标注与 `merged_1223` 只是旧底稿，不再是默认输入，验收包只带 `standard`。

| 计分规则 | 命中 / 漏报 / 误报 | 召回率 | 精确率 | F1 | 误报占告警 |
|---|---|---:|---:|---:|---:|
| 严格：时间交并比 > 0.50 | 34 / 11 / 29 | 75.6% | 54.0% | 0.630 | 46.0% |
| 宽松：时间有正重叠 | 38 / 7 / 25 | 84.4% | 60.3% | 0.704 | 39.7% |

## 文件对应关系

- `standard/manifest.csv` 逐片指向 `standard/rules/` 的区域配置。每片一个通道区域；若以后同片有多个区域，应另加区域 ID。
- `standard/labels.csv` 有 45 起持续至少 8 秒的占用；`near_miss.csv` 有 6 次满 6 秒但不足 8 秒的短停，不能算正例。两者各自从 1 编号。没有实测距离就留空。
- `standard/frozen.json` 保留原文件指纹、视频清单、组员原记录和六处疑点的模型判读。未做独立双人盲标。
- `standard/inputs/predictions.csv` 是 63 条已存告警。旁边的 `summary.json` 是原始历史轮次，复算只读每段时长，不读历史分数作为答案。两段旧预测加上新增九段的实际推理。时间在原 CSV 中保留至十分之一秒，与未舍入区间对照，两种口径的计数均不变。
- `standard/benchmarks/` 为严格参考结果；其 `overlap/` 是宽松对照。各有逐片指标、配对结果、报告。复算不是推理，速度列空白。`standard/stability.json` 来自另一次 20 段连续运行测试，不能当作准确率评测。

## 指定计分方式或重新推理

```powershell
.venv\Scripts\python -m zhunxun.evaluate --mode strict
.venv\Scripts\python -m zhunxun.evaluate --mode overlap
.venv\Scripts\python -m zhunxun.evaluate --infer --videos-dir 视频内容 --out-dir eval/fresh
```

最后一条需要另备原片。换批次要一起传 `--manifest`、`--labels`、`--near-miss`、`--events-csv` 以及独立输出目录。实拍通道占用用 8 秒；程序内置演示样例用 3 秒。时间偏移是预测起点加阈值再减标注起点，不是界面延迟。
