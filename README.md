# 帧巡 FramePatrol

面向校园夜间安全巡检的**离线**视频事件分析系统。导入固定机位视频 → 自适应抽帧 →
YOLOv8n（ONNX，CPU）检测 → 按「区域 + 类别 + 持续时长 + 冷却」判定事件 → 输出告警、
证据帧与 HTML 巡检报告。纯 Python、不调用云 API、不依赖 GPU。

> 第 11 组｜组长：郝仁昱。郭欣翰负责集成测试、评测与打包验证。
>
> 当前状态：**桌面端主流程已跑通，立项目标部分达成**。登录 → 导入视频 → 后台分析（可取消、显示剩余时间）
> → 事件列表 → 证据与原视频回放 → 人工复核 → 统计图表 → HTML 巡检报告 / CSV 导出，
> 已在样例视频上走通全流程。pytest 共 160 项，需按 `requirements.txt` 装齐 OpenCV/onnxruntime。
>
> **结项演示｜北京邮电大学国际学院 · 第 11 组**
> 在解压后的项目根目录（能看到 `requirements.txt`）打开 PowerShell，依次执行：

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m zhunxun.app
```

首次安装依赖需要网络或本地安装包，运行与推理不需要联网。首次管理员登录 `admin` / `admin123` 后须先改密。演示时点“使用样例视频”→“开始分析”→双击首条→回放和复核→导出。样例使用 **3 秒规则**，本机实测得到 3 条事件，不能拿样例计算正式的召回率。

**统一验收入口：11 段、45 起通道占用，63 条预测**（不需要原片）。关闭图形界面后在同一目录运行：

```powershell
.venv\Scripts\python -m zhunxun.evaluate
```

同一份输入独立匹配两次。主结果见 `eval/replay/metrics.csv`（严格：时间交并比 > 0.50，命中 34、漏报 11、误报 29）；对照见 `eval/replay/overlap/metrics.csv`（正重叠：命中 38、漏报 7、误报 25）。复算不运行模型，耗时和吞吐留空。默认从 `eval/standard/` 读取 11 段联合标注和已存预测，不使用工作区根层历史两段。详见 [评测说明](eval/README.md) 和 [打包说明](docs/打包说明.md)。

**换片提醒**：内置样例只选左侧通道，离开间隔 1 秒，关闭空场与精细扫描。切回普通文件时自动恢复选样例前的规则与间隔。首次加载普通视频默认不选演示规则。机位变更后仍需核对区域；重现实拍应只选该机位对应的规则，间隔 2.5 秒，使用首帧作为空场。

---

## 1. 一键跑通（示例视频）

装好依赖后，从项目根目录运行：

```powershell
.venv\Scripts\python -m zhunxun.run_minimal `
  --video zhunxun\data\samples\vtest.avi `
  --rules zhunxun\resources\rules.demo.json `
  --db zhunxun\data\demo_run\zhunxun.db `
  --data-dir zhunxun\data\demo_run `
  --max-gap 1.0 `
  --json-out zhunxun\data\demo_run\run.json
```

结项核验（2026-12-15，Python 3.13.9，CPU，6 推理线程）：

| 指标 | 结果 |
|---|---|
| 视频 | 768×576 @ 10 fps，79.5 s，795 帧 |
| 采样 | 155 帧，1.95 fps，较固定 5 fps 降 **61.1%** |
| 检测 | 1278 个目标，平均单帧推理 119.4 ms |
| 事件 | **3 条**（16.5–31.9 s、52.3–57.9 s、61.5–75.2 s） |
| 证据 | 3 张带区域、检测框和时间戳的 JPEG |
| 速度 | **2.50× 实时**（本次耗时 31.85 s，实际受机器和负载影响） |

上表对应 12 月 15 日的源码样例记录。12 月 25 日第 11 版 Windows 免安装包在本机新目录解压后，用命令行完整运行同一 768×576 样例，程序计时 13.65 秒，三条事件区间和证据数量一致。两次运行的时间不能替代单独的 720p 性能评测。

提交包的 `示例输出/` 保留原样例数据库、证据图和摘要；`sample.html` 已用修订版导出逻辑从同一数据库重新生成。三条记录均未复核，已复核误报率应显示“—”。样例库不含真实用户，不要替换程序运行库。

模型文件 `zhunxun/resources/models/yolov8n.onnx` 已随仓库放置（来源与 SHA256 见
[`models/README.md`](zhunxun/resources/models/README.md)）。缺失时可用该 README 里的
镜像命令重新下载。

---

## 2. 图形界面

```powershell
.venv\Scripts\python -m zhunxun.app
```

首次启动会自动创建管理员 `admin` / `admin123`，**首次登录会强制设置新密码**，之后登录页不再显示初始密码；
同时把 `rules.json`、`rules.demo.json` 导入规则表。**演示最快路径**：导入分析 → 「使用样例视频」→ 开始分析（本机约半分钟）→
分析成功自动进入本次事件列表，双击任意一条。取消或失败不跳转，查看状态栏与任务进度。普通刷新保留手动筛选，从任务页切换视频则重置状态和等级。

**不完整视频**：按实际读取帧数估算处理时长。片头提供总帧数时允许最多两帧的索引误差，明显提前结束会标记失败，不计满进度。完全无法读取也会报错。若容器未提供帧数，无法仅凭 EOF 判断是否缺少片尾；按实际读取时长记录。主动设置 `--max-seconds` 不会被误判为中断。失败和取消任务中可能已有部分事件，不代表全片结果。

| 页面 | 能做什么 |
|---|---|
| 登录 / 注册 | PBKDF2 校验；失败写审计；停用账号无法登录。登录页“没有账号？注册”可自助注册**值班员**（用户名格式、密码强度、重名（不区分大小写）在服务层校验，写 `user_register` 审计）；管理员只能由管理员创建；`config.auth.allow_register=false` 可关闭注册 |
| 导入分析 | 选视频/样例，首帧叠加规则区域预览；选点位、勾选本次规则；可比对空场画面找静置物品；后台分析，进度 + 预计剩余时间，可取消 |
| 视频任务 | 分析成功自动跳至本视频并清除旧的状态与等级筛选；失败或取消不跳转。双击任务也可重新定位。管理员删除任务后，已失效的详情与复核按钮随之清空 |
| 事件列表 | 按视频、复核状态、告警等级组合筛选；CSV 和 HTML 按这三个条件导出。HTML 卡片、图表、时间轴与明细使用同一批事件 |
| 事件详情 | 证据帧（检测框 + 区域 + 时间戳）；事件前 2 秒/开始/中段/结束/后 2 秒五张关键帧；**原视频回放**（拖动、播放、事件进行中区域变红）；确认/误报/撤销，复核后自动跳到下一条待复核 |
| 统计报表 | 5 张数字卡片 + 4 张图（按规则、严重等级、按点位、复核状态），误报率按已复核事件计算 |
| 规则配置 | **在视频首帧上点击画区域**（拖动顶点、右键删点）；设类别/持续/置信度/冷却/等级；JSON 导入导出；值班员修改会被服务层拒绝并写审计 |
| 用户管理 | 新增用户、停用/启用、改密码。备份先校验临时快照，再替换目标。恢复前自动备份，校验八表、关键字段、外键和库完整性；从界面恢复还须有可用管理员，成功后重新登录 |
| 日志查询 | 仅管理员可见，两个页签：**审计日志**（登录、越权、账号/规则变更、复核、备份导出）按用户/操作/日期/关键字筛选；**运行日志**（`data/logs/zhunxun.log` 及轮转文件，含异常堆栈）按级别/日期/关键字筛选、看完整堆栈、打开日志文件夹；两者都能导出 CSV |

在「统计报表」查看全库统计，回到「事件列表」按当前筛选导出。源码版的导出文件默认在 `zhunxun\data\exports\`。HTML 报告内嵌图表和可用的证据缩略图，视频数与时长按所选视频统计。误报率为筛选结果中误报数除以已复核数；尚未复核显示“—”，而非 0%。证据缺失或损坏时该行保留并标明“无证据图”。

---

## 3. 这一版到底做了什么

```
┌──────────────┐   frame    ┌─────────────────┐  sampled   ┌──────────────┐
│ cv2.VideoCapture │ ───────> │ AdaptiveSampler │ ─────────> │ YoloV8Onnx   │
│ 逐帧解码          │          │ 帧差/清晰度/场景  │            │ letterbox    │
└──────────────┘            └─────────────────┘            │ 解码/NMS     │
                                                             └──────┬───────┘
                                                                    │ detections
                                                                    ▼
┌──────────────┐  event+evidence  ┌─────────────────┐  ROI+dwell  ┌──────────────┐
│ SQLite 8 表   │ <─────────────── │ VideoPipeline   │ <────────── │ RuleEngine   │
│ videos/events │                  │ 证据帧/进度/统计  │             │ 类别/冷却     │
│ evidence/...  │                  └─────────────────┘             └──────────────┘
└──────────────┘
```

已实现：

**AI 核心**
- `ai_core/detector.py`：ONNX 加载、letterbox、`1×84×8400` 解码、COCO 类别过滤、
  纯 numpy NMS、原图坐标还原、单帧计时。
- `ai_core/sampler.py`：帧差能量 0.5 + 拉普拉斯清晰度 0.3 + 场景切换 0.2 的自适应采样，
  低负载 1 fps、高负载逼近 10 fps；`info_floor` 避免静止画面被清晰度抬频。
- `ai_core/recheck.py`：**两阶段复核**。首轮 0.25~0.45 的灰区目标外扩 1.6 倍裁剪，
  放大后二次推理取较高分；记录复核次数与改判率。结项样例：复核 62 次，6 次升为可信。
  命令行 `--no-recheck` 或 `config.recheck.enable=false` 可关闭。
- `ai_core/rule_engine.py`：归一化多边形 ROI（底边中点命中）、类别白名单、`dwell_s`
  持续判定、片段结束回填 `end_ts/duration/conf_avg`。普通区域片段从首次触发告警起冷却 `cooldown_s` 秒，冷却阻止新片段启动，不会截断已有片段，也不从结束时重计。人员滞留与空场物品按轨迹单独计时。
- `ai_core/pipeline.py`：解码→采样→推理→复核→判定→入库；支持复用已建的视频记录、
  `should_stop` 取消；证据帧用 `cv2.imencode + Path.write_bytes`，兼容中文路径。

**数据、权限、导出**
- `storage.py`：8 张表、完整 CRUD、带筛选的事件查询、人工复核（同事务写审计）、
  统计汇总、规则编辑、备份/恢复。
- `auth.py`：PBKDF2 加盐（60 万次迭代）、会话 8 小时过期、自助注册（仅值班员）、服务层角色校验
  （用户管理/改密/规则修改/删除视频都要求 token）、越权写 `permission_denied` 审计。
- `resource.py`：模型/规则/配置自检，源码运行与打包运行两种路径。
- `exporter.py`：CSV（带 BOM，Excel 直接打开）与单文件 HTML 报告；原子写，
  目录只读/文件被占用时抛 `ExportError`，界面提示重试。
- `viz.py`：Matplotlib 图表，统计页与 HTML 报告共用。

**界面**（`ui/`，不直接写 SQL）
- `main_window.py` 导航与页面联动；`views.py` 登录窗口；`view_tasks.py` 导入与任务；
  `view_events.py` 事件列表、详情、视频回放；`view_admin.py` 统计、规则、用户管理、审计日志；
  `roi_canvas.py` 区域标定画布；`dialogs.py` 规则/用户/密码对话框；
  `worker.py` 后台分析线程（独立数据库连接）。

**打包**：`.venv\Scripts\python packaging\build_windows.py` 一条命令打出
`dist\FramePatrol\`（图形界面 `FramePatrol.exe` + 命令行 `FramePatrol-cli.exe`，无需安装 Python）
和 `dist\FramePatrol-Windows-x64.zip`，并自动分析内置视频前 40 秒。若之前的构建还在，新的输出在 `dist\release_…` 子目录中，不覆盖上一版的数据库、证据和压缩包。
详见 [`docs/打包说明.md`](docs/打包说明.md)。

**评测**：`python -m zhunxun.evaluate` 默认复算。持有 11 段原片时才使用 `python -m zhunxun.evaluate --infer --videos-dir 视频内容 --out-dir eval/fresh`。严格时间交并比口径：召回率 **75.6%（34/45）**、精确率 **54.0%（34/63）**。旧口径仅作对照。实拍采用视觉模型辅助标注，不等同于独立双人复核。详情见 [评测报告](docs/评测报告.md)。

### 本版没有完成的内容

- **功能缺口**：分析失败需手动重启，未做自动重试和断点续跑。事件页只按视频、状态、等级筛选，未做分页、按点位/时间/类型筛选和日期趋势图。每起只保存一张证据图；前后各两帧未单独留存，五个关键时点需从原片读取。未实现逐帧置信度轨迹、逐次保存两阶段分数及证据图人脸模糊。备份仅覆盖数据库，不包含配置、证据、原视频或缺失文件清单。
- **处理限制**：单个后台任务中解码、推理和写库依次执行，非批量或并发推理；未实现 416 输入档位和 INT8 量化。人员占用仍按区域计时，密集场景可能合并，按个人分别冷却尚未实现。门厅木椅漏报尚未解决。
- **未达标**：严格召回率 75.6%（目标 ≥85%），误报占告警 46.0%（目标 ≤20%），720p 实测 2.36× 和 2.50×（目标 ≥3×）。稳定性部分达标：20 段均完成，首尾内存 201→317 MB，增长 57.7%（目标 <10%），跨分辨率结果不能直接判为泄漏。
- **未覆盖**：通道评测为 11 段、45 起，未达到 20 段、60 起。未做独立双人盲标、人员滞留专项实拍评测、公开素材逐条真值核对及异机完整试跑。无需原片可复算已有预测，但重跑模型仍需原视频。

## 4. 目录结构

```
11_帧巡\
├─ 结项材料\                     ← 结项报告、AI 交互日志、含讲稿的汇报 PPT
├─ 示例输出\                     ← 样例数据库、运行摘要、证据图和 HTML 报告
├─ README.md                     ← 本文件
├─ requirements.txt
├─ pytest.ini
├─ eval\standard\stability.json           ← 20 段连续处理的进程内存、耗时与事件数
├─ docs\打包说明.md               ← 打包步骤与打包版使用说明
├─ docs\评测报告.md               ← 召回率/精确率、逐条结果与漏报原因
├─ eval\                         ← 评测集：标注、临界动作、各机位通道区域
│                                  （标准输入 eval\standard\，复算输出 eval\replay\，原片不入库）
├─ packaging\build_windows.py    ← 一键打包脚本（含冒烟测试与压缩）
└─ zhunxun\
   ├─ app.py                    GUI 程序入口（登录 → 主窗口）
   ├─ run_minimal.py            命令行最小链路
   ├─ config.py                 config.json 读写/校验/原子写
   ├─ logger.py                 轮转日志 + excepthook
   ├─ storage.py                SQLite 8 表 + CRUD + 备份恢复
   ├─ auth.py                   用户认证、PBKDF2、会话、权限
   ├─ resource.py               资源自检、路径解析
   ├─ exporter.py               CSV / 单文件 HTML 报告
   ├─ viz.py                    统计图表（界面与报告共用）
   ├─ ai_core\
   │  ├─ detector.py            ONNX 推理
   │  ├─ sampler.py             自适应采样
   │  ├─ recheck.py             两阶段复核
   │  ├─ rule_engine.py         ROI/类别/dwell/cooldown
   │  └─ pipeline.py            解码→采样→推理→复核→判定→入库
   ├─ ui\
   │  ├─ main_window.py         主窗口、导航、页面联动
   │  ├─ views.py               登录窗口 + 各页面汇总
   │  ├─ view_tasks.py          导入分析、视频任务
   │  ├─ view_events.py         事件列表、事件详情、视频回放
   │  ├─ view_admin.py          统计报表、规则配置、用户管理、审计日志
   │  ├─ roi_canvas.py          区域标定画布
   │  ├─ dialogs.py             规则/用户/密码对话框
   │  ├─ worker.py              后台分析线程
   │  └─ common.py              公共部件与界面样式
   ├─ resources\
   │  ├─ config.json
   │  ├─ rules.json             正式示例（消防通道/人员滞留）
   │  ├─ rules.demo.json        样例视频专用（左侧通道）
   │  └─ models\yolov8n.onnx
   ├─ data\
   │  ├─ samples\vtest.avi      开发夹具
   │  ├─ demo_run\              实测产物：db + evidence + run.json
   │  ├─ exports\               导出的 CSV / HTML 报告
   │  └─ logs\
   └─ tests\                    160 项 pytest（含参数化用例）
```

硬约束仍然有效：`ai_core/` 不 import PySide6；`ui/` 不直接写 SQL（走 `storage.py`）。

---

## 5. 规则与配置

### 5.1 ROI 命中

`rules.json` 的 `polygon` 是 **0~1 归一化坐标**，按顺序连成多边形：

```json
{
  "name": "消防通道占用",
  "event_type": "passage_blocked",
  "classes": [0, 24, 26, 28, 56],
  "polygon": [[0.1, 0.6], [0.9, 0.6], [0.9, 0.95], [0.1, 0.95]],
  "dwell_s": 8,
  "conf_thr": 0.45,
  "cooldown_s": 30,
  "severity": "high",
  "enabled": true
}
```

命中用检测框**底边中点**（人脚/物体落地处），比框中心更贴近地面区域。
调 ROI 时先跑 `--max-seconds 10`，看控制台事件和 `data\...\evidence\` 里的证据图，
确认多边形落在地面上而不是悬空。

### 5.2 关键参数

| 参数 | 默认 | 作用 |
|---|---|---|
| `sampler.fps_min` / `fps_max` | 1 / 10 | 低/高信息量时的采样帧率 |
| `sampler.diff_thr` | 0.02 | 帧差归一化阈值，越小越敏感 |
| `sampler.blur_thr` | 30 | 拉普拉斯清晰度基准 |
| `sampler.info_floor` | 0.10 | 低于此信息量按 1 fps，省 CPU |
| `model.threads` | 6 | onnxruntime intra-op 线程数 |
| `model.conf_thr` | 0.25 | 检测器总置信度门槛（规则还会再卡 `conf_thr`） |
| `--max-gap` | 2.5 | 两次命中超过该秒数视为离开；低帧率可调小 |
| `occupancy.tile_scan` / `--tile-scan` | false | 不比对空场时，把含“行李箱”的区域切块再检测找小箱子；每帧多 4~12 次推理，约慢 3 倍 |
| `auth.allow_register` | true | 登录页是否显示“注册”入口 |
| `rule.dwell_s` | 规则内 | 连续命中多久才出事件 |
| `rule.cooldown_s` | 规则内 | 同规则两次事件的最小间隔 |

### 5.3 事件生命周期

1. 第一次命中创建片段 `run`（`start_ts`、最佳框、最佳帧）。
2. 后续命中延续片段；间隔 > `max_gap` 视为离开并结束。
3. 片段持续 ≥ `dwell_s` 时**立即**插入 `events`，同时写一条 `evidence`（`stage=first`）。
4. 片段结束时回填 `end_ts / duration / conf_avg`，事件跨度是真实在场时长。
5. 普通片段结束后在 `cooldown_s` 内不新建同规则的普通片段，避免来回走动刷屏。轨迹分支另按目标计算。

---

## 6. 测试

```powershell
$env:PYTHONIOENCODING = "utf-8"   # 避免中文控制台乱码
.venv\Scripts\python -m pytest zhunxun\tests -v
```

覆盖：
- **核心链路**：配置合并/损坏回退、8 表建表、事件/证据事务与级联删除、备份恢复、
  采样器静态/运动/场景切换、ROI 判断、dwell/cooldown/间隔结束、ONNX 真图检测、
  假检测器端到端流水线、复用视频记录与取消。
- **两阶段复核**：灰区筛选、裁剪外扩、分数只升不降、每帧上限。
- **账号与权限**：PBKDF2、登录与会话、自助注册与输入校验、账号停用、改密码、服务层越权拦截
  （含删除视频）与 `permission_denied` 审计、弱口令策略、资源自检。
- **界面数据与导出**：带筛选的事件查询、人工复核写审计、误报率统计、规则编辑与删除、
  CSV（Excel 兼容）、单文件 HTML 报告、不可写路径报错。

> 当前 160 项全部通过（Python 3.13 + OpenCV 5.1 + onnxruntime 1.32）。
> `test_model_detects_person` 需要 `yolov8n.onnx`；模型缺失时跳过。
> 界面端到端（导入样例 → 分析 → 复核 → 导出）另用 offscreen 脚本验证过。

---

## 7. 已知限制与下一步

- **通道人员按区域计时**：不同的人连续经过时可能合并成一个长事件。独立的人员滞留规则和空场物品则已按轨迹计时。
- **顺序单线程**：解码/推理/写库串行（界面不卡，分析在后台线程）。后续可改成
  `解码线程 → 有界队列(8) → 推理线程池(2) → 事件线程`。
- **性能与稳定性**：门厅转码版 720p 两次为 2.36×、2.50× 实时，未达 3×。连续处理 20 段素材无崩溃，工作集峰值 513 MB。首尾 RSS 增长 57.7%，末段分辨率也更高，仍需固定分辨率复测。
- **中文路径**：OpenCV 的 `imread/imwrite` 在 Windows 中文路径会静默失败；本项目
  视频用 `VideoCapture`（已支持），证据图用 `imencode + write_bytes`。外部工具读图
  请用 `np.fromfile + cv2.imdecode`。
- **模型输入尺寸**：现成 ONNX 的 DFL 头含 8400 常量，不能直接把 640 改成 416；
  需要 ultralytics 重新导出或量化，详见 `models/README.md`。

---

## 8. 参考

- 通道占用评测：[`docs/评测报告.md`](docs/评测报告.md)
- 命令行运行和安装包使用：[打包及使用说明](docs/打包说明.md)
- 评测数据说明：[标注、临界样本与复算](eval/README.md)
- 模型来源：[`zhunxun/resources/models/README.md`](zhunxun/resources/models/README.md)
- 样例视频：[`zhunxun/data/samples/README.md`](zhunxun/data/samples/README.md)

---

## 9. 快速开始指南

### 首次运行

1. **安装依赖**
   ```powershell
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. **验证模型存在**
   ```powershell
   # 检查模型文件
   Test-Path zhunxun\resources\models\yolov8n.onnx
   ```

3. **命令行测试**（无需 GUI）
   ```powershell
   .venv\Scripts\python -m zhunxun.run_minimal --video zhunxun\data\samples\vtest.avi --rules zhunxun\resources\rules.demo.json --max-gap 1.0 --db test.db
   ```

4. **启动 GUI**
   ```powershell
   .venv\Scripts\python -m zhunxun.app
   # 默认账号: admin / admin123
   ```

### 常见问题

**Q: 启动 GUI 提示缺少 PySide6？**  
A: `pip install PySide6`

**Q: 测试失败提示模型不存在？**  
A: 下载 YOLOv8n ONNX 模型放到 `zhunxun/resources/models/yolov8n.onnx`，或参考 `models/README.md`

**Q: 命令行模式和 GUI 模式的区别？**  
A: 命令行模式（`run_minimal.py`）适合批量处理和自动化；GUI 模式（`app.py`）提供完整的用户管理、事件复核、统计报表功能

**Q: 如何添加新用户？**  
A: 两种方式：登录页点“没有账号？注册”自助注册值班员；或管理员登录 → 用户管理 → 新增用户（可选角色）。
