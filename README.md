# 帧巡 FramePatrol

面向校园夜间安全巡检的**离线**视频事件分析系统。导入固定机位视频 → 自适应抽帧 →
YOLOv8n（ONNX，CPU）检测 → 按「区域 + 类别 + 持续时长 + 冷却」判定事件 → 输出告警、
证据帧与 HTML 巡检报告。纯 Python、不调用云 API、不依赖 GPU。

> 当前状态：**桌面端完整可用**。登录 → 导入视频 → 后台分析（可取消、显示剩余时间）
> → 事件列表 → 证据与原视频回放 → 人工复核 → 统计图表 → HTML 巡检报告 / CSV 导出，
> 已在样例视频上走通全流程。pytest 覆盖 70 项：认证/权限 13 项已在无 OpenCV 环境通过，
> 完整套件需按 `requirements.txt` 装齐 OpenCV/onnxruntime。
>
> - 图形界面：`py -3.14 -m zhunxun.app`（默认账号 `admin` / `admin123`）
> - 命令行：`py -3.14 -m zhunxun.run_minimal --video ...`
>
> 立项报告见 [`11_帧巡_立项报告.pdf`](11_帧巡_立项报告.pdf)。

---

## 1. 一键跑通（示例视频）

环境已就位时（本机为 Python 3.14 + OpenCV 5.0 + onnxruntime 1.27，无 GPU）：

```powershell
cd D:\python课作业

py -3.14 -m zhunxun.run_minimal `
  --video zhunxun\data\samples\vtest.avi `
  --rules zhunxun\resources\rules.demo.json `
  --db zhunxun\data\demo_run\zhunxun.db `
  --data-dir zhunxun\data\demo_run `
  --max-gap 1.0 `
  --json-out zhunxun\data\demo_run\run.json
```

本机实测输出（2026-12-06，i7-13650HX / 6 推理线程 / CPU）：

| 指标 | 结果 |
|---|---|
| 视频 | 768×576 @ 10 fps，79.5 s，795 帧 |
| 采样 | 155 帧，1.95 fps，较固定 5 fps 降 **61.1%** |
| 检测 | 1296 个目标（COCO 过滤后），单帧推理 **90.4 ms** |
| 事件 | **3 条**（17.7–31.9 s、52.3–57.9 s、61.5–75.8 s） |
| 证据 | 3 张带 ROI/检测框/时间戳的 JPEG，入库路径正确 |
| 速度 | **4.28× 实时**（总耗时 18.58 s） |

> 6 线程是这台 14 核机器实测的较优值；4 核以下机器在
> `config.json` 里把 `model.threads` 调到 2~4，或命令行加 `--threads 2`。
> 功耗策略会影响长时推理，评测时以同一台机器、同一电源方案为准。
>
> **Python 版本**：最小链路在本机 Python 3.14 上验证；M2 接 PySide6 前建议切到
> Python 3.11/3.12 的独立虚拟环境（PySide6 对 3.14 的 wheel 支持可能滞后）。
> 代码只使用 3.10+ 语法和 `Self`（3.11+），没有 3.14 专属特性。

首次安装依赖：

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

模型文件 `zhunxun/resources/models/yolov8n.onnx` 已随仓库放置（来源与 SHA256 见
[`models/README.md`](zhunxun/resources/models/README.md)）。缺失时可用该 README 里的
镜像命令重新下载。

---

## 2. 图形界面

```powershell
py -3.14 -m pip install PySide6 matplotlib   # 首次
py -3.14 -m zhunxun.app
```

首次启动会自动创建管理员 `admin` / `admin123`，并把 `rules.json`、`rules.demo.json`
导入规则表。**演示最快路径**：导入分析 → 「使用样例视频」→ 开始分析（约 10 秒）→
事件列表双击任意一条。

| 页面 | 能做什么 |
|---|---|
| 登录 | PBKDF2 校验；失败写审计；停用账号无法登录 |
| 导入分析 | 选视频/样例，首帧叠加规则区域预览；选点位、勾选本次规则；后台分析，进度 + 预计剩余时间，可取消 |
| 视频任务 | 全部视频、状态、事件数；双击跳到该视频的事件；管理员可删除 |
| 事件列表 | 按视频/状态/等级筛选；导出 CSV；**一键生成 HTML 巡检报告** |
| 事件详情 | 证据帧（检测框 + 区域 + 时间戳）；事件前 2 秒/开始/中段/结束/后 2 秒五张关键帧；**原视频回放**（拖动、播放、事件进行中区域变红）；确认/误报/撤销，复核后自动跳到下一条待复核 |
| 统计报表 | 5 张数字卡片 + 4 张图（按规则、严重等级、按点位、复核状态），误报率按已复核事件计算 |
| 规则配置 | **在视频首帧上点击画区域**（拖动顶点、右键删点）；设类别/持续/置信度/冷却/等级；JSON 导入导出；值班员修改会被服务层拒绝并写审计 |
| 用户管理 | 新增用户、停用/启用、改密码、一键备份、恢复（恢复前自动再备份） |
| 审计日志 | 独立页面：登录失败、越权尝试、账号/规则变更、备份导出；仅管理员可见 |

导出文件默认在 `zhunxun\data\exports\`。HTML 报告是单文件（图表、证据图都内嵌），
可直接拷走或打印。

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
  放大后二次推理取较高分；记录复核次数与改判率。样例视频：复核 74 次，4 次升为可信，
  额外耗时 3.5 s。命令行 `--no-recheck` 或 `config.recheck.enable=false` 可关闭。
- `ai_core/rule_engine.py`：归一化多边形 ROI（底边中点命中）、类别白名单、`dwell_s`
  持续判定、`cooldown_s` 冷却、片段结束回填真实 `end_ts/duration/conf_avg`。
- `ai_core/pipeline.py`：解码→采样→推理→复核→判定→入库；支持复用已建的视频记录、
  `should_stop` 取消；证据帧用 `cv2.imencode + Path.write_bytes`，兼容中文路径。

**数据、权限、导出**
- `storage.py`：8 张表、完整 CRUD、带筛选的事件查询、人工复核（同事务写审计）、
  统计汇总、规则编辑、备份/恢复。
- `auth.py`：PBKDF2 加盐（60 万次迭代）、会话 8 小时过期、服务层角色校验（用户管理/
  改密/规则修改都要求 token）、越权写 `permission_denied` 审计。
- `resource.py`：模型/规则/配置自检，源码运行与打包运行两种路径。
- `exporter.py`：CSV（带 BOM，Excel 直接打开）与单文件 HTML 报告；原子写，
  目录只读/文件被占用时抛 `ExportError`，界面提示重试。
- `viz.py`：Matplotlib 图表，统计页与 HTML 报告共用。

**界面**（`ui/`，不直接写 SQL）
- `main_window.py` 导航与页面联动；`views.py` 登录窗口；`view_tasks.py` 导入与任务；
  `view_events.py` 事件列表、详情、视频回放；`view_admin.py` 统计、规则、用户管理、审计日志；
  `roi_canvas.py` 区域标定画布；`dialogs.py` 规则/用户/密码对话框；
  `worker.py` 后台分析线程（独立数据库连接）。

尚未实现：

- 并发流水线（解码线程 + 有界队列 + 推理线程池）。目前单线程已达 5~11× 实时，
  优先级降低。
- `evaluate.py` 评测脚本：需要先有标注好的评测视频。
- PyInstaller 打包。

## 4. 目录结构

```
D:\python课作业\
├─ 11_帧巡_立项报告.docx / .pdf
├─ README.md                     ← 本文件
├─ requirements.txt
├─ pytest.ini
├─ docs\最小链路.md               ← M1 设计、状态机、参数与实测细节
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
   └─ tests\                    70 项 pytest
```

硬约束仍然有效：`ai_core/` 不 import PySide6；`ui/` 不直接写 SQL（走 `storage.py`）。

---

## 5. 规则与配置

### 4.1 ROI 命中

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

### 4.2 关键参数

| 参数 | 默认 | 作用 |
|---|---|---|
| `sampler.fps_min` / `fps_max` | 1 / 10 | 低/高信息量时的采样帧率 |
| `sampler.diff_thr` | 0.02 | 帧差归一化阈值，越小越敏感 |
| `sampler.blur_thr` | 30 | 拉普拉斯清晰度基准 |
| `sampler.info_floor` | 0.10 | 低于此信息量按 1 fps，省 CPU |
| `model.threads` | 6 | onnxruntime intra-op 线程数 |
| `model.conf_thr` | 0.25 | 检测器总置信度门槛（规则还会再卡 `conf_thr`） |
| `--max-gap` | 2.5 | 两次命中超过该秒数视为离开；低帧率可调小 |
| `rule.dwell_s` | 规则内 | 连续命中多久才出事件 |
| `rule.cooldown_s` | 规则内 | 同规则两次事件的最小间隔 |

### 4.3 事件生命周期

1. 第一次命中创建片段 `run`（`start_ts`、最佳框、最佳帧）。
2. 后续命中延续片段；间隔 > `max_gap` 视为离开并结束。
3. 片段持续 ≥ `dwell_s` 时**立即**插入 `events`，同时写一条 `evidence`（`stage=first`）。
4. 片段结束时回填 `end_ts / duration / conf_avg`，事件跨度是真实在场时长。
5. `cooldown_s` 内不允许同规则新片段开始，避免来回走动刷屏。

---

## 6. 测试

```powershell
cd D:\python课作业
$env:PYTHONIOENCODING = "utf-8"   # 避免中文控制台乱码
py -3.14 -m pytest zhunxun\tests -v
```

覆盖：
- **核心链路**：配置合并/损坏回退、8 表建表、事件/证据事务与级联删除、备份恢复、
  采样器静态/运动/场景切换、ROI 判断、dwell/cooldown/间隔结束、ONNX 真图检测、
  假检测器端到端流水线、复用视频记录与取消。
- **两阶段复核**：灰区筛选、裁剪外扩、分数只升不降、每帧上限。
- **账号与权限**：PBKDF2、登录与会话、账号停用、改密码、服务层越权拦截与
  `permission_denied` 审计、弱口令策略、资源自检。
- **界面数据与导出**：带筛选的事件查询、人工复核写审计、误报率统计、规则编辑与删除、
  CSV（Excel 兼容）、单文件 HTML 报告、不可写路径报错。

> 当前认证/权限 13 项在无 OpenCV 环境下通过；完整 70 项需装齐
> `opencv-python`、`onnxruntime`、`matplotlib` 后执行。
> `test_model_detects_person` 需要 `yolov8n.onnx`；模型缺失时跳过。
> 界面端到端（导入样例 → 分析 → 复核 → 导出）另用 offscreen 脚本验证过。

---

## 7. 已知限制与下一步

- **未做多目标跟踪**：同一规则区域内多人连续经过会合并成一个长事件。后续加
  IoU/ByteTrack 后按目标分别累计 dwell，才能区分「路过」与「停留」。
- **顺序单线程**：解码/推理/写库串行（界面不卡，分析在后台线程）。后续可改成
  `解码线程 → 有界队列(8) → 推理线程池(2) → 事件线程`。
- **720p 正式吞吐未测**：样例是 768×576@10 fps。720p@25 fps 下解码/采样开销更高，
  需用评测集复测；不达标时降档（416 输入 / int8 / 采样降至 2 fps）。
- **中文路径**：OpenCV 的 `imread/imwrite` 在 Windows 中文路径会静默失败；本项目
  视频用 `VideoCapture`（已支持），证据图用 `imencode + write_bytes`。外部工具读图
  请用 `np.fromfile + cv2.imdecode`。
- **模型输入尺寸**：现成 ONNX 的 DFL 头含 8400 常量，不能直接把 640 改成 416；
  需要 ultralytics 重新导出或量化，详见 `models/README.md`。

---

## 8. 参考

- 立项报告：[`11_帧巡_立项报告.pdf`](11_帧巡_立项报告.pdf)
- 权限与审计补丁：[`docs/权限与审计补丁.md`](docs/权限与审计补丁.md)
- 最小链路设计与实测：[`docs/最小链路.md`](docs/最小链路.md)
- 模型来源：[`zhunxun/resources/models/README.md`](zhunxun/resources/models/README.md)
- 样例视频：[`zhunxun/data/samples/README.md`](zhunxun/data/samples/README.md)

---

## 9. 快速开始指南

### 首次运行

1. **安装依赖**
   ```powershell
   pip install -r requirements.txt
   ```

2. **验证模型存在**
   ```powershell
   # 检查模型文件
   Test-Path zhunxun\resources\models\yolov8n.onnx
   ```

3. **命令行测试**（无需 GUI）
   ```powershell
   python -m zhunxun.run_minimal --video zhunxun\data\samples\vtest.avi --rules zhunxun\resources\rules.demo.json --db test.db
   ```

4. **启动 GUI**
   ```powershell
   python -m zhunxun.app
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
A: 以管理员身份登录 → 用户管理 → 新增用户（普通用户无权限）
