# HyperInsight

将已导出的 Ascend / MindSpore / PyTorch TEXT profiling 生成一份离线交互 HTML，包含「全局总览」「训练并行时间轴」「算子详情」。在数据所在机器运行脚本即可生成 HTML。算子详情也支持单独读取兼容的 Ascend Profiling DB。

Agent 首次分析新采集先询问：仅离线报告、当前对话 AI 复核，还是网页 AI 问答？用户未明确选择时只做离线解析。批处理 CLI 不弹出询问，也不默认启动模型服务。

HyperParallel 与 XY-Train 共用离线分析入口，自动识别框架，可显式选择。只需 Profiling；按需补充启动脚本、模型源码和训练日志。训练配置从启动脚本引用发现。见[设计](references/dual-framework-design.md)、[命令和产物](references/commands.md)与[数据口径](references/data-semantics.md)。

时间轴 HTML 使用无损列式压缩与共享字典，保留算子、精确时间及已有的 I/O、调用栈和通信详情。已有解析结果可用 `--render-only` 重新渲染。 [优化方式、实测及复现命令](references/html-performance.md)

## 功能一：全局总览

先了解一个 Step 的整体时间分布，再比较不同 Stage 的差异。

![全局总览预览：配置栏和各Stage时间统计表](assets/previews/overview.png)

- **配置与规模**：查看实际采集卡数、总卡数、GBS、MBS、MBN、PP / DP / EP / CP / TP 和单 Step 耗时。
- **时间分解**：按 Stage / 实采卡展示计算、未掩盖通信、掩盖通信、总通信、Free 和端到端时间。
- **并行通信分解**：展示 PP / DP / EP / CP / TP、梯度相关 AllReduce、bubble 及扣除 bubble 的有效耗时；有采集证据时展示层数、重计算和显存。
- **时间与百分比**。默认秒，可切换毫秒或微秒。时间占比以本行端到端时间为分母，层数、重计算和显存保留原值，百分比模式额外显示理论 bubble。
- **筛选与导出**。按 Step、Stage 和卡号选择数据，支持 Stage 和卡号多选、表头排序、行列悬停高亮及当前表格 CSV 导出。首次看到筛选栏时会显示「本行筛选」提示。

适合回答：哪个 Stage 较慢？未掩盖通信占比有多高？各 Stage 的计算和通信是否均衡？

## 功能二：训练并行时间轴

在统一时间轴上查看每个 Stage / Rank 的执行过程，将总览中的差异定位到时间区间和具体算子。

![训练并行时间轴示例，画面选中了计算流和通信流](assets/previews/parallel.png)

- **显示流**。默认依次显示计算、通信、未掩盖通信和 Free，拷贝可单独开启。未掩盖通信位于通信下一行，保留 MindStudio `Overlap Analysis` 中 `Communication(Not Overlapped)` 的起止区间。普通通信的重叠事件分行展示。
- **筛选**。按 Stage、卡号、通信组、流、标注和通信域组合查看，支持事件名称搜索。通信域包括 PP、DP、EP、CP、TP、GLOBAL、TP-Extend-EP、DP-Modulo-EP、DP-With-CP 和 DP-With-CP-Modulo-EP，缺少证据的域显示为「未确认」。
- **显示标注**。`1F/1B micro` 和 `L1F/L1B 层` 默认开启，每项同时控制正反向。`R1 重计算` 和 `opt 优化器更新` 可按需开启。逐层区间按已归属 NPU 算子首尾绘制，缺少设备关联时标明框架证据。
- **缩放与选区**。W/S 围绕鼠标位置缩放，A/D 平移。左键拖拽框选，按 E 放大选区，右键拖拽直接放大。双击旗位区块或标注也可放大。按 Q 回上一级，连按两次回全局。没有新选区时，按 E 恢复下一级，连按两次到最深一级。
- **通信组速选**。悬停或点击左侧 Stage / Rank 标签，勾选通信组后，上方卡号与通信域同步显示所选组的并集。未采集卡仅列出，不加入筛选。取消最后一项恢复原筛选。
- **旗位**。单击插旗，右键旗子或区间可重命名。右键区间后选「复制信息」或按 `C`，复制名称、Step、Stage / Rank、起止时间、时长及可见泳道的事件证据。`F` 可在游标或新选区两端插旗，也可删除悬停或已框选的旗子。
- **详情与统计**。悬停事件可预览，单击后在左下角保留可复制的详情。计算详情包含 I/O shape、dtype、format 和有证据的 FLOPs / MFU。通信详情包含收发 Rank、通信量、传输时间、等待时间和带宽。可复制区间、查看已有 Python 调用栈、筛选和导出事件，也可汇总框选或标注范围内的计算量。

适合回答：这段等待发生在哪张卡？计算与哪些通信重叠？这个算子的输入输出是什么？某段区间包含哪些事件？

### AI 辅助分析

「寻找问题区间」选择问题类型后显示筛选后的候选数与判读说明，不改变时间轴选区、标注或视窗。多卡按「找可切分的」「找不均衡的」「找未掩盖的」分组。右侧「案例讲解」可独立查看 13 个教学案例及 A/B 对照。「常用优化方向」保留九项优化线索及框选、跳转和复制定位功能。候选需要复核，不是异常判定。两部分均可断网查看。

方向按钮只计离线规则候选。默认显示同类代表区间，保留整组跨卡比较和导入标注；可切换查看全部。当前窗和全报告分别列出规则候选、复核框及对照框。负载均衡可单看通信到达差或计算忙时差，缺少可比数据时显示未证实。详见[判读口径](references/assistant.md#22-问题区间标注机制)。

**用电脑上已有的 Agent**。让当前 Agent 读取可信报告，在时间轴框选后按 `C`，将选区和问题粘贴到当前对话并注明报告。当前 Agent 可[只读核对选区](references/assistant.md#本机复核)。服务器无需安装 Codex，离线页面不会自动发送数据。

**在网页里问答**。当前 Agent 能保持双向交互进程时，可使用 Linux 回环服务和 `--agent` 接收端，无需安装 Codex。选择服务器内置 Codex 时，Linux 服务端需安装 Codex CLI、`aiohttp` 和 `cryptography`，统一入口加 `--agent-cli web --port 8771` 并在「AI 辅助分析 → 模型设置」配置获准的模型服务。管理员可用 `HYPERINSIGHT_ALLOWED_BASE_URLS` 限定地址。连接后用 `V` 发送选区。详见[标注、会话与归档](references/assistant.md)。

## 功能三：算子详情

- **分组**。按卡查看计算算子、计算算子类型、通信算子和通信算子类型，默认显示「计算算子类型」。类型统计含数量、总耗时、平均值、最大值和最小值，可展开组内明细。
- **耗时饼图**。计算算子视图超过 50 项时，显示耗时最高的 49 项和 Others。点击 Others 可查看其中的算子。悬停扇区可查看耗时和占比。
- **加速器核饼图**。支持单核勾选及「全选」「清除」「cube」「vector」预设。两张饼图都可框选并筛选表格，「上一级」可退回上一次范围，「重置」恢复初始视图。核表头筛选跟随核图的勾选和框选，合计核占比以本卡计算总耗时为分母。
- **表格与导出**。支持关键词筛选、点表头排序、拖动调列宽、分页和组内展开。计算明细保留输入输出形状、数据类型、格式和已采集的 PMU 字段。开始时间用相对毫秒，时长和等待用微秒。CSV 下载覆盖当前卡、当前分组的完整结果。

**Agent 工作目录**。默认使用生成报告时传入的 Profiling 目录。多卡任务保留外层目录，CSV 和 DB 文件取所在目录。生成报告或启动 CLI 问答服务时可用 `--work-dir` 指定其他已有目录。默认值保存在本机的 `workflow.json`，与报告放在一起。

在线 CLI 模式下，可在「AI 分析 → 工作目录」输入服务所在机器上的绝对路径，下一次发送生效。「恢复默认」回到本次启动的默认目录。页面刷新会重置临时修改。只复制 HTML 到另一台机器时可重新指定目录，留空使用临时目录。修改工作目录不会授权源码检索或改变当前外部 Agent 的目录。

## 如何使用

### Windows 本机 Agent

在技能目录打开 PowerShell。首次使用安装在线依赖，然后打开已有的可信时间轴报告。

```powershell
py -3 -m pip install -r scripts/requirements-web.txt
py -3 scripts/serve_analysis.py .\report.html --agent-cli local --open
```

仅使用 Windows 上的 Codex 时，把 `--agent-cli local` 换成 `--agent-cli codex`，启动时只检测 Codex。也可以直接从采集目录生成并打开报告。

```powershell
py -3 scripts/launch_offline.py .\profiling --agent-cli local --port 8771
```

打开「AI 分析」，选择 Agent、模型和思考强度。支持的选项由本机客户端返回。测试连接会向模型发送一条简短测试消息。确认允许向该模型提供分析数据后，框选时间轴并按 `V`，或直接输入问题。切换 Agent 自动新建会话，工作目录、模型或强度变更会创建新的客户端会话。同一份报告的历史记录可在下拉框中继续。

客户端使用当前 Windows 用户已有的登录。优先检测 Codex 桌面版随附的执行程序，同时检测 PATH 下的 Codex 和 Claude Code。可在启动前用环境变量 `HYPERINSIGHT_CODEX` 或 `HYPERINSIGHT_CLAUDE` 指定可信 EXE 绝对路径，`HYPERINSIGHT_CODEX_HOME` 可指定 Codex 用户目录。每次启动重新读取选项，无需在网页填写凭据。服务只监听本机回环地址，问答默认保存在当前用户 LocalAppData 下的 HyperInsight 目录，按端口分开。前台服务按 Ctrl+C 结束。仅打开静态 HTML 时保持离线。

### Linux 服务器离线运行

下载或克隆仓库后，用服务器的 Python 3.10+ 和 `ijson` 运行。依赖就绪后，解析无需联网或启动 Agent。在仓库根目录执行以下命令，并换成实际采集路径。

```bash
bash .agent/skills/hyper-insight/run_linux.sh "/data/job/ASCEND_PROFILER_OUTPUT"
```

传入任务目录、单卡采集目录或 `ASCEND_PROFILER_OUTPUT` 时，默认生成全局总览、训练并行时间轴和算子详情。直接传入算子明细 CSV 或兼容的 Ascend Profiling DB 时，自动生成算子详情。

#### 多 Rank 采集

多卡采集时，传入同一次采集的外层目录。例如，以下两个 Rank 都在 `/data/job` 下。

```text
/data/job/
├── rank0_ascend_pt/
│   ├── profiler_info.json
│   └── ASCEND_PROFILER_OUTPUT/
└── rank1_ascend_pt/
    ├── profiler_info.json
    └── ASCEND_PROFILER_OUTPUT/
```

```bash
bash .agent/skills/hyper-insight/run_linux.sh "/data/job"
```

脚本会递归发现 `*_ascend_pt` 和 `*_ascend_ms` 采集目录，根据 `profiler_info*.json` 识别各卡的全局 Rank，并合并到一份报告。各卡必须来自同一次采集，全局 Rank 必须唯一。传入单卡的 `/data/job/rank0_ascend_pt/ASCEND_PROFILER_OUTPUT` 时，只解析 Rank 0。

#### 常用参数

```bash
bash .agent/skills/hyper-insight/run_linux.sh "/data/job" --output-dir "/data/reports/job" --workers 2
bash .agent/skills/hyper-insight/run_linux.sh "/data/kernel_details.csv"
```

终端会打印解析进度和结果路径。默认在采集目录之外的 `profiling-results/` 中为每份输入建子目录，同一输入路径再次运行可复用缓存。解析完成后，将输出中的 `report.html` 下载到本地浏览器打开。各功能的状态和缺项见 `summary.md`，失败时可以结合 `workflow.json` 和功能日志排查。

部分记录无法识别或数据校验出现差异时，终端显示 `WARNING`，解析继续生成可用的报告。详细告警见 `summary.md`、功能日志和 `validation.json`。完整参数可通过 `bash .agent/skills/hyper-insight/run_linux.sh --help` 查看。

缺少 `ijson` 时，可提前下载适用于服务器 Python 和架构的 wheel，再离线安装。

```bash
python3 -m pip install --no-index --find-links /path/to/wheels -r .agent/skills/hyper-insight/scripts/requirements.txt
```

### 从源码运行

需要 Python 3.10+ 和 `ijson`，支持 Linux 和 Windows。将 `SKILL_DIR` 设置为本目录的实际路径。

```bash
python3 -m pip install -r "$SKILL_DIR/scripts/requirements.txt"
python3 "$SKILL_DIR/scripts/run_analysis.py" \
  --profiling "/path/to/profiling-or-job" \
  --output-dir "/path/to/analysis-result"
```

生成结果：

| 文件 | 用途 |
| --- | --- |
| `analysis-result/report.html` | 本次成功功能合并的离线交互报告 |
| `analysis-result/workflow.json` | 执行状态、统计、输出路径和耗时 |
| `analysis-result/summary.md` | 结果摘要及数据限制 |
| `analysis-result/overview/`、`parallel/`、`operator/` | 各功能的数据、页面和缓存 |

只生成一个功能时，选择 `--features overview`、`--features parallel` 或 `--features operator`。算子详情支持 `kernel_details*.csv`、`op_summary*.csv`、兼容的 Ascend Profiling DB 或包含这些文件的导出目录。

输入支持任务目录、profiling 目录、单卡采集目录或 `ASCEND_PROFILER_OUTPUT`。首次完整分析按卡扫描原始 trace 一次，按 CPU、内存、I/O 和实采卡数自动选择并发，`--workers N` 设置上限，`--resource-plan` 只读预检。纯页面更新可用 `--render-only`。旧输出缺少未掩盖通信的派生区间时，带 `--profiling` 重跑生成命令。单文件 HTML 可离线打开，支持 Ctrl+滚轮缩放、中键拖动平移和原有框选。开关见 [性能说明](references/performance.md)。

## 数据与复现边界

截图来自已有实采报告，反映截图当时的筛选与版本。实际报告的默认选项和操作以上述功能说明为准。

字段是否完整取决于采集内容。缺少日志、shape、硬件峰值、通信统计或因果调用链时保留未知，不由 Agent 补造。带宽中的「采集值为0」「未记录有效传输」和缺失 `-` 分别展示；小带宽采用自适应精度。`partial` 可以表示数据不完整但报告正常生成，具体以执行状态和限制说明为准。

## 进一步了解

- [Agent执行说明](SKILL.md)：首次生成、结果交付与后续查询。
- [完整功能和交互规则](references/features.md)：页面默认项、筛选和操作。
- [数据口径](references/data-semantics.md)：时间、通信、FLOPs / MFU 和证据边界。
- [高级命令](references/commands.md)：缓存、区间查询及单功能维护。
- [性能说明和实测](references/performance.md)：并发选择、独立目录实验及内存开销。

维护介绍文档时，可以从最新报告重新截图。此步骤才需要额外安装 Playwright 和 Chromium，正常生成报告不需要：

```bash
python3 -m pip install playwright
python3 -m playwright install chromium
python3 "$SKILL_DIR/scripts/capture_previews.py" \
  --html "/path/to/analysis-result/report.html"
```

参考资料：
https://github.com/Ascend/msinsight
