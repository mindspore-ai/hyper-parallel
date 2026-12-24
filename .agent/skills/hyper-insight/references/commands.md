# 命令和产物

以下`SKILL_DIR`为本技能根目录，不是运行命令的当前目录。为每份profiling使用独立输出目录，避免不同任务页面或缓存混用。

## 统一入口

双框架共用 `--framework auto`，可选 `hyper-parallel` 或 `xy-train`。以下为 HyperParallel 补证示例：

```bash
python3 "$SKILL_DIR/scripts/run_analysis.py" --profiling "$RUN/profiling" --output-dir "$RESULT" \
  --launch-script "$SRC/run.sh" --training-source "$SRC/train.py" \
  --training-source "$SRC/network.py" --training-source "$DEMO/plan.py" \
  --log-dir "$RUN/logs"
```

XY-Train 同一入口及可选复核查询：

```bash
python3 "$SKILL_DIR/scripts/run_analysis.py" --profiling "$RUN/profiling" --output-dir "$OUT" \
  --launch-script "$SRC/run_xy.sh" --training-source "$SRC/train_xy.py" --log-dir "$RUN/run_log"
python3 "$SKILL_DIR/scripts/query_evidence.py" --output-dir "$OUT" --feature review --limit 20
```

仅静态读取指定材料。脚本内声明的配置见[设计](dual-framework-design.md)，不提供单独的配置参数。有 `$RUN/source.sha256` 时核对同名文件，缺清单仅保留候选。HyperParallel 示例按 `logs/*/*/<rank>/stdout.log` 核对 `mesh ready`、`RESULT` 和 `DONE`；XY-Train 按 `worker_<rank>.log` 读取训练参数与可选的逐卡记录。`--source-root` 仅用于网页 Agent 授权。`run_evidence.json` 含内部组标识，`evidence.json` 记录字段来源，`review_queue.json` 是复核队列。仅交付脱敏的合并 HTML。更换补证材料时正常重跑，不使用 `--render-only`。原有同级 `run_log/` 自动发现机制仍适用。

```bash
python3 "$SKILL_DIR/scripts/run_analysis.py" --profiling /data/job/profiling --output-dir /data/reports/job
python3 "$SKILL_DIR/scripts/run_analysis.py" --profiling /data/job --output-dir /data/reports/job --log-dir /data/job/run_log
python3 "$SKILL_DIR/scripts/run_analysis.py" --output-dir /data/reports/job --render-only
python3 "$SKILL_DIR/scripts/run_analysis.py" --output-dir /data/reports/job --render-only --browser-check
python3 "$SKILL_DIR/scripts/run_analysis.py" --output-dir /data/reports/job --validate-only
```

`--features overview|parallel|operator|all` 控制需要的功能。算子 CSV 或 Profiling DB 可用 `--features operator` 单独运行。`--communication-only` 仅影响功能2。`--step` 限制采集 Step，缺省使用全部 Step。`--browser-check` 对正常运行或重渲染增加可选浏览器验收，需要 Playwright 和浏览器。

浏览器验收会核对功能2的默认选流及泳道，以及功能3的双饼图对齐、占比位置、`cube` 与 `vector` 同行和加速器核下拉联动。

单设备平铺 TEXT 采集可以直接指定采集根目录或 `ASCEND_PROFILER_OUTPUT`。入口在输出目录的 `.input/` 准备分析输入副本，并记录文件状态和卡号依据。采集根目录的 `logs/` 会被发现；训练日志放在别处时，用 `--log-dir` 指定。汇总 HTML 可独立离线打开，显示路径由入口处理。

```bash
python3 -m pip install playwright
python3 -m playwright install chromium
```

`--refresh`重建派生数据；`--reindex`额外重建功能2原始索引。通常使用正常入口让它判断缓存有效性，修改模板用render-only即可。

默认Grad AR模式为gradient；`--grad-ar-mode pp_allreduce`是保留的旧兼容口径，仅在用户明确要求时使用。

## 离线验收

`launch_offline.py` 与主入口共用 `--framework`、`--launch-script`、可重复的 `--training-source` 和 `--log-dir`。新输出目录未指定网页 Agent 时，主入口发出 `ai_choice_reminder`，不阻塞、不联网。已确认选择时忽略提醒；重绘和复验不提醒。

```bash
python3 scripts/offline_checks.py "$OUT"
python3 scripts/check_offline.py
node scripts/features/parallel/script/check_rank_groups.cjs "$OUT/report.html"
```

第一条只读可信工作流和工作流记录的 HTML、字段证据及并行校验文件，可追加其他分析目录，每个目录输出一行 JSON。不执行页面脚本，不重扫原始采集。正常生成或 `--render-only` 在替换合并页前自动执行同一套结构与语义检查，结果写入 `workflow.json`、`offline_checks.json` 和 `summary.md`。已生成报告复验还对照整页 SHA-256 和大小。`complete`、`partial` 复验返回 0，按 `actions` 区分证据不足和所需材料；损坏、已验证的收发边界越界或工作流不匹配返回 2。离线复验不替代重跑原始数据的 `--validate-only`。先检查主流程返回码，功能失败不能因其他页面可用而忽略。

第二条运行合成回归。第三条为完整 Skill 的可选本机浏览器验收，只接受可信的时间轴 HTML，支持多文件；需预装 Node、playwright-core 和 Chromium，可用 `PLAYWRIGHT_CORE`、`CHROMIUM_BIN` 指定本地位置。检查桌面与窄屏的域勾选、成员并集、移除和筛选恢复。无合适组标为 `not_applicable`，只有一个可测试组时 `multi=false`。常规生成不依赖浏览器。

## 辅助分析

离线脚本不询问、不安装、不启动 Agent。已有统一时间轴 HTML 可用 `scripts/analysis_report.py` 更新或导入复核索引。在线问答需 Linux 和 `aiohttp`。网页认证使用 `--agent-cli web`，另需 `cryptography` 和 Codex CLI。默认可在网页填写 HTTPS 地址；`HYPERINSIGHT_ALLOWED_BASE_URLS` 可选，显式设为空值会禁用网关访问。以下 `auto` 示例仅限已授权的本机 CLI 环境。启用前确认允许向模型发送问答、相关证据及授权源码片段。详见[模式、标注格式、启动和归档](assistant.md)。

```bash
# 新采集：生成报告后自动启动本地服务
python3 -B "$SKILL_DIR/scripts/run_analysis.py" --profiling /data/job/profiling --output-dir /data/reports/job --agent-cli auto --port 8771
# 已有报告：直接启动，复用相同状态目录，无需重跑解析
python3 -B "$SKILL_DIR/scripts/serve_analysis.py" /data/reports/job/report.html --state-dir /data/reports/job/.hyperinsight --agent-cli auto --background --port 8771
```

统一入口支持 `--features all` 或 `parallel`，也可配合 `--render-only`，不支持 `--validate-only`。默认端口为 8771，占用时另选空闲端口。启动失败返回非零，已生成的 HTML 仍可离线使用。

## 输出

```text
analysis-result/
  .input/                      平铺导出适配后的输入副本和来源记录
  report.html                  本次成功功能的合并离线 HTML
  workflow.json                Agent优先读取的聚合状态/统计/路径
  summary.md                   聚合摘要
  overview.log / parallel.log / operator.log
  overview/
    report.html                  本功能独立页面
    workflow.json / summary.md / agent_tasks.json
    report.json / configuration.json / communication_breakdown.json
    overview_step_<step>_time.csv / overview_step_<step>_percent.csv
    validation.json / analysis_manifest.json / cache/
  parallel/
    report.html                  本功能独立页面
    workflow.json / summary.md / agent_tasks.json
    report.json / unified_report.json / unified_summary.json
    domains/{PP,DP,EP,CP,TP,GLOBAL,TP-Extend-EP,DP-Modulo-EP,DP-With-CP,DP-With-CP-Modulo-EP,unresolved}/
    streams/ / timeline_cache/
    phase_markers.json / free_boundaries.json
    operator_details.json / operator_details_validation.json
    presentation_summary.json / validation.json / analysis_manifest.json
  operator/
    report.html / report.json / workflow.json / summary.md
```

缓存与载荷文件也在各功能输出中，不放进技能源目录。详细manifest保存输入/代码/产物指纹，正常无需读入Agent上下文。语义不完整的partial可以返回码0；统一入口非零返回表示至少一个所选功能执行失败。

仅渲染需要已有解析结果及其记录的元数据/日志来源可访问；已生成的HTML本身则独立离线。压缩载荷缓存与模板分离，命中解析缓存也会读取最新模板。

## 小范围证据查询

```bash
python3 "$SKILL_DIR/scripts/query_evidence.py" --output-dir /data/reports/job --rank 16 --step 5 --start-us 1640000 --end-us 3620000 --include-details --include-stack --limit 10
python3 "$SKILL_DIR/scripts/query_evidence.py" --output-dir /data/reports/job --unresolved --limit 10
python3 "$SKILL_DIR/scripts/query_evidence.py" --output-dir /data/reports/job --feature overview --rank 16 --step 5 --limit 10
```

默认feature=parallel，时间为公共原点相对us；absolute选项使用绝对us。contained只返回完整落入时间区间的事件。组ID使用完整字符串，name为名称子串。truncated表示结果超过上限，不等于源数据没有其他事件。overview时间查询要求absolute，不能把图中相对区间直接用于它。

## Python 调用栈参考

用与目标相同的模型代码、输入和并行配置，对目标 Rank 采集第一个完整 micro 的正反向，启用框架的 `with_stack`。若使用带采集入口修订的 VeOmni HY106，给原训练命令加 `--profile-with-stack`，并用 `--profile-start-step N --profile-end-step N+1` 指定一个完整 Step，其中结束步填写实际整数。保持原来的 profiling 模式和采集 Rank，导出 TEXT 后核对 `capture_config.json` 的 `with_stack`。

```bash
python3 "$SKILL_DIR/scripts/run_analysis.py" --features parallel --profiling /data/with-stack --output-dir /data/reference
python3 "$SKILL_DIR/scripts/run_analysis.py" --features parallel --profiling /data/target --output-dir /data/analysis --stack-reference /data/reference/parallel/streams/stack_reference.json
```

同一次采集包含多次正反向时，入口可直接从首个完整 micro 建库并匹配后续序列。空参考文件表示采集未提供可关联的 Python 帧或未识别到成对的 micro。输出在 `parallel/streams/`，`stack_reference.json` 仅含直接关联的帧。报告区分直接栈、序列匹配栈与框架下发链。

## 确认通信语义后的映射

无需映射的回归：`python3 scripts/check_topology.py` 覆盖三组并行度、部分采集、来源冲突、错误成员顺序、GLOBAL、无日志及动态 batch。可追加完整、未注入映射的 MindSpeed 回归输出目录，例如 `python3 scripts/check_topology.py output-A output-B`，核对事件守恒、域、Stage、micro 和总览一致性。这是完整样例的验收条件，不适用于只采单卡的报告。浏览器规则另运行 `node scripts/features/parallel/script/check_rules.cjs`。升级旧报告时使用原始采集重新运行，`--render-only` 不会重建早期 PP 拓扑。

正常不提供映射；只有元数据/调用证据明确且现有规则未覆盖时使用`--domain-roles /path/to/roles.json`。示例：

```json
{
  "communication_group_roles": {"完整组ID": "DP"},
  "evidence": {"完整组ID": {"reason": "确认域身份的依据", "source_file": "/path/to/evidence.json"}}
}
```

两功能共用的基础映射角色为PP、DP、EP、CP、TP、GLOBAL、unresolved；功能2底层另支持四个扩展域。跨功能统一映射只使用共同角色，扩展域优先由内置规则识别。仅做功能1时其底层另支持Grad AR/其他通信。来源及映射文件进入分析指纹；不要因为组人数相同给出映射。

## 单功能底层工具

只在统一入口不覆盖的维护/定位任务中使用。各功能路径下的script可独立运行，帮助信息由`--help`提供。

- `features/overview/script/run_overview.py`：全局总览完整流程。
- `features/parallel/script/run_parallel.py`：并行图完整流程。
- `features/operator/script/run_operator.py`：算子详情独立生成、重渲染和数据校验。
- `render_overview.py` / `render_parallel.py`：读取已有JSON和模板生成HTML。
- `operator_details.py`：从导出CSV/JSON重建详情侧文件；`validate_operator_details.py`核对全部引用。
- `phase_markers.py`：从有效设备/框架缓存重建逐层r和Adam opt。
- `script_catalog.py --public-only`：静态脚本能力目录。

修改数据派生规则后正常入口会重新判断代码/输入指纹。adopt-existing仅用于已审核旧产物的迁移，不能用它绕过来源变化检查或宣称未经核对的缓存有效。

## 生成流程与完整性

统一入口自动执行：输入规范化→按CPU/内存/实采卡数决定并发→首次一次原始扫描生成各功能缓存→功能1解析/缓存/校验/模板注入→功能2解析/缓存/校验/模板注入→assemble_report.py拼装本次成功功能→workflow.json和summary.md。普通使用不要求Agent拼接任何HTML。各功能进程使用独立模块路径，避免同名workflow_support串用。

最终HTML只包含本次成功功能；没有成功功能时不发布新HTML，以workflow.rendered为准。部分成功时返回码非0，并明确成功范围；元数据不全的正常partial返回码为0，不阻塞首次交付。

核对包完整性（无需profiling）：

```bash
python3 "$SKILL_DIR/scripts/verify_package.py" --check-hashes
```

仅有已生成的功能页面时也可以用纯Python重拼装，无需原始profiling或模板推理：

```bash
python3 "$SKILL_DIR/scripts/assemble_report.py" \
  --overview /data/reports/job/overview/report.html \
  --parallel /data/reports/job/parallel/report.html \
  --html /data/reports/job/report.html
```

首次无需此额外命令，run_analysis.py会自动调用。手工重拼装前应确认两份功能页面来自同一profiling；正常入口已检查已有产物的一致性。

## 首次解析性能

`python3 scripts/run_analysis.py --profiling /data/job --resource-plan` 只读输出逐卡预算。完整分析默认按 CPU、内存、I/O 和实采卡数自动调度，`--workers N` 设置上限。无法读取实时指标时沿用保守估算。详见 [回退与预算](performance.md)。

首次完整分析（包含parallel、非communication-only、未强制refresh/reindex，且所选功能均没有analysis_manifest.json）启用`ingest_trace.py`。它用同一事件流调用两个功能原有提取规则，写入本输出目录下各功能的缓存和`ingest.json`、`ingest_ranks/`；各功能随后读本次刚生成的缓存。没有跨任务或跨输出目录的全局缓存。

单Rank仍顺序扫描，多个Rank并行。GC优化只作用于无环JSON/Node索引构建与加载，退出时恢复；调用链关联阶段不全程关闭GC。轻量Python/DistComm索引避免重复解压全量CPU索引，大缓存分块编码，大型派生JSON紧凑输出。字段、时间精度和调用栈证据不变。

仅重渲染不重新扫描。指定Step通常仍要顺序读取原始JSON，不能把`--step`理解为可以物理跳过其他Step。详细实验及限制见[性能说明](performance.md)。

## HTML体积与内存核对

正常生成自动启用列式压缩，不需要新增参数。已有数据执行统一入口`--render-only`，不重新扫描trace；第一次迁移重新编码载荷，后续命中载荷缓存仍读取最新模板。浏览器支持gzip DecompressionStream即可，正常生成不需要Playwright、psutil或Node。

可选全量无损核对使用独立时间轴 HTML。合并报告会将本机路径替换为可移植路径。

```bash
python3 "$SKILL_DIR/scripts/features/parallel/script/validate_html_payload.py" \
  --html "/path/to/analysis-result/parallel/report.html" \
  --output-dir "/path/to/analysis-result/parallel"
```

可选浏览器性能对比需要额外安装Playwright/Chromium和psutil；这些不是正常解析依赖。用一个新的输出目录执行：

```bash
python3 "$SKILL_DIR/scripts/benchmark_html.py" \
  --case baseline=/path/to/old-report.html \
  --case optimized=/path/to/new-report.html \
  --runs 3 --output-dir /path/to/new-benchmark-directory
```

脚本交替顺序，每次启动独立浏览器；保存HTML大小、首次可操作耗时、JS堆、渲染进程RSS采样、流切换与缩放耗时、截图及默认筛选CSV。实验数据与限制见[HTML性能说明](html-performance.md)。
