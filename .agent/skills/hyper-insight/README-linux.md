# HyperInsight Linux 离线包构建

日常在服务器上直接从仓库运行 `.agent/skills/hyper-insight/run_linux.sh`。以下流程供维护者在需要随包提供 Python 时使用。

服务器需要 Bash 和 glibc。用 `uname -m` 确认架构后，使用针对 `x86_64` 或 `aarch64` 构建的包。包内包含 CPython 3.12 和 `ijson`。

```bash
tar -xzf hyper-insight-linux-x86_64.tar.gz
cd hyper-insight-linux-x86_64
bash run_linux.sh "/data/job/ASCEND_PROFILER_OUTPUT"
```

可传入任务目录、采集目录或 `ASCEND_PROFILER_OUTPUT`。默认生成全局总览、训练并行时间轴和算子详情。直接传入算子明细 CSV 或兼容 DB 时自动切换为算子详情。

```bash
bash run_linux.sh "/data/job" --output-dir "/data/reports/job" --workers 2
bash run_linux.sh "/data/job" --resource-plan
bash run_linux.sh "/data/kernel_details.csv"
bash run_linux.sh --help
```

终端显示进度、输出目录和本次执行结果。默认在采集之外的 `profiling-results/` 下建立以输入路径区分的子目录，重复使用同一输入路径可复用缓存。遇到目录不可写或空间不足时可用 `--output-dir` 指向可写磁盘。

将输出中的 `report.html` 下载到本地浏览器打开。 `summary.md` 有各功能状态和覆盖范围。 `partial` 表示结果有缺项，终端同时提供本次报告路径和摘要。发生错误时，以终端退出码、`workflow.json` 和本次日志判断是否生成了新报告。

维护者在有网络的打包机上，进入仓库的 `.agent/skills/hyper-insight/` 目录，用 Python 3.11+ 执行以下命令。构建脚本校验缓存中的依赖和源码清单。

```bash
python3 scripts/build_linux_bundle.py --arch x86_64 --cache-dir /tmp/profiling-assets --output-dir /tmp/profiling-dist
python3 scripts/build_linux_bundle.py --arch aarch64 --cache-dir /tmp/profiling-assets --output-dir /tmp/profiling-dist
```
