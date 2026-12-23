# DSV4.1 复现说明

> 新环境的八卡训练见 [2026-12-23 复核](../验证材料/复核-06c430cd/README.md)。下文保留升级前的版本和结果。

[返回问题表](../README.md) · [逐例 CSV](../DSV4.1整图编译案例明细.csv) · [可选运行名和历史版本](../验证材料/failure-inventory.json) · [精度对照](../验证材料/精度对照.md)

本目录用于查证历史运行。`run_dsv41` 保存报告，实际训练时用 `--repo` 指向匹配的 HyperParallel 源码。复现入口使用指定的源码和本地资产，不会自动切换分支或下载数据。旧训练入口、模型构造函数和测试辅助函数跨版本有变动，直接使用当前分支未必能加载早期配置。

## 当前版本与历史配置

下面的命令用于复现归档时的实现。[#2079](https://github.com/mindspore-ai/hyper-parallel/pull/2079) 已移除 `dynamic_arg_dims`，旧的 `cpu.py` 和部分旧模型入口依赖当时的接口。运行历史用例需选择与其匹配的代码。当前版本应删除旧映射，由数据生产者或 Adapter 标记输入。`dynamic: true` 本身不再把所有维度符号化。

2026-12-22 使用当时的单层测试入口。见[当日复核](../验证材料/当前代码复核.md)。补充的[四卡 Online Graph 配置](../验证材料/复核-855807b6/graph.yaml)与[Eager 配置](../验证材料/复核-855807b6/eager.yaml)来自 PR 的中间修订，使用相同资产占位符。两份作为对照证据单独保留，不占用旧用例编号。

## 快速复现

在归档目录根部（包含 `scripts` 与 `验证材料`）运行。入口需要 Python 3 和 PyYAML。`--dry-run` 只解析参数和配置并列出命令，无需训练环境。下例中 `HP_SRC` 指向对应历史源码，`DSV_ASSETS` 指向本地资产目录。先在运行环境中设置这两个值。

```bash
python scripts/replay.py M01 --dry-run
python scripts/replay.py S02 --run after --dry-run
```

单机 NPU 训练需预先激活匹配的 PyTorch、torch_npu 和 HyperParallel 依赖环境，按设备安装路径加载 CANN 的 `set_env.sh`。原机安装目录为 `/data/cann`。通过 `ASCEND_RT_VISIBLE_DEVICES` 选择足够的空闲设备。以下命令每次仅启动指定用例，并在新的临时目录里写出实际配置、训练日志及观测结果。

```bash
python scripts/replay.py M01 --repo "$HP_SRC" --assets "$DSV_ASSETS" --output ./runs
python scripts/replay.py M01 --run allfinal --repo "$HP_SRC" --assets "$DSV_ASSETS" --output ./runs
python scripts/replay.py V02 --run replay --repo "$HP_SRC" --assets "$DSV_ASSETS" --output ./runs
```

- `--run` 取 CSV 中用例斜杠后的值。默认选择第一组图侧实验，先跑 Eager，再用独立进程跑 Graph。仅执行基准时传 `--run eager`。F01 至 F04 只保留了 Eager。任一进程失败，入口返回非零。
- `--run` 选择当次输入与脚本参数，不会自动打补丁。同一份 YAML 在不同代码下可能表现不同。切换修复前后版本需分别指定相应 `--repo`。V02 的 `graph` 和 `replay` 是同配置不同设备上的两次历史启动，初始化超时不保证复现。
- 原生效 YAML 保留计算、训练、并行、数据选项和编译参数。`@ASSETS@` 与 `@OUTPUT@` 替代了机器路径。入口会按运行变体隔离缓存、监控和检查点目录。请使用入口展开路径。
- 本次归档只验证了资料一致性、脚本语法和运行计划，未重新执行训练。对比请先核对输入与初始权重，再检查 Loss、Grad Norm、梯度和更新权重。进程退出码不用于判定数值精度。

## 版本和资产

| 用例 | 历史代码或实验环境 | 复现要点 |
| --- | --- | --- |
| Q076、P076 | 复核目录分别对应 `8e9e60b2`、`b963293d` | 8 卡 4K，3 步与 10 步。[parity.py](./parity.py) 复用逐卡签名逻辑，Q076 另存裁剪后梯度。实际算子路径由历史源码决定，见 [PREC-1](../验证材料/PREC-1.md)。 |
| S01、S04、M01、K01、C01、C02、F01 至 F04 | `dc599ea2` 附近的基线与实验工作树。动态实验摘要记录 torch `2.14.0.dev20260701+cpu` 和 torch_npu `2.14.0+git213ed90` | [observe.py](./observe.py) 按用例名重建当时的变长裁剪、文档边界和对照。`allbase`、`allfinal` 为历史记录中的运行名。 |
| S05 | 开发中的模型 Adapter | 依赖实验版本，未随源码提交。可用 S05 的 `extra` 观察手工补齐路径。 |
| V02 | [b3409bfb](https://github.com/honghaowang25/hyper-parallel/commit/b3409bfbb638e7ab807864b0f34c64f1be5ea80a) | 4 卡。V02 裁剪输入与标签，保留同一张量的别名，保留截断位置之前的真实文档起点。 |
| S02、S03、S06、S07 | [cpu.py](./cpu.py) 使用当时的 `test_document_layout` 辅助函数。S06 使用 `b25986f5` 附近的私有 Adapter 接口 | 单进程先算 Eager 并反传，随后捕获或回放同一张图。参数 YAML 由原脚本还原，无需模型资产。S02 前组只有 Query 分块改动，后组加入符号滑窗。 |

原始实验中的中间工作树未全部固化为提交。版本标识用于定位代码阶段，不代表这些历史快照都可以直接从远端检出。归档脚本整合了多个观测驱动，显式传入实验名，避免用户输出目录名称影响裁剪逻辑。S04 的 `VIOLATED` 行来自原调试工作树，一般源码可能只输出汇总错误。

按 YAML 中的 `@ASSETS@` 引用准备所需资产，文件和目录直接放在 `--assets` 下。仓库不包含训练样本、模型权重、分词器或 Engram 资产。模型参数、数据顺序、分词器和文档索引不匹配时，历史指标及具体报错边界可能变化。

| 名称 | 用途 |
| --- | --- |
| `demo-model/` | 本地 tokenizer 与早期模型配置 |
| `model/` | 部分 12 月 21 日裁剪模型使用的配置目录 |
| `engram_d8.json`、`engram4.json` | YAML 指定的配套 Engram 资产。F01 记录当时不匹配的选择 |
| `wikitext-train.jsonl` | Online 数据 |
| `wikitext_text_document.bin`、`wikitext_text_document.idx` | Indexed 数据，配置指向无后缀前缀 |

## CPU 单层

```bash
python scripts/replay.py S02 --run before --repo "$HP_SRC"
python scripts/replay.py S03 --run cross --repo "$HP_SRC"
python scripts/replay.py S06 --run no_mark --repo "$HP_SRC"
```

`mode=all` 表示全动态，`graph` 表示动态开关配空映射，`ids` 指定输入的序列维，`static` 关闭动态。`bounds` 给出每步的累计文档边界。S06 用 `tag` 控制是否准备压缩块、是否调用 `mark_dynamic`。联合日志按用例筛选原始 JSONL。每行代表一个步骤，报错行已经完成 Eager 前反向，但没有该步完整的图侧更新。数值字段是差值，不是绝对 Loss。

## 记录约定

[动态 Shape 单测摘要](../验证材料/shape-tests.log) · [多卡观测脚本](./observe.py) · [复现入口](./replay.py)

- [CSV](../DSV4.1整图编译案例明细.csv) 按一次 NPU 进程组或一次 CPU 联合运行列出。空退出码表示没有独立记录。CPU 每条记录对应同一进程内选定的测试序列。HCCL 首次 Eager 错误单独挂在 ENV-1 下，未虚构该次启动的配置副本。
- [索引](../验证材料/failure-inventory.json) 以运行名记录历史阶段、入口、步骤、异常和原始文件 SHA-256。CPU 多个用例可能来自同一原始 JSONL，散列相同。散列针对脱敏前的源文件，用于已有源文件的核对。
- `train.log` 按原序保留训练进度、指标、相关输入摘要、关键栈帧和异常，去除环境噪声、机器路径及重复异常。`compare.json` 根据历史逐卡观测记录重新配对，只统计两端都有的阶段。`precision.json` 保留当次验收摘要。重放生成的新文件不会覆盖历史记录。
