## 输入

结合本轮诊断和 COMMON 经验小节中的历史内容。先看 actual 和 experience，再对照 change、reference 及 evaluations 中的正式 Val。历史由程序提供，无需自行读取经验文件。

## 输出

[]

## 要求

精度必须通过，MFU、显存、主机内存必须完整实测。晋级按 MFU、显存、主机内存依次判断，相对容差分别为 $GATE_MFU_TOLERANCE、$GATE_DEVICE_MEMORY_TOLERANCE、$GATE_HOST_MEMORY_TOLERANCE；改善超出容差则保存，退化超出容差则淘汰，容差内才比较下一项。

遵循任务约束，参考 mfu-riser 的 **Iteration workflow** 和 perf-playbook 对应章节。结合诊断排序与最新试验历史选择一个方案并实施源码改动。若报告中的方案已试完，根据最新证据提出新方案。正式评测和候选验收由编排执行。

若诊断发现 Profile 包含冷启动，修正 Train 采集逻辑。先预热，再采集最后 `execution.profiled_steps` 步，如实记录全局步号，保持 Val 和 Test 计时规则不变。

本地 Python 探针使用 `python -B`，临时文件放在候选目录外，避免 __pycache__ 等非源码改动导致提交被拒。交付候选源码即可，无需额外生成优化文档。在会话中简要说明采用方案的依据、修改位置和当时的预期。重试旧方案时说明这次有什么变化。未改动源码时说明原因。
