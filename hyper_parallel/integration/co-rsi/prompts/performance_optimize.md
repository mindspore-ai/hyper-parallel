## 输入

依据本轮诊断排序选择一个方案，用 COMMON 中的实际结果和经验核对可行性。若方案已试完，根据新证据另选方案。

## 输出

[]

## 要求

按 `mfu-riser` 的 Iteration workflow 和 perf-playbook 修改候选源码。保持精度，确保 MFU、显存和主机内存可完整实测。编排器负责评测和验收，依次比较 MFU、显存、主机内存，相对容差为 $GATE_MFU_TOLERANCE、$GATE_DEVICE_MEMORY_TOLERANCE、$GATE_HOST_MEMORY_TOLERANCE。仅在容差内比较下一项，超出容差时改善则晋级，退化则淘汰。

若 Profile 包含冷启动，修正 Train 采集窗口，预热后只采集最后 `execution.profiled_steps` 步，记录实际全局步号，保持 Val 和 Test 计时规则不变。

本地探针使用 `python -B`，临时文件放在候选目录外。只交付源码，在会话中简述依据、改动和预期。重试说明差异，未改动说明原因。
