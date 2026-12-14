## 输入
任务 $task_file 和本轮诊断报告。

## 参考与交付
参考 mfu-riser 的 Iteration workflow 和 perf-playbook 中对应的瓶颈章节。

## 收益评估与选择

参考已通过精度检查的 Val 步时和 Train profile，结合精度、显存和剩余时间，每轮实现一个预期端到端收益最大的可行方案。只修改允许范围内的源码或配方，保持实验语义，由 Co-RSI 评测。

更换 S3 推荐的并行配置时，本轮须用相同初始状态和输入完成 Co-RSI 精度评测，通过后才能采用。
