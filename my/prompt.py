使用 hyper-parallel 代码
使用 hzk-1201 容器环境
使用 hyper-parallel/.agent/skills/hf-model-integration 这个 skill
尝试进行 data/SmolLM2-360M 这个模型的迁移，进行mfu优化，mfu越高越好
GBS=36、MBS=9、SEQ=4096、最多可以使用8卡、attn禁止eager 使用这个进行实验
270 TFLOPS/卡参考峰值
精度验证的1000步可以改成50步
exp 在这个文件夹新建目录，将这个目录作为工作文件夹
你是全新的实验，不要关注之前实验产物，以及收之前实验影响






对话中，还有添加约束
- 性能验证时，跑3步，1步看精度、1步看性能、1步采集profile
- 如果一个修改，loss和grad norm在1%内，就确认这个修改是精度正常的