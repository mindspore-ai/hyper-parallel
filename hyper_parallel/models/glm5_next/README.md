# GLM-5.3-Flash 并行训练设计

基于 `feat/glm5-next-kpool-1736` 的 `0c2c9ab8`。统一使用 Transformers 的
`glm5_next` 和 `Glm5NextForConditionalGeneration`。原实验模型、单独的训练架构名和目录别名一起移除。
本设计文档随代码移至 `models/glm5_next/`。原实验的多模态 packed replay 配方不适用于连续文本训练。

## 模型与并行边界

- `__init__.py` 延迟导出同名类。`glm5_next_spec.py` 注册并声明参数布局。
- `modeling_glm5_next.py` 复用 HF 外层 forward、输出、损失、视觉塔、嵌入、归一化、路由和共享专家。
  模型只构造一次参数树。文本层直接接入公共 KPool 和模型专用 KDA，保留 HF 主干权重名。
- Trainer 在分片前根据 mesh 选择 CP 模块。KPool 保留本地 Q 并收集 KV，
  KDA 按头执行 Ulysses，要求线性注意力头数能被 CP 整除。
  `components/` 负责 GLM 合并卷积、嵌套遗忘门、融合 mHC 和 MTP。
- 模型构造时将主干和 MTP 的路由专家接入公共 `GroupedExperts`，复用 HF 的两组三维投影参数，
  保持 SwiGLU 截断和输出加权。路由打分、选路和归一化保留 FP32。仅在 GLM 的
  `token_restore` 中将权重转成专家输出的 dtype，避免 NPU 融合还原算子反向产生 NaN。
  CPU 参考测试可显式设置 `config.text_config.use_grouped_experts = False` 以保留 HF 专家。
  EP 大于 1 时检查每层专家边界。路由器和共享专家由普通 FSDP 管理。

## MTP 与离线数据

原实验模型有一层 MTP，之前的 HF 组装版缺少这层。在主干 N 层之后追加
`model.language_model.layers.N`，不改变 HF 的 `num_hidden_layers`。独立归一化下一位置的
embedding 和当前主干输出，拼接投影后通过全索引 KPool、普通残差、MoE 和共享头归一化。
复用输入嵌入和 LM head 权重。MTP 的专家、CP 和重算边界随主干一起规划。
`mtp_weight=0` 时不分配额外参数，支持和 HF 严格对照。仅训练且提供 labels 时计算附加损失。

连续文本样本内，位置 t 的 LM 目标为 x[t+1]，MTP 输入为 x[t+1]，目标为 x[t+2]。
离线数据的 labels 已预移一位，在 CP 切分前对完整行生成下一位置的输入及目标。
行尾以 -100 屏蔽缺失目标，不跨行借词。按全行有效 LM/MTP 数量校正本地 MTP 求和，
再交给 Trainer 按 LM token 加权。单卡直接调用也接受 HF 未移动的 labels。
数据扩展仅放在模型目录，复用 TextParallelBatch、优化器和 Trainer。

## 启动

使用包含 `transformers.models.glm5_next` 的环境。把[离线配方](recipes/train_sparse_offline.yaml)
中的模型目录和 indexed 数据前缀改为本地资源。目录需要 config.json 和匹配的 tokenizer。
从配置随机初始化，冻结视觉塔。四卡 CP2、EP2，普通参数分四片，专家分区在两个 EDP rank 上分片。
全局批量 4，每卡微批量 1。全尺寸训练须按显存调整规模。

```bash
torchrun --nproc-per-node=4 scripts/train_lm.py hyper_parallel/models/glm5_next/recipes/train_sparse_offline.yaml
```

Ascend 融合路径需要 fla_npu、支持 mHC V2 的 CANN 算子和 KPool 算子。
GLM 默认使用 `kpool_layout=expanded`，按 HF 顺序投影 K/V，适合精度对照。
该路径在 CP 通信后展开 KV，显存开销较高。离线配方显式选择 `absorbed`，保留共享 KV 和 CANN MLA。
直接构造时可用 eager KDA 和 HF mHC。训练关闭 KV cache，输入连续无 padding，
不在行内重置文档状态。混合层要求 TP=PP=1。此配方不涵盖多模态 CP。

## 精度验证

[八层裁剪配置](recipes/config_precision.json) 和[三组对照方案](precision.md)独立于四卡训练示例。
[单元测试](../../../tests/ut/auto_models/models/glm5_next/test_modeling_glm5_next.py)覆盖 HF 接口、
MTP 目标与梯度、CP 分界、专家权重归属和 meta 初始化。
