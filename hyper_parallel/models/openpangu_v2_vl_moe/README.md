# OpenPangu 单卡视频训练

在仓库根目录使用已经准备好的 NPU Python 环境运行：

```bash
bash hyper_parallel/models/openpangu_v2_vl_moe/recipes/run_vl_small.sh
```

环境需要 PyTorch / torch_npu、CANN、Omni 自定义算子、Transformers 5.11.x 和 OpenCV。
启动脚本会配置 Omni vendor 路径，检查当前仓库的导入位置，并生成本地测试数据。
可用 `PYTHON_BIN` 指定 NPU Python 环境，并使用该环境安装项目及依赖：

```bash
python -m pip install -e .
python -m pip install "transformers==5.11.0" "opencv-python==4.9.0.80"
```

启用 MHC 时还需要公共 MHC 后端使用的 `cann_ops_transformer` 算子包。
当前 patch 投影直接使用 `nn.Linear`，无需构建或加载 Conv3d 后端补丁。

未安装 MHC 后端时，可显式关闭 MHC 进行单卡功能验证：

```bash
bash hyper_parallel/models/openpangu_v2_vl_moe/recipes/run_vl_small.sh \
  --model.config.text_config.use_mhc=false --training.train_iters=1
bash hyper_parallel/models/openpangu_v2_vl_moe/recipes/run_small.sh \
  --model.config.use_mhc=false --training.train_iters=1
```

配方默认保留 MHC；启动器不会因缺少依赖而自动切换模型结构。

输出头和 patch 投影直接实例化 `nn.Linear`，patch 输入 dtype 转换位于
[components/vision.py](../components/vision.py)。Decoder 仅将 `config` 和独立的 `layer_idx`
传入 [OpenPangu 专属 MLA/DSA family](../components/attention.py)。
[文本配置类](../configuration_openpangu_v2vl.py) 根据原有字段派生 bias、norm、indexer 冻结和初始化策略，
模型专属子类读取这些规范字段，并负责参数构造和初始化，无需创建每层 attention config 副本。
前向计算与 [CP 通信子类](../components/attention_cp.py) 继续继承公共实现，
公共 attention 模块保持原有接口和默认行为。MTP 标签与 loss 归约位于
[components/loss.py](../components/loss.py)。

文本模型直接使用传入配置，不再在构造时强制覆盖 attention、MHC 和路由选项。
公共 MLP 所需的 `config.bias` 动态映射到 `config.mlp_bias`。
当前 attention 不支持 MOME 和 parameter sink，配置中须显式设置 `use_mome=false`、
`param_sink_number=0`；启用时由 attention 报错，原配置值保持不变。
两个训练配方已显式设置这些选项。

配置只声明当前模型和公共模块实际使用的选项；已移除无效的旧 routing、SWA、融合后端和批处理开关。
旧 checkpoint 中的这些废弃字段读取时会被忽略，再次保存时不会输出；
`in_chans`、`block_post_layernorm_idx`、`index_n_heads` 等仍生效的别名继续保留。

文本 decoder、MLA/DSA 和 MTP 的 RMSNorm 统一使用公共 fused 实现。
RMSNorm 不再提供后端选择参数；读取旧配置时忽略 `use_fused_rmsnorm`，保存配置时不再输出该字段。
直接构造 RMSNorm 时显式传入 `hidden_size`，并将模型的 `config.rms_norm_eps` 传给 `eps`。
文本构建入口直接传递当前 Trainer 的 `activation_checkpoint` 策略，不再注入已移除的 `activation_swap` 参数。

视觉 LayerNorm 在自身 forward 中按已物化的仿射参数 dtype 对齐输入。
路由专家直接使用公共 `GroupedExperts`，在公共 `compute_experts` 中取得本地权重后，按专家表 dtype 转换输入；
路由分数与 token-slot 加权保持 FP32。两处处理均兼容 FP32 初始化、BF16 FSDP 前向以及
`cast_forward_inputs=false`，并保留原有参数名称。

[train_vl_small.yaml](train_vl_small.yaml) 中的 `model.config` 直接定义模型结构。
文本部分为 hidden_size=512、2 层 decoder、1 层 MTP、4 个路由专家和 1 个共享专家，
开启 4 路 MHC；视觉部分为 hidden_size=128、2 层 Transformer。
这是约 785 万参数的随机初始化功能配置，默认训练 10 步。

脚本生成 12 个真实 MP4 文件，每个视频包含 4 帧 8×8 像素的动态图案。
数据文件位于 `output/training_demo/openpangu_vl/data/`。
数据层实际解码 RGB 帧，执行归一化和 temporal/spatial patch 编码，得到
`pixel_values_videos` 和 `video_grid_thw`。视觉特征替换对应的 video token，
只对回答文本计算 loss；标签在数据层保持未移位，由模型 loss 完成移位。
本例的词表和归一化仅用于随机小模型调试，不是预训练模型的正式 processor。

默认日志位于 `output/training_demo/openpangu_vl/run-时间戳/train.log`。
可以用 `OUTPUT_DIR` 指定新的输出目录。`model_integration/` 保存结构、数据契约、
FP32 主参数布局、视觉梯度和逐步参数更新的检查结果。运行期探针会增加开销，
本例不用于吞吐性能评估，也不保存 checkpoint。

## 精度与并行范围

使用 FP32 初始化和优化器主参数、BF16 前向参数、FP32 梯度归约；
FSDP 不自动转换输入，模型在对应投影内部对齐输入 dtype。

| 子树 | 本例的 TP / CP / EP | FSDP shard degree |
| --- | --- | --- |
| `model.language_model` | 均为 1 | 1 |
| `model.visual.blocks` | 均为 1 | 1 |
| patch embedding / merger / vision projection | 均为 1 | 1 |
| 视觉特征插入文本序列 | 单卡本地计算 | 参数随所属模块管理 |

本例不证明多卡 TP/CP/EP、DSA、完整模型或预训练权重精度对齐。

## Patch 投影与权重兼容

视觉 patch 投影使用 `nn.Linear`，在 `OpenPanguVisionPatchEmbed.forward` 中按投影权重 dtype 转换输入。
每个输入 patch 已包含完整的时间、空间和通道维度，展平后直接执行线性投影。
`proj.weight` 使用二维 `[embed_dim, channels * temporal_patch_size * patch_size ** 2]` 布局。
模块的 `load_state_dict` 支持将旧五维 Conv3d 权重展平后加载；旧预训练 HF 流式加载和
原格式导出尚未验证。

当前实现不调用 Conv3d，启动脚本不再提供卷积补丁 vendor 的加载入口。
旧补丁原本只构建独立 vendor 库，没有修改系统 CANN；已生成的库属于历史构建产物。

迁移后已完成文本和真实 MP4 视频小模型各 1 步单卡 Trainer 训练，均未启用 MHC，
并通过结构、数据契约及 FP32 主参数布局检查。这不代表启用 MHC 后的完整环境与训练验收。
视觉投影和 LayerNorm 使用模型标准初始化；视觉 RoPE buffer 接入框架的存储重建机制。
