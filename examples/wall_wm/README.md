# WALL-WM DiT-LoRA 训练

此示例通过 HyperParallel `DiTTrainer` 训练 WALL-WM，LoRA 保留原仓 PEFT 实现。`native_model.yaml` 默认是完整宽度、30 层视频/动作耦合结构；不是验证用的小模型。默认使用四卡、1000 个 optimizer step 和仓库中的单条真实机器人样例。完整 FP32 初始化需要每 rank 约 56 GB 主机权重空间；完整 checkpoint 也约 56 GB，需为保存周期预留存储。

## 环境

使用独立虚拟环境并以 editable 方式安装当前 HyperParallel checkout。不要改动已有 CANN、torch、torch_npu、torchvision、Python、lerobot、datasets、pyarrow、pandas。`requirements-overlay.txt` 只列额外依赖，安装时使用 `--no-deps`，避免解析器升级受保护组件。xDataset 也以 `--no-deps -e <xDataset 源码路径>` 安装。

此 checkout 需要 Transformers 5.x；原训练环境 PEFT 0.17.1 会导入已移除的 `HybridCache`，因此独立环境使用 PEFT 0.18.1，仍调用原仓相同的 `LoraConfig` 和 `inject_adapter_in_model`。原训练环境不受影响。

```bash
python -m venv --system-site-packages .venv-wall-wm
. .venv-wall-wm/bin/activate
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install --no-deps -r examples/wall_wm/requirements-overlay.txt
python -m pip install --no-deps -e "$XDATASET_SOURCE"
```

准备现有本地 UMT5 tokenizer，不需要模型权重。对只有 `spiece.model` 的旧版目录，应先使用原环境的 `AutoTokenizer.from_pretrained(..., use_fast=True, local_files_only=True).save_pretrained(...)` 导出含 `tokenizer.json` 的独立目录，再交给 Transformers 5.x。确认实际训练文本的 token IDs 与原 tokenizer 一致；byte fallback 等边界文本需要另行检查。也可以在原生模型配置中提供预计算的 `text_feature_cache_path`，这会按原仓路径跳过文本编码器。

## 四卡启动

在当前工程根目录运行。`WALL_WM_ASSETS` 指向包含原仓样例、视频和统计文件的资源根目录；不要求从该目录导入代码。以下命令只使用本地文件，启动脚本强制 Hugging Face 离线模式。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
bash examples/wall_wm/run.sh \
  --tokenizer "$LOCAL_TOKENIZER" \
  --dataset-config examples/wall_wm/data.yaml \
  --data-root "$WALL_WM_ASSETS" \
  --output outputs/wall_wm/checkpoints \
  --steps 1000 --dp-shard-size 4
```

`data.yaml` 沿用原仓样例预处理和相对资源路径。也可通过 `--dataset-config` 指定自己的 xDataset YAML。数据先构建未按 rank 分片的原生采样池，再由 HP sampler 分片一次；任务平衡池保留，shuffle/恢复游标归 HP 管理，随机顺序不承诺与原仓逐样本一致。`repeats: 8` 让单条样例在每轮可提供足够的批次；正式数据可在 `train.yaml` 中调整。缓存使用资源根目录的独立命名空间，防止复用包含旧相对路径的原仓缓存。

每步仅对原生 `total_loss` 做一次梯度累积缩放，调度器收到 optimizer global step。默认开启原仓 block 内 checkpoint，HP 的第二层 checkpoint 包装关闭。首版限定 TP=CP=PP=EP=1。

## 恢复和导出

```bash
bash examples/wall_wm/run.sh \
  --tokenizer "$LOCAL_TOKENIZER" \
  --dataset-config examples/wall_wm/data.yaml \
  --data-root "$WALL_WM_ASSETS" \
  --output outputs/wall_wm/checkpoints \
  --resume outputs/wall_wm/checkpoints/global_step_250 \
  --steps 1000 --dp-shard-size 4
```

输出目录会保存初次启动的 `run_config.yaml` 和 `model_config.json`。恢复时保持原模型和数据配置一致。`--steps` 是训练总步数。DCP 保存完整冻结底座和优化器；随机底座场景不能用仅 LoRA 文件恢复。`checkpoint.is_peft` 和 `save_peft_adapter` 均保持 false，避免调用 HP 原生 LoRA 保存路径。单独导出原仓 adapter 的函数见 `hyper_parallel/models/wall_wm/adapter/checkpoint.py`，输入必须是已聚合的完整 state dict。

## 验证

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/trainer/test_dit_trainer.py \
  tests/ut/auto_models/models/wall_wm
```

测试包含原仓 PEFT 注入与直接 PEFT 的数值/梯度一致性、参数名和 adapter 保存恢复、total loss 缩放、CPU 初始化、冻结动作塔的输入梯度，以及保留 30 层结构的真实 flow-matching 前后向。测试使用缩窄宽度和本地生成的文本特征缓存，不下载权重。实机短跑结果与适用范围见本目录的 `VALIDATION.md`。

可重现的四卡短跑配置：

```bash
python examples/wall_wm/make_smoke_config.py \
  --tokenizer "$LOCAL_TOKENIZER" --data-root "$WALL_WM_ASSETS" \
  --output outputs/wall_wm_smoke --steps 2
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  scripts/train_dit.py outputs/wall_wm_smoke/train.yaml
```

该生成器只缩窄宽度，保留 30 层 DiT、30 层动作塔、24 层文本编码器及原 VAE 层级；加 `--full-size` 可验证默认完整宽度。通过生成器的 `--resume <global_step_1>` 和新的 `--output` 可重现第 1 步到第 2 步恢复检查。
