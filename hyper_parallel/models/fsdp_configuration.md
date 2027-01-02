# Configuring FSDP by model type

**English** | [简体中文](fsdp_configuration.zh.md) | [Model training](README.md) | [Multimodal integration](multimodal_integration.md)

Why does an eight-rank Qwen3.5 vision run use `dp_shard_size: 8` while Qwen3-Omni uses 4 with the same four data replicas? Qwen3.5 splits each sequence across two ranks that can also share parameter storage. Omni splits each matrix across two ranks. Only the four ranks with the same matrix slice can shard that slice together.

Choose a starting recipe below, then calculate shard sizes. Section 3 shows excerpts to merge into the original YAML. Section 4 covers wrapping, fusion and prefetch. Section 5 shows how to verify a run. Section 6 lists all 42 recipes. This guide covers the eager Trainer path. For direct API use, see the [FSDP guide](../../docs/guide/fsdp.md).

## 1. Which recipe should I start from?

| Workload | Starting point | First check |
| --- | --- | --- |
| Dense text | [Qwen3](qwen3/recipe/qwen3.yaml) · [Qwen3.8](qwen3_8/recipes/train.yaml) | Are attention and the MLP called separately? |
| MoE text | [Qwen3-MoE](qwen3_moe/recipes/train.yaml) · [DeepSeek-V3.2](deepseek_v32/recipes/train_parallel_offline.yaml) | Which ranks own the same experts and how many copies exist? |
| Vision-language, including MoE | [Qwen3.5](qwen3_5/recipes/train_lego.yaml) · [GLM5-Next](glm5_next/recipes/train_lego.yaml) · [Qwen4-Exp](qwen4_exp/recipe/train_lego.yaml) | Does execution bypass the tower? Are there precision exceptions or explicit classes? |
| Vision, audio and text | [Qwen3-Omni](qwen3_omni/recipe/train_lego.yaml) | Which root owns the audio convolutions, layers and projections? |
| Vocabulary or pipeline parallelism at scale | [DeepSeek-V4.1](deepseek_v41/recipe/train_lego.yaml) · [Kimi K2.6](kimi_k26/recipes/train_lego.yaml) · [Kimi K3](kimi_k3/recipe/kimi_k3.yaml) | How many ranks remain in each pipeline stage? |
| Video generation with a DiT | [Wan2.1](wan2_1/tools/wan2_1_t2v_14b_full.yaml) | How are self-attention, cross-attention and the feed-forward network sharded? |

## 2. Count eligible ranks before choosing shard sizes

`accelerator` splits tensors (TP), sequences (CP), pipeline stages (PP), experts (EP) and vocabulary (VP). Compute ranks per stage as `N = world_size / PP` and independent data readers as `DP = N / (TP × CP)`. EP and VP regroup the same stage ranks. Do not divide DP by them again.

`fsdp_config` controls how many ranks store a parameter together. D, E and V are shorthand in this guide. Each degree must be a positive divisor of its group size.

| Parameters | YAML field | Eligible ranks | Replica groups |
| --- | --- | --- | --- |
| Dense | D = `dp_shard_size` | `DP × CP = N / TP` | `N / (TP × D)` |
| Experts assigned by EP | E = `edp_shard_size` | `N / EP` | `N / (EP × E)` |
| Vocabulary with VP enabled | V = `vdp_shard_size` | `N / VP` | `N / (VP × V)` |

A degree of 1 keeps the local slice intact on each replica. Gradients may still need synchronization. The full group size leaves one distributed copy. A divisor in between gives hybrid sharding (HSDP) with several copies. Try larger degrees for memory pressure, then measure smaller groups when memory permits. VP 1 normalizes V to 1. Expert mesh selection also depends on the model’s EP layout.

**Worked example on eight ranks.** DeepSeek-V3.2 uses TP 2, CP 2, EP 4 and PP 1. DP is 2. Four ranks can shard dense parameters, so D 2 leaves two copies. Two ranks can shard each expert partition, so E 2 leaves one copy. E 4 fails mesh validation. For global batch 8 and microbatch 1, ordinary gradient accumulation takes `8 / (2 × 1) = 4` microbatches per update.

## 3. Apply the model-specific settings

The excerpts show selected fields. Retain model, data, batch, precision and loss settings from the complete recipe. Recheck the layout with section 5 when changing rank count.

### 3.1 Dense language models

[Qwen3](qwen3/qwen3_spec.py) and the Qwen3.5 text recipe start at D 1. The [Qwen3.8 recipe](qwen3_8/recipes/train.yaml) below uses CP 2, DP 4 and D 8 on eight ranks. Keep E and V at their default of 1 for dense parameters alone.

```yaml
accelerator:
  tp_size: 1
  cp_size: 2
  ep_size: 1
  pp_size: 1
fsdp_config:
  dp_shard_size: 8
  forward_prefetch_depth: 1
  backward_prefetch_depth: 1
  reduce_comm_interval: 3
```

The common plan separates attention and the MLP. It gathers weights in call order and reshards each unit after forward by default. When token embeddings and the output head share weights, or a chunked loss reads `lm_head.weight` directly, the common plan leaves the tied weights or directly read head on the enclosing root. This avoids relying on a forward hook that never runs.

### 3.2 MoE language models

The [parallel DeepSeek-V3.2 recipe](deepseek_v32/recipes/train_parallel_offline.yaml) implements the eight-rank example. Check DSA attention’s `kv_cp_size` when changing CP. Its single-rank `train.yaml` omits parallel settings. Both DeepSeek-V3 recipes also start at D/E 1/1.

```yaml
accelerator:
  tp_size: 2
  cp_size: 2
  ep_size: 4
  pp_size: 1
fsdp_config:
  dp_shard_size: 2
  edp_shard_size: 2
  reshard_after_forward: true
  reshard_after_backward: true
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    cast_forward_inputs: false
```

- [Qwen3-MoE](qwen3_moe/adapter/registration.py) uses D 8 and EP 1. MoE can run without EP. When enabling EP, verify expert counts, assignment and E, then inspect the expert mesh on the wrapped modules.
- The [common plan](fsdp_plan.py) lists the router, experts and shared experts when present. [Qwen2-MoE](qwen2_moe/adapter/registration.py) and [Qwen3.5-MoE](qwen3_5_moe/qwen3_5_moe_spec.py) use `shared_first_fsdp_plan` to put shared experts before routing. Qwen2-MoE has a registration and no dedicated YAML in this directory.
- When expert code indexes a `ModuleList`, the list itself receives no forward call. The common plan keeps the enclosing MoE together. A custom plan must account for the units required by EP.

### 3.3 Vision-language models with dense or MoE decoders

[Qwen3.5](qwen3_5/qwen3_5_spec.py) goes from D 1 for ordinary vision-language training to D 2 for the encoder parallel example and D 8 for LEGO as the layout changes. Its vision plan and Qwen3.5-MoE’s retain individual vision blocks and leave `patch_embed` and `merger` to the parent. [Encoder parallel execution](qwen3_5/components/encoder_parallel.py) can call those components directly, bypassing `model.visual(...)`. The independent vision root covers the full encoding call.

| Model | What to preserve |
| --- | --- |
| Qwen3.6-MoE, Qwen3.8 | The LEGO recipes reuse the Qwen3.5-MoE and Qwen3.5 integration paths respectively. Verify the classes and parameter names of the loaded model. |
| [Qwen3-VL-MoE](qwen3_vl_moe/adapter/registration.py) | TP 2, EP 2 and D/E 4/4. Keep vision blocks intact and check gradients through intermediate DeepStack features. |
| [Qwen4-MoE-Exp](qwen4_moe_exp/adapter/registration.py) | Also uses 4/4. TP partitions the vocabulary, EP places routed experts, and linear attention, PLE and shared experts stay replicated along TP. |

**GLM5-Next precision exceptions.** The regular recipe uses D/E 4/2. The [LEGO recipe](glm5_next/recipes/train_lego.yaml) below uses 8/4. It preserves FP32 for hyper-connections and forget-gate parameters and adds FP32 for the vision tower. Check that the patterns match the intended parameters after a model change.

```yaml
fsdp_config:
  dp_shard_size: 8
  edp_shard_size: 4
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    cast_forward_inputs: false
    custom_params:
      model.visual.*:
        param_dtype: float32
      model.language_model.layers.*.*_hc.*:
        param_dtype: float32
      model.language_model.layers.*.self_attn.forget_gate.A_log:
        param_dtype: float32
      model.language_model.layers.*.self_attn.forget_gate.dt_bias:
        param_dtype: float32
```

**Qwen4-Exp class overrides.** The regular and encoder parallel recipes use 4/2. The [LEGO recipe](qwen4_exp/recipe/train_lego.yaml) below uses 8/4. All three wrap by class and disable prefetch in both directions. Clearing `wrapper_class` restores the model plan and changes unit boundaries and fusion flags. Test this separately.

```yaml
fsdp_config:
  wrapper_class:
  - Qwen4ExpTextDecoderLayer
  - Qwen4ExpVisionBlock
  - Embedding
  dp_shard_size: 8
  edp_shard_size: 4
  forward_prefetch_depth: 0
  backward_prefetch_depth: 0
```

### 3.4 Vision, audio and independent roots

The [whole-model Qwen3-Omni recipe](qwen3_omni/recipe/qwen3_omni_single.yaml) uses TP 1, D 8 and CPU offload. The [LEGO recipe](qwen3_omni/recipe/train_lego.yaml) below uses TP 2, D 4 and disables offload. The computation layout changes too, so a timing comparison cannot isolate offload.

```yaml
accelerator:
  tp_size: 2
  cp_size: 1
  ep_size: 1
  pp_size: 1
fsdp_config:
  dp_shard_size: 4
  enable_offload: false
  forward_prefetch_depth: 1
  backward_prefetch_depth: 1
  reshard_after_forward: true
  reshard_after_backward: true
```

A root is the outermost FSDP unit for a call. Ordinary training usually calls the whole model. LEGO can encode two image microbatches, then four audio microbatches, then decode one at a time. The [model builder](stage_roots.py) assigns the original subtrees in `module_paths` to their encoders and the rest to the decoder. It computes the child plan once and distributes units to the corresponding roots. Parameter names, optimizer ownership and updates per window stay unchanged.

| Omni call | Example child units | Parameters retained by the root | Default fusion |
| --- | --- | --- | --- |
| Vision | `thinker.visual.patch_embed`, `blocks.0`, `merger` | Remaining vision parameters | Listed units on, root off |
| Audio | Whole layers such as `thinker.audio_tower.layers.0` | Audio convolutions and projections | Audio root and all units on |
| Decoder | `thinker.model.layers.0.self_attn` and feed-forward units | Final normalization and other leftovers | Off by default |

- Staged execution requires eager mode and `pp_size: 1`. Each `stage.forward` or `adapter.decoder_forward` enters its own root. Prefetch and reductions stay within that tree. Vision backward can run without gathering audio parameters.
- Missing or overlapping paths are errors. An undeclared stage, tied parameters across stages or undeclared parameters directly on a split parent keep the single root. Call the full model to trigger its hooks. The ordinary plan also fuses audio layers. Remaining audio parameters follow the whole-model root policy.
- To train only audio, set `model.freeze_config` to `["thinker.visual", "thinker.model", "thinker.lm_head"]`. The frozen decoder still propagates loss gradients to audio features. With a model plan, frozen units retain forward prefetch and gather on demand during backward. Verify frozen weights stay fixed and audio gradients exist.

### 3.5 Large MoE, vocabulary parallelism and pipelines

[DeepSeek-V4.1](deepseek_v41/deepseek_v41_spec.py) lists vision before token embeddings. The [LEGO example](deepseek_v41/recipe/train_lego.yaml) below targets 16 ranks. DP is 4. Dense parameters use two groups of eight ranks. Each expert and vocabulary partition has two eligible ranks. E and V are both 1, keeping two copies. The layout minimum of eight gives no memory guarantee for the complete recipe.

```yaml
accelerator:
  tp_size: 1
  cp_size: 4
  ep_size: 8
  vp_size: 8
  pp_size: 1
fsdp_config:
  dp_shard_size: 8
  edp_shard_size: 1
  vdp_shard_size: 1
```

- Both [Kimi K2.6](kimi_k26/adapter/registration.py) recipes require at least 512 ranks. EP 128 leaves four ranks per expert partition, with E 4. D 128 leaves four copies at TP 1 and two at TP 2 in LEGO. The LEGO example freezes vision and uses native loss.
- [Kimi K3](kimi_k3/kimi_k3_spec.py) with PP 4 on 1,024 ranks has 256 ranks per stage, TP 4, CP 2, DP 32, D 64, EP 64 and E 4. Optional MTP has its own prefetch scope. Pipeline partitions clear plan fusion flags. MPipe preprocessing replicas wrap the final vision normalization separately. Keep global fusion off for this pipeline. The separate eight-rank LEGO recipe uses PP 1 and D/E 8/4.

**Moving a reduced run to eight A5 ranks.** Keep PP 1, microbatch size 1 and vision grouping 2 for these LEGO runs. Use the layouts below with the reduced models, kernels and input setup in the [experiment notes](../../docs/design/lego/lego_training_recipes.md). All three use a global batch of 8. Changing the rank count affects the number of microbatches. Kimi K2.6 also needs smaller expert and sharding groups.

| Model | TP / CP / EP / VP | D / E / V | Vision CP | Microbatches per update | Tested sequence length |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1 | 1 / 4 / 8 / 8 | 8 / 1 / 1 | 4 | 4 | 4096 |
| Kimi K3 | 1 / 2 / 2 / 1 | 8 / 4 / 1 | 2 | 2 | 4096 |
| Kimi K2.6 | 2 / 1 / 2 / 1 | 4 / 4 / 1 | 1 | 2 | 2048 |

For DeepSeek-V4.1, reducing the world size to eight lowers DP from 4 to 2. The vision tower processes microbatches 0 and 1 together, then 2 and 3. The decoder runs four times per update. With D still at 8, dense parameters now have one replica group. EP and VP both use 8 ranks, leaving one rank per expert or vocabulary partition. Set E and V to 1.

### 3.6 Video generation with a DiT

[Wan2.1](wan2_1/adapter/registration.py) uses DiTTrainer. The common plan recognizes `blocks.*.attn1`, `attn2` and the feed-forward unit for self-attention, cross-attention and feed-forward calls. The [14B recipe](wan2_1/tools/wan2_1_t2v_14b_full.yaml) uses D 8 and full activation checkpointing. Setting `reshard_after_backward: false` allows retaining gathered weights during accumulation. With global batch 8, DP 8 and microbatch 1, the only microbatch is already the last backward.

```yaml
fsdp_config:
  dp_shard_size: 8
  reshard_after_forward: true
  reshard_after_backward: false
  reduce_comm_interval: 3
  comm_fusion: false
```

**Validation scope.** Wan’s parallel fields pass layout checks in isolation. The [DiT entry point](../../scripts/train_dit.py) uses the shared training parser. The original YAML lacks the required `dataset.data_config.max_seq_len` and fails before model construction. Align the data configuration before launching. This entry documents the existing sharding policy.

## 4. How YAML changes communication

### 4.1 Start a new integration by tracing one forward pass

List the first `module(...)` call that needs each parameter. Consider a model with two vision blocks, a separate projector, two decoder layers and a final normalization. One image-text forward takes the following path.

```text
pixels → vision_tower.blocks.0 → vision_tower.blocks.1 → mm_projector
       → layers.0.self_attn → layers.0.mlp → layers.1.self_attn → layers.1.mlp → norm
```

**One `fully_shard` unit manages parameters used at the same call boundary.** The [API](../core/fully_shard/api.py) installs sharding state and hooks on a module. It normally gathers before forward, reshards according to policy, gathers again if backward needs full weights and reduces gradients when ready. Replica groups may also use AllReduce. Prefetch can start the next gather early. Count calls, parameters and collectives separately.

| Part of the example | Wrapping choice | Reason |
| --- | --- | --- |
| `vision_tower.blocks.0` | One fused unit for the entire block | Attention and MLP run together. Keeping the block intact allows small collectives to coalesce. |
| `mm_projector` | Separate unit, fusion off by default | It has its own forward. Test fusion separately with a selector. |
| `layers.0` | Separate attention and MLP units | The first can release full weights sooner to lower the live parameter count. |
| `norm` | Leave on the decoder root | The enclosing unit can manage the two small parameters without an extra boundary. |

Run the following Python example from the repository root. Linear layers stand in for attention computation. The module paths, plan builder and prefetch functions are real. No process group is needed. For your own model, replace `Example()` with the model after module replacement and checkpoint wrapping and use its registered provider.

```python
from torch import nn

from hyper_parallel.distributed.fsdp_plan import prefetch_links
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan


def inspect_plan(model):
    modules = dict(model.named_modules())
    plan = transformer_fsdp_plan(model)
    names = [unit.fqn for unit in plan]
    assert len(names) == len(set(names))
    links = prefetch_links(plan, forward_depth=1, backward_depth=1)
    for unit in plan:
        assert unit.fqn in modules
        forward, backward = links[unit.fqn]
        print(unit.fqn, unit.scope, unit.comm_fusion, forward, backward)
    return plan


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(8, 8)
        self.mlp = nn.Linear(8, 8)

    def forward(self, x):
        return self.mlp(self.self_attn(x))


class Example(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.blocks = nn.Sequential(Layer(), Layer())
        self.mm_projector = nn.Linear(8, 8)
        self.layers = nn.Sequential(Layer(), Layer())
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        features = self.mm_projector(self.vision_tower.blocks(x))
        return self.norm(self.layers(features))


model = Example()
plan = inspect_plan(model)
assert len(plan) == 7
```

**Reading the output.** The seven rows are child units. Each gives the module path, prefetch scope, plan fusion flag, forward targets and backward targets. The manager adds the root later, so there is no separate `norm` row. These are the two queues at depth 1.

```text
vision_tower.blocks.0 vision_tower.blocks True ('vision_tower.blocks.1',) ()
vision_tower.blocks.1 vision_tower.blocks True ('mm_projector',) ('vision_tower.blocks.0',)
mm_projector vision_tower.blocks False () ('vision_tower.blocks.1',)
layers.0.self_attn layers False ('layers.1.self_attn',) ()
layers.0.mlp layers False ('layers.1.mlp',) ()
layers.1.self_attn layers False () ('layers.0.self_attn',)
layers.1.mlp layers False () ('layers.0.mlp',)
```

### 4.2 From candidate units to installation order and prefetch queues

There are three orders to check. **Call order** follows model execution. **Installation order** lets children claim parameters first. **Prefetch order** tells installed units whose weights they can prepare early. Follow the same example through each step.

[FSDP2Manager](../distributed/_builder/fsdp_adapter.py) chooses boundaries in the following order. It wraps the deepest children first and wraps the root last to own remaining parameters.

1. A nonempty `wrapper_class` matches exact runtime class names. Supply class names here. Avoid modules without parameters, modules sharing parameters outside their subtree and modules whose calls are bypassed.
2. Otherwise the manager uses the ordered [FSDPUnitSpec](../distributed/fsdp_plan.py) list from `ModelAdapterSpec.fsdp_plan(model)`. Each unit has a fully qualified module name (`fqn`), a `role` and a prefetch queue `scope`. Omitting a required EP unit from an explicit plan is an error.
3. Whole-model execution falls back to decoder discovery when neither is supplied. Class selection and discovery both add missing expert units. The independent root builder defaults to `transformer_fsdp_plan` when a model has no provider.

**Where do the seven candidates come from?** The [common plan](fsdp_plan.py) walks the final `named_modules()` tree. It strips `_checkpoint_wrapped_module` for recognition and restores the actual paths in its output. It recognizes `layers.N`, `blocks.N`, `transformer_blocks.N` and `stages.N`. Here `vision_tower.blocks.N` contributes two intact encoder blocks. The text `layers.N` contribute two attention and two MLP units. Appending `mm_projector` to the vision queue gives 2 + 1 + 4 units. The decoder root owns `norm`. **The planner infers order from the tree and model rules without executing a forward.** Choose a matching plan or declare the order yourself when the model calls shared experts first or uses a custom tower name.

**Install from the leaves up.** The [owner resolver](../distributed/_builder/fsdp_adapter.py) collects every alias of each parameter and chooses the deepest unit containing all aliases, falling back to the root. A stable sort orders children by descending dot count in the path. Before each `fully_shard` call the manager picks the dense, expert or vocabulary mesh from source layouts and supplies precision, replication exceptions and fusion settings. A parent skips parameters already managed by its children.

In the whole-model example the six paths with two dots are installed first, then `mm_projector`, then the root. The following shows the manager’s equivalent call order with mesh and precision arguments omitted. Trainer performs this automatically.

```text
fully_shard(vision_tower.blocks.0) → fully_shard(vision_tower.blocks.1)
→ fully_shard(layers.0.self_attn) → fully_shard(layers.0.mlp)
→ fully_shard(layers.1.self_attn) → fully_shard(layers.1.mlp)
→ fully_shard(mm_projector) → fully_shard(model)
```

**Prefetch in call order.** The [link builder](../distributed/fsdp_plan.py) groups units by `scope` and keeps plan order inside each scope. The vision queue contains two blocks and a projector, with width 1. Block zero requests block one, which requests the projector. The text queue has four units and width 2. Installing the projector late does not move it behind the decoder. Class-based selection and automatic discovery instead follow module traversal order and select the configured number of adjacent successors or predecessors.

For model plans, the offset equals the widest ordinary layer in the scope, measured in units, times depth. Exclude Engram and PLE when measuring width. Walk the plan forward for forward prefetch and in reverse for backward. At depth 1, `layers.0.self_attn` looks two units ahead to `layers.1.self_attn`. A leading embedding or head can seed the queue. Depth 0 disables that direction. For explicit targets, `None` requests inference and an empty tuple requests no targets.

### 4.3 Register the model and separate multimodal execution

For a model that already routes images through Encoder Parallel and accepts `RoutedVision` in the decoder, use this function to update its existing [ModelAdapterSpec](adapter_spec.py) during [registration](registry.py). The toy model in section 4.1 only prints queues. A real adapter must [encode and inject features](multimodal_integration.md). A text-only model needs only the `fsdp_plan` field for this integration.

```python
from dataclasses import replace
from functools import partial

from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan


def register_training_paths(spec, get_encoder_parallel_spec):
    return replace(
        spec,
        encoder_parallel=get_encoder_parallel_spec,
        fsdp_plan=transformer_fsdp_plan,
        lego=partial(
            bind_routed_vision,
            module_paths=("vision_tower", "mm_projector"),
        ),
    )
```

For nonstandard names, construct `FSDPUnitSpec` entries in actual call order. A tower named `camera` could start with `FSDPUnitSpec("camera.blocks.0", "encoder_block", "camera.blocks", comm_fusion=True)`. Update `module_paths` accordingly. A custom provider must return every required unit, including other stages and required experts. Use actual paths after replacement and checkpoint wrapping. Keep explicit prefetch targets inside the same tree.

Now use two microbatches per update and group them into one vision call. Assign both `vision_tower` and `mm_projector` to vision. A projector that executes inside vision but belongs to the decoder may see sharded weights at call time.

| When | Active owner | Data and communication |
| --- | --- | --- |
| Build | [Builder](_transformers/model_builder.py) and [stage roots](stage_roots.py) | Build one model plan. The decoder root gets four text units and the residual `norm`. The vision root gets two blocks and the projector. Run the manager separately for each tree, children first and root last. |
| Vision forward (0,1) | `stage.forward` → vision root | Encoder Parallel distributes pixels and routes features. Vision prefetch stays local to the tree. [FeatureBridge](../lego/lego_bridge.py) tracks features and backward dependencies by microbatch and port. |
| Decode (0), then (1) | `adapter.decoder_forward` → decoder root | Each microbatch takes its features and runs decoder forward and backward. The bridge collects both feature gradients. Decoder prefetch cannot start vision AllGather. |
| Vision backward (0,1) | Vision graph | Once gradients arrive, backpropagate through the retained graph or rebuild it for recomputation. Backward prefetch walks from projector to block one to block zero. Trainer updates once at the end of the window. |

Inspect `base.hsdp_model_parts` after construction. Expect two trees, seven children and two roots in this example. If there is one root, look for `Using one FSDP root` and check the stage paths, cross-stage weight ties and direct parameters on shared parents. Class overrides only change child selection.

**Who owns parameters on a shared parent?** [DeepSeek-V4.1](deepseek_v41/deepseek_v41_spec.py) assigns `model.vision` and `model.aligner` to the vision root. The [decoder](deepseek_v41/modeling_deepseek_v41.py) inserts image start, end and newline vectors when it merges image features into the token sequence. Its `ModelAdapterSpec` assigns those three parameters to the decoder root.

```python
lego_decoder_params=("model.image_start", "model.image_end", "model.image_newline"),
```

The [builder](stage_roots.py) shares the parent's parameter registry with the decoder view. When the decoder root gathers or reshards a weight, the original forward sees the same tensor. Optimizer and checkpoint names stay unchanged. Use this declaration only when the decoder exclusively owns every direct parameter on that parent. An undeclared parameter or a weight tied across the vision and decoder trees keeps the whole-model root.

Pass a constructed `VLMTrainer` to this helper to inspect **installed** units, owned parameter tensor counts, fusion policies and fusion groups. If you expected separate vision blocks but see only a whole tower, check class overrides and adapter selection. If policy is enabled but no group exists, check whether the unit owns eligible parameters. These diagnostic attributes are implementation details.

```python
def show_fsdp_units(trainer):
    for index, root in enumerate(trainer.base.hsdp_model_parts):
        for name, module in root.named_modules():
            scheduler = getattr(module, "hsdp_scheduler", None)
            if scheduler is None:
                continue
            state = scheduler.hsdp_state
            policy = scheduler.comm_fusion_policy
            print(index, name or "<root>", len(state.hsdp_params),
                  policy.enable_comm_fusion, state.param_group is not None)
```

With the subtrees from section 4.1, the check produces the following rows. The columns are root index, module path, directly managed parameter tensor count, fusion policy and whether a fusion group exists. The vision root has zero residual parameters because its three children cover every weight in that stage.

```text
0 <root> 2 False False
0 layers.0.self_attn 2 False False
0 layers.0.mlp 2 False False
0 layers.1.self_attn 2 False False
0 layers.1.mlp 2 False False
1 <root> 0 False False
1 vision_tower.blocks.0 4 True True
1 vision_tower.blocks.1 4 True True
1 mm_projector 2 False False
```

This diagnostic prints traversal order. Use `prefetch_links` from section 4.1 and the profiler’s per-unit AllGather events to verify prefetch order. Use `trainer.lego_runtime.plan(2).operations` to verify the four LEGO operations in this example.

### 4.4 Which units fuse communication?

A unit fuses communication if its root configuration enables `comm_fusion`, its model plan sets `comm_fusion=True`, or `comm_fusion_modules` selects it. Global `false` preserves plan-level vision and audio fusion. The independent audio root always enables fusion locally. External `mm_projector` and `model.aligner` units lack default fusion flags in the common plan.

To fuse one additional existing attention unit in Omni, merge the following into the recipe. Check the actual module path after activation checkpoint wrapping.

```yaml
fsdp_config:
  comm_fusion: false
  comm_fusion_modules:
    - "fqn:thinker.model.layers.0.self_attn"
```

Selectors accept `root`, a class name or `fqn:full.path`. The `root` selector covers the residual parameters of each independent root. Selectors enable fusion on existing units. To change boundaries, edit the class list or plan. Leave `comm_fusion_zero_copy` unset to use the backend policy. Profile collective counts and peak memory alongside step time.

**Use three comparisons on a new model.** Keep Encoder Parallel fixed and compare whole-model execution with `lego.group_size.vision=1`. Once they agree, test grouping at 2. Keep group size 2 and add fusion only to the projector. This separates the effects of scheduling, batch shape and fusion. Use the selector for your model below.

| Model | `fsdp_config.comm_fusion_modules` | Effect in the eight-rank crop |
| --- | --- | --- |
| DeepSeek-V4.1 | `["fqn:model.aligner"]` | The 32 vision blocks, patch embedding and vision normalization already fuse. Adding the aligner yields 35 fused units. |
| Kimi K3 | `["fqn:mm_projector"]` | With three vision layers the fused count goes from four to five. |
| Kimi K2.6 | `["fqn:model.mm_projector"]` | With two vision layers the fused count goes from three to four. |

For Kimi K2.6 the [TP planner](../distributed/_builder/planner.py) replicates the declared vision and projector subtrees. Repeating TP parameter layouts for individual children in `plan_overrides` causes two boundaries to claim the same weight. Keep the decoder replacements and remove the duplicate layouts. The projector can still have its own fused `fully_shard` unit. See the [experiment scope and numerical limits in Chinese](../../docs/design/lego/lego_training_recipes.md).

### 4.5 How do I trade memory for communication while preserving precision?

See [FSDP2Config](build_options.py) for defaults and the [Trainer runtime](../trainer/runtime/fsdp.py) for microbatch behavior. Keep topology and wrapping fixed while testing one change at a time.

| Setting and default | How to use it |
| --- | --- |
| `reshard_after_forward: true` | Reshard after forward, including residual root parameters. Disabling this can save backward gathers at the cost of retaining full weights. |
| `reshard_after_backward: true` | Disabling allows gathered weights to survive intermediate accumulation microbatches. The last microbatch restores resharding. |
| `requires_grad_sync: true` | In ordinary sharded accumulation, try disabling it to defer synchronization until the last backward. Check memory for unreduced gradients. |
| `forward_prefetch_depth` and `backward_prefetch_depth` default to 1 | Try 0 separately in each direction for high memory peaks. Compare 1 and 2 if compute stalls on AllGather and memory permits. |
| `reduce_comm_interval: null` | Keep the root wait policy. Zero waits immediately after ReduceScatter submission. Three allows overlap with three subsequent units. This counts wrapped units and leaves the microbatch count unchanged. |
| `replicate_params: []` | Use exact parameter names to retain replicas, for example for small weights read in full. Check matches and extra memory per rank. |
| `mix_precision` | Dtypes default to unset and `cast_forward_inputs` to true. BF16 parameters with FP32 reductions are common. `output_dtype` controls outputs. Match `custom_params` globs against full parameter names and avoid conflicting rules. Configure initialization and `optimizer.fp32_main_params` separately. |
| `enable_offload: false` | CPU offload can reduce resident device state. Measure host memory and transfer time. LEGO manages intermediate features separately with `lego.feature_policy`. |

An explicit `reduce_comm_interval` or nonempty `comm_fusion_modules` selects eager device scheduling with replica synchronization per unit mesh. [VLMTrainer](../trainer/vlm_trainer.py) passes microbatch index 0 and count 1 for each LEGO operation. A window with four decodes can communicate before the fourth decode. The optimizer still steps once.

## 5. Validate before launch and during the first run

Run this from the repository root. It parses the recipe and constructs a logical layout without initializing process groups. The output gives the minimum rank count, actual DP and dense replica groups.

```python
from hyper_parallel.distributed.mesh import (
    ParallelTopologySpec, infer_minimum_world_size, resolve_parallel_layout,
)
from hyper_parallel.trainer.config.parser import load_training_config

path = "hyper_parallel/models/deepseek_v32/recipes/train_parallel_offline.yaml"
cfg = load_training_config(path)
spec = ParallelTopologySpec.from_config(cfg)
layout = resolve_parallel_layout(spec, world_size=8)
print(infer_minimum_world_size(spec), layout.dp_size, layout.dp_replicate_size)
# 8 2 2
```

1. **Check the batch.** Substitute your recipe and rank count. Check the global batch against DP and microbatch size, then verify layer, expert and head counts. Budget for parameters, optimizer, gradients, activations and temporary communication buffers.
2. **Check wrapping.** Use `--debug.check_fsdp_runtime=true`. Inspect `base.hsdp_model_parts`, actual root calls, `wrap_modules`, `fusion_units` and the local `config.comm_fusion` in each manager. For missing weights, look for direct `.forward(...)` or `.weight` access bypassing hooks.
3. **Check numerics.** Match initial weights, sample order, step count and learning rate. Compare first-step gradients, per-step loss and gradient norm, and updated weights at steps 1 and 12 on each rank. Capture gradients before optimizer preparation for FP32 master weights. If repeats vary, rerun both sides with `--training.enable_full_determinism=true` and report the modes separately.
4. **Check performance.** Hold the workload fixed and use the slowest rank per step after warmup. Record mean, median, peak memory and collective counts. Check whether fewer small collectives reduce end-to-end time. See the [multimodal measurement notes in Chinese](../../docs/design/lego/lego_training_recipes.md).

## 6. Recipe reference

The table includes defaults. Rows group recipes for a model only when the displayed fields match. Fwd/Bwd are prefetch depths and Wait is `reduce_comm_interval`. A dash keeps the default. The Wan row uses its parallel fields in isolation. Follow the links for precision, freezing, data and launch requirements.

The [layout minimum](../distributed/mesh.py) is `PP × lcm(TP × CP, TP × D, EP × E, VP × V)`. It checks divisibility only. Use the target recipe’s training scale and actual memory budget for launch decisions.

| Model | Recipe | TP/CP/EP/PP/VP | D/E/V | Fwd/Bwd | Wait | Min ranks |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3 | [`qwen3`](qwen3/recipe/qwen3.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | 3 | 1 |
| Qwen3.5 | [`train_text`](qwen3_5/recipes/train_text.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| Qwen3.8 | [`train`](qwen3_8/recipes/train.yaml), [`train_online`](qwen3_8/recipes/train_online.yaml), [`train_online_p2p_kv_allgather`](qwen3_8/recipes/train_online_p2p_kv_allgather.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3-MoE | [`train`](qwen3_moe/recipes/train.yaml) | 1/1/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| DeepSeek-V3 | [`deepseek_v3`](deepseek_v3/recipe/deepseek_v3.yaml), [`deepseek_v3_crop`](deepseek_v3/recipe/deepseek_v3_crop.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| DeepSeek-V3.2 | [`train`](deepseek_v32/recipes/train.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| DeepSeek-V3.2 | [`train_parallel_offline`](deepseek_v32/recipes/train_parallel_offline.yaml) | 2/2/4/1/1 | 2/2/1 | 1/1 | 3 | 8 |
| Qwen3.5-MoE | [`qwen3_5_moe`](qwen3_5_moe/recipe/qwen3_5_moe.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | 3 | 1 |
| Qwen3.6-MoE | [`train_online`](qwen3_6_moe/recipes/train_online.yaml), [`train_online_p2p_kv_allgather`](qwen3_6_moe/recipes/train_online_p2p_kv_allgather.yaml), [`train_online_p2p_kv_allgather_unpacked`](qwen3_6_moe/recipes/train_online_p2p_kv_allgather_unpacked.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | 3 | 8 |
| DeepSeek-V4.1 | [`train_deepseek_v41_online`](deepseek_v41/recipe/train_deepseek_v41_online.yaml) | 1/4/8/1/8 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3.5 | [`train_vlm`](qwen3_5/recipes/train_vlm.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| Qwen3.5 | [`train_vlm_encoder_cp`](qwen3_5/recipes/train_vlm_encoder_cp.yaml) | 1/2/1/1/1 | 2/1/1 | 1/1 | — | 2 |
| Qwen3.5 | [`train_lego`](qwen3_5/recipes/train_lego.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | — | 8 |
| Qwen3.8 | [`train_online_vlm`](qwen3_8/recipes/train_online_vlm.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3.8 | [`train_lego`](qwen3_8/recipes/train_lego.yaml) | 1/2/1/1/1 | 8/1/1 | 1/1 | — | 8 |
| Qwen3.5-MoE | [`qwen3_5_moe_vlm`](qwen3_5_moe/recipe/qwen3_5_moe_vlm.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | 3 | 1 |
| Qwen3.5-MoE | [`train_lego`](qwen3_5_moe/recipe/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Qwen3.6-MoE | [`train_online_vlm`](qwen3_6_moe/recipes/train_online_vlm.yaml), [`train_online_vlm_p2p_kv_allgather`](qwen3_6_moe/recipes/train_online_vlm_p2p_kv_allgather.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | 3 | 8 |
| Qwen3.6-MoE | [`train_lego`](qwen3_6_moe/recipes/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Qwen3-VL-MoE | [`train_lego`](qwen3_vl_moe/recipes/train_lego.yaml) | 2/1/2/1/1 | 4/4/1 | 1/1 | — | 8 |
| GLM5-Next | [`train`](glm5_next/recipes/train.yaml) | 1/2/2/1/1 | 4/2/1 | 1/1 | 3 | 4 |
| GLM5-Next | [`train_lego`](glm5_next/recipes/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Qwen4-Exp | [`qwen4_exp`](qwen4_exp/recipe/qwen4_exp.yaml), [`train_encoder_parallel`](qwen4_exp/recipe/train_encoder_parallel.yaml) | 1/2/2/1/1 | 4/2/1 | 0/0 | — | 4 |
| Qwen4-Exp | [`train_lego`](qwen4_exp/recipe/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 0/0 | — | 8 |
| Qwen4-MoE-Exp | [`train_lego`](qwen4_moe_exp/recipes/train_lego.yaml) | 2/1/2/1/1 | 4/4/1 | 1/1 | — | 8 |
| Qwen3-Omni | [`qwen3_omni_single`](qwen3_omni/recipe/qwen3_omni_single.yaml) | 1/1/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
| Qwen3-Omni | [`train_lego`](qwen3_omni/recipe/train_lego.yaml) | 2/1/1/1/1 | 4/1/1 | 1/1 | — | 8 |
| DeepSeek-V4.1 | [`train_deepseek_v41_vlm_online`](deepseek_v41/recipe/train_deepseek_v41_vlm_online.yaml) | 1/4/8/1/8 | 8/1/1 | 1/1 | 3 | 8 |
| DeepSeek-V4.1 | [`train_lego`](deepseek_v41/recipe/train_lego.yaml) | 1/4/8/1/8 | 8/1/1 | 1/1 | — | 8 |
| Kimi K2.6 | [`train`](kimi_k26/recipes/train.yaml) | 1/1/128/1/1 | 128/4/1 | 1/1 | 3 | 512 |
| Kimi K2.6 | [`train_lego`](kimi_k26/recipes/train_lego.yaml) | 2/1/128/1/1 | 128/4/1 | 1/1 | — | 512 |
| Kimi K3 | [`kimi_k3`](kimi_k3/recipe/kimi_k3.yaml) | 4/2/64/4/1 | 64/4/1 | 1/1 | — | 1024 |
| Kimi K3 | [`kimi_k3_crop`](kimi_k3/recipe/kimi_k3_crop.yaml) | 1/1/1/1/1 | 1/1/1 | 1/1 | — | 1 |
| Kimi K3 | [`train_lego`](kimi_k3/recipe/train_lego.yaml) | 1/2/2/1/1 | 8/4/1 | 1/1 | — | 8 |
| Wan2.1 | [`wan2_1_t2v_14b_full`](wan2_1/tools/wan2_1_t2v_14b_full.yaml) | 1/1/1/1/1 | 8/1/1 | 1/1 | 3 | 8 |
