"""Reference Python hooks for the #1438 MegaMoE multi-scale optimization series.

Install these hooks before calling `expert.configure(ep_group, top_k)`.
Combine with the matching native kernel overlay:
  - 32 dies  (L=4): fwd1bf + gradl4dwl2, bwd_variant="m7_gord1", act_order="stock"
  - 256 dies (L=1): fwd1bf + gradl4alldw, bwd_variant="dw256_g256", tile_split=4096
  - 512 dies (L=1): fwd1bf + gradl4alldw, bwd_variant="dw256_g256", tile_split=4096,
                    act_order="true_act_first", m3_prefetch=True (single-launch verified)
"""

import array


def install_megamoe_opt_hooks(
    *,
    bwd_variant: str = "dw256_g256",
    act_order: str = "true_act_first",
    m3_prefetch: bool = False,
) -> None:
    """Install tiling, backward schedule, and optional route prefetch hooks."""
    from hyper_multicore.modules.mega_moe.backends.bf16 import plan as native_plan
    from hyper_multicore.modules.mega_moe.backends.bf16.backward import (
        gen_runtime_data as bwd_builder,
    )
    from hyper_multicore.scheduler import scheduler as hmc_scheduler

    if act_order == "true_act_first":
        def _keep_act_first(cfg, tsv, act_grad_task_num, num_cube_cores=24):
            del cfg, tsv, act_grad_task_num, num_cube_cores

        bwd_builder.revise_gmm_task_queue_bwd = _keep_act_first
        hmc_scheduler.revise_gmm_task_queue_bwd = _keep_act_first
    elif act_order != "stock":
        raise ValueError(f"Unsupported act_order: {act_order!r}")

    def adapt_tile(raw: bytes, name: str) -> bytes:
        words = array.array("I", raw)
        assert words.itemsize == 4 and len(words) == 504 * 24
        for off in range(0, len(words), 504):
            i = off + 418
            if (
                words[i] == 24
                and words[off + 10] in (0, 2)
                and words[i + 8 : i + 13].tolist() == [128, 256, 64, 8, 8]
            ):
                if name == "get_up_proj_tiling_bytes":
                    words[i + 8], words[i + 9] = 256, 128
                elif bwd_variant == "m7_gord1":
                    if name in ("get_w1_grad_tiling_bytes", "get_w2_grad_tiling_bytes"):
                        words[i + 6], words[i + 8], words[i + 9] = 128, 256, 128
                    elif name == "get_gate_grad_tiling_bytes":
                        words[i + 6], words[i + 8], words[i + 9], words[i + 17] = (
                            128,
                            256,
                            128,
                            1,
                        )
                elif bwd_variant == "dw256_g256":
                    if name in (
                        "get_w1_grad_tiling_bytes",
                        "get_w2_grad_tiling_bytes",
                        "get_gate_grad_tiling_bytes",
                    ):
                        words[i + 6], words[i + 8], words[i + 9] = 128, 256, 128
                else:
                    raise ValueError(f"Unsupported bwd_variant: {bwd_variant!r}")
        return words.tobytes()

    def wrap_table(fn):
        def adapted(*args, **kwargs):
            return adapt_tile(fn(*args, **kwargs), fn.__name__)

        return adapted

    for key in (
        "get_w1_grad_tiling_bytes",
        "get_w2_grad_tiling_bytes",
        "get_up_proj_tiling_bytes",
        "get_down_proj_tiling_bytes",
        "get_act_grad_tiling_bytes",
        "get_gate_grad_tiling_bytes",
    ):
        setattr(native_plan, key, wrap_table(getattr(native_plan, key)))

    if m3_prefetch:
        import torch
        from hyper_multicore.modules.mega_moe import route as rt

        orig_ub = rt.device_ub_bytes
        orig_start = rt._start_prepared_device_route
        gather_orig = rt._start_dynamic_gather
        collect_orig = rt._collect_parallel_metadata
        inflight = {}

        def _issue(payload, spec):
            buf, work = gather_orig(payload, spec)
            if rt.device_ub_bytes is not orig_ub:
                return buf, work
            if work is not None:
                work.wait()
            pending = orig_start(buf, spec)
            if pending is not None and not inflight:
                inflight[id(buf)] = pending
                return buf, None
            return buf, work

        def _consume(hidden, counts, gathered, work, spec, workspace, stream):
            if id(gathered) not in inflight:
                return collect_orig(hidden, counts, gathered, work, spec, workspace, stream)
            with torch.npu.stream(stream):
                assert work is None
                item = inflight.pop(id(gathered))
                summary, rows, metadata = item.finish(spec)
                return summary, rows, metadata, item

        rt._start_dynamic_gather = _issue
        rt._collect_parallel_metadata = _consume
