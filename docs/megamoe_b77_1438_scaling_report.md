# MegaMoE (#1438) Multi-Scale Optimization Series (32 / 256 / 512 Dies)

This document summarizes the verified optimization series and exact benchmark measurements for the `#1438` MegaMoE target block (`E=128`, `top_k=13`, per-rank input `[8192, 8192]` BF16, `hidden=8192`, `intermediate=3072`) across **32-die (`EP=32, L=4`)**, **256-die (`EP=128, edp=2, L=1`)**, and **512-die (`EP=128, edp=4, L=1`)** topologies on Ascend 910B.

Every recommended variant passes full-rank numerical alignment against the stock `M0` reference (`gate_max = 0.0` on checked outputs and gradients: `out`, `dx`, `gate.weight`, `experts.gate_up_proj`, `experts.down_proj`, `shared_experts.*`).

---

## 1. Recommended Implementation per Scale

| Scale | Topology | Recommended Variant | Key Components | `block_ms` | vs `M0` | Peak Mem | `gate_max` |
|---:|---|---|---|---:|---:|---:|---:|
| **32 dies** | `4 nodes x 8`, `EP=32, L=4` | **`M9` / `M11`** | `fwd1bf + gradl4dwl2 + m7_gord1 + retain` (`M11` adds `serialize_shared=False` + no router checkpoint) | `253.49` (`M9`) / `250.93` (`M11`, min `248.69`) | `-23.56%` / `-25.00%` | — | `0.0` |
| **256 dies** | `32 nodes x 8`, `EP=128, edp=2, L=1` | **`M12a` / `M12c`** | `M11 + tile=4096 + gradl4alldw (or gradl4alldwgpair) + dw256_g256` | `316.20` (5-run mean, min step `314.45`) / `316.06` (2-run mean) | `-21.66%` / `-21.69%` | `8.29 GiB` | `0.0` |
| **512 dies** | `64 nodes x 8`, `EP=128, edp=4, L=1` | **`M12a`** (multi-run) / **`m13a` & `m13c`** (single-launch) | `M12a` + `true_act_first` (`m13a`), or + `M3_PREFETCH=1` (`m13c`) | `316.21` (`M12a`, A-B-B-A mean `318.65`) / **`306.61` (`m13a`)** / **`306.35` (`m13c`)** | `-21.60%` / **`-23.98%`** / **`-24.04%`** | `8.29 GiB` / `9.92 GiB` | `0.0` |

> **Rigorousness note**: On 512 dies, `m13a` and `m13c` (`true_act_first`, keeping backward Cube queue as `[ActGrad, W2Grad, GateGrad, W1Grad]` without stock `revise_gmm_task_queue_bwd`) each completed one 4-step launch with `gate_max_512 = 0.0` and tight step variance (`304.93–308.11 ms` / `305.37–307.04 ms`), reducing `k_bwd` by ~`10 ms` vs `M12a`. A follow-up paired A-B-B-A retest on 512 dies is recommended before making `true_act_first` the default upstream schedule.

---

## 2. Full Benchmark Data

### 2.1 32 Dies (`4 nodes x 8`, `EP=32, L=4`)

| Variant | Key Config | `fwd_ms` | `bwd_ms` | `kernel_ms` | `block_ms` | `ActGrad` | `W2Grad` | `GateGrad` | `W1Grad` | `gate_max` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M8` (`grad4-m7_gord1`) | baseline local4 + `m7_gord1` | 71.37 | 152.98 | 224.05 | 257.35 | 21.85 | 27.73 | 32.36 | 60.36 | `0.0` |
| **`M9`** (`dwl2-m7_gord1`) | `gradl4dwl2 + m7_gord1` | 71.96 | **147.98** | **219.55** | **253.49** | 21.83 | **27.02** | 32.37 | **59.56** | **`0.0`** |
| `M9a` (`alldw-dw256_g256`) | `gradl4alldw + dw256_g256` | 71.21 | 150.14 | 221.30 (min `218.01`) | 254.68 | 21.73 | 27.01 | 31.70 | 59.43 | `0.0` |
| `M9b` (`gpair-dw256_g256`) | `gradl4alldwgpair + dw256_g256` | 71.79 | 150.68 | 222.41 | 255.76 | 21.70 | 27.03 | 31.70 | 59.50 | `0.0` |
| **`M10`** | `M9 + serialize_shared=False` | — | — | 222.29 | **250.44** (min `249.21`) | — | — | — | — | **`0.0`** |
| **`M11`** | `M10 + no_ckpt_router` | — | — | 224.99 | **250.93** (min `248.69`) | — | — | — | — | **`0.0`** |

Key hardware insight at 32 dies:
- `HyperMegaMoeGrad` is **95.3% MTE2-bound** (`aic_mte2_time = 137.24–140.96 ms` vs `aic_mac_time = 90.3 ms`).
- On `L=4`, `gradl4dwl2` (`W1Grad`/`W2Grad` `256x128` + L2 write bypass) avoids the `256 B` half-line write slowdown wave triggered by bypassing L2 writes on `GateGrad` or forward `GMM1`.
- Setting `serialize_shared=False` hides `5.53 ms` of forward shared expert compute (`diff(blk-k)`: `33.35 -> 27.97 ms`), and removing router activation checkpointing saves another `~2.0 ms` (`diff(blk-k) -> 25.94 ms`).

### 2.2 256 Dies (`32 nodes x 8`, `EP=128, edp=2, L=1`)

| Attempt | Variant | `block_ms` | `k_fwd_ms` | `k_bwd_ms` | `k_sum_ms` | `diff_blk_k` | `peak_GiB` | `gate_max_256` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `att-15` | `M0` (`stock`, `t4096`) | 403.61 | 158.01 | 203.36 | 357.02 | 46.58 | 8.30 | ref |
| `att-2` | `M9` (`gradl4dwl2`, `t512`) | 322.92 | 96.01 | 192.66 | 287.89 | 35.03 | 8.04 | — |
| `att-3` | `M10` (`M9 + serFalse`) | 320.13 | 99.02 | 192.13 | 290.40 | 29.73 | 8.04 | — |
| `att-4` | `M11` (`M10 + no_ckpt_router`, `t512`) | 318.07 | 98.92 | 193.76 | 292.11 | 25.97 | 8.30 | — |
| `att-16` | `M11` (`t512`, gated) | 318.15 | 97.77 | 194.09 | 291.30 | 26.85 | 8.30 | `0.0` |
| `att-19/22` | `M11-t4096-dwl2` (paired A1/A2) | 317.80 / 317.04 (mean **317.42**) | 96.78 / 96.62 | 194.99 / 194.84 | 290.57 / 290.62 | 27.23 / 26.42 | 8.29 | — |
| `att-13/17/20/21/28` | **`M12a`** (`gradl4alldw + dw256_g256 + t4096`) | 315.80 / 316.33 / 316.59 / 315.88 / 316.42 (mean **316.20**, min step `314.45`) | 97.07–98.78 | **193.31–193.50** | 289.33–290.62 | 25.70–27.10 | 8.29 | **`0.0`** |
| `att-23/27` | **`M12c`** (`gradl4alldwgpair + dw256_g256 + t4096`) | 316.01 / 316.10 (mean **316.06**) | 97.05 / 97.31 | **193.21 / 193.40** | 289.19 / 289.56 | 26.81 / 26.54 | 8.29 | **`0.0`** |

Other screened 256-die configs:
- `att-12` (`t8192`, `dwl2`): `319.21 ms` (`k_bwd=199.09 ms`, worse than `t4096`).
- `att-14` (`m7_w1_ord1`, `dwl2`): `319.97 ms` (worse).

### 2.3 512 Dies (`64 nodes x 8`, `EP=128, edp=4, L=1`)

| Attempt | Variant | `block_ms` (4-step mean) | `block_steps` | `k_fwd_ms` | `k_bwd_ms` | `diff_blk_k` | `peak_GiB` | `gate_max_512` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `att-1` | `M0` (`stock`, `t4096`) | 403.31 | `[403.49, 402.13, 404.54, 403.08]` | 159.16 | 203.24 | 45.30 | 8.30 | ref |
| `att-2` | `M9` (`gradl4dwl2`, `t512`) | 326.59 | `[327.24, 326.84, 327.71, 324.59]` | 98.18 | 193.02 | 36.46 | 8.04 | — |
| `att-3` | `M11` (`gradl4dwl2`, `t512`) | 317.90 | `[320.30, 317.59, 316.36, 317.36]` | 97.90 | 194.63 | 26.75 | 8.30 | **`0.0`** |
| `att-4` | **`M12a`** (`gradl4alldw + dw256_g256 + t4096`) | **316.21** | `[314.77, 317.15, 314.75, 318.17]` | 98.06 | 193.72 | 25.97 | 8.29 | **`0.0`** |
| `att-5` | `M12c` (`gradl4alldwgpair + dw256_g256 + t4096`) | 317.85 | `[315.92, 318.96, 318.23, 318.30]` | 99.41 | 194.30 | 26.03 | 8.29 | **`0.0`** |
| `att-6/8` | `M11-t4096-dwl2` (A-B-B-A) | 321.85 / 318.33 (mean 320.09) | — | 99.55 / 97.93 | 195.81 / 194.81 | 27.85 / 27.06 | 8.29 | — |
| `att-7` | `M12a` (A-B-B-A pair) | 321.09 | `[319.54, 320.80, 320.53, 323.48]` | 98.66 | 195.29 | 28.55 | 8.29 | — |
| `att-9` | `M12a` (`t512`) | 320.26 | `[320.27, 323.60, 320.91, 316.23]` | 100.64 | 193.72 | 27.28 | 8.30 | — |
| `att-14` | `M12a` (`profbase` + trace) | 319.01 | `[321.76, 320.60, 316.49, 317.18]` | 98.35 | 194.39 | 28.39 | 8.29 | **`0.0`** |
| **`att-15`** | **`m13a` (`M12a + true_act_first`)** | **306.61** | `[306.55, 306.85, 304.93, 308.11]` | 98.04 | **184.27** | 26.15 | 9.92 | **`0.0`** |
| `att-16` | `m13b` (`M12a + act_gate_first`) | 316.82 | `[318.88, 314.56, 314.86, 318.98]` | 98.00 | 194.73 | 26.22 | 9.92 | **`0.0`** |
| **`att-17`** | **`m13c` (`m13a + M3_PREFETCH=1`)** | **306.35** | `[305.37, 306.95, 307.04, 306.06]` | 98.32 | **184.00** | 25.97 | 9.92 | **`0.0`** |
| `att-18` | `m13d` (`M12a + M3_PREFETCH=1 + early_exact`) | 321.93 | `[319.87, 323.07, 323.39, 321.38]` | 99.77 | 195.90 | 28.08 | 8.54 | **`0.0`** |

### 2.4 512-Die Internal Stage Trace (`Rank 0`, `PROF_TRACE=1`)

In `att-14` (`M12a`, stock `revise_gmm_task_queue_bwd` which reorders Cube queue to `[W2Grad, ActGrad, GateGrad, W1Grad]`):
- **Forward (`total_span = 93.56 ms`)**: `Dispatch 0.00-17.16`, `GMM1 0.00-53.32`, `SwiGLU 15.56-57.67`, `GMM2 53.27-74.84`, `Combine 57.54-92.49`.
- **Backward (`total_span = 186.17 ms`)**:
  - `DispatchGrad 0.00-17.00 ms` (`17.00 ms`, `512` tasks)
  - `W2Grad 0.02-50.79 ms` (**`50.76 ms`**, blocks behind `DispatchGrad` global trigger for ~17 ms!)
  - `SwiGLUGrad 15.40-82.87 ms` (`67.46 ms`, `24576` trace records)
  - `ActGrad 50.78-68.07 ms` (`17.29 ms`)
  - `GateGrad 67.92-114.12 ms` (`46.19 ms`)
  - `CombineGrad 82.37-131.77 ms` (`49.40 ms`)
  - `W1Grad 113.41-186.16 ms` (`72.75 ms`)

In `att-16` (`act_gate_first`): `ActGrad` finishes at `34.50 ms` and `SwiGLUGrad` finishes at **`49.28 ms`** (`-33.59 ms` earlier than `att-14`!), confirming that running `ActGrad` first frees `SwiGLUGrad` immediately and overlaps it with `DispatchGrad` + `GateGrad`. `m13a`/`m13c` (`true_act_first`, `[ActGrad, W2Grad, GateGrad, W1Grad]`) captures that overlap without delaying `W2Grad` past `GateGrad`, dropping `k_bwd` from `194.39 -> 184.00 ms` (`-10.39 ms`).

---

## 3. Kernel Artifact SHA-256 Digests

| Tag | Target File | SHA-256 |
|---|---|---|
| `fwd1bf` | `HyperMegaMoe_8fa11c3f49d35b114d045c751d29ca02.o` | `bdbe7e05254088ec15498e5570280c729e0f1ca822d3d4fc44c435cdb20ed6d0` |
| `fwd1bf` | `HyperMegaMoe_8fa11c3f49d35b114d045c751d29ca02.json` | `4e9ceeb1030b732162f30e7527bb54b3e8f47e075b32c15c316194384cca5251` |
| `gradl4dwl2` | `HyperMegaMoeGrad_4a749b390f901cd7613a0b8a93a36252.o` | `dff305268af34628cf02a39ea19e749b17c4cd43ecfa0833008a6f9b4f3e86ba` |
| `gradl4dwl2` | `HyperMegaMoeGrad_4a749b390f901cd7613a0b8a93a36252.json` | `3e05810a20292325e1d962ac98df50ec4af3cc1e9ad7bdea62cb906edb7f5745` |
| `gradl4alldw` | `HyperMegaMoeGrad_4a749b390f901cd7613a0b8a93a36252.o` | `ed7637c3d390048884356c9c54e2493ef3d8b5cdb22bcff837f1689227c97301` |
| `gradl4alldw` | `HyperMegaMoeGrad_4a749b390f901cd7613a0b8a93a36252.json` | `6c8cc15f792e5a42f66cd565f5983d4f87f1966e2e8d3ffb1bd7e7af0b5f5e1c` |
| `gradl4alldwgpair` | `HyperMegaMoeGrad_4a749b390f901cd7613a0b8a93a36252.o` | `5697db981c4bc82f0fa395a99f88dcb732a25d4be919fdfbb60224241b6d05df` |
| `gradl4alldwgpair` | `HyperMegaMoeGrad_4a749b390f901cd7613a0b8a93a36252.json` | `c8bb7150f65f1970cddec949f5868a07d97b8b17c06c9ce19ce088474bc0778a` |

---

## 4. Reference Python Hooks

See [megamoe_b77_1438_opt_hooks.py](megamoe_b77_1438_opt_hooks.py) for the exact Python-level tiling, backward Cube queue (`true_act_first`), and dynamic-route metadata prefetch (`M3_PREFETCH`) hooks used in the 256-die and 512-die runs.
