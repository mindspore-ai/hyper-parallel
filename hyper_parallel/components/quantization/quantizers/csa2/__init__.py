# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""CSA2 packed-cache codecs and autograd boundaries.

NPU operators load only when a codec runs. The shared quantizer owns storage
wrappers and STE gradients.
"""

from hyper_parallel.components.quantization.quantizers.csa2.csa2_cache import (
    CSA2CacheQuantizer,
)
from hyper_parallel.components.quantization.quantizers.csa2.indexer_qk import (
    dequantize_indexer_k,
    indexer_qk_quantize_dequantize,
    quantize_indexer_k,
)
from hyper_parallel.components.quantization.quantizers.csa2.main_kv import (
    dequantize_main_kv,
    quantize_main_kv,
)
from hyper_parallel.components.quantization.quantizers.csa2.swa_kv import (
    dequantize_swa_kv,
    quantize_swa_kv,
)

__all__ = [
    "CSA2CacheQuantizer",
    "dequantize_indexer_k",
    "dequantize_main_kv",
    "dequantize_swa_kv",
    "indexer_qk_quantize_dequantize",
    "quantize_indexer_k",
    "quantize_main_kv",
    "quantize_swa_kv",
]
