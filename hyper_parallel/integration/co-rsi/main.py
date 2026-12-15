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

"""启动基于 HF 精度参考的 MFU 优化实验。"""

from orchestrator import Orchestrator
from task import OptimizationTask


def main(argv: list[str] | None = None) -> int:
    """解析命令行参数并返回实验编排器的退出码。"""
    return Orchestrator().run_experiment(OptimizationTask.parse(argv))


if __name__ == "__main__":
    raise SystemExit(main())
