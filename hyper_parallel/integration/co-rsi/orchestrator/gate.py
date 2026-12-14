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

"""Compare candidate and parent performance."""

import json
from decimal import Decimal

from corsi.contracts.models import Decision
from corsi.contracts.validation import OperatorConfigurationError
from corsi.substrate.configuration import fields, number
from library.common.operators.gate.simple_hillclimb_gate import SimpleHillclimbGate


class PerformanceGate(SimpleHillclimbGate):
    """Compare formal Val scores with a relative MFU improvement margin."""

    def __init__(self, noise_fraction: float):
        super().__init__(strict=True)
        self.noise_fraction = number(noise_fraction, "noise_fraction", inclusive=True)

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        value = fields(config, {}, ("noise_fraction",))
        return {"noise_fraction": cls(**value).noise_fraction}

    def decide(self, candidate_val, parent_val, ctx):
        if ctx.config["primary_metric"] != "mfu_percent" or ctx.config["direction"] != "maximize":
            raise OperatorConfigurationError("Performance gate requires maximizing MFU")

        comparison = super().decide(candidate_val, parent_val, ctx)
        parent = parent_val["metrics"]["mfu_percent"]
        candidate = candidate_val["metrics"]["mfu_percent"]
        threshold = Decimal(str(parent)) * (1 + Decimal(str(self.noise_fraction)))
        accepted = comparison.accepted and Decimal(str(candidate)) > threshold
        return Decision(accepted, json.dumps({
            "metric": "mfu_percent",
            "parent": parent,
            "candidate": candidate,
            "noise_fraction": self.noise_fraction,
            "required_mfu_exclusive": float(threshold),
            "accepted": accepted,
        }, sort_keys=True))
