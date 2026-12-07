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
"""Native adapters must work when the external adapter package is unavailable."""

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class TestNativeLora(unittest.TestCase):
    """Run the complete adapter lifecycle behind an import blocker."""

    def test_build_train_export_reload_without_third_party(self):
        """No optional adapter library may be imported by construction or transport."""
        program = textwrap.dedent("""
            import importlib.abc
            import sys
            import tempfile
            from pathlib import Path
            from unittest.mock import patch
            import torch
            import torch.optim.optimizer as torch_optimizer
            from torch import nn

            class BlockExternalAdapters(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] == 'peft':
                        raise ImportError('External adapter dependency is forbidden')
                    return None

            sys.meta_path.insert(0, BlockExternalAdapters())
            hardware_probe = patch.object(
                torch_optimizer, '_get_foreach_kernels_supported_devices',
                side_effect=AssertionError('CPU optimizer tests must not probe accelerator devices'),
            )
            hardware_probe.start()
            from hyper_parallel.components.peft import LoraConfig
            from hyper_parallel.components.peft.state_dict import export_lora_adapter, load_lora_weights
            from hyper_parallel.models._transformers.model_builder import apply_model_infrastructure

            model = nn.Sequential(nn.Linear(4, 3))
            base = model[0].weight.detach().clone()
            options = LoraConfig(target_modules=['0'], r=2, lora_alpha=4)
            apply_model_infrastructure(model, peft_config=options, device=torch.device('cpu'))
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, foreach=False)
            model(torch.ones(2, 4)).sum().backward()
            optimizer.step()
            assert torch.equal(model[0].base_layer.weight, base)
            assert model[0].lora_B.default.weight.count_nonzero() > 0
            identities = {name: id(p) for name, p in model.named_parameters()}
            expected = model(torch.ones(2, 4)).detach().clone()
            with tempfile.TemporaryDirectory() as directory:
                export_lora_adapter(model, directory)
                assert {p.name for p in Path(directory).iterdir()} == {'adapter_config.json', 'adapter_model.safetensors'}
                with torch.no_grad():
                    model[0].lora_B.default.weight.zero_()
                load_lora_weights(model, directory)
            torch.testing.assert_close(model(torch.ones(2, 4)), expected, rtol=0, atol=0)
            assert identities == {name: id(p) for name, p in model.named_parameters()}
            assert not any(name == 'peft' or name.startswith('peft.') for name in sys.modules)
        """)
        subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).resolve().parents[4], check=True)
