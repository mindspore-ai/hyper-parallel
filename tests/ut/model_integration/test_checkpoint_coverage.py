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
"""Coverage must diagnose invalid transforms without compiling target templates as regexes."""

import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from hyper_parallel.components.checkpoint.weight_conversion import WeightRenaming
from hyper_parallel.tools.model_integration.checkpoint_coverage import build_checkpoint_coverage


class TestCheckpointCoverageTransforms(unittest.TestCase):
    """Inspect real forward/inverse rename rules, including numbered replacement groups."""

    @staticmethod
    def _model(transform, name):
        model = nn.Module()
        model.register_parameter(name, nn.Parameter(torch.ones(2)))
        model._weight_conversions = (transform,)
        model._hp_checkpoint_load_report = SimpleNamespace(
            loaded_keys=(name,), missing_keys=(), unexpected_keys=())
        return model

    def test_numbered_target_template_uses_inverse_source_matcher(self) -> None:
        """Regression case.

        Feature: Target coverage.
        Description: A template contains a backreference.
        Expectation: Valid coverage.
        """
        transform = WeightRenaming(source_patterns=[r'old_(weight|bias)'],
                                   target_patterns=[r'new_(weight|bias)'])
        before = copy.deepcopy((transform.source_patterns, transform.target_patterns))
        model = self._model(transform, 'new_weight')
        coverage, findings = build_checkpoint_coverage(model)
        self.assertEqual(coverage['status'], 'PASS')
        self.assertFalse(findings)
        self.assertEqual(coverage['entries'][0]['category'], 'same_shape_rename')
        self.assertEqual((transform.source_patterns, transform.target_patterns), before)
        reverse = copy.deepcopy(transform).reverse_transform()
        self.assertEqual(reverse.rename_source_key('new_weight')[0], 'old_weight')

    def test_invalid_reverse_returns_error_finding(self) -> None:
        """Regression case.

        Feature: Reverse validation.
        Description: Reverse compilation raises re.error.
        Expectation: FAIL report.
        """
        transform = WeightRenaming(source_patterns=[r'(attention)_(weight|bias)'],
                                   target_patterns=[r'renamed_\2'])
        model = self._model(transform, 'renamed_weight')
        coverage, findings = build_checkpoint_coverage(model)
        self.assertEqual(coverage['status'], 'FAIL')
        self.assertEqual(coverage['entries'][0]['category'], 'unverified_transform')
        self.assertTrue(findings)
        errors = findings[0].facts['transforms']
        self.assertIn('invalid group reference', errors[0]['error'])
        self.assertEqual(errors[0]['target_patterns'], [r'renamed_\2'])
