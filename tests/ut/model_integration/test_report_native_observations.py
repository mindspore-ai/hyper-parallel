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


"""Preserve isolated native observation evidence during bilingual rendering."""
import pytest
from hyper_parallel.tools.model_integration import cli
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
@pytest.mark.parametrize("language", ["en", "zh"])
def test_mapping_observations_render_without_changing_status(language: str) -> None:
    """Feature: report native observations.
    Description: Mapping observations render without changing status.
    Expectation: A retained structured native report is data rather than iterable row keys."""
    original = {"status": "PASS", "logits": {"equal": True, "max_abs_diff": 0.0}}
    parity = {"status": "PASS", "cases": [{"case": "native", "status": "PASS", "observations": original}]}
    rendered = cli._detailed_parity_entries(parity, language)
    assert any("logits" in entry and "max_abs_diff" in entry for entry in rendered)
    assert any("PASS" in entry for entry in rendered)
    assert parity["cases"][0]["observations"] is original
    assert original["logits"]["equal"] is True


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
@pytest.mark.parametrize("language", ["en", "zh"])
def test_list_observations_keep_numeric_rows(language: str) -> None:
    """Feature: report native observations.
    Description: List observations keep numeric rows.
    Expectation: Existing canonical observation rows retain their measured errors."""
    parity = {
        "cases": [
            {
                "case": "module",
                "status": "FAIL",
                "observations": [{"name": "forward", "status": "FAIL", "max_abs_errors": {"output": 0.125}}],
            }
        ]
    }
    rendered = cli._detailed_parity_entries(parity, language)
    assert any("forward" in entry and "0.125" in entry for entry in rendered)
    assert any("FAIL" in entry for entry in rendered)
