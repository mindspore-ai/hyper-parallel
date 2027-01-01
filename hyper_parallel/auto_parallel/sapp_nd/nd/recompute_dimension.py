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
"""Recompute as a dimension of the search: the activation checkpoint modes a candidate may run.

A parallel degree is stated as one value, a list of candidates or ``auto``,
and the recompute dimension is stated the same way: ``full``, ``[off, full]``
or ``auto``. Its values are HyperParallel's activation checkpoint modes. The
search prices every candidate under each mode the dimension allows and ranks
the pairs together, each with its own memory check, so a mode left out of the
list is never proposed: selective, say, which the estimate prices as a policy
that runs well would run, while HyperParallel's own selective path runs
slower than full recompute.

The degrees are integers whose product is the device count, which the search
enumerates together; a mode is no factor of it, so the search runs once per
mode instead (:meth:`ParallelizeLayer.run_generation_to_ordering`).
"""
import copy
import re
from typing import Any, List, Optional, Sequence, Tuple

from hyper_parallel.auto_parallel._exec_spec import RecomputeRange
from hyper_parallel.auto_parallel.sapp_nd.nd.common.config import Config
from hyper_parallel.auto_parallel.sapp_nd.nd.common.derive import hyper_rec_op

RECOMPUTE_MODES = ("off", "selective", "full")
# The modes a train yaml may state, which the trainer runs. Hybrid runs the
# full layers and the selective modules both, and reads here as full.
TRAINER_AC_MODES = ("off", "selective", "full", "hybrid")
# The parsers whose recompute is HyperParallel's activation checkpoint mode,
# and whose selective switches follow from it alone.
HYPER_FRAMEWORKS = ("hyper_v2", "hyperparallel2")
# The modes a search chooses among for HyperParallel's trainer: its selective
# mode is not one of them, so "auto" is these two there.
HYPER_SEARCH_MODES = ("off", "full")
# Why: the trainer's selective mode states the module targets it recomputes,
# while ND prices the op-level policy that mode ran before (HYPER_SELECTIVE_REC_OP,
# derive.py). A chosen selective would be costed one way and run another, and
# the yaml a search writes states a mode with no targets for the trainer to run.
SELECTIVE_UNPRICED = (
    "selective is no mode this search chooses for HyperParallel: the trainer states it as the module targets it "
    "recomputes, which ND neither plans nor prices. Choose among off and full"
)
# Older search configs state no recompute as "none".
_ALIASES = {"none": "off"}
# A range of layers as full.recompute_layer writes one, the trainer's own
# form (_LAYER_RANGE_PATTERN, trainer/config/parallelism.py): no spaces, and
# both ends stated, so a lone index is written as a number and not as a string.
_LAYER_RANGE = re.compile(r"^(\d+)-(\d+)$")


def read_recompute_modes(stated: Any, where: str, framework: Optional[str] = None) -> Optional[Tuple[str, ...]]:
    """Read a recompute dimension stated the way a parallel degree is.

    Args:
        stated: None where nothing states it; ``"auto"`` for every mode; one
            mode; or a list of modes. YAML reads an unquoted ``off`` as False,
            which counts as ``"off"``.
        where: Where it was stated, for the error message.
        framework: The parser the search runs under, where the caller knows
            it. Under one of :data:`HYPER_FRAMEWORKS` the modes a search
            chooses among are :data:`HYPER_SEARCH_MODES`, which ``auto``
            gives and which selective is refused against
            (:data:`SELECTIVE_UNPRICED`); without a framework every mode of
            :data:`RECOMPUTE_MODES` is read, as a mode a config states is.

    Returns:
        The modes in the order stated, each once, or None where nothing
        states the dimension and the search keeps the config's own recompute.

    Raises:
        ValueError: An empty list, a value that is neither a mode nor auto,
            or selective under a HyperParallel framework.
    """
    if stated is None:
        return None
    hyper = framework in HYPER_FRAMEWORKS
    listed = list(stated) if isinstance(stated, (list, tuple)) else [stated]
    if [str(value).strip().lower() for value in listed] == ["auto"]:
        return HYPER_SEARCH_MODES if hyper else RECOMPUTE_MODES
    modes: List[str] = []
    for value in listed:
        mode = "off" if value is False else str(value).strip().lower()
        mode = _ALIASES.get(mode, mode)
        if mode not in RECOMPUTE_MODES:
            raise ValueError(
                f"{where}: {value!r} is not a recompute mode; expected one of "
                f"{', '.join(RECOMPUTE_MODES)}, a list of them, or auto"
            )
        if hyper and mode == "selective":
            raise ValueError(f"{where}: {SELECTIVE_UNPRICED}")
        if mode not in modes:
            modes.append(mode)
    if not modes:
        raise ValueError(f"{where}: an empty list allows no recompute mode")
    return tuple(modes)


def read_activation_checkpoint_mode(stated: Any, where: str) -> str:
    """Read one activation checkpoint mode the way the trainer reads ``activation_checkpoint.mode``.

    Nothing stated is the trainer's default, ``"off"``, as is the older
    ``"none"``. YAML reads an unquoted ``off`` as False, which the trainer's
    config resolver turns back into ``"off"``, as here. Anything else that
    is not one of :data:`TRAINER_AC_MODES` is refused, True included: ND used
    to price a mode it did not know as no recompute, so a typo of ``full``
    was costed at the off memory, and a False fell through to the legacy
    default.

    ``hybrid`` recomputes the layers ``full.recompute_layer`` names and the
    modules ``selective.recompute`` names besides. It reads as ``full``,
    which prices those layers (:func:`read_recompute_layers`); the modules
    are not priced, and the parser that reads the mode says so.

    Args:
        stated: The mode as the yaml states it.
        where: Where it was stated, for the error message.

    Returns:
        One of :data:`RECOMPUTE_MODES`, ``hybrid`` included as ``full``.

    Raises:
        ValueError: A list, auto, True, or a name that is no mode.
    """
    if stated is None:
        return "off"
    if isinstance(stated, (list, tuple)) or str(stated).strip().lower() == "auto":
        raise ValueError(f"{where}: {stated!r} is not one activation checkpoint mode; expected one of "
                         f"{', '.join(TRAINER_AC_MODES)}")
    if str(stated).strip().lower() == "hybrid":
        return "full"
    return read_recompute_modes(stated, where)[0]


def read_recompute_layers(stated: Any, where: str) -> Optional[Tuple[int, ...]]:
    """Read the layers ``activation_checkpoint.full.recompute_layer`` names, as the trainer reads them.

    The trainer takes a non-empty list of whole numbers from 0 and of
    closed ranges written ``"first-last"``, and recomputes the blocks they
    name and no others; without the field it recomputes every block it
    discovers. What it refuses is refused here, so that no estimate prices
    a yaml the trainer will not run: a selector that is neither, a bare
    value that is no list, an empty list, a boolean, a negative index, a
    range that runs backwards, and a layer named twice
    (``_normalize_layer_set``, trainer/config/parallelism.py).

    Args:
        stated: The selector as the yaml states it: a list of indices and
            ranges, or None where the yaml states none.
        where: Where it was stated, for the error message.

    Returns:
        The layers in order, each once, or None where nothing states them.

    Raises:
        ValueError: Whatever the trainer refuses, as above.
    """
    if stated is None:
        return None
    if not isinstance(stated, (list, tuple)) or not stated:
        raise ValueError(f"{where}: {stated!r} is no layer set; expected a non-empty list of whole numbers from 0 "
                         'and of closed ranges written "first-last"')
    layers: List[int] = []
    for value in stated:
        if isinstance(value, bool):
            raise ValueError(f"{where}: {value!r} is no layer")
        bounds = _LAYER_RANGE.match(value) if isinstance(value, str) else None
        if isinstance(value, int):
            if value < 0:
                raise ValueError(f"{where}: {value} is no layer; the layers are counted from 0")
            expanded: Tuple[int, ...] = (value,)
        elif bounds is not None:
            first, last = (int(group) for group in bounds.groups())
            if first > last:
                raise ValueError(f"{where}: the range {value!r} runs backwards")
            expanded = tuple(range(first, last + 1))
        else:
            raise ValueError(f"{where}: {value!r} is no layer; expected a whole number from 0 or a closed range "
                             'written "first-last"')
        for index in expanded:
            if index in layers:
                raise ValueError(f"{where}: layer {index} is named twice")
            layers.append(index)
    return tuple(sorted(layers))


def recompute_ranges_of(layers: Sequence[int], count: int) -> Tuple[RecomputeRange, ...]:
    """The layers *layers* names as recompute ranges over a model of *count* layers.

    Consecutive layers share one range, as a range of layers that recompute
    alike is one entry, and a layer no range covers is not recomputed. An
    empty result states that no layer recomputes, which is a statement too
    (:func:`~.layer_order.stated_recompute`).

    Args:
        layers: The layers that recompute fully, in order and each once.
        count: The model's layers, its MTP layers included.

    Returns:
        The ranges in model order.

    Raises:
        ValueError: A layer the model does not have.
    """
    past = [index for index in layers if index >= count or index < 0]
    if past:
        raise ValueError(f"activation_checkpoint.full.recompute_layer names layer(s) {past}, and the model has "
                         f"{count} layer(s)")
    ranges: List[List[int]] = []
    for index in layers:
        if ranges and ranges[-1][0] + ranges[-1][1] == index:
            ranges[-1][1] += 1
        else:
            ranges.append([index, 1])
    return tuple(RecomputeRange(first=first, count=number, option="full") for first, number in ranges)


def _mode_configs(ccfg: Any) -> List[Any]:
    """The configs a mode is stated on: the model's, and each submodule's of a multimodal one."""
    configs = [ccfg]
    if getattr(ccfg, "multimodal", False):
        configs += [ccfg.mm_ccfgs[name] for name in ccfg.mm_order]
    return configs


def state_recompute_mode(ccfg: Any, mode: str) -> None:
    """State one activation checkpoint mode on a model's cost model config, as the HyperParallel parsers read it.

    Each candidate's full recompute comes from the pipeline balancing, which
    the search states separately (:meth:`GlobalConfig.state_recompute`).

    Args:
        ccfg: The whole model's cost model config.
        mode: One of :data:`RECOMPUTE_MODES`.
    """
    for config in _mode_configs(ccfg):
        config.full_rec = mode == "full"
        config.sel_rec = mode == "selective"
        config.rec_op = Config(hyper_rec_op(config.sel_rec))
        # One mode for every layer replaces the ranges the train yaml states,
        # as a per-stage ExecSpec recompute does (apply_exec): left in place
        # they would answer stated_recompute and shadow this mode, so the
        # search would price the yaml's layers and report its own choice.
        config.recompute_ranges = None


def parsed_recompute(ccfg: Any) -> List[Tuple[Any, Any, Any, Any, Any]]:
    """Each config's recompute as its parser stated it, for :func:`restore_recompute`.

    The ranges go with the mode: :func:`state_recompute_mode` drops them, so
    a config that goes back to its parser's recompute needs them back.
    """
    return [(config, copy.deepcopy(config.full_rec), copy.deepcopy(config.sel_rec),
             copy.deepcopy(getattr(config, "rec_op", None)),
             copy.deepcopy(getattr(config, "recompute_ranges", None)))
            for config in _mode_configs(ccfg)]


def restore_recompute(parsed: List[Tuple[Any, Any, Any, Any, Any]]) -> None:
    """Give each config back the recompute :func:`parsed_recompute` took from it."""
    for config, full_rec, sel_rec, rec_op, ranges in parsed:
        config.full_rec = copy.deepcopy(full_rec)
        config.sel_rec = copy.deepcopy(sel_rec)
        config.rec_op = copy.deepcopy(rec_op)
        config.recompute_ranges = copy.deepcopy(ranges)
