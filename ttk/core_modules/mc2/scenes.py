#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Scene registry.

The reference implementation dispatches ~17 scenes inline in ``mc2_test.py``.  This
module names them in one place so the CLI can validate a scene up front and an
unimplemented one fails loudly instead of silently doing nothing.
"""

from typing import Dict, NamedTuple, Tuple

__all__ = ["SCENES", "SceneDef", "get_scene", "is_implemented", "two_stage"]

#: Scenes that need ``--world-size >= 2`` and accept a ``--num start end`` range.
_MULTI_RANK_PREFIX = "one_hccl"


class SceneDef(NamedTuple):
    """One dispatchable scene."""

    name: str
    stage: str
    multi_rank: bool
    summary: str
    #: The CPU golden leg runs separately (``one_hccl_cpu``) and its output is read back.
    reads_cpu_golden: bool = False


SCENES: Dict[str, SceneDef] = {
    # ── P1: precision, the three legs the acceptance criteria cover ──
    "one_hccl_cpu": SceneDef("one_hccl_cpu", "P1", True, "CPU golden on gloo, saved for the NPU leg"),
    "one_hccl_npu": SceneDef(
        "one_hccl_npu", "P1", True, "Eager leg: reference cascade vs fused op", reads_cpu_golden=True
    ),
    "one_hccl_graph": SceneDef(
        "one_hccl_graph", "P1", True, "Graph leg: reference cascade vs fused op", reads_cpu_golden=True
    ),
    # ── P4: the remaining scenes, declared so the CLI can name them ──
    "one_hccl": SceneDef("one_hccl", "P4", True, "Eager leg with performance collection"),
    "one_hccl_npu_baseline": SceneDef("one_hccl_npu_baseline", "P4", True, "Eager leg against a stored baseline"),
    "one_hccl_graph_baseline": SceneDef("one_hccl_graph_baseline", "P4", True, "Graph leg against a stored baseline"),
    "one_hccl_aclnn_golden": SceneDef(
        "one_hccl_aclnn_golden", "P4", True, "Save the reference cascade output for aclnn"
    ),
    "one_hccl_dfx": SceneDef("one_hccl_dfx", "P4", True, "Eager leg with plog/device log collection"),
    "cpu": SceneDef("cpu", "P4", False, "Single-card CPU golden"),
    "npu": SceneDef("npu", "P4", False, "Single-card eager leg"),
    "graph": SceneDef("graph", "P4", False, "Single-card graph leg"),
    "aclnn": SceneDef("aclnn", "P4", False, "Single-card aclnn leg"),
    "aclnn_golden": SceneDef("aclnn_golden", "P4", False, "Save the single-card reference output"),
    "performance": SceneDef("performance", "P4", False, "Single-card performance"),
    "determin": SceneDef("determin", "P4", False, "Single-card determinism, two runs compared by md5"),
    "determin_graph": SceneDef("determin_graph", "P4", False, "Graph determinism"),
    "dfx": SceneDef("dfx", "P4", False, "Single-card DFX"),
    "dfx_graph": SceneDef("dfx_graph", "P4", False, "Graph DFX"),
    "recheck_save": SceneDef("recheck_save", "P4", True, "Multi-round precision recheck, save"),
    "recheck_graph": SceneDef("recheck_graph", "P4", True, "Multi-round precision recheck, graph"),
}

#: Scenes implemented in this stage.  Everything else raises on selection.
#: Every declared scene has a recipe in ``ops.SCENE_LEGS``.
_IMPLEMENTED: Tuple[str, ...] = tuple(SCENES)


def get_scene(name: str) -> SceneDef:
    """Look up a scene, raising a message the CLI can print verbatim."""
    scene = SCENES.get(name)
    if scene is None:
        known = ", ".join(sorted(SCENES))
        raise ValueError(f"unknown scene {name!r}; known scenes: {known}")
    return scene


def is_implemented(name: str) -> bool:
    return name in _IMPLEMENTED


def two_stage(scene: str) -> bool:
    """Whether the CPU golden has to exist before this scene can judge precision."""
    return SCENES[scene].reads_cpu_golden
