#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Where the mc2 operator implementations live, and how to load one.

The implementations sit in the operator repo, one directory per operator
(``mc2/<op>/tests/assets/impl/operators/``).  They inherit ``MC2_OP`` from
:mod:`ttk.core_modules.mc2.reffunc` and import their helpers as ``script`` and
``op_class``; those two names are published by :func:`reffunc.install`, so the
operator files are used as they are.

Discovery: ``TTK_MC2_OP_REPO`` names the operator repo root, otherwise a sibling
``ops-transformer`` next to this checkout is used.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from . import reffunc

__all__ = ["op_repo", "impl_dirs", "registry", "load_op_class"]

_REGISTRY: Dict[str, Any] = {}

#: Operator directory -> the op_class module it contributes, for the operators this
#: framework runs.  The key is the ``op_name`` column of the case table.
_OP_DIRS = {
    "aclnnAllGatherMatmul": "all_gather_matmul",
    "aclnnAllGatherMatmulV2": "all_gather_matmul_v2",
    "aclnnAlltoAllMatmul": "allto_all_matmul",
    "aclnnAlltoAllQuantMatmul": "allto_all_matmul",
    "aclnnAlltoAllvGroupedMatMul": "allto_allv_grouped_mat_mul",
    "aclnnAlltoAllvQuantGroupedMatMul": "allto_allv_quant_grouped_mat_mul",
    "aclnnGroupedMatMulAlltoAllv": "grouped_mat_mul_allto_allv",
    "aclnnWeightQuantMatmulAllReduce": "matmul_all_reduce",
    "aclnnMatmulAllReduce": "matmul_all_reduce",
    "aclnnMatmulAllReduceV2": "matmul_all_reduce",
    "aclnnQuantMatmulAllReduce": "matmul_all_reduce",
    "aclnnQuantMatmulAllReduceV2": "matmul_all_reduce",
    "aclnnQuantMatmulAllReduceV3": "matmul_all_reduce",
    "aclnnQuantMatmulAllReduceV4": "matmul_all_reduce",
    "aclnnMatmulAlltoAll": "matmul_allto_all",
    "aclnnQuantMatmulAlltoAll": "matmul_allto_all",
    "aclnnMatmulReduceScatter": "matmul_reduce_scatter",
    "aclnnMatmulReduceScatterV2": "matmul_reduce_scatter_v2",
    "aclnnQuantAllReduce": "quant_all_reduce",
    "aclnnQuantGroupedMatMulAlltoAllv": "quant_grouped_mat_mul_allto_allv",
    "aclnnQuantReduceScatter": "quant_reduce_scatter",
}

#: ``tests/assets/impl/operators/`` holds the operator modules; see the operator repo layout.
_IMPL_SUFFIX = Path("tests") / "assets" / "impl" / "operators"


def op_repo() -> Path:
    """Operator repo root, or raise naming the places that were tried."""
    env = os.environ.get("TTK_MC2_OP_REPO")
    candidates: List[Path] = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    # The operator repo usually sits next to the TTK checkout.
    for parent in here.parents:
        candidates.append(parent / "ops-transformer")
        if len(candidates) > 8:
            break
    for candidate in candidates:
        if (candidate / "mc2").is_dir():
            return candidate
    tried = "\n  ".join(str(c) for c in candidates)
    raise RuntimeError(
        "operator repo not found (looked for a 'mc2' directory). "
        "Set TTK_MC2_OP_REPO to the repo root.\nTried:\n  " + tried
    )


def impl_dirs() -> List[Path]:
    """Directories that make up the ``op_class`` package, for every known operator."""
    root = op_repo()
    dirs = []
    for op_dir in sorted(set(_OP_DIRS.values())):
        path = root / "mc2" / op_dir / _IMPL_SUFFIX
        if path.is_dir():
            dirs.append(path)
        else:
            logging.warning("[mc2] %s has no operator implementation (%s)", op_dir, path)
    return dirs


def _seed_package() -> None:
    """Give ``op_class`` a search path covering the base class and every operator."""
    reffunc.install()
    pkg = sys.modules["op_class"]
    for path in impl_dirs():
        if str(path) not in pkg.__path__:
            pkg.__path__.append(str(path))


def registry() -> Dict[str, Any]:
    """``{op_name: class}`` collected from every operator directory.

    Operators import the decorator from ``op_class.registry`` (published by
    :func:`reffunc.install`) and register into its dict.  Loading one operator can pull in
    its parent class from another directory, so the whole set is imported together.
    """
    if _REGISTRY:
        return _REGISTRY
    import importlib

    _seed_package()
    # One module per operator; importing a subclass also pulls in its parent's module.
    for module in sorted(_OP_DIRS):
        try:
            importlib.import_module(f"op_class.{module}")
        except Exception as exc:  # noqa: BLE001 - one broken operator must not stop the rest
            logging.warning("[mc2] op_class.%s unavailable: %s", module, str(exc).splitlines()[0][:160])
    live = sys.modules.get("op_class.registry")
    if live is not None:
        _REGISTRY.update(live.class_registry_func)
    return _REGISTRY


def load_op_class(op_name: str) -> Any:
    """Operator class for ``op_name`` (the case table's ``op_name`` column)."""
    classes = registry()
    cls = classes.get(op_name)
    if cls is None:
        known = ", ".join(sorted(classes)) or "<none>"
        raise KeyError(f"no operator class named {op_name!r}; available: {known}")
    return cls
