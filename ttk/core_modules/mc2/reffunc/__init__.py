#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reference helpers the mc2 cases share.

Two pieces, both kept byte-for-byte from the reference release so the verdicts match it:

``script/``
    data generators, comparison rules and HCCL/profiling helpers; imported by the operator
    code as ``from script import func``.
``base/``
    the ``MC2_OP`` base class the operator code inherits, plus its class registry.

The files import each other by their original top-level names (``script``, ``op_class``),
so :func:`install` publishes them under those names instead of rewriting the imports.
"""

import os
import sys
import types

__all__ = ["install", "SCRIPT_DIR", "BASE_DIR"]

_HERE = os.path.dirname(os.path.abspath(__file__))
#: Directory holding the helper modules, published under the name ``script``.
SCRIPT_DIR = os.path.join(_HERE, "script")
#: Directory holding ``common.py`` and ``registry.py``, published inside ``op_class``.
BASE_DIR = os.path.join(_HERE, "base")

_installed = False


def install() -> None:
    """Publish the helpers under ``script`` and seed the ``op_class`` package.

    Idempotent; safe to call before every import that reaches for either name.
    """
    global _installed
    if _installed:
        return
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    pkg = sys.modules.get("op_class")
    if pkg is None:
        pkg = types.ModuleType("op_class")
        pkg.__path__ = []
        sys.modules["op_class"] = pkg
    if BASE_DIR not in pkg.__path__:
        pkg.__path__.append(BASE_DIR)
    _installed = True
