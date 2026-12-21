#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression tests for:
1. float64→double GE/TBE dtype alias normalization on dyn compile path
   (impl DTYPE_MAP.get("float64") → None → TypeError).
2. Explicit (csv-written) inplace marks expanding once at testcase level from
   top-level ordinals to flat input slots ("Dynamic output with partial
   inplace inputs"); golden side keeps the single flat-slot contract.
"""

import numpy as np
import pytest

from ttk.utilities import GE_TILING_DTYPE_ALIAS, to_ge_tiling_dtype


def _import_golden():
    try:
        from ttk.core_modules.kernel.golden import _alloc_output_buffers
    except Exception as e:  # 环境相关导入失败(torch_npu/triton segfault 风险链)时跳过
        pytest.skip(f"kernel golden import unavailable in this env: {e}")
    return _alloc_output_buffers


class TestGeTilingDtype:
    def test_scalar_alias(self):
        assert to_ge_tiling_dtype("float64") == "double"
        assert to_ge_tiling_dtype("float32") == "float32"
        assert to_ge_tiling_dtype("int64") == "int64"

    def test_nested_containers(self):
        assert to_ge_tiling_dtype(["float64", "float32"]) == ["double", "float32"]
        assert to_ge_tiling_dtype(("float64",)) == ("double",)
        assert to_ge_tiling_dtype([("float64", "float16"), "int32"]) == [("double", "float16"), "int32"]

    def test_alias_table_is_single_source(self):
        try:
            from ttk.core_modules.kernel.operator.op_interface import OperatorInterface
        except Exception as e:
            pytest.skip(f"op_interface import unavailable in this env: {e}")
        assert OperatorInterface._GE_TILING_DTYPE_ALIAS is GE_TILING_DTYPE_ALIAS
        assert OperatorInterface._ge_tiling_dtype("float64") == "double"


class TestInplaceExpand:
    """testcase 侧 _expand_indices 的显式标记展开语义（与自动推断路径同一实现）。"""

    @staticmethod
    def _exp():
        from ttk.core_modules.kernel.testcase import TestcaseKernel

        return TestcaseKernel._expand_indices

    def test_explicit_top_mark_expands_all_members(self):
        # scatter_list 形态: 输入 top=[var(3成员), indice, updates, mask], whole dist=(3,0,0,0,3)
        assert self._exp()(4, (3, 0, 0, 0, 3), [0]) == [0, 1, 2]

    def test_multi_output_marks(self):
        # out top0→in0(3成员), out top1→in1(单槽)
        assert self._exp()(4, (3, 0, 0, 0, 3, 0), [0, 1]) == [0, 1, 2, 3]

    def test_foreach_tensorlist(self):
        # foreach_add_list_inplace 形态: 输入 top=[x1(3), x2(3), alpha]
        assert self._exp()(3, (3, 3, 0, 3), [0]) == [0, 1, 2]

    def test_none_mark_passthrough(self):
        assert self._exp()(2, (0, 0), [0, None]) == [0, None]

    def test_no_tensorlist_identity(self):
        assert self._exp()(2, (0, 0), [0, 1]) == [0, 1]


def _stub_ctx(**kw):
    base = {
        "op_name": "stub_op",
        "shape_unknown_slot_count": 0,
        "output_shape_unknown_indexes": (),
        "manual_input_binaries": (),
        "output_distribution": (),
        "input_distribution": (),
        "output_inplace_indexes": (),
    }
    base.update(kw)
    return type("StubCtx", (), base)


class TestGoldenFlatContract:
    """golden 侧保持单一展平契约: 值=展平输入索引, 不再二次换算。"""

    def test_flat_marks_passthrough(self):
        """展平标记(0,1,2)按展平输出槽直接消费。"""
        ctx = _stub_ctx(
            flat_output_shapes=[(4,), (4,), (4,)],
            output_distribution=(3,),
            input_distribution=(3, 1),
            output_inplace_indexes=(0, 1, 2),
        )
        bufs = _import_golden()(ctx, [], ["float32"] * 3)
        assert bufs == [0, 1, 2]

    def test_non_identity_flat_marks_passthrough(self):
        """非首输入原地目标: 展平标记原样透传, 不被二次换算。"""
        ctx = _stub_ctx(
            flat_output_shapes=[(4,), (4,), (4,)],
            output_distribution=(3,),
            input_distribution=(3, 3),
            output_inplace_indexes=(3, 4, 5),
        )
        bufs = _import_golden()(ctx, [], ["float32"] * 3)
        assert bufs == [3, 4, 5]

    def test_none_mark_allocates_fresh(self):
        ctx = _stub_ctx(
            flat_output_shapes=[(4,), (4,)],
            output_distribution=(1, 1),
            input_distribution=(1, 1),
            output_inplace_indexes=(None, 1),
        )
        bufs = _import_golden()(ctx, [], ["float32"] * 2)
        assert isinstance(bufs[0], np.ndarray)
        assert bufs[1] == 1
