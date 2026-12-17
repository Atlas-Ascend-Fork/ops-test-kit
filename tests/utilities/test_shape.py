# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""shape 测试：形状代数——numel/span/stride 语义与 shape 校验/标量升维。"""

import pytest

from ttk.utilities.shape import (
    dense_base_axes,
    is_shape,
    promote_scalar_shapes,
    shape_numel,
    shape_span,
    shape_stride,
)


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((2, 3, 4), 24),
        ((), 1),  # 0-d 标量占 1 元素
        ((2, 0, 3), 0),
    ],
)
def test_shape_numel(shape, expected):
    assert shape_numel(shape) == expected


def test_shape_stride():
    assert shape_stride((2, 3, 4)) == (12, 4, 1)
    assert shape_stride(()) == ()
    assert shape_stride((5,)) == (1,)


@pytest.mark.parametrize(
    ("shape", "strides", "expected"),
    [
        ((2, 3), (4, 1), 7),  # (2-1)*4 + (3-1)*1 + 1：非连续 span > numel(6)
        ((2, 3), (1, 2), 6),  # 列主序：span == numel
        ((2, 0), (1, 1), 0),  # 任一维为 0 → 0
        ((), (), 1),  # 空视图 span=1
    ],
)
def test_shape_span_not_numel(shape, strides, expected):
    """span 语义：strided view 触及的最大扁平元素数（缓冲区大小），非 numel。"""
    assert shape_span(shape, strides) == expected


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ((2, 3), True),
        ([2, 3], True),
        ((2, -1), True),
        ((2, 3.0), False),
        ("shape", False),
        (2, False),
    ],
)
def test_is_shape(candidate, expected):
    assert is_shape(candidate) is expected


def test_promote_scalar_shapes():
    """空 shape () 原样保留，None 原样保留。"""
    assert promote_scalar_shapes(((), (2, 3), None)) == ((), (2, 3), None)
    assert promote_scalar_shapes(None) == ()


def test_dense_base_axes_transpose():
    assert dense_base_axes((8, 128), (1, 8)) == ((1, 0), 1024)
    assert dense_base_axes((2, 6, 4), (24, 1, 6)) == ((0, 2, 1), 48)


def test_dense_base_axes_singleton_stride_tie():
    """单例 batch 维与外邻轴等 stride。"""
    assert dense_base_axes((3, 1, 2, 322, 33), (21252, 21252, 10626, 1, 322)) == ((0, 1, 2, 4, 3), 63756)


def test_dense_base_axes_consecutive_singleton_stride_tie():
    assert dense_base_axes((3, 1, 1, 2, 322, 33), (21252, 21252, 21252, 10626, 1, 322)) == (
        (0, 1, 2, 3, 5, 4),
        63756,
    )


@pytest.mark.parametrize(
    ("shape", "strides"),
    [
        ((2, 3), (4, 1)),
        ((2, 3), (0, 1)),
        ((2, 3), (1,)),
        ((), ()),
    ],
)
def test_dense_base_axes_rejects_non_dense(shape, strides):
    assert dense_base_axes(shape, strides) is None
