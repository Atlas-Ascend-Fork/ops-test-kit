#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ScaleNZ keeps E8M0 logical order; dense strided views survive NZ cast."""

import sys
from types import SimpleNamespace

import pytest
import torch

from ttk.core_modules.framework_api.torch.tensor_binding import apply_format_cast


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int8, torch.uint8])
@pytest.mark.parametrize("with_e8m0", [False, True])
def test_non_scale_nz_keeps_original_cast_path(monkeypatch, dtype, with_e8m0):
    tensor = torch.arange(12).reshape(3, 4).to(dtype)
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value.contiguous()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    companion = SimpleNamespace(dtype="float8_e8m0") if with_e8m0 else None
    outputs = apply_format_cast([tensor, companion], ["FRACTAL_NZ", "ND"])
    result = outputs[0]
    assert outputs[1] is companion
    assert len(seen) == 1
    assert seen[0][0] is tensor
    assert seen[0][1] == 29
    assert result.is_contiguous()
    torch.testing.assert_close(result, tensor)


@pytest.mark.parametrize(
    "base_shape",
    [(3, 4), (3, 5, 7), (1, 4, 3), (3, 66, 130)],
    ids=["2d", "3d-tail", "singleton-batch", "issue-525-x2"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int8])
def test_dense_transpose_casts_base_and_restores_view(monkeypatch, base_shape, dtype):
    """Cast the (N, K)-order contiguous base, then rebuild the transpose view.

    The cast must receive a contiguous tensor (its kernel flattens non-contiguous
    views), reading the declared base storage order without a pre-copy, and the
    bound tensor must keep the CSV-declared view shape/stride.
    """
    base = torch.arange(torch.tensor(base_shape).prod().item()).reshape(base_shape).to(dtype)
    tensor = base.transpose(-1, -2)
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value.contiguous()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor], ["FRACTAL_NZ"])[0]
    assert len(seen) == 1
    received, fmt = seen[0]
    assert fmt == 29
    assert received.is_contiguous()
    assert received.data_ptr() == base.data_ptr()
    assert tuple(received.shape) == tuple(base.shape)
    torch.testing.assert_close(received, base)
    assert tuple(result.shape) == tuple(tensor.shape)
    assert tuple(result.stride()) == tuple(tensor.stride())
    assert not result.is_contiguous()
    torch.testing.assert_close(result, tensor)


def test_dense_permutation_casts_base_and_restores_view(monkeypatch):
    """Arbitrary axis permutations (not only tail swaps) recover their base.

    A batch-axis transpose is no transpose(-1, -2) round-trip away from its
    base, yet its strided view is still a pure permutation of one contiguous
    block: the cast must receive that block and the view be rebuilt.
    """
    base = torch.arange(105).reshape(3, 5, 7)
    tensor = base.transpose(0, 1)
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value.contiguous()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor], ["FRACTAL_NZ"])[0]
    assert len(seen) == 1
    received, fmt = seen[0]
    assert fmt == 29
    assert received.is_contiguous()
    assert received.data_ptr() == base.data_ptr()
    assert tuple(received.shape) == tuple(base.shape)
    torch.testing.assert_close(received, base)
    assert tuple(result.shape) == tuple(tensor.shape)
    assert tuple(result.stride()) == tuple(tensor.stride())
    assert not result.is_contiguous()
    torch.testing.assert_close(result, tensor)


def test_dense_offset_view_casts_covered_block(monkeypatch):
    """A dense view starting mid-storage casts exactly the block it visits.

    On device the cast output inherits its input's storage_offset, so the base
    must reach the cast at offset 0 for the rebuilt view to line up.
    """
    storage = torch.arange(24)
    tensor = torch.as_strided(storage, (4, 3), (1, 4), 5)
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        # Mirrors the device: the output keeps the input's storage_offset.
        buffer = torch.empty(value.numel() + value.storage_offset(), dtype=value.dtype)
        output = buffer.as_strided(value.shape, value.stride(), value.storage_offset())
        output.copy_(value)
        return output

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor], ["FRACTAL_NZ"])[0]
    assert len(seen) == 1
    received, fmt = seen[0]
    assert fmt == 29
    assert received.is_contiguous()
    assert received.storage_offset() == 0
    assert received.data_ptr() != storage.data_ptr()
    assert tuple(received.shape) == (3, 4)
    torch.testing.assert_close(received, storage[5:17].reshape(3, 4))
    assert tuple(result.shape) == tuple(tensor.shape)
    assert tuple(result.stride()) == tuple(tensor.stride())
    assert not result.is_contiguous()
    torch.testing.assert_close(result, tensor)


def test_unrecoverable_strided_view_keeps_direct_cast(monkeypatch):
    tensor = torch.arange(24).reshape(4, 6)[:, ::2]
    assert not tensor.is_contiguous()
    assert not tensor.transpose(-1, -2).is_contiguous()
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value.contiguous()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor], ["NZ"])[0]
    assert len(seen) == 1
    assert seen[0][0] is tensor
    assert result.is_contiguous()
    torch.testing.assert_close(result, tensor)


@pytest.mark.parametrize("base_shape", [(5, 1), (3, 4, 1), (2, 1, 3)])
def test_singleton_tail_transpose_stays_direct(monkeypatch, base_shape):
    tensor = torch.arange(torch.tensor(base_shape).prod().item()).reshape(base_shape).transpose(-1, -2)
    assert tensor.is_contiguous()
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value.contiguous()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor], ["FRACTAL_NZ"])[0]
    assert len(seen) == 1
    assert seen[0][0] is tensor
    torch.testing.assert_close(result, tensor)


def test_canonical_scale_is_not_transposed(monkeypatch):
    seen = []

    def cast(tensor, fmt):
        seen.append(tuple(tensor.shape))
        return tensor

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    scale = torch.ones(3, 17, 2)
    assert apply_format_cast([scale], ["FRACTAL_NZ"])[0] is scale
    assert seen == [(3, 17, 2)]


@pytest.mark.parametrize("transposed", [False, True])
def test_e8m0_pair_axis_keeps_logical_order(monkeypatch, transposed):
    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        pytest.skip("torch does not expose E8M0")
    raw = torch.arange(3 * 17 * 2, dtype=torch.uint8).reshape(3, 17, 2)
    if transposed:
        raw = raw.reshape(3, 2, 17).transpose(-1, -2)
    scale = raw.view(dtype)
    seen = []
    contiguous = torch.Tensor.contiguous

    def copy_bytes(value, *args, **kwargs):
        assert value.dtype != dtype, "device contiguous must not run an E8M0 transpose"
        return contiguous(value, *args, **kwargs)

    def cast(tensor, fmt):
        assert tensor.is_contiguous()
        seen.append((tuple(tensor.shape), fmt))
        return tensor.clone()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    monkeypatch.setattr(torch.Tensor, "contiguous", copy_bytes)
    result = apply_format_cast([scale], ["FRACTAL_NZ"])[0]
    assert seen == [((3, 17, 2), 29)]
    torch.testing.assert_close(result.view(torch.uint8), raw.contiguous())


def test_dense_transpose_with_singleton_batch_stride_tie(monkeypatch):
    """A size-1 batch axis ties strides; cast the (3,1,2,33,322) base."""
    base = torch.arange(3 * 1 * 2 * 33 * 322, dtype=torch.float32).reshape(3, 1, 2, 33, 322)
    tensor = base.transpose(-1, -2)
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value.contiguous()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor], ["FRACTAL_NZ"])[0]
    assert len(seen) == 1
    received, fmt = seen[0]
    assert fmt == 29
    assert received.is_contiguous()
    assert tuple(received.shape) == (3, 1, 2, 33, 322)
    assert tuple(result.shape) == tuple(tensor.shape)
    assert tuple(result.stride()) == tuple(tensor.stride())
    torch.testing.assert_close(result, tensor)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int8, torch.uint8])
def test_nd_and_contiguous_nz_are_unchanged(monkeypatch, dtype):
    tensor = torch.arange(12).reshape(3, 4).to(dtype)
    seen = []

    def cast(value, fmt):
        seen.append((value, fmt))
        return value

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    result = apply_format_cast([tensor, tensor, None], ["ND", "NZ", "NZ"])
    assert result == [tensor, tensor, None]
    assert len(seen) == 1
    assert seen[0][0] is tensor
    assert seen[0][1] == 29
