#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""GE graph NZ input rewriting and ACLGraph clone_input selection."""

import torch

from ttk.core_modules.framework_api.torch.graph_runner import (
    _aclgraph_compile_options,
    _GraphModel,
    _has_nz_inputs,
    _infer_dense_perm,
    _wrap_nz_graph_inputs,
)

_NZ = 29
_ND = 2


def _fmt_nz(_tensor):
    return _NZ


def _fmt_nd(_tensor):
    return _ND


def _is_npu(_tensor):
    return True


def test_infer_dense_perm_2d_3d_4d():
    assert _infer_dense_perm((6, 4), (1, 6)) == ((4, 6), (1, 0))
    assert _infer_dense_perm((2, 6, 4), (24, 1, 6)) == ((2, 4, 6), (0, 2, 1))
    assert _infer_dense_perm((3, 3, 66, 2), (396, 2, 6, 1)) == (
        (3, 66, 3, 2),
        (0, 2, 1, 3),
    )


def test_infer_dense_perm_singleton_batch_stride_tie():
    """A size-1 batch axis ties strides with its outer neighbour."""
    assert _infer_dense_perm((3, 1, 2, 322, 33), (21252, 21252, 10626, 1, 322)) == (
        (3, 1, 2, 33, 322),
        (0, 1, 2, 4, 3),
    )


def test_infer_dense_perm_consecutive_singleton_stride_tie():
    assert _infer_dense_perm((3, 1, 1, 2, 322, 33), (21252, 21252, 21252, 10626, 1, 322)) == (
        (3, 1, 1, 2, 33, 322),
        (0, 1, 2, 3, 5, 4),
    )


def test_infer_dense_perm_rejects_views_with_holes():
    assert _infer_dense_perm((2, 3), (4, 1)) is None


class _Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x1, x2):
        self.seen = (tuple(x2.shape), tuple(x2.stride()), x2.is_contiguous(), x2.clone())
        return x2


def test_wrap_nz_graph_inputs_feeds_base_and_rebuilds_view():
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6).to(torch.bfloat16)
    view = base.transpose(-1, -2)
    x1 = torch.zeros(2, 6, dtype=torch.bfloat16)
    inner = _Recorder()
    bundle = _GraphModel(inner, [x1, view], {}, False, None, None)

    wrapped = _wrap_nz_graph_inputs(bundle, get_npu_format=_fmt_nz, is_npu=_is_npu)

    assert wrapped is not bundle
    assert torch.equal(wrapped.fwd_args[1], base)
    assert wrapped.fwd_args[1].is_contiguous()
    wrapped.model(*wrapped.fwd_args)
    shape, stride, contiguous, value = inner.seen
    assert shape == (6, 4)
    assert stride == (1, 6)
    assert contiguous is False
    torch.testing.assert_close(value, view)


def test_wrap_nz_graph_inputs_singleton_batch_view():
    base = torch.arange(3 * 1 * 2 * 33 * 322, dtype=torch.float32).reshape(3, 1, 2, 33, 322).to(torch.bfloat16)
    view = base.transpose(-1, -2)
    x1 = torch.zeros(2, 6, dtype=torch.bfloat16)
    inner = _Recorder()
    bundle = _GraphModel(inner, [x1, view], {}, False, None, None)

    wrapped = _wrap_nz_graph_inputs(bundle, get_npu_format=_fmt_nz, is_npu=_is_npu)

    assert wrapped is not bundle
    assert tuple(wrapped.fwd_args[1].shape) == (3, 1, 2, 33, 322)
    assert wrapped.fwd_args[1].is_contiguous()
    wrapped.model(*wrapped.fwd_args)
    shape, stride, contiguous, value = inner.seen
    assert shape == (3, 1, 2, 322, 33)
    assert stride == (21252, 21252, 10626, 1, 322)
    assert contiguous is False
    torch.testing.assert_close(value, view)


def test_wrap_nz_graph_inputs_skips_mutable_slots():
    base = torch.zeros(4, 6, dtype=torch.bfloat16)
    view = base.transpose(-1, -2)
    bundle = _GraphModel(torch.nn.Identity(), [view], {}, False, None, None)
    assert _wrap_nz_graph_inputs(bundle, mutable_slots={0}, get_npu_format=_fmt_nz, is_npu=_is_npu) is bundle


def test_wrap_nz_graph_inputs_keeps_nd_inputs():
    view = torch.zeros(4, 6, dtype=torch.bfloat16).transpose(-1, -2)
    bundle = _GraphModel(torch.nn.Identity(), [view], {}, False, None, None)
    assert _wrap_nz_graph_inputs(bundle, get_npu_format=_fmt_nd, is_npu=_is_npu) is bundle


def test_wrap_nz_graph_inputs_kwargs():
    base = torch.zeros(4, 6, dtype=torch.bfloat16)
    view = base.transpose(-1, -2)
    inner = _Recorder()
    bundle = _GraphModel(
        inner,
        [torch.zeros(2, 6, dtype=torch.bfloat16)],
        {"x2": view},
        False,
        None,
        None,
    )
    wrapped = _wrap_nz_graph_inputs(bundle, get_npu_format=_fmt_nz, is_npu=_is_npu)
    assert wrapped.fwd_kwargs["x2"].is_contiguous()
    wrapped.model(*wrapped.fwd_args, **wrapped.fwd_kwargs)
    assert inner.seen[1] == (1, 6)


def test_has_nz_inputs_nested():
    view = torch.zeros(4, 6, dtype=torch.bfloat16).transpose(-1, -2)

    def fmt(t):
        return _NZ if t is view else _ND

    assert _has_nz_inputs([torch.zeros(2), [view]], {}, get_npu_format=fmt, is_npu=_is_npu)
    assert not _has_nz_inputs([torch.zeros(2)], {}, get_npu_format=_fmt_nd, is_npu=_is_npu)


def test_aclgraph_options_only_disable_clone_for_nz():
    assert _aclgraph_compile_options(False, True) == {"static_kernel_compile": False}
    assert _aclgraph_compile_options(False, False) == {
        "static_kernel_compile": False,
        "clone_input": False,
    }
