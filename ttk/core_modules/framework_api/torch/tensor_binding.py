#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
torch tensor 绑定 —— L2 绑定特化（npu_format_cast）。

L1 张量构造（np → torch.Tensor，非连续 view 经 as_strided 重建）属设备原语，
实现位于 common/backend/torch_backend.np_to_torch_inputs，此处不重复。
"""

from ....utilities import FORMAT_CODES, NZ_FORMATS, dtype_to_name, shape_stride


def _contiguous_base(tensor):
    """Recover the contiguous base a dense (hole-free) strided view permutes.

    稠密视图（按 stride 链完整铺满一段区间，无洞/无广播）与其连续基底只是
    轴序不同；带洞/广播视图还原不出基底，返回 None。判据与 _clone_full_storage
    的 _resolve_base_shape 同构，但不要求铺满整个 storage——区间起点即
    view 的 storage_offset。

    Returns (base, sizes, strides, offset): base 覆盖视图访问的连续区间，
    其余三项在 cast 结果上 as_strided 重建声明视图（offset 相对基底起点）。
    """
    import torch

    sizes = tuple(tensor.shape)
    strides = tuple(tensor.stride())
    if not sizes or tensor.numel() == 0 or any(s <= 0 for s in strides):
        return None
    # 稠密 ⇔ 按 stride 升序排序后，size>1 的轴构成 row-major stride 链
    # （size-1 轴透明，任意 stride 不影响访问区间）。
    order = sorted(range(len(sizes)), key=lambda d: strides[d])
    expected = 1
    for d in order:
        if sizes[d] > 1:
            if strides[d] != expected:
                return None
            expected *= sizes[d]
    if expected != tensor.numel():
        return None
    base_shape = tuple(sizes[d] for d in reversed(order))
    # stride 非负 ⇒ 视图访问区间的最小下标即 storage_offset，基底自此连续铺开。
    base = torch.as_strided(tensor, base_shape, shape_stride(base_shape), tensor.storage_offset())
    return base, sizes, strides, 0


def apply_format_cast(tensors, formats):
    """Apply NPU format cast to tensors that require non-default formats."""
    import torch
    import torch_npu

    result = []
    for tensor, fmt in zip(tensors, formats):
        if tensor is None or fmt not in NZ_FORMATS:
            result.append(tensor)
            continue
        # E8M0's final axis is a pair of exponents, not a matrix axis.
        # Materialize its logical order; never restore a tail-pair transpose.
        if dtype_to_name(tensor.dtype) in ("float8_e8m0", "float8_e8m0fnu"):
            # Copy exponent bytes: the device transpose kernel may not support E8M0.
            base = tensor if tensor.is_contiguous() else tensor.view(torch.uint8).contiguous().view(tensor.dtype)
            result.append(torch_npu.npu_format_cast(base, FORMAT_CODES[fmt]))
            continue
        # npu_format_cast flattens non-contiguous views (its cast kernel runs
        # src.contiguous() first), silently dropping a CSV-declared transpose.
        # Dense views are instead cast as their contiguous base and rebuilt
        # via as_strided, so the declared shape/stride/storage order reach
        # the operator.
        if not tensor.is_contiguous():
            recovered = _contiguous_base(tensor)
            if recovered is not None:
                base, sizes, strides, offset = recovered
                # The cast output inherits its input's storage_offset while the
                # view is rebuilt from the base start: materialize offset bases.
                if base.storage_offset() != 0:
                    base = base.clone()
                # Cast the declared contiguous base so the NZ fractal blocking
                # follows the storage order, then rebuild the declared view.
                converted = torch_npu.npu_format_cast(base, FORMAT_CODES[fmt])
                result.append(converted.as_strided(sizes, strides, offset))
                continue
        result.append(torch_npu.npu_format_cast(tensor, FORMAT_CODES[fmt]))
    return result


def bind_tensors(testcase, backend, dev_tensors, raw_inputs):  # noqa: ARG001
    """L2 绑定特化（TorchAdapter.bind_tensors 委托）：非默认排布（NZ 系）张量
    在上设备后做 npu_format_cast；是否支持由 backend.supports_format_cast() 决定
    （TfBackend 恒 False）。"""
    if testcase.tensor_formats and backend.supports_format_cast():
        return apply_format_cast(dev_tensors, testcase.flat_tensor_formats)
    return dev_tensors
