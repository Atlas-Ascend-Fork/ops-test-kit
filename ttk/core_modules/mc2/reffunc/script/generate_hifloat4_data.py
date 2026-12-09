#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#!/usr/bin/python3
# coding=utf-8

import numpy as np


# One 32-bit scale word covers 64 values: E6M2(8) + E1_8(8) + E1_16(16).
HIF4_SCALE_COVERAGE = 64
HIF4_E1M2_VALUES = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=np.float32)


def pack_hif4_codes(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.ndim != 2:
        raise ValueError(f"HiFloat4 codes must be 2-D, got shape {codes.shape}")
    if codes.shape[-1] % 2 != 0:
        raise ValueError(f"HiFloat4 packed axis must be even, got {codes.shape[-1]}")
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def unpack_hif4_codes(packed):
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.ndim != 2:
        raise ValueError(f"HiFloat4 packed data must be 2-D, got {packed.shape}")
    codes = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    codes[:, 0::2] = packed & np.uint8(0x0F)
    codes[:, 1::2] = packed >> np.uint8(4)
    return codes


def decode_hif4_codes(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    magnitude = HIF4_E1M2_VALUES[codes & np.uint8(0x07)]
    sign = np.where((codes & np.uint8(0x08)) == 0, 1.0, -1.0)
    return (magnitude * sign).astype(np.float32)


def generate_hif4_codes(rows, cols, rng):
    index = rng.randint(0, 8, size=(rows, cols)).astype(np.uint8)
    sign = rng.randint(0, 2, size=(rows, cols)).astype(np.uint8)
    return index | (sign << np.uint8(3))


def generate_hif4_packed(rows, cols, rng):
    if cols % 2 != 0:
        raise ValueError(f"HiFloat4 column count must be even, got {cols}")
    return pack_hif4_codes(generate_hif4_codes(rows, cols, rng))


def generate_hif4_scale(rows, groups, rng, base_scale_range=None):
    """生成每组覆盖 64 个元素的 uint32 metadata，兼容默认范围和用例表范围。

    不传 base_scale_range 或传 None 时，沿用编码 180~182，即 0.125/0.15625/0.1875。
    传入 (下界, 上界) 时，按实际基础倍率闭区间均匀抽取可表示值，不含子组倍率。
    两端相同只固定基础倍率，两个子组指数域仍随机生成，最终倍率还会乘 1、2 或 4。
    """
    if base_scale_range is None:
        # 保留原有三次随机调用及其顺序，旧算子相同 seed 的输入和后续随机序列不变。
        e6m2 = rng.randint(180, 183, size=(rows, groups)).astype(np.uint8)
        e1_8 = rng.randint(0, 256, size=(rows, groups)).astype(np.uint8)
        e1_16 = rng.randint(0, 65536, size=(rows, groups)).astype(np.uint16)
        return e6m2.astype(np.uint32) | (e1_8.astype(np.uint32) << np.uint32(8)) | (e1_16.astype(np.uint32) << np.uint32(16))

    if not isinstance(base_scale_range, (tuple, list)) or len(base_scale_range) != 2:
        raise ValueError("HiFP4 scale 范围须为 (基础倍率下界, 基础倍率上界)，不支持字典配置")
    lower, upper = base_scale_range
    valid_range = np.isfinite([lower, upper]).all() and 0 < lower <= upper
    if not valid_range:
        raise ValueError("HiFP4 基础倍率范围须为有限正数且下界不大于上界，不能用 (0, 0) 表示零倍率")
    # 0xFF 是 NaN，不参与普通随机用例；用实际倍率筛选，避免将编码当成数值。
    codes = np.arange(0xFF, dtype=np.uint8)
    values = _decode_hif4_meta(codes.astype(np.uint32))[0].astype(np.float64)
    candidates = codes[(values >= lower) & (values <= upper)]
    if candidates.size == 0:
        raise ValueError(f"HiFP4 基础倍率范围 {base_scale_range} 内没有可表示的 E6M2 数值")
    metadata = rng.choice(candidates, size=(rows, groups)).astype(np.uint32)
    # 高 24 位依次存放 8 个 group8 指数位和 16 个 group4 指数位，每位随机取 0/1。
    subgroup_bits = rng.randint(0, 1 << 24, size=(rows, groups), dtype=np.uint32)
    return metadata | (subgroup_bits << np.uint32(8))


def _decode_hif4_meta(meta):
    meta = np.ascontiguousarray(meta).astype(np.uint32, copy=False)
    e6m2 = (meta & np.uint32(0xFF)).astype(np.uint8)
    e1_8 = ((meta >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    e1_16 = ((meta >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)

    exponent = (e6m2 >> np.uint8(2)).astype(np.float32) - np.float32(48.0)
    mantissa = np.float32(1.0) + (e6m2 & np.uint8(0x03)).astype(np.float32) / np.float32(4.0)
    base_scale = np.exp2(exponent).astype(np.float32) * mantissa
    base_scale = np.where(e6m2 == np.uint8(0xFF), np.nan, base_scale)
    return base_scale.astype(np.float32), e1_8, e1_16


def dequantize_hif4(packed, meta, scale_axis=-1):
    """Dequantize packed HiFloat4; scale_axis selects the 64-value grouping axis."""
    values = decode_hif4_codes(unpack_hif4_codes(packed))
    rows, cols = values.shape
    positions = np.arange(HIF4_SCALE_COVERAGE, dtype=np.uint32)

    if scale_axis in (-1, 1):
        # ceil: 支持非64对齐的K，最后一组按有效元素计算后截断
        groups = -(-cols // HIF4_SCALE_COVERAGE)
        padded_cols = groups * HIF4_SCALE_COVERAGE
        meta = np.asarray(meta).reshape(rows, groups)
        base_scale, e1_8, e1_16 = _decode_hif4_meta(meta)
        e18_bit = ((e1_8[:, :, None] >> (positions[None, None, :] // np.uint32(8))) & np.uint8(1)).astype(np.float32)
        e116_bit = ((e1_16[:, :, None] >> (positions[None, None, :] // np.uint32(4))) & np.uint16(1)).astype(np.float32)
        scale = base_scale[:, :, None] * np.power(np.float32(2.0), e18_bit + e116_bit)
        if padded_cols != cols:  # 非对齐尾巴：填充到整组后计算，再截断回实际列数
            values = np.pad(values, ((0, 0), (0, padded_cols - cols)), mode="constant")
        out = (values.reshape(rows, groups, HIF4_SCALE_COVERAGE) * scale).reshape(rows, padded_cols)
        return out[:, :cols].astype(np.float32)

    if scale_axis == 0:
        # ceil: 支持非64对齐的K，最后一组按有效元素计算后截断
        groups = -(-rows // HIF4_SCALE_COVERAGE)
        padded_rows = groups * HIF4_SCALE_COVERAGE
        meta = np.asarray(meta).reshape(groups, cols)
        base_scale, e1_8, e1_16 = _decode_hif4_meta(meta)
        e18_bit = ((e1_8[:, :, None] >> (positions[None, None, :] // np.uint32(8))) & np.uint8(1)).astype(np.float32)
        e116_bit = ((e1_16[:, :, None] >> (positions[None, None, :] // np.uint32(4))) & np.uint16(1)).astype(np.float32)
        scale = base_scale[:, :, None] * np.power(np.float32(2.0), e18_bit + e116_bit)
        scale = scale.transpose(0, 2, 1).reshape(padded_rows, cols)
        if padded_rows != rows:  # 非对齐尾巴：填充到整组后计算，再截断回实际行数
            values = np.pad(values, ((0, padded_rows - rows), (0, 0)), mode="constant")
        out = values * scale
        return out[:rows].astype(np.float32)

    raise ValueError(f"Unsupported HiFloat4 scale axis: {scale_axis}")


def reorder_hif4_scale_transb0(scale):
    """Reorder logical [scaleGroup, N, 1] words for transB=false device input."""
    scale = np.ascontiguousarray(scale, dtype=np.uint32)
    shape = scale.shape
    rows, cols = shape[0], shape[1]
    scale = scale.reshape(rows, cols)
    halves = np.empty((rows * 2, cols), dtype=np.uint16)
    halves[0::2] = (scale & np.uint32(0xFFFF)).astype(np.uint16)
    halves[1::2] = (scale >> np.uint32(16)).astype(np.uint16)
    halves = halves.reshape(-1).astype(np.uint32)
    return (halves[0::2] | (halves[1::2] << np.uint32(16))).reshape(shape)


def unpack_hif4_scale_nn(packed):
    """从最终 NN 输入缓冲还原每列完整 metadata，供 CPU Golden 使用。"""
    packed = np.asarray(packed, dtype=np.uint32)
    groups, n = packed.shape
    halves = np.stack((packed & np.uint32(0xFFFF), packed >> np.uint32(16)), axis=-1)
    halves = halves.reshape(groups, 2, n)
    return halves[:, 0, :] | (halves[:, 1, :] << np.uint32(16))


def expand_hif4_scale(meta, shape, scale_axis=-1):
    """将逻辑 metadata 展开为逐元素倍率，按实际 K 裁去尾组填充。

    scale_axis=-1/1 时 meta 为 [rows,K组]，为 0 时 meta 为 [K组,cols]。
    可带末尾长度为 1 的维度；必须是完整 metadata，设备 NN 重排由调用者提前还原。
    """
    if scale_axis not in (-1, 0, 1):
        raise ValueError(f"Unsupported HiFloat4 scale axis: {scale_axis}")
    rows, cols = shape
    k = rows if scale_axis == 0 else cols
    groups = (k + HIF4_SCALE_COVERAGE - 1) // HIF4_SCALE_COVERAGE
    metadata = np.asarray(meta).reshape((groups, cols) if scale_axis == 0 else (rows, groups))
    if scale_axis == 0:
        # 先统一为 [非 K 维,K组]，展开后再恢复原矩阵方向。
        metadata = metadata.T
    base_scale, e1_8, e1_16 = _decode_hif4_meta(metadata)
    positions = np.arange(HIF4_SCALE_COVERAGE, dtype=np.uint32)
    e18_bit = ((e1_8[:, :, None] >> (positions // np.uint32(8))) & np.uint8(1)).astype(np.float32)
    e116_bit = ((e1_16[:, :, None] >> (positions // np.uint32(4))) & np.uint16(1)).astype(np.float32)
    scale = base_scale[:, :, None] * np.power(np.float32(2.0), e18_bit + e116_bit)
    scale = scale.reshape(metadata.shape[0], groups * HIF4_SCALE_COVERAGE)[:, :k]
    return np.ascontiguousarray(scale.T if scale_axis == 0 else scale)


def generate_hif4_matrix(rows, k, seed, transpose=False, base_scale_range=None):
    """生成打包数据和 metadata；transpose=True 生成非转置 x2 布局。

    常规布局为 [rows,K/2]、[rows,ceil(K/64),1]；转置布局为
    [K,rows/2]、[ceil(K/64),rows,1]，scale 每组的低、高 16 位分开排列。
    base_scale_range 为 None 时使用默认基础倍率，否则按闭区间抽取。
    """
    rng = np.random.RandomState(seed)
    codes = generate_hif4_codes(rows, k, rng)
    scale = generate_hif4_scale(rows, (k + HIF4_SCALE_COVERAGE - 1) // HIF4_SCALE_COVERAGE, rng, base_scale_range)
    if transpose:
        codes, scale = codes.T, reorder_hif4_scale_transb0(scale.T)
    return np.ascontiguousarray(pack_hif4_codes(codes)), np.ascontiguousarray(scale[..., None], dtype=np.uint32)
