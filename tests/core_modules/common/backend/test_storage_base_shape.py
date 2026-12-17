# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Tests for storage base-shape recovery in Backend._clone_full_storage.

设备侧 NPUStorageDesc.base_sizes_ 在分配时确定、view 算子不刷新它。把 storage
压成 1 维搬到设备会让依赖 base_sizes_ 的转置判定失效（如 op-plugin 的
is_transpose_last_two_dims，进而使 A16W4 打包 weight 的 K 维校验误报）。
_resolve_base_shape 只在视图稠密铺满 storage 时还原基底形状，其余情况返回
None 以保持原有 1 维基底行为。
"""

import pytest
import torch

from ttk.core_modules.common.backend.torch_backend import TorchBackend, _resolve_base_shape


def _backend():
    tb = TorchBackend()
    tb.torch_lib = "cpu"
    tb.profile = {}
    return tb


class TestResolveBaseShape:
    """纯函数：稠密视图还原基底形状，其余一律 None。"""

    def test_dense_transpose_2d(self):
        """转置视图 (8,128)/(1,8) → 基底 (128,8)。"""
        assert _resolve_base_shape((8, 128), (1, 8), 0, 1024) == (128, 8)

    def test_contiguous_view_keeps_shape(self):
        """连续视图 → 基底即视图形状。"""
        assert _resolve_base_shape((8, 128), (128, 1), 0, 1024) == (8, 128)

    def test_dense_permute_3d(self):
        """3D 转置视图 (1024,100,128)/(12800,1,100) → 基底 (1024,128,100)。"""
        numel = 1024 * 128 * 100
        assert _resolve_base_shape((1024, 100, 128), (12800, 1, 100), 0, numel) == (1024, 128, 100)

    def test_unit_dim_transpose(self):
        """含 1 的维度不影响稠密判定。"""
        assert _resolve_base_shape((1, 128), (1, 1), 0, 128) == (128, 1)

    def test_singleton_batch_transpose(self):
        """单例 batch 维与外邻轴等 stride，基底轴序不得交换。"""
        numel = 3 * 1 * 2 * 33 * 322
        assert _resolve_base_shape((3, 1, 2, 322, 33), (21252, 21252, 10626, 1, 322), 0, numel) == (
            3,
            1,
            2,
            33,
            322,
        )

    def test_consecutive_singleton_batch_transpose(self):
        """连续多个单例 batch 维按原轴序落位。"""
        numel = 3 * 1 * 1 * 2 * 33 * 322
        assert _resolve_base_shape((3, 1, 1, 2, 322, 33), (21252, 21252, 21252, 10626, 1, 322), 0, numel) == (
            3,
            1,
            1,
            2,
            33,
            322,
        )

    def test_strided_gap_returns_none(self):
        """stride 链断裂（storage 大于视图覆盖范围）→ None。"""
        assert _resolve_base_shape((1, 128, 8, 4), (16384, 64, 4, 1), 0, 16384) is None

    def test_broadcast_stride_returns_none(self):
        """stride=0 的广播视图 → None。"""
        assert _resolve_base_shape((2, 3), (0, 1), 0, 3) is None

    def test_nonzero_offset_returns_none(self):
        """带 offset 的切片视图（前导空洞）→ None。"""
        assert _resolve_base_shape((4, 4), (1, 8), 18, 64) is None

    def test_overlapping_axes_returns_none(self):
        """轴重叠（stride 链与 numel 不自洽）→ None。"""
        assert _resolve_base_shape((2, 3), (2, 1), 0, 5) is None

    def test_stride_rank_mismatch_returns_none(self):
        """stride 维数与 shape 不一致（用例表格缺维）→ None，不抛异常。"""
        assert _resolve_base_shape((15, 96, 216), (1, 96), 0, 15 * 216 * 96) is None

    @pytest.mark.parametrize(
        ("shape", "strides", "offset", "numel"),
        [
            ((), (), 0, 0),
            ((0, 4), (4, 1), 0, 0),
            ((4,), (1,), 0, -1),
        ],
    )
    def test_degenerate_inputs_return_none(self, shape, strides, offset, numel):
        """0 维 / 空张量 / 非法 numel → None。"""
        assert _resolve_base_shape(shape, strides, offset, numel) is None


class TestCloneFullStorageBaseShape:
    """_clone_full_storage 必须按还原出的基底形状分配，并保持 stride/数据不变。"""

    def _capture_base(self, monkeypatch, tensor):
        """跑一次 _clone_full_storage，捕获传给 as_strided 的基底 tensor。"""
        captured = {}
        orig = torch.as_strided

        def spy(base, size, stride, offset=0):
            captured["base"] = base
            return orig(base, size, stride, offset)

        monkeypatch.setattr(torch, "as_strided", spy)
        out = _backend()._clone_full_storage(tensor)
        return captured["base"], out

    def test_dense_transpose_base_shape_restored(self, monkeypatch):
        """稠密转置视图：基底 (128,8)，视图 stride/数据不变。"""
        storage = torch.arange(1024, dtype=torch.float32)
        view = torch.as_strided(storage, (8, 128), (1, 8), 0)
        base, out = self._capture_base(monkeypatch, view)
        assert tuple(base.shape) == (128, 8)
        assert out.stride() == (1, 8)
        assert out.shape == (8, 128)
        assert torch.equal(out, view)

    def test_singleton_batch_transpose_base_shape_restored(self, monkeypatch):
        """基底恢复到 (3,1,2,33,322)，视图 stride/数据不变。"""
        base = torch.arange(3 * 1 * 2 * 33 * 322, dtype=torch.float32).reshape(3, 1, 2, 33, 322)
        view = base.transpose(-1, -2)
        captured, out = self._capture_base(monkeypatch, view)
        assert tuple(captured.shape) == (3, 1, 2, 33, 322)
        assert out.stride() == view.stride()
        assert out.shape == view.shape
        assert torch.equal(out, view)

    def test_gap_view_falls_back_to_flat_base(self, monkeypatch):
        """带洞视图：基底回退 1 维，stride/数据不变。"""
        storage = torch.arange(16384, dtype=torch.float32)
        view = torch.as_strided(storage, (1, 128, 8, 4), (16384, 64, 4, 1), 0)
        base, out = self._capture_base(monkeypatch, view)
        assert tuple(base.shape) == (16384,)
        assert out.stride() == (16384, 64, 4, 1)
        assert torch.equal(out, view)

    def test_clone_dense_transpose_preserves_data(self):
        """clone() 走同一路径：int32 打包 weight 形态数据/stride 不变。"""
        storage = torch.arange(128 * 8, dtype=torch.int32).reshape(128, 8)
        view = torch.as_strided(storage, (8, 128), (1, 8), 0)
        out = _backend().clone(view)
        assert out.stride() == (1, 8)
        assert not out.is_contiguous()
        assert torch.equal(out, view)
        assert out.data_ptr() != view.data_ptr()
