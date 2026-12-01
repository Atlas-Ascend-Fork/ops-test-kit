# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""输入生成载体归一不变式：gen() 出口所有非空槽位必为统一载体。

_promote_dtype 的按载体分流（torch.Tensor → .to()；numpy → astype）不再做
入口前置检查，其安全性由本不变式保证：is_torch_dtype_support() 为整例判定，
gen() 尾部据此把所有非 None 槽位二选一转换为 torch.Tensor（全部原生 dtype）
或 numpy.ndarray（任一非原生 dtype）；customize_inputs 钩子经既有视图写穿、
不改变载体。本文件锁定该不变式，防止后续改动引入混载或非 numpy/torch 实物。
"""

import numpy
import pytest
import torch

from ttk.core_modules.aclnn import input_generate as aclnn_input_generate
from ttk.core_modules.aclnn.input_generate import InputGenerator
from ttk.core_modules.aclnn.testcase import TestcaseAclnn
from ttk.utilities import deep_flatten


def _fake_keeper(tensor_names=(), scalar_names=()):
    """OpApiInfoKeeper 桩：仅 aclnnTest 有 info，形参名按类别给定。"""

    class _Info:
        tensors = list(tensor_names)
        scalars = list(scalar_names)

    class _Keeper:
        def info_of(self, api_name):
            return _Info() if api_name == "aclnnTest" else None

    return _Keeper


def _make_case(shapes, dtypes, formats=None):
    """最小可生成用例：嵌套声明 + 空属性 + 无输出槽。

    TensorList 经 shapes 嵌套表达（tensor_list_dist 由嵌套推导，不直接赋值）。
    """
    case = TestcaseAclnn()
    case.testcase_name = "aclnnTest_carrier"
    case.api_name = "aclnnTest"
    case.tensor_view_shapes = tuple(shapes)
    case.tensor_dtypes = tuple(dtypes)
    case.tensor_formats = tuple(formats) if formats else tuple(["ND"] * len(shapes))
    case.tensor_storage_shapes = ()
    case.tensor_view_strides = ()
    case.tensor_view_offsets = ()
    case.scalar_dtypes = ()
    case.scalar_data_ranges = ()
    case.attributes = {}
    case.input_data_ranges = ()
    case.output_tensor_indexes = ()
    case.output_inplace_indexes = None
    case.manual_tensor_binaries = None
    case.manual_golden_binaries = None
    return case


def _non_none_carriers(case):
    return [t for t in deep_flatten(case.tensors) if t is not None]


@pytest.fixture(autouse=True)
def _mock_env(monkeypatch):
    monkeypatch.setattr(aclnn_input_generate, "OpApiInfoKeeper", _fake_keeper())
    # get_plugin_function 经 SpecResolver 无 plugin_path（None）→ 无定制输入；
    # switches 用最小桩：随机生成仅需 distribution/seed，输入钩子解析仅需 plugin_path。
    monkeypatch.setattr(
        aclnn_input_generate,
        "get_global_storage",
        lambda: type("SW", (), {"input_distribution": "uniform", "random_seed": None, "plugin_path": None})(),
    )


def test_gen_native_dtypes_yields_all_torch_carriers():
    """全原生 dtype：gen() 出口所有非空槽位均为 torch.Tensor，无 numpy 混入。"""
    case = _make_case(((2, 3), (4,)), ("float16", "float32"))
    assert case.is_torch_dtype_support() is True
    InputGenerator(case).gen()
    carriers = _non_none_carriers(case)
    assert len(carriers) == 2
    assert all(isinstance(t, torch.Tensor) for t in carriers)
    assert not any(isinstance(t, numpy.ndarray) for t in carriers)


def test_gen_non_native_dtype_yields_all_numpy_carriers():
    """任一非原生 dtype（hifloat8）：整例退回 numpy，所有非空槽位均为 ndarray。"""
    en_dtypes = pytest.importorskip("en_dtypes")
    ver = tuple(int(x) for x in en_dtypes.__version__.split(".")[:3])
    if ver < (0, 0, 4):
        pytest.skip(f"en-dtypes >= 0.0.4 required for hifloat8, got {en_dtypes.__version__}")
    case = _make_case(((2, 3), (4,)), ("hifloat8", "float32"))
    assert case.is_torch_dtype_support() is False
    InputGenerator(case).gen()
    carriers = _non_none_carriers(case)
    assert len(carriers) == 2
    assert all(isinstance(t, numpy.ndarray) for t in carriers)
    assert not any(isinstance(t, torch.Tensor) for t in carriers)
    assert carriers[0].dtype == en_dtypes.hifloat8
    assert carriers[1].dtype == numpy.float32


def test_gen_optional_none_slot_preserved_and_uniform():
    """可选槽 None 装载保持 None；非空槽载体保持统一（原生例全 torch）。"""
    case = _make_case(((2, 3), None), ("float16", None))
    InputGenerator(case).gen()
    flat = list(deep_flatten(case.tensors))
    assert len(flat) == 2
    assert flat[1] is None
    carriers = _non_none_carriers(case)
    assert len(carriers) == 1
    assert isinstance(carriers[0], torch.Tensor)


def test_conversion_boundary_keeps_none_and_nests_flat():
    """载体归一边界本身：TensorList 按嵌套声明推导 dist，非 None 槽统一转换。"""
    case = _make_case((((3,), (2,)), (4,)), (("float32", "float32"), "float32"))
    assert tuple(case.tensor_list_dist) == (2, 0)
    InputGenerator(case).gen()
    assert len(case.tensors) == 2
    group0, group1 = case.tensors[0], case.tensors[1]
    assert isinstance(group0, (list, tuple))
    assert len(group0) == 2
    assert isinstance(group1, torch.Tensor)
    assert all(isinstance(t, torch.Tensor) for t in deep_flatten(case.tensors))


def test_restore_replay_keeps_carrier_uniformity():
    """回放装载（stored_inputs）走同款二选一转换，载体不变式同样成立。"""
    case = _make_case(((2, 3),), ("float32",))
    stored = [numpy.random.uniform(-2, 2, (2, 3)).astype(numpy.float32)]
    InputGenerator(case).gen(stored_inputs=stored)
    carriers = _non_none_carriers(case)
    assert len(carriers) == 1
    assert isinstance(carriers[0], torch.Tensor)
    assert tuple(carriers[0].shape) == (2, 3)
