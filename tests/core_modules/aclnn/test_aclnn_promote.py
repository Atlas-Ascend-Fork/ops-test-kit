# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Tests for ACLNN golden promote dtype context."""

from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from ttk.core_modules.aclnn.golden import GoldenGenerator
from ttk.core_modules.aclnn.info_keeper import OpApiInfo
from ttk.core_modules.aclnn.testcase import TestcaseAclnn
from ttk.core_modules.aclnn.worker import _resolve_tolerance as _aclnn_resolve_tolerance


def _mock_switches(golden_mode="Promote"):
    sw = MagicMock()
    sw.dev_plat = "Ascend910B2"
    sw.short_soc_version = "Ascend910B"
    sw.golden_mode = golden_mode
    sw.plugin_path = None
    sw.overflow_mode = 0
    return sw


def _make_op_api_info(tensor_names, scalar_names=()):
    params = OrderedDict()
    for n in tensor_names:
        params[n] = {"type": "aclTensor*"}
    for n in scalar_names:
        params[n] = {"type": "aclScalar*"}
    return OpApiInfo(params=params)


def _make_testcase(api_name, tensors, tensor_dtypes):
    case = TestcaseAclnn()
    case.testcase_name = f"test_{api_name}_promote"
    case.api_name = api_name
    case.tensors = list(tensors)
    case.tensor_dtypes = tensor_dtypes
    case.scalars = None
    case.attributes = {}
    case.output_tensor_indexes = ()
    case._pure_output_indexes = ()
    case.manual_golden_binaries = None
    return case


class _RecordDtype:
    """class-form golden:无自定义 __init__(走 cls() 守卫);__call__ 记录收到的 dtype。"""

    received = {}

    def __call__(self, x):
        type(self).received["dtype"] = str(x.dtype)
        return [x]


def _require_en_dtypes():
    """hifloat8 用例的 en_dtypes 门禁：版本须 ≥ 0.0.4（对齐 resolve_numpy_dtype
    的 NUMPY_DTYPE_SOURCES 要求），旧版缺 hifloat8 编码/解码语义。缺席跳过。"""
    en_dtypes = pytest.importorskip("en_dtypes")
    ver = tuple(int(x) for x in en_dtypes.__version__.split(".")[:3])
    if ver < (0, 0, 4):
        pytest.skip(f"en_dtypes >= 0.0.4 required for hifloat8, got {en_dtypes.__version__}")
    return en_dtypes


class _RecordArray:
    """class-form golden：记录 golden 实收的数组对象（含 dtype/数值）。"""

    received = {}

    def __call__(self, x):
        type(self).received["x"] = x
        return [x]


class _RecordRaise:
    """class-form golden：进入即抛，验证 Promote 上下文的异常退出恢复。"""

    def __call__(self, x):
        raise RuntimeError("IN_GOLDEN_EXCEPTION")


@pytest.fixture(autouse=True)
def _mock_env(monkeypatch):
    for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH"):
        monkeypatch.delenv(k, raising=False)


@patch("ttk.core_modules.aclnn.golden.OpApiInfoKeeper")
@patch("ttk.core_modules.aclnn.golden.get_global_storage")
@patch("ttk.core_modules.common.plugin.resolver.get_plugin_function")
class TestAclnnPromote:
    def test_promote_float16_to_float32_and_restore(self, mock_get_plugin, mock_sw, mock_op_info):
        """Promote: float16 输入 → golden(class __call__)收 float32;退出后 ctx 还原 float16。"""
        _RecordDtype.received = {}
        mock_get_plugin.return_value = _RecordDtype
        mock_sw.return_value = _mock_switches("Promote")
        mock_op_info.return_value.info_of.return_value = _make_op_api_info(["x"])
        inp = torch.tensor([1.0, 2.0], dtype=torch.float16)
        case = _make_testcase("aclnnRec", [inp], ("float16",))
        GoldenGenerator(case)._generate_golden()
        assert _RecordDtype.received.get("dtype") == "torch.float32"
        assert str(case.tensors[0].dtype) == "torch.float16"

    def test_promote_hifloat8_numpy_carrier_astype_value_exact(self, mock_get_plugin, mock_sw, mock_op_info):
        """numpy 载体的 hifloat8 输入按实际载体放行——astype 一步解码升精度，
        golden 实收 float32 且数值与独立预言（编码前的 fp32 常量，不经过被测
        promote/astype 路径）逐元素一致，退出后 ctx 还原原数组。"""
        en_dtypes = _require_en_dtypes()
        expected = np.array([1.5, -2.25, 96.0, 0.0078125], dtype=np.float32)
        inp = expected.astype(en_dtypes.hifloat8)
        # 前提：所选常量 hifloat8 可精确表示（编码往返无损），非断言被测路径
        assert np.array_equal(inp.astype(np.float32), expected)
        _RecordArray.received = {}
        mock_get_plugin.return_value = _RecordArray
        mock_sw.return_value = _mock_switches("Promote")
        mock_op_info.return_value.info_of.return_value = _make_op_api_info(["x"])
        case = _make_testcase("aclnnRec", [inp], ("hifloat8",))
        GoldenGenerator(case)._generate_golden()
        got = _RecordArray.received.get("x")
        assert got is not None
        assert str(got.dtype) == "float32"
        assert np.array_equal(got, expected)
        assert case.tensors[0] is inp
        assert case.tensors[0].dtype == en_dtypes.hifloat8

    def test_promote_restores_inputs_after_in_golden_exception(self, mock_get_plugin, mock_sw, mock_op_info):
        """golden 内抛异常时，Promote 上下文 finally 恢复输入（dtype/对象不变）。"""
        mock_get_plugin.return_value = _RecordRaise
        mock_sw.return_value = _mock_switches("Promote")
        mock_op_info.return_value.info_of.return_value = _make_op_api_info(["x"])
        inp = np.array([1.5, -2.25, 96.0], dtype=np.float16)
        case = _make_testcase("aclnnRec", [inp], ("float16",))
        result = GoldenGenerator(case)._generate_golden()
        assert result == ["GOLDEN_FAILURE"]
        assert case.tensors[0] is inp
        assert case.tensors[0].dtype == np.float16


def test_resolve_tolerance_promote_exemptions():
    """mix_tolerance 判据下：Enable 挂 golden_mode_override，XPU/Disable/NPU 不挂。"""

    def _resolve(golden_mode):
        case = SimpleNamespace(
            api_name="Add",
            flat_output_dtypes=("float32",),
            flat_precision_tolerances=None,
            flat_absolute_precision=None,
        )
        sw = MagicMock()
        sw.compare_method = None
        sw.plugin_path = None
        sw.golden_mode = golden_mode
        spec = MagicMock()
        spec.resolve_tolerance.return_value = None
        with patch("ttk.core_modules.aclnn.worker.SpecResolver", return_value=spec):
            _aclnn_resolve_tolerance(case, sw)
        return case

    for mode in ("XPU", "Disable", "NPU"):
        assert not hasattr(_resolve(mode), "golden_mode_override")
    assert _resolve("Enable").golden_mode_override == "Promote"
