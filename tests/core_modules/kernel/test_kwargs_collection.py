# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
Tests for kwargs collection in golden/input generation:
- output_generation._collect_dynamic_golden_kwargs
- input_generation._collect_dynamic_kwargs

Verifies that kwargs use nested fields directly after normalize.
"""

from unittest.mock import MagicMock, patch

import numpy as np

# Access module-level private functions via getattr to avoid name mangling in classes
from ttk.core_modules.kernel import golden as _out_gen_mod
from ttk.core_modules.kernel import input_generate as _in_gen_mod

_collect_golden_kwargs = _out_gen_mod._collect_dynamic_golden_kwargs
_collect_input_kwargs = _in_gen_mod._collect_dynamic_kwargs


def _make_arrays(shapes, dtypes):
    arrays = []
    for shape, dtype in zip(shapes, dtypes):
        if shape is None:
            arrays.append(None)
        else:
            arrays.append(np.ones(shape, dtype=dtype))
    return arrays


def _mock_switches():
    sw = MagicMock()
    sw.dev_plat = "Ascend910B2"
    sw.short_soc_version = "Ascend910B"
    sw.golden_mode = "Enable"
    sw.plugin_path = None
    return sw


# =====================================================================
# Tests for output_generation._collect_dynamic_golden_kwargs
# =====================================================================


class TestGoldenKwargsNonTensorList:
    @patch("ttk.core_modules.kernel.golden.OpInfoKeeper")
    @patch("ttk.core_modules.kernel.golden.get_global_storage")
    def test_input_dtypes_matches_stc(self, mock_sw, mock_op_info, make_kernel_case, validate_kernel_case):
        mock_sw.return_value = _mock_switches()
        mock_op_info.return_value.info_of.return_value = {"inputs": []}

        case = make_kernel_case(
            input_shapes=((8,), (8,), (8,)),
            input_dtypes=("float16", "float32", "int32"),
            output_shapes=((8,),),
            output_dtypes=("float16",),
        )
        validate_kernel_case(case)
        case.input_arrays = tuple(_make_arrays(case.flat_input_shapes, case.flat_input_dtypes))

        kwargs = _collect_golden_kwargs(case)
        assert kwargs["input_dtypes"] == case.input_dtypes
        assert kwargs["input_dtypes"] == ("float16", "float32", "int32")

    @patch("ttk.core_modules.kernel.golden.OpInfoKeeper")
    @patch("ttk.core_modules.kernel.golden.get_global_storage")
    def test_all_format_fields_match(self, mock_sw, mock_op_info, make_kernel_case, validate_kernel_case):
        mock_sw.return_value = _mock_switches()
        mock_op_info.return_value.info_of.return_value = {"inputs": []}

        case = make_kernel_case(
            input_shapes=((8,), (8,)),
            input_dtypes=("float16", "float16"),
            output_shapes=((8,),),
            output_dtypes=("float16",),
            input_formats=("ND", "NCHW"),
            input_ori_formats=("ND", "ND"),
            output_formats=("ND",),
            output_ori_formats=("ND",),
        )
        validate_kernel_case(case)
        case.input_arrays = tuple(_make_arrays(case.flat_input_shapes, case.flat_input_dtypes))

        kwargs = _collect_golden_kwargs(case)
        assert kwargs["input_formats"] == case.input_formats
        assert kwargs["input_ori_formats"] == case.input_ori_formats
        assert kwargs["output_formats"] == case.output_formats
        assert kwargs["output_ori_formats"] == case.output_ori_formats


# =====================================================================
# Tests for input_generation._collect_dynamic_kwargs
# =====================================================================


class TestInputKwargsNonTensorList:
    @patch("ttk.core_modules.kernel.input_generate.OpInfoKeeper")
    @patch("ttk.core_modules.kernel.input_generate.get_global_storage")
    def test_input_ranges_matches_stc(self, mock_sw, mock_op_info, make_kernel_case, validate_kernel_case):
        mock_sw.return_value = _mock_switches()
        mock_op_info.return_value.info_of.return_value = {"inputs": []}

        case = make_kernel_case(
            input_shapes=((8,), (8,)),
            input_dtypes=("float16", "float16"),
            output_shapes=((8,),),
            output_dtypes=("float16",),
            input_data_ranges=((-1.0, 1.0), (-2.0, 2.0)),
        )
        validate_kernel_case(case)
        _make_arrays(case.flat_input_shapes, case.flat_input_dtypes)

        kwargs = _collect_input_kwargs(case)
        assert kwargs["input_ranges"] == case.input_data_ranges


# =====================================================================
# test_options passthrough
# =====================================================================


class TestTestOptionsPassthrough:
    @patch("ttk.core_modules.kernel.golden.OpInfoKeeper")
    @patch("ttk.core_modules.kernel.golden.get_global_storage")
    def test_golden_kwargs_include_test_options(self, mock_sw, mock_op_info, make_kernel_case, validate_kernel_case):
        mock_sw.return_value = _mock_switches()
        mock_op_info.return_value.info_of.return_value = {"inputs": []}
        case = make_kernel_case(test_options={"declare_output_dtype": True})
        validate_kernel_case(case)
        kwargs = _collect_golden_kwargs(case)
        assert kwargs["test_options"] == {"declare_output_dtype": True}

    @patch("ttk.core_modules.kernel.input_generate.OpInfoKeeper")
    @patch("ttk.core_modules.kernel.input_generate.get_global_storage")
    def test_input_kwargs_include_test_options(self, mock_sw, mock_op_info, make_kernel_case, validate_kernel_case):
        mock_sw.return_value = _mock_switches()
        mock_op_info.return_value.info_of.return_value = {"inputs": []}
        case = make_kernel_case(test_options={"declare_output_dtype": True})
        validate_kernel_case(case)
        kwargs = _collect_input_kwargs(case)
        assert kwargs["test_options"] == {"declare_output_dtype": True}


def test_test_options_header_and_default():
    from ttk.core_modules.common.testcase.field_types import FIELD_TYPES
    from ttk.core_modules.kernel.testcase import TestcaseKernel

    case = TestcaseKernel()
    assert case.test_options == {}
    assert TestcaseKernel.complete_headers["test_options"][0] == FIELD_TYPES.DICT
