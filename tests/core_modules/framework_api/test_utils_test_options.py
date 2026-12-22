#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from types import SimpleNamespace

from ttk.core_modules.framework_api.utils import build_plugin_call


class _Plan:
    def build_args(self, nested_inputs):
        return [], {}, {}


def _plugin(test_options=None, **kwargs):
    return test_options


def test_build_plugin_call_passes_test_options():
    testcase = SimpleNamespace(
        testcase_name="case",
        tensor_formats=(),
        tensor_dtypes=(),
        attributes={},
        test_options={"declare_output_dtype": True},
    )
    switches = SimpleNamespace(short_soc_version="Ascend950", golden_mode="Enable")
    _, kwargs = build_plugin_call(
        _plugin,
        testcase,
        switches,
        _Plan(),
        [],
        backend="cpu",
        use_numpy=True,
    )
    assert kwargs["test_options"] == {"declare_output_dtype": True}
