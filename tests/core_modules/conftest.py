# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""core_modules 各通路单测共享的夹具。"""

from unittest.mock import MagicMock, patch

import pytest

from ttk.utilities.singleton import Singleton


@pytest.fixture
def _clean_singleton():
    saved = dict(Singleton._instances)
    yield
    Singleton._instances.clear()
    Singleton._instances.update(saved)


@pytest.fixture
def switches():
    sw = MagicMock()
    sw.random_seed = None
    with patch("ttk.core_modules.common.instance.get_global_storage", return_value=sw):
        yield sw


def _make_mock_switches(golden_mode="Enable"):
    sw = MagicMock()
    sw.dev_plat = "Ascend910B2"
    sw.short_soc_version = "Ascend910B"
    sw.golden_mode = golden_mode
    sw.plugin_path = None
    sw.overflow_mode = 0
    return sw


@pytest.fixture
def mock_switches():
    return _make_mock_switches
