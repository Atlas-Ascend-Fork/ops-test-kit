# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Tests for manual-data mode KernelInstance."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ttk.core_modules.kernel.instance import KernelInstance


def _instance():
    instance = KernelInstance.__new__(KernelInstance)
    instance.switches = SimpleNamespace(
        no_prof=True,
        manual_data_dirs=("out",),
        device_count=-1,
        dev_plat="Ascend950",
        short_soc_version=None,
        mode=SimpleNamespace(is_model=lambda: False, is_online_board=lambda: True),
        compile_only=False,
        validate_only=False,
    )
    return instance


@pytest.mark.parametrize(
    ("directories", "requested_count", "worker_slots"),
    [((), -1, 1), (("out",), -1, 1), ((), 2, 1), (("out",), 2, 1)],
)
def test_no_prof_resolves_logical_slots_without_querying_devices(
    monkeypatch, directories, requested_count, worker_slots
):
    instance = _instance()
    instance.switches.manual_data_dirs = directories
    instance.switches.device_count = requested_count
    dsmi = MagicMock(side_effect=AssertionError("DSMI must not be queried"))
    monkeypatch.setattr("ttk.core_modules.kernel.instance.DSMIInterface", dsmi)

    instance._resolve_device_count()

    assert instance.switches.device_count == worker_slots
    assert not dsmi.called
