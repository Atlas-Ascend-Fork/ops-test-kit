# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""KernelExecutor 向 MsProfiler 传递 SoC 版本的契约测试。"""

from types import SimpleNamespace

import pytest

from ttk.core_modules.common.profiler import TtkMsProfType
from ttk.core_modules.kernel import execute as execute_mod
from ttk.core_modules.kernel.execute import KernelExecutor


class _DeviceStub:
    device_id = 0

    def is_model(self):
        return False

    def clear_l0(self, _switches):
        pass

    def clear_ub(self, _switches):
        pass

    def clear_l1(self, _switches):
        pass

    def synchronize_with_stream(self, _stream, timeout=None):
        pass

    def handle_stream_sync_exception(self, _code):
        return "OK"


class _ProfilerStub:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def step(self):
        pass

    def report_op_dfx(self, _op_dfx):
        pass


@pytest.mark.parametrize(
    ("short_soc_version", "expected"),
    [
        pytest.param("Ascend960", "Ascend960", id="short-soc"),
        pytest.param(None, None, id="missing-short-soc"),
    ],
)
def test_kernel_executor_passes_short_soc_version_without_dev_plat_fallback(
    monkeypatch, tmp_path, short_soc_version, expected
):
    switches = SimpleNamespace(
        short_soc_version=short_soc_version,
        dev_plat="Ascend960DT_9571",
        run_timeout=0,
        reuse_hbm=False,
        task_profiling=False,
        deterministic_level=0,
    )
    executor = KernelExecutor.__new__(KernelExecutor)
    executor._switches = switches
    executor._device = _DeviceStub()
    executor._param = SimpleNamespace(
        kernel_name="kernel",
        block_dim=1,
        kernel_json_info=SimpleNamespace(core_type="AiCore", task_ration=(1, 0)),
    )
    executor._prof_type = TtkMsProfType.OP
    executor._prof_result_path = str(tmp_path)
    executor._run_time = 1
    executor._alloc_device_memory = lambda _repeat_idx: None
    executor._kernel_assert_setup = lambda: None
    executor._launch_kernel = lambda _stream: None
    executor._print_dump_workspace = lambda: None
    executor._copy_output_from_hbm = lambda: ["NO_OUTPUT"]
    executor._check_output_out_of_bounds = lambda: "PASS"
    executor._free_device_memory = lambda: None

    captured = {}

    def _profiler_factory(*args, **kwargs):
        captured.update(kwargs)
        return _ProfilerStub()

    monkeypatch.setattr(execute_mod, "MsProfiler", _profiler_factory)

    executor._rts_kernel_sequence_v2()

    assert captured["short_soc_version"] == expected
