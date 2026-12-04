# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""framework_api worker 图模式执行顺序 pin：static → dynamic → aclgraph。

torch_npu 内 npugraph_ex（--aclgraph）与 torchair（-c/-d）各有一份以
hasattr(torch.ops.npu_define, "broadcast") 为守卫的 hcom_broadcast.py，而 torchair 的
hcom_allgather.py 无条件导入 op_broadcast。aclgraph 若先于 cst/dyn 执行，npugraph_ex
先注册 broadcast，torchair 随后导入失败，cst/dyn 落 GRAPH_EXEC_FAILURE。本文件用桩
adapter 记录各执行模式的调用顺序防回归。
"""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from ttk.core_modules.common.dump import DumpConfig
from ttk.core_modules.framework_api import worker as e2e_worker
from ttk.core_modules.framework_api.testcase import TestcaseE2e
from ttk.switches import SWITCHES, get_global_storage, set_global_storage

_PHASE_OF = {"static": "OnGraphCst", "dynamic": "OnGraphDyn", "aclgraph": "OnGraphAclgraph"}


def _graph_phases(stages):
    """取出图模式执行阶段（剔除 OnGraphComparison 等比对阶段），保持先后顺序。"""
    return [stage for stage in stages if stage in _PHASE_OF.values()]


@pytest.fixture(autouse=True)
def _restore_global_storage():
    prev = get_global_storage()
    yield
    set_global_storage(prev)


class _RecordingAdapter:
    """记录各执行模式调用顺序的桩 adapter。"""

    framework = "torch"

    def __init__(self):
        self.calls = []

    def load_api(self, _api_name):
        return (lambda *args, **kwargs: None), False

    def is_inplace(self, _resolved, _is_tensor_method):
        return False

    def run_eager(self, *_args, **_kwargs):
        self.calls.append("eager")
        return [np.array([3.0, 4.0], np.float32)], None, None

    def run_graph(self, *_args, dynamic=False, is_aclgraph=False, **_kwargs):
        if is_aclgraph:
            mode = "aclgraph"
        elif dynamic:
            mode = "dynamic"
        else:
            mode = "static"
        self.calls.append(mode)
        return [np.array([3.0, 4.0], np.float32)], None, None, None

    def setup_device_state(self, _backend, _testcase, _process_ctx):
        return None


def _case():
    case = TestcaseE2e()
    case.testcase_name = "graph_leg_order"
    case.api_name = "torch.add"
    case.tensor_view_shapes = ((2,), (2,))
    case.tensor_dtypes = ("float32", "float32")
    case.tensor_formats = ("ND", "ND")
    case.tensor_storage_shapes = ((2,), (2,))
    case.tensor_view_offsets = (0, 0)
    case.tensor_view_strides = ((1,), (1,))
    case.output_tensor_indexes = (1,)
    case.inplace_input_indexes = ()
    case.attributes = {}
    case.input_data_ranges = ((-1, 1), (-1, 1))
    case.golden_api = ""
    case._tensor_list_dist = (0, 0)
    case._pure_output_indexes = [1]
    case._param_plan_cache = object()  # 跳过签名解析（非本测试焦点）
    return case


def _switches(cst, dyn, aclgraph, eager=True):
    sw = SWITCHES()
    sw.dump_config = DumpConfig()
    sw.no_prof = False
    sw.manual_data_dirs = ()
    sw.eager_enabled = eager
    sw.cst_switches.enabled = cst
    sw.dyn_switches.enabled = dyn
    sw.aclgraph_enabled = aclgraph
    return sw


def _run(monkeypatch, switches):
    """跑完整 worker 入口，返回 (adapter 调用序列, 上报的阶段序列, 结果)。"""
    adapter = _RecordingAdapter()
    stages = []
    inputs = [np.ones(2, np.float32), np.zeros(2, np.float32)]
    golden = [np.array([3.0, 4.0], np.float32)]
    backend = SimpleNamespace(
        device_type=lambda: "cpu",
        has_device=lambda: False,
        is_npu=lambda: False,
        set_device=lambda *_: None,
        inputs_from_numpy=lambda tc, ri: ri,
        supports_graph_mode=lambda: True,
    )
    process_ctx = SimpleNamespace(
        notify_status=stages.append,
        change_name=lambda *_: None,
        storage={"framework_api_backend": backend},
    )

    def generate(testcase, *_args, **_kwargs):
        testcase.np_storages = list(inputs)
        return list(inputs)

    def evaluate_eager(_testcase, _raw_inputs, _nps, _golden_nps, _switches, perf, return_struct, *_rest):
        return_struct.construct("1.0", "PASS", perf)

    def evaluate_graph(_testcase, _raw_inputs, _nps, _golden_nps, _switches, return_struct, _mode, *_rest, **_kwargs):
        return_struct.construct("1.0", "PASS", None)

    monkeypatch.setattr(e2e_worker, "process_context", lambda: process_ctx)
    monkeypatch.setattr(e2e_worker, "gate_host_memory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(e2e_worker, "build_single_log_dir", lambda *_args, **_kwargs: "unused")
    monkeypatch.setattr(e2e_worker, "default_logging_config", lambda **_kwargs: None)
    monkeypatch.setattr(e2e_worker, "generate_inputs", generate)
    monkeypatch.setattr(e2e_worker, "adapter_for_testcase", lambda *_: adapter)
    monkeypatch.setattr(e2e_worker, "DeviceLock", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(e2e_worker, "_profiling_print", lambda *_: None)
    monkeypatch.setattr(e2e_worker, "_profiling_end_print", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(e2e_worker, "dump_inputs", lambda *_, **__: None)
    monkeypatch.setattr(e2e_worker, "dump_goldens", lambda *_, **__: None)
    monkeypatch.setattr(e2e_worker, "dump_outputs", lambda *_, **__: None)
    monkeypatch.setattr(e2e_worker, "_generate_golden", lambda *_args, **_kwargs: list(golden))
    monkeypatch.setattr(e2e_worker, "evaluate_eager_precision", evaluate_eager)
    monkeypatch.setattr(e2e_worker, "evaluate_graph_precision", evaluate_graph)

    set_global_storage(switches)
    ret = e2e_worker.run(_case(), {}, {}, 0)
    return adapter.calls, stages, ret


@pytest.mark.parametrize(
    ("cst", "dyn", "aclgraph"),
    [
        (False, False, False),
        (False, False, True),
        (False, True, False),
        (False, True, True),
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_graph_modes_run_in_fixed_order(monkeypatch, cst, dyn, aclgraph):
    """开启的图模式按 static → dynamic → aclgraph 依次执行，eager 仍在最前，未开启的跳过。"""
    calls, stages, ret = _run(monkeypatch, _switches(cst, dyn, aclgraph))

    expected = [mode for mode, enabled in (("static", cst), ("dynamic", dyn), ("aclgraph", aclgraph)) if enabled]
    assert calls == ["eager", *expected]
    assert _graph_phases(stages) == [_PHASE_OF[mode] for mode in expected]
    assert ret.precision_status == "PASS"


def test_aclgraph_runs_after_torchair_without_eager(monkeypatch):
    """--eager=false 不改变图模式之间的先后：aclgraph 仍在 cst/dyn 之后。"""
    calls, stages, _ret = _run(monkeypatch, _switches(True, True, True, eager=False))

    assert calls == ["static", "dynamic", "aclgraph"]
    assert _graph_phases(stages) == ["OnGraphCst", "OnGraphDyn", "OnGraphAclgraph"]
