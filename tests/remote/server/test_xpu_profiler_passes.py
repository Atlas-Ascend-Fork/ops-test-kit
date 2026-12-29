# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""xpu_profiler 双 pass 契约测试（server 同源消费面）。

- torch_xpu_profiler_pass：prepare/call 次数 = wait+warmup+runtime、outputs
  透传、CPU-only 下 device_us=0、未知名 activity → RuntimeError（config error
  语义）
- _sum_annotated_device_us：只汇总标注子树下的设备内核，标注缺失返回 None
- tf_xpu_profiler_pass：invoke 次数 = 2 warmup + runtime、返回形状
- _is_device_kernel：容器 span / CPU 算子 / cuda API 事件三种身份剔除
"""

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_is_device_kernel_filters_host_spans():
    """key_averages 拍平后同一段 device 时间以三种身份出现；只保留真实内核条目。"""
    from ttk.core_modules.common.profiler.torch_profiler import _is_device_kernel

    assert _is_device_kernel(SimpleNamespace(key="void elementwise_kernel<void>(int)"))
    assert not _is_device_kernel(SimpleNamespace(key="ProfilerStep#5"))  # schedule 容器 span
    assert not _is_device_kernel(SimpleNamespace(key="aten::add"))  # CPU 侧算子视角
    assert not _is_device_kernel(SimpleNamespace(key="cudaLaunchKernel"))  # host API 事件


def test_torch_xpu_profiler_pass_smoke_cpu(caplog):
    from ttk.remote.server.xpu_profiler import torch_xpu_profiler_pass

    prepared = []
    called = []

    def prepare():
        prepared.append(1)
        return "inst"

    def call(inst):
        called.append(inst)
        return "out"

    with caplog.at_level(logging.WARNING):
        outputs, device_us = torch_xpu_profiler_pass(prepare, call, runtime=3, device="cuda", activities_cfg=["CPU"])
    assert outputs == "out"
    assert len(prepared) == 5  # wait(1) + warmup(1) + active(3)
    assert len(called) == 5
    assert device_us == 0.0  # CPU-only: no device kernel events
    assert "call-phase annotation" not in caplog.text  # 标注命中，未走整轮回退


def test_torch_xpu_profiler_pass_unknown_activity_raises():
    """配置错误（未知 activity）经共享 resolve_activities raise ValueError——
    server config error → 500，非 NA degrade。"""
    from ttk.remote.server.xpu_profiler import torch_xpu_profiler_pass

    with pytest.raises(ValueError, match="unknown ProfilerActivity 'WARP'"):
        torch_xpu_profiler_pass(lambda: None, lambda _inst: None, runtime=1, device="cuda", activities_cfg=["WARP"])


def test_sum_annotated_device_us_sums_only_annotated_subtree():
    """只汇总目标标注子树下的设备内核；标注外与其他标注不计入。"""
    from ttk.remote.server.xpu_profiler import _CALL_PHASE_ANNOTATION, _sum_annotated_device_us

    def kernel(duration):
        return SimpleNamespace(duration=duration)

    annotated = SimpleNamespace(
        is_user_annotation=True,
        key=_CALL_PHASE_ANNOTATION,
        kernels=[],
        cpu_children=[
            SimpleNamespace(
                is_user_annotation=False, key="aten::add", kernels=[kernel(2.0), kernel(3.0)], cpu_children=[]
            ),
            SimpleNamespace(
                is_user_annotation=False,
                key="aten::mul",
                kernels=[kernel(1.5)],
                cpu_children=[
                    SimpleNamespace(is_user_annotation=False, key="aten::copy_", kernels=[kernel(0.5)], cpu_children=[])
                ],
            ),
        ],
    )
    outside = SimpleNamespace(is_user_annotation=False, key="aten::ones", kernels=[kernel(99.0)], cpu_children=[])
    other = SimpleNamespace(is_user_annotation=True, key="user_annotation", kernels=[kernel(7.0)], cpu_children=[])

    assert _sum_annotated_device_us([outside, annotated, other], _CALL_PHASE_ANNOTATION) == 7.0
    assert _sum_annotated_device_us([outside], _CALL_PHASE_ANNOTATION) is None


def test_sum_annotated_device_us_multiple_annotations():
    """多轮 active 的标注逐轮累加（调用方再除以 runtime 得每轮均值）。"""
    from ttk.remote.server.xpu_profiler import _CALL_PHASE_ANNOTATION, _sum_annotated_device_us

    def annotation(duration):
        return SimpleNamespace(
            is_user_annotation=True,
            key=_CALL_PHASE_ANNOTATION,
            kernels=[SimpleNamespace(duration=duration)],
            cpu_children=[],
        )

    events = [annotation(1.0), annotation(2.5), annotation(0.5)]
    assert _sum_annotated_device_us(events, _CALL_PHASE_ANNOTATION) == 4.0


def test_sum_annotated_device_us_real_profiler_cpu():
    """真实 profiler 事件树：标注可见且可遍历（CPU 无设备内核，汇总为 0）。"""
    import torch.profiler as prof

    from ttk.remote.server.xpu_profiler import _CALL_PHASE_ANNOTATION, _sum_annotated_device_us

    schedule = prof.schedule(wait=1, warmup=1, active=2, repeat=1)
    with prof.profile(activities=[prof.ProfilerActivity.CPU], schedule=schedule) as p:
        for _ in range(4):
            with prof.record_function(_CALL_PHASE_ANNOTATION):
                torch.ones(2) + 1
            p.step()
    assert _sum_annotated_device_us(p.events(), _CALL_PHASE_ANNOTATION) == 0.0


def test_tf_xpu_profiler_pass_smoke_cpu():
    """子进程隔离运行：本仓 pytest 进程会加载 torch_npu，与 TF profiler 同进程
    共存会段错误（test_kernel_xpu_e2e.py 的 TF 检查同样走子进程）。"""
    import subprocess
    import sys

    # 探针跟着用例真正用到的 API 走：镜像里 import 正常、建张量才 SIGSEGV
    probe = subprocess.run(
        [sys.executable, "-c", "import tensorflow as tf; tf.constant(1.0)"],
        capture_output=True,
        timeout=300,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("tensorflow runtime unusable")

    script = """
import tensorflow as tf
from ttk.remote.server.xpu_profiler import tf_xpu_profiler_pass
calls = []
def invoke():
    calls.append(1)
    return tf.constant(1.0) + 1.0
outputs, device_us = tf_xpu_profiler_pass(invoke, runtime=2)
assert outputs is not None
assert len(calls) == 4, len(calls)  # 2 warmup（丢弃）+ 2 profiled
assert device_us >= 0.0
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=_REPO_ROOT,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr[-2000:]}"


@pytest.mark.parametrize(
    ("available", "expected_calls"),
    [
        ("tensorflow.core.profiler.protobuf", ["tensorflow.core.profiler.protobuf"]),
        (
            "tensorflow.tsl.profiler.protobuf",
            ["tensorflow.core.profiler.protobuf", "tensorflow.tsl.profiler.protobuf"],
        ),
        (None, ["tensorflow.core.profiler.protobuf", "tensorflow.tsl.profiler.protobuf"]),
    ],
    ids=["legacy", "tf221_tsl_fallback", "both_missing"],
)
def test_load_xplane_pb2_import_layouts(monkeypatch, available, expected_calls):
    """旧路径优先；TF 2.21 的 TSL 路径兜底；两者均缺失时保留 NA 语义。"""
    import builtins

    from ttk.remote.server import xpu_profiler

    expected = object()
    real_import = builtins.__import__
    paths = {"tensorflow.core.profiler.protobuf", "tensorflow.tsl.profiler.protobuf"}
    calls = []

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in paths:
            calls.append(name)
            if name == available:
                return SimpleNamespace(xplane_pb2=expected)
            raise ImportError(f"No module named {name!r}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    actual = xpu_profiler._load_xplane_pb2()

    assert calls == expected_calls
    if available is None:
        assert actual is None
    else:
        assert actual is expected
