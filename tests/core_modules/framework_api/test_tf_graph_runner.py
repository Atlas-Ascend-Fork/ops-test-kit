# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""tf graph_runner 两阶段 mutable 执行时序看护。

无输出有状态算子的回读取变量当前值：Phase 2（profiling 窗口内不复位）会在
Phase 1 结果之上继续累积状态，因此比对结果必须在 Phase 1 末尾定格。修复前
result_nps 在 Phase 2 之后才回读，读到 init + (run_count+1)·delta，与 golden
（init + delta）比对必误报。conftest 的 _framework_preload shim 已保证本进程
内 tensorflow 可用（RTLD_DEEPBIND）。"""

from types import SimpleNamespace

import numpy as np
import pytest

# 整模块跳过：本文件的用例在 pytest 主进程内直接建/用 tf.Variable 与 tf.constant，
# runner 镜像的 TF 运行时在这些路径上 SIGSEGV
# (constant_op.convert_to_eager_tensor <- resource_variable_ops.assign)，会把整个
# ut.sh 进程打崩（跨 PR 复现，非本仓代码问题）。子进程隔离（其它 TF 用例的做法）
# 不适用于本文件：用例直接 monkeypatch 本进程模块状态。
# 镜像修复后删除下面这一行即可恢复。
pytest.skip("runner image TF runtime SIGSEGV on tf.Variable/tf.constant", allow_module_level=True)

tf = pytest.importorskip("tensorflow")

from ttk.core_modules.framework_api.tf.graph_runner import execute_tf_graph  # noqa: E402


class _FakeBackend:
    tf_device_type = "CPU"

    def is_npu(self):
        return False

    def to_device(self, t, dev_id, preserve_stride=True):
        return t

    def needs_numpy_fallback(self, testcase):
        return False

    def result_to_numpy(self, result, copy=False):
        if result is None:
            return [None]
        results = result if isinstance(result, (tuple, list)) else [result]
        return [r.numpy() if hasattr(r, "numpy") else np.asarray(r) for r in results]

    def synchronize(self, dev_id):
        pass


class _FakeProfiler:
    def __init__(self):
        self.windows = 0

    def __enter__(self):
        self.windows += 1
        return self

    def __exit__(self, *exc):
        return False

    def result(self, run_count):
        return f"perf:{run_count}"


class _FakePlan:
    """空参数计划：无 overload_params，走无签名自动 trace 路径。"""

    overload_params = ()

    def build_args(self, tensors):
        return list(tensors), {}, None


class _FakeTensorListPlan:
    """AddN 参数计划：inputs 为 TensorList（kw-only）；tensor_param_bindings
    返回值与真 ParamPlan 同构（参数名 → [(槽位, 容器, 键, is_vararg)]）。"""

    def __init__(self):
        from ttk.core_modules.framework_api.api_model import ParamInfo

        self.overload_params = [
            ParamInfo(name="inputs", type="list of Tensors", is_keyword_only=True),
            ParamInfo(name="name", type="str", is_keyword_only=True),
        ]

    def build_args(self, tensors):
        return [], {"inputs": tensors[0]}, None

    def tensor_param_bindings(self, nested_tensors):
        return {"inputs": [(0, "kwargs", "inputs", False)]}


def _switches(tmp_path, run_time=3):
    return SimpleNamespace(
        task_profiling=True,
        run_time=run_time,
        warmup=False,
        root_path=str(tmp_path),
        plugin_path=None,
    )


def test_no_output_mutable_readback_pinned_to_phase1(tmp_path, monkeypatch):
    """核心看护：Phase 2 照跑（计时窗口不可省），但 result_nps 必须定格在
    Phase 1 末尾（恰一次复位后执行的结果），不被窗口内累积状态污染。"""
    import ttk.core_modules.common.profiler as prof_mod
    import ttk.core_modules.framework_api.tf.param_extractor as pex

    calls = {"n": 0}

    def fake_stateful_op(var):
        calls["n"] += 1
        var.assign_add(1.0)

    def fake_collect(api_name, args=None, kwargs=None):
        return [v for v in (args or ()) if isinstance(v, tf.Variable)]

    profiler = _FakeProfiler()
    monkeypatch.setattr(pex, "collect_mutable_variables", fake_collect)
    monkeypatch.setattr(prof_mod, "get_profiler", lambda *a, **k: profiler)

    var = tf.Variable(0.0)
    tc = SimpleNamespace(
        api_name="tf.raw_ops.FakeStateful",
        testcase_name="case_stateful",
        tensors=[var],
        flat_tensors=[var],
        tensor_list_dist=(),
        flat_tensor_view_shapes=(),
        flat_tensor_dtypes=(),
        const_input_indexes=set(),
        dyn_input_slot_indexes=(),
    )
    raw_inputs = [np.zeros((), dtype=np.float32)]

    result_nps, perf, det_status, _err = execute_tf_graph(
        tc,
        _FakeBackend(),
        0,
        _switches(tmp_path),
        _FakePlan(),
        fake_stateful_op,
        False,
        False,
        raw_inputs,
        dynamic=False,
        deterministic_level=0,
    )

    # 恰一次 trace（assign_add 图执行 6 次：3 正确性 + 3 计时），变量累积到 4.0
    assert calls["n"] == 1
    assert var.numpy() == 4.0
    # 但比对结果必须是恰一次执行后的 1.0（修复前此处读到 4.0）
    assert result_nps == [1.0]
    assert perf == "perf:3"
    assert det_status is None
    assert profiler.windows == 1


def test_output_bearing_result_from_last_run(tmp_path, monkeypatch):
    """有返回值 API（无 mutable 位）走单阶段路径，结果取末轮返回值。"""
    import ttk.core_modules.common.profiler as prof_mod

    counter = tf.Variable(0)

    def fake_op(x):
        counter.assign_add(1)
        return x * 2

    profiler = _FakeProfiler()
    monkeypatch.setattr(prof_mod, "get_profiler", lambda *a, **k: profiler)

    tc = SimpleNamespace(
        api_name="tf.fake.Scale",
        testcase_name="case_scale",
        tensors=None,
        tensor_list_dist=(),
        flat_tensor_view_shapes=(),
        flat_tensor_dtypes=(),
        const_input_indexes=set(),
        dyn_input_slot_indexes=(),
    )
    raw_inputs = [np.ones(3, dtype=np.float32)]

    result_nps, perf, det_status, _err = execute_tf_graph(
        tc,
        _FakeBackend(),
        0,
        _switches(tmp_path),
        _FakePlan(),
        fake_op,
        False,
        False,
        raw_inputs,
        dynamic=False,
        deterministic_level=0,
    )

    # 图执行 3 次（闭包计数变量被 capture，随每次调用累积）
    assert counter.numpy() == 3
    assert result_nps[0].tolist() == [2.0, 2.0, 2.0]
    assert perf == "perf:3"
    assert det_status is None
    assert profiler.windows == 1


def test_unmappable_dtype_fails_leg(tmp_path, monkeypatch):
    """dtype 无法映射 tf.dtype 时必须显式失败（[] 返回），
    不得静默降级为无签名自动 trace（静态模式语义变动态、对外仍报 static）。"""
    import ttk.core_modules.common.profiler as prof_mod

    def fake_op(x):
        return x

    profiler = _FakeProfiler()
    monkeypatch.setattr(prof_mod, "get_profiler", lambda *a, **k: profiler)

    tc = SimpleNamespace(
        api_name="tf.fake.Scale",
        testcase_name="case_bogus_dtype",
        tensors=None,
        tensor_list_dist=(),
        flat_tensor_view_shapes=((3,),),
        flat_tensor_dtypes=("not_a_dtype",),
        const_input_indexes=set(),
        dyn_input_slot_indexes=(),
    )
    raw_inputs = [np.ones(3, dtype=np.float32)]

    result_nps, perf, det_status, _err = execute_tf_graph(
        tc,
        _FakeBackend(),
        0,
        _switches(tmp_path),
        _FakePlan(),
        fake_op,
        False,
        False,
        raw_inputs,
        dynamic=False,
        deterministic_level=0,
    )

    assert (result_nps, perf, det_status) == ([], None, None)
    assert _err is not None
    assert "TF graph static execution failed" in _err
    assert "not_a_dtype" in _err
    assert profiler.windows == 0


# ── TensorList 参数图模式绑定 ─────────────────────────────────────


def _run_tf_graph(tmp_path, monkeypatch, tc, plan, api_func, raw_inputs, dynamic=False):
    import ttk.core_modules.common.profiler as prof_mod

    profiler = _FakeProfiler()
    monkeypatch.setattr(prof_mod, "get_profiler", lambda *a, **k: profiler)
    return execute_tf_graph(
        tc,
        _FakeBackend(),
        0,
        _switches(tmp_path),
        plan,
        api_func,
        False,
        False,
        raw_inputs,
        dynamic=dynamic,
        deterministic_level=0,
    )


def _addn_tc(**extra):
    return SimpleNamespace(
        api_name="tf.raw_ops.AddN",
        testcase_name="case_addn_list",
        tensors=None,
        tensor_list_dist=(2,),
        flat_tensor_view_shapes=((2, 3), (2, 3)),
        flat_tensor_dtypes=("float32", "float32"),
        const_input_indexes=set(),
        dyn_input_slot_indexes=(),
        inplace_input_indexes=(),
        **extra,
    )


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_tensorlist_param_binds_group(tmp_path, monkeypatch, dynamic):
    """TensorList 参数（inputs 为 N*T 列表输入）经嵌套 input_signature 组回
    list 绑定，不得按签名下标 1:1 对位（inputs 只收到第一个张量）。"""

    def fake_addn(inputs, name=None):
        assert isinstance(inputs, list), "inputs 必须以 list 形态到达算子"
        assert len(inputs) == 2
        return tf.add_n(inputs)

    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.full((2, 3), 10.0, dtype=np.float32)
    result_nps, perf, det_status, err = _run_tf_graph(
        tmp_path, monkeypatch, _addn_tc(), _FakeTensorListPlan(), fake_addn, [a, b], dynamic=dynamic
    )

    assert err is None, err
    np.testing.assert_array_equal(result_nps[0], a + b)
    assert perf == "perf:3"
    assert det_status is None


def test_tensorlist_group_with_baked_member(tmp_path, monkeypatch):
    """TensorList 组内 const 成员不进签名（GE Const 语义）：按成员序与 traced
    成员重组回完整 list（flat 0 走闭包烘焙，flat 1 走签名 trace）。"""

    def fake_addn(inputs, name=None):
        assert isinstance(inputs, list)
        assert len(inputs) == 2
        return tf.add_n(inputs)

    tc = _addn_tc(const_input_indexes={0})
    a = np.full((2, 3), 1.0, dtype=np.float32)
    b = np.full((2, 3), 10.0, dtype=np.float32)
    result_nps, _perf, _det, err = _run_tf_graph(tmp_path, monkeypatch, tc, _FakeTensorListPlan(), fake_addn, [a, b])

    assert err is None, err
    np.testing.assert_array_equal(result_nps[0], a + b)


class TestBuildInputSignature:
    """complex32 → fp16 + 尾维 [2] lanes 签名（与 eager 喂入形态一致）。"""

    @staticmethod
    def _testcase(shapes, dtypes, api_name="tf.raw_ops.FakeBin", inplace_input_indexes=()):
        return SimpleNamespace(
            flat_tensor_view_shapes=shapes,
            flat_tensor_dtypes=dtypes,
            const_input_indexes=set(),
            tensor_list_dist=(),
            api_name=api_name,
            inplace_input_indexes=inplace_input_indexes,
        )

    @pytest.mark.parametrize(
        ("dtype", "dynamic", "expected"),
        [
            pytest.param("complex32", False, (2, 3, 2), id="static"),
            pytest.param("complex32", True, (None, None, 2), id="dynamic"),
            pytest.param("c32", False, (2, 3, 2), id="alias"),
        ],
    )
    def test_complex32_maps_to_fp16_lanes(self, dtype, dynamic, expected):
        from ttk.core_modules.framework_api.tf.graph_runner import _build_input_signature

        sig, sig_idx = _build_input_signature(self._testcase(((2, 3),), (dtype,)), dynamic=dynamic)
        assert sig_idx == [0]
        assert sig[0].shape == expected
        assert sig[0].dtype == tf.float16

    def test_native_dtype_unchanged(self):
        from ttk.core_modules.framework_api.tf.graph_runner import _build_input_signature

        sig, _ = _build_input_signature(self._testcase(((2, 3), (1,)), ("float32", "int32")), dynamic=False)
        assert sig[0].shape == (2, 3)
        assert sig[0].dtype == tf.float32
        assert sig[1].shape == (1,)
        assert sig[1].dtype == tf.int32

    @pytest.mark.parametrize(
        ("api_name", "indexes"),
        [
            pytest.param("tf.raw_ops.InplaceAdd", (), id="registry"),
            pytest.param("tf.raw_ops.FakeBin", (0,), id="declared"),
        ],
    )
    def test_mutable_slot_excluded_from_signature(self, api_name, indexes):
        """被写槽（kernel 别名写注册表 / CSV 声明）挤出 input_signature，
        经闭包捕获 Variable，配合 mutable_backups 逐轮复位。"""
        from ttk.core_modules.framework_api.tf.graph_runner import _build_input_signature

        sig, sig_idx = _build_input_signature(
            self._testcase(
                ((8, 4), (1,), (1, 4)),
                ("uint8", "int32", "uint8"),
                api_name=api_name,
                inplace_input_indexes=indexes,
            ),
            dynamic=False,
        )
        assert sig_idx == [1, 2]
        assert len(sig) == 2
