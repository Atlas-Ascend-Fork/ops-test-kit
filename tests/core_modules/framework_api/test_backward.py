#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
TTK backward 专项测试：后缀协议 / 带参拒绝 / 梯度 dtype 锚点 / CPU golden 链。
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _make_case(api_name, **kw):
    from ttk.core_modules.framework_api.testcase import TestcaseE2e

    case = TestcaseE2e()
    case.testcase_name = kw.pop("testcase_name", "bw_t")
    case.api_name = api_name
    case.tensor_view_shapes = kw.pop("tensor_view_shapes", ((2, 3), (2, 3)))
    case.tensor_dtypes = kw.pop("tensor_dtypes", ("float32", "float32"))
    for k, v in kw.items():
        setattr(case, k, v)
    case.validate()
    return case


class TestResultToNumpyFlatBackwardGate:
    """_result_to_numpy 的元组启发式必须带 backward 门控：原生返回
    (Tensor, list[Tensor]) 的 API 不得被误拆（list 项走 np.array 堆叠语义）。"""

    class _KeepListBackend:
        """模拟 base.result_to_numpy 语义：list 项 np.array 堆叠、不递归展开。"""

        @staticmethod
        def result_to_numpy(result, copy=False):
            if result is None:
                return [None]
            results = result if isinstance(result, (tuple, list)) else [result]
            out = []
            for r in results:
                out.append(r.numpy() if hasattr(r, "numpy") else np.asarray(r))
            return out

    def test_native_tuple_list_not_split_without_backward(self):
        from ttk.core_modules.framework_api.utils import _result_to_numpy

        t0, t1, t2 = torch.ones(2), torch.full((2,), 2.0), torch.full((2,), 3.0)
        result = (t0, [t1, t2])  # API 原生返回形态
        nps = _result_to_numpy(self._KeepListBackend(), result)
        assert len(nps) == 2
        assert nps[1].shape == (2, 2)  # list 项整体堆叠，非逐项展开

    def test_backward_wrapper_split_with_gate(self):
        from ttk.core_modules.framework_api.utils import _result_to_numpy

        t0, t1, t2 = torch.ones(2), torch.full((2,), 2.0), torch.full((2,), 3.0)
        result = (t0, [t1, t2])  # backward 包装 (forward, grads) 同形态
        nps = _result_to_numpy(self._KeepListBackend(), result, backward=True)
        assert len(nps) == 3
        assert nps[1].tolist() == [2.0, 2.0]
        assert nps[2].tolist() == [3.0, 3.0]


class TestBackwardSuffixProtocol:
    @pytest.mark.parametrize(
        ("api_name", "backward_mode"),
        [("torch.add.backward", True), ("torch.add", False)],
        ids=["plain-suffix-stripped", "no-suffix-untouched"],
    )
    def test_backward_suffix_detection(self, api_name, backward_mode):
        case = _make_case(api_name)
        assert case.backward_mode is backward_mode
        assert case.api_name == "torch.add"

    @pytest.mark.parametrize(
        ("api_name", "reason_fragment"),
        [
            ("torch.add.backward(grad_tensors=...)", "parameterized"),
            (".backward", "unsupported backward suffix"),
            ("torch..backward", "unsupported backward suffix"),
        ],
        ids=["parameterized-suffix-rejected", "empty-forward-rejected", "trailing-dot-forward-rejected"],
    )
    def test_invalid_backward_api_name_rejected(self, api_name, reason_fragment):
        case = _make_case(api_name)
        assert case.is_valid is False
        assert reason_fragment in case.fail_reason


class TestBackwardDtypeAnchor:
    def _ext(self, dtypes=("float32", "float32")):
        from ttk.core_modules.framework_api.compare import _extend_backward_dtypes

        case = _make_case("torch.add.backward", tensor_dtypes=dtypes)
        return _extend_backward_dtypes(case, ("float32",))

    def test_appends_grad_dtypes_for_floating_inputs(self):
        assert self._ext() == ("float32", "float32", "float32")

    def test_mixed_dtypes_only_floating_grads(self):
        assert self._ext(("float32", "int64")) == ("float32", "float32")

    def test_complex_grad_dtypes_keep_input_order(self):
        assert self._ext(("complex64", "float32")) == ("float32", "complex64", "float32")
        assert self._ext(("int64", "complex128")) == ("float32", "complex128")

    def test_noop_without_backward_mode(self):
        from ttk.core_modules.framework_api.compare import _extend_backward_dtypes

        case = _make_case("torch.add")
        assert _extend_backward_dtypes(case, ("float32",)) == ("float32",)


class TestTensorListBackward:
    @pytest.mark.parametrize("container", [list, tuple])
    def test_prepare_and_collect_in_input_order(self, container):
        from ttk.core_modules.framework_api.torch import TorchAdapter

        adapter = TorchAdapter()
        a, b = torch.ones(2, 3), torch.ones(4, 3)
        index = torch.arange(3)
        tensors = container([a, b])
        args = [tensors, None, index]
        adapter.eager_prepare_backward(None, args)
        assert a.requires_grad
        assert b.requires_grad
        assert not index.requires_grad
        result = torch.cat(args[0]) * torch.arange(6, dtype=a.dtype).view(6, 1)
        grads = adapter.eager_backward(None, result, args)
        assert len(grads) == 2
        torch.testing.assert_close(grads[0], torch.arange(2, dtype=a.dtype).view(2, 1).expand_as(a))
        torch.testing.assert_close(grads[1], torch.arange(2, 6, dtype=b.dtype).view(4, 1).expand_as(b))

    def test_tensorlist_plugin_gradients(self):
        from ttk.core_modules.framework_api.golden import _call_plugin_with_plan

        case = _make_case(
            "torch.cat.backward",
            tensor_view_shapes=(((2, 3), (4, 3)),),
            tensor_dtypes=("float32",),
            attributes={"dim": 0},
        )
        case.tensors = [[torch.ones(2, 3), torch.ones(4, 3)]]

        def golden(tensors, dim):
            return torch.cat(tensors, dim=dim) * 2

        class Cat:
            def __call__(self, tensors, dim):
                return golden(tensors, dim)

        def explicit(tensors, dim):
            return (golden(tensors, dim), *(torch.full_like(t, 2) for t in tensors))

        for plugin in (golden, Cat, explicit):
            arrays = _call_plugin_with_plan(case, plugin)
            assert [a.shape for a in arrays] == [(6, 3), (2, 3), (4, 3)]
            for grad in arrays[1:]:
                np.testing.assert_array_equal(grad, np.full_like(grad, 2))
            assert not any(t.requires_grad for t in case.tensors[0])

    def test_golden_includes_each_input_gradient(self):
        from ttk.core_modules.framework_api.golden import _exec_and_convert

        tensors = [torch.ones(2, 3), torch.ones(4, 3)]
        arrays = _exec_and_convert("torch.cat", [tensors], {"dim": 0}, backward_mode=True)
        assert [a.shape for a in arrays] == [(6, 3), (2, 3), (4, 3)]
        for grad in arrays[1:]:
            np.testing.assert_array_equal(grad, np.ones_like(grad))


class TestBackwardExecutionHelpers:
    def test_complex_abs_backward(self):
        from ttk.core_modules.framework_api.torch.eager_runner import enable_requires_grad, run_backward

        x = torch.tensor([3 + 4j, 0j, -4 + 3j])
        enable_requires_grad(None, [x])
        grads = run_backward(None, x.abs(), [x])
        assert len(grads) == 1
        torch.testing.assert_close(grads[0], torch.tensor([0.6 + 0.8j, 0j, -0.8 + 0.6j]))

    def test_enable_requires_grad_skips_integers(self):
        from ttk.core_modules.framework_api.torch.eager_runner import enable_requires_grad as _enable_requires_grad

        a = torch.randn(2, 3)
        b = torch.randn(2, 3, requires_grad=True)
        i = torch.ones(2, 3, dtype=torch.int64)
        _enable_requires_grad(None, [a, b, i, "x", None])
        assert a.requires_grad
        assert b.requires_grad
        assert not i.requires_grad

    def test_run_backward_non_scalar_output(self):
        from ttk.core_modules.framework_api.torch.eager_runner import run_backward as _run_backward

        a = torch.randn(2, 3, requires_grad=True)
        b = torch.randn(2, 3, requires_grad=True)
        out = torch.add(a, b)
        grads = _run_backward(None, out, [a, b])
        assert len(grads) == 2
        assert torch.equal(grads[0], torch.ones(2, 3))
        assert torch.equal(grads[1], torch.ones(2, 3))

    def test_run_backward_unused_input(self):
        from ttk.core_modules.framework_api.torch.eager_runner import run_backward as _run_backward

        a = torch.randn(2, 3, requires_grad=True)
        b = torch.randn(2, 3, requires_grad=True)
        out = a * 2
        grads = _run_backward(None, out, [a, b])
        assert len(grads) == 1
        assert torch.equal(grads[0], torch.full((2, 3), 2.0))

    @pytest.mark.parametrize("container", [tuple, list])
    def test_run_backward_selects_differentiable_outputs(self, container):
        from ttk.core_modules.framework_api.torch.eager_runner import run_backward

        x = torch.arange(6.0, requires_grad=True)
        out = container([x * 2, x.detach(), None, x * 3])
        grads = run_backward(None, out, [x])
        assert len(grads) == 1
        assert torch.equal(grads[0], torch.full_like(x, 5.0))
        assert run_backward(None, (x.detach(), None), [x]) is None

    @pytest.mark.parametrize("suffix", ["", ".backward"])
    def test_sort_golden_keeps_indices_and_appends_only_input_gradient(self, suffix):
        from ttk.core_modules.framework_api.golden import generate_golden

        case = _make_case("torch.sort" + suffix, tensor_view_shapes=((2, 3),), tensor_dtypes=("float32",))
        data = np.array([[3, 1, 2], [4, 6, 5]], dtype=np.float32)
        actual = generate_golden(case, [data])
        assert len(actual) == (3 if suffix else 2)
        np.testing.assert_array_equal(actual[0], np.sort(data))
        np.testing.assert_array_equal(actual[1], np.argsort(data))
        if suffix:
            np.testing.assert_array_equal(actual[2], np.ones_like(data))


@pytest.mark.parametrize("strided", [False, True])
def test_inplace_backward_uses_original_input_each_round(monkeypatch, tmp_path, strided):
    from types import SimpleNamespace

    from ttk.core_modules.common.backend.cpu_torch_backend import CpuTorchBackend
    from ttk.core_modules.framework_api import utils
    from ttk.core_modules.framework_api.adapter import get_adapter
    from ttk.core_modules.framework_api.golden import _exec_and_convert

    source = torch.tensor([[-2.0, 3.0], [1.0, -4.0]])
    if strided:
        source = source.t()
    original = source.clone()
    backend = CpuTorchBackend()
    adapter = get_adapter("torch")
    case = SimpleNamespace(api_name="torch.relu_", testcase_name="relu_inplace", backward_mode=True)
    ctx = SimpleNamespace(
        backend=backend,
        dev_id=0,
        switches=SimpleNamespace(task_profiling=False, root_path=str(tmp_path)),
        resolved=torch.relu_,
        is_tensor_method=False,
        warmup_count=1,
        run_count=2,
        deterministic_level=0,
    )
    monkeypatch.setattr(utils, "prepare_device_args", lambda *a, **kw: ([source], {}))
    actual, _, _ = adapter.run_eager(ctx, testcase=case, plan=None, is_inplace=True, raw_inputs=None)
    golden = _exec_and_convert(case.api_name, [original.clone()], {}, cpu_backend=backend, backward_mode=True)
    for outputs in (actual, golden):
        assert len(outputs) == 2
        np.testing.assert_array_equal(outputs[0], original.relu().numpy())
        np.testing.assert_array_equal(outputs[1], (original > 0).float().numpy())
    torch.testing.assert_close(source, original)


class TestKeywordBackwardInputs:
    @staticmethod
    def _cov_inputs():
        x = torch.tensor([[1.0, 2.0, 4.0, 8.0], [3.0, 2.0, 0.0, 1.0]])
        return x, {
            "correction": 1,
            "fweights": torch.tensor([1, 2, 1, 2]),
            "aweights": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        }

    @pytest.mark.parametrize("inplace", [False, True])
    def test_eager_rounds_match_reference_slots(self, monkeypatch, tmp_path, inplace):
        from types import SimpleNamespace

        from ttk.core_modules.common.backend.cpu_torch_backend import CpuTorchBackend
        from ttk.core_modules.framework_api import utils
        from ttk.core_modules.framework_api.adapter import get_adapter
        from ttk.core_modules.framework_api.golden import _exec_and_convert

        x, kwargs = self._cov_inputs()
        if inplace:
            kwargs = {}
        api_name, resolved = ("torch.relu_", torch.relu_) if inplace else ("torch.cov", torch.cov)
        backend = CpuTorchBackend()
        case = SimpleNamespace(api_name=api_name, testcase_name="backward_slots", backward_mode=True)
        ctx = SimpleNamespace(
            backend=backend,
            dev_id=0,
            switches=SimpleNamespace(task_profiling=False, root_path=str(tmp_path)),
            resolved=resolved,
            is_tensor_method=False,
            warmup_count=1,
            run_count=2,
            deterministic_level=0,
        )
        ref_x, ref_kwargs = self._cov_inputs()
        monkeypatch.setattr(utils, "prepare_device_args", lambda *a, **kw: ([x], kwargs))
        actual, _, _ = get_adapter("torch").run_eager(
            ctx, testcase=case, plan=None, is_inplace=inplace, raw_inputs=None
        )
        golden = _exec_and_convert(
            api_name, [ref_x], {} if inplace else ref_kwargs, cpu_backend=backend, backward_mode=True
        )
        assert len(actual) == len(golden)
        if not inplace:
            assert len(actual) == 3
            assert kwargs["aweights"].requires_grad
            assert not kwargs["fweights"].requires_grad
        for output, reference in zip(actual, golden):
            np.testing.assert_allclose(output, reference)

    def test_golden_keyword_weight_in_input_order(self):
        from ttk.core_modules.framework_api.golden import _exec_and_convert

        x, kwargs = self._cov_inputs()
        result = _exec_and_convert("torch.cov", [x], kwargs, backward_mode=True)
        assert [item.shape for item in result] == [(2, 2), (2, 4), (4,)]
        expected = torch.autograd.grad(torch.cov(x, **kwargs).sum(), (x, kwargs["aweights"]))
        np.testing.assert_allclose(result[1], expected[0].numpy())
        np.testing.assert_allclose(result[2], expected[1].numpy())

    def test_out_buffer_is_not_an_input(self):
        from ttk.core_modules.framework_api.utils import backward_inputs

        x, weight, out = torch.ones(3), torch.zeros(3), torch.empty(3)
        inputs = backward_inputs([x], {"weight": weight, "out": out})
        assert len(inputs) == 2
        assert inputs[0] is x
        assert inputs[1] is weight
