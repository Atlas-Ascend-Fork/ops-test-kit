#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""attributes 定值回写 original_input_arrays 的回归测试（kernel/GEIR 共用 gen_input）。

零维输入的形状 ``()`` 原样保留。按输入名定值后，运行格式数组要回写到原始格式数组；
回写必须兼容零维，并保持原地赋值的语义：目标对象、形状和数据类型不变，相邻输入与
TensorList 的相邻子项不受影响。

回写分四条路径，都要覆盖：

- 普通张量 / TensorList 子项
- 无需格式转换（直接写回；自动生成时两份数组是同一对象）/ 需要格式转换（转换后写回，两份数组相互独立）
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy
import pytest

from ttk.core_modules.geir import graph_validate as _graph_validate
from ttk.core_modules.geir.graph_validate import validate_graph_case
from ttk.core_modules.geir.proto_loader import ProtoLoader
from ttk.core_modules.geir.testcase import GeirTestcase
from ttk.core_modules.kernel import input_generate as _in_gen
from ttk.core_modules.kernel.params import pickup_by_names
from ttk.core_modules.kernel.testcase import TestcaseKernel
from ttk.switches import SWITCHES
from ttk.utilities.format import nd_shape_to_nz

_gen_input = _in_gen.gen_input

# 生成初值恒为 0，与定值不同，才能证明数组里的值来自 attributes
_ZERO_RANGE = (0, 0)
_ND_SHAPE = (2, 3)
_NZ_SHAPE = nd_shape_to_nz(_ND_SHAPE, "float32")

# 图校验只认 REG_OP 原型。取与图校验测试相同的单节点 mul（x1、x2 → y），
# 不依赖本机 CANN 的算子原型头文件。
_MUL_PROTO = """
REG_OP(Mul)
    .INPUT(x1, TensorType({DT_FLOAT}))
    .INPUT(x2, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(Mul)
"""

# 需要格式转换的布局：x 是 FRACTAL_NZ 输入（原始格式 ND），y 是 ND 输入且不定值
_TRANSFORM_LAYOUTS = {
    "tensor": {
        "shapes": (_NZ_SHAPE, _ND_SHAPE),
        "ori_shapes": (_ND_SHAPE, _ND_SHAPE),
        "formats": ("FRACTAL_NZ", "ND"),
        "dtypes": ("float32", "float32"),
        "fixed": 3,
        "expected": (3,),
    },
    "tensorlist": {
        "shapes": ((_NZ_SHAPE, _NZ_SHAPE), _ND_SHAPE),
        "ori_shapes": ((_ND_SHAPE, _ND_SHAPE), _ND_SHAPE),
        "formats": (("FRACTAL_NZ", "FRACTAL_NZ"), "ND"),
        "dtypes": (("float32", "float32"), "float32"),
        "fixed": [3, 5],
        "expected": (3, 5),
    },
}


@pytest.fixture
def op_inputs(monkeypatch):
    """按输入名定值依赖算子元数据；返回一个设置输入名表的函数。

    同时关掉输入插件和批量播种，让输入只取决于 attributes 和数据范围。
    forbid_op_info=True 时，查询算子元数据会直接报错，用来确认用例没有走单算子分支。
    """

    def _setup(input_names, *, forbid_op_info=False):
        switches = SWITCHES()
        switches.random_seed = None
        switches.input_distribution = "uniform"
        switches.plugin_path = ()
        monkeypatch.setattr(_in_gen, "get_global_storage", lambda: switches)
        monkeypatch.setattr(_in_gen, "get_plugin_function", lambda *_args, **_kwargs: None)
        if forbid_op_info:

            def _forbidden(*_args, **_kwargs):
                raise AssertionError("graph mode must not look up the anchor operator in OpInfoKeeper")

            monkeypatch.setattr(_in_gen, "OpInfoKeeper", _forbidden)
            return
        keeper = MagicMock()
        keeper.return_value.info_of.return_value = {"inputs": [{"name": name} for name in input_names]}
        monkeypatch.setattr(_in_gen, "OpInfoKeeper", keeper)

    return _setup


def _zero_ranges(dtypes):
    """与 dtypes 同构的数据范围，每个张量都取 ``[0, 0]``。"""
    return tuple(_zero_ranges(dtype) if isinstance(dtype, (tuple, list)) else _ZERO_RANGE for dtype in dtypes)


def _make_case(case_class, input_names, shapes, dtypes, attributes, *, ori_shapes=None, formats=None):
    """手工构造填好字段的用例（GeirTestcase 继承 TestcaseKernel）。

    输入的生成范围统一为 ``[0, 0]``，初值恒为 0。shapes/dtypes/formats 按 CSV 的写法给出，
    TensorList 槽位是嵌套结构；原始格式缺省为 ND、原始形状缺省与 shapes 相同。
    """
    case = case_class()
    case.testcase_name = "attr_override_ori_sync"
    case.op_name = "dummy_op"
    case.input_shapes = shapes
    case.input_ori_shapes = ori_shapes or shapes
    case.input_dtypes = dtypes
    case.input_formats = formats or ("ND",) * len(shapes)
    case.input_ori_formats = ("ND",) * len(shapes)
    case.input_data_ranges = _zero_ranges(dtypes)
    case.output_shapes = ((2,),)
    case.output_dtypes = ("float32",)
    case.output_formats = ("ND",)
    case.output_ori_shapes = case.output_shapes
    case.output_ori_formats = case.output_formats
    case.output_inplace_indexes = ()
    case.output_shape_unknown_indexes = ()
    case.attributes = attributes
    case.precision_tolerances = ((0.001, 0.001),)
    case.absolute_precision = (0.0001,)
    case.is_valid = True
    case.fail_reason = None
    case._flatten_nested_fields()
    # 与校验期的定值切分一致：按输入名把 attributes 分成定值表和其余属性
    case._spec_tensors_cache = pickup_by_names(case.attributes, input_names)
    case._spec_attrs_cache = {k: v for k, v in case.attributes.items() if k not in case._spec_tensors_cache}
    return case


def _mul_proto_loader(tmp_path):
    """只含 mul 原型的 ProtoLoader（头文件目录结构与图校验测试相同）。"""
    inc = tmp_path / "opp" / "built-in" / "op_graph" / "inc"
    inc.mkdir(parents=True)
    (inc / "ops_proto_graphmode_ut.h").write_text(_MUL_PROTO, encoding="utf-8")
    return ProtoLoader(ascend_path=str(tmp_path))


def _as_list(value):
    """单个数组与 TensorList 都按数组序列处理。"""
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


class TestGenInputRank0FixedInputs:
    """全零维输入按名定值（现场用例 bernoulli_geir_all_scalar_i64_tensor 的形状）。"""

    # 输入名与定值对应 stateless_bernoulli 的 shape/prob/seed/offset
    _NAMES = ("shape", "prob", "seed", "offset")
    _DTYPES = ("int64", "float32", "int64", "int64")
    _FIXED = {"shape": 7, "prob": 0.5, "seed": 6, "offset": 8}

    def _scalar_case(self, case_class, attributes):
        return _make_case(case_class, self._NAMES, ((), (), (), ()), self._DTYPES, attributes)

    def test_generated_initial_values_are_zero(self, op_inputs):
        """前提：不指定定值时四个零维输入的初值都是 0，与定值不同。"""
        op_inputs(self._NAMES)
        case = self._scalar_case(GeirTestcase, {})

        _gen_input(case)

        assert [int(arr[()]) for arr in case.input_arrays] == [0, 0, 0, 0]

    @pytest.mark.parametrize("case_class", [TestcaseKernel, GeirTestcase])
    def test_rank0_fixed_inputs_sync_original_arrays(self, op_inputs, case_class):
        """零维输入定值后生成成功；无格式转换时两份数组同引用，形状与数据类型不变。"""
        op_inputs(self._NAMES)
        case = self._scalar_case(case_class, dict(self._FIXED))

        _gen_input(case)

        for idx, name in enumerate(self._NAMES):
            run_array = case.input_arrays[idx]
            assert run_array.shape == ()
            assert run_array.dtype == numpy.dtype(self._DTYPES[idx])
            assert run_array[()] == self._FIXED[name], f"{name} should take the value from attributes"
            assert case.original_input_arrays[idx] is run_array

    def test_tensorlist_rank0_fixed_inputs_keep_sub_item_objects(self, op_inputs):
        """TensorList 的零维子项逐个定值，回写不替换子项对象。"""
        names = ("x", "y")
        attributes = {"x": [3, 5], "y": 6}
        case = _make_case(TestcaseKernel, names, (((), ()), ()), (("int32", "int32"), "int32"), attributes)
        op_inputs(names)

        _gen_input(case)

        assert [int(arr[()]) for arr in case.input_arrays[0]] == [3, 5]
        assert int(case.input_arrays[1][()]) == 6
        for run_array, ori_array in zip(case.input_arrays[0], case.original_input_arrays[0]):
            assert ori_array is run_array
            assert run_array.shape == ()
            assert run_array.dtype == numpy.dtype("int32")
        assert case.original_input_arrays[1] is case.input_arrays[1]

    def test_graph_mode_rank0_fixed_inputs(self, op_inputs, monkeypatch, tmp_path):
        """GEIR 图模式的常量定值经图校验按 dN 落位，同样要同步到原始格式数组。"""
        op_inputs((), forbid_op_info=True)
        monkeypatch.setattr(_graph_validate, "ProtoLoader", lambda: _mul_proto_loader(tmp_path))
        monkeypatch.setattr(_graph_validate, "_safe_info_of", lambda _op_name: None)
        case = _make_case(GeirTestcase, ("d0", "d1"), ((), ()), ("float32", "float32"), {"o0": {"x1": 7, "x2": 6}})
        case.graph_ops = ("mul",)
        case.graph_edges = (("d0", "o0:x1"), ("d1", "o0:x2"))
        case.output_shapes = (((),),)
        case.output_ori_shapes = case.output_shapes

        assert validate_graph_case(case) == []

        assert case.spec_tensors == {"d0": 7, "d1": 6}
        _gen_input(case)
        for idx, expected in enumerate((7, 6)):
            run_array = case.input_arrays[idx]
            assert run_array.shape == ()
            assert run_array[()] == expected
            assert case.original_input_arrays[idx] is run_array


class TestGenInputFixedInputsWithTransform:
    """需要格式转换的输入：定值经逆变换写回独立的原始格式数组。"""

    _NAMES = ("x", "y")

    @pytest.mark.parametrize("case_class", [TestcaseKernel, GeirTestcase])
    @pytest.mark.parametrize("layout", sorted(_TRANSFORM_LAYOUTS))
    def test_fixed_value_is_transformed_back_to_ori(self, op_inputs, case_class, layout):
        """原始格式数组拿到定值的逆变换结果，形状与数据类型不变，且与运行格式数组相互独立。"""
        spec = _TRANSFORM_LAYOUTS[layout]
        op_inputs(self._NAMES)
        case = _make_case(
            case_class,
            self._NAMES,
            spec["shapes"],
            spec["dtypes"],
            {"x": spec["fixed"]},
            ori_shapes=spec["ori_shapes"],
            formats=spec["formats"],
        )
        _gen_input(case)

        for run_array, ori_array, expected in zip(
            _as_list(case.input_arrays[0]),
            _as_list(case.original_input_arrays[0]),
            spec["expected"],
        ):
            assert run_array.shape == _NZ_SHAPE
            assert ori_array is not run_array
            assert ori_array.shape == _ND_SHAPE
            assert ori_array.dtype == numpy.dtype("float32")
            numpy.testing.assert_array_equal(ori_array, numpy.full(_ND_SHAPE, expected, numpy.float32))
        # 定值只作用于 x：不定值的 y 保持初值 0，两份数组仍同引用
        for array in (case.input_arrays[1], case.original_input_arrays[1]):
            numpy.testing.assert_array_equal(array, numpy.zeros(_ND_SHAPE, numpy.float32))
        assert case.original_input_arrays[1] is case.input_arrays[1]


def _write_back_context(shape, distribution, run_format, ori_format):
    """_transform_single_to_ori 读取的用例字段。"""
    count = sum(max(num, 1) for num in distribution)
    return SimpleNamespace(
        input_distribution=distribution,
        flat_input_shapes=(shape,) * count,
        flat_input_ori_shapes=(shape,) * count,
        flat_input_formats=(run_format,) * count,
        flat_input_ori_formats=(ori_format,) * count,
        attributes={},
    )


class TestWriteBackKeepsTarget:
    """直接调用 _transform_single_to_ori：四条回写路径对零维与高维数组的行为一致。"""

    @pytest.mark.parametrize("shape", [(), (1,), (0,), (2, 3)], ids=["rank0", "one_element", "empty", "2d"])
    @pytest.mark.parametrize("branch", ["direct", "transform"])
    @pytest.mark.parametrize("kind", ["tensor", "tensorlist"])
    @pytest.mark.parametrize("link", ["shared", "independent"])
    def test_write_back_keeps_target(self, monkeypatch, shape, branch, kind, link):
        """回写是原地赋值：目标对象、形状和数据类型不变，相邻子项不被改写。

        link=shared 时目标就是源数组（自动生成、无需格式转换时的形态）；
        link=independent 时目标是另一个数组（需要格式转换时的形态）。
        源数组用 int64，独立的目标数组用 int32，用来确认回写沿用目标的数据类型。
        """
        source = numpy.full(shape, 7, dtype=numpy.int64)
        target = source if link == "shared" else numpy.full(shape, -1, dtype=numpy.int32)
        dtype_before = target.dtype
        adjacent = numpy.full(shape, -1, dtype=numpy.int32)
        if kind == "tensor":
            context = _write_back_context(shape, (0,), "ND", "ND")
            nested_ori = [target]
            group_idx, sub_idx = 0, None
        else:
            context = _write_back_context(shape, (2,), "ND", "ND")
            nested_ori = [[adjacent, target]]
            group_idx, sub_idx = 0, 1

        expected = 7
        if branch == "transform":
            # 两种非 ND 格式、形状相同，才会进入格式转换分支；用整体平移模拟转换
            context.flat_input_formats = ("FMT_RUN",) * len(context.flat_input_formats)
            context.flat_input_ori_formats = ("FMT_ORI",) * len(context.flat_input_ori_formats)
            monkeypatch.setattr(_in_gen.format_transformation, "is_transformable", lambda *_args: True)
            monkeypatch.setattr(_in_gen.format_transformation, "transform", lambda data, *_args, **_kwargs: data + 100)
            expected += 100

        _in_gen._transform_single_to_ori(context, source, nested_ori, group_idx, sub_idx)

        written = nested_ori[0] if kind == "tensor" else nested_ori[0][sub_idx]
        assert written is target
        assert written.shape == shape
        assert written.dtype == dtype_before
        numpy.testing.assert_array_equal(written, numpy.full(shape, expected, dtype=dtype_before))
        if kind == "tensorlist":
            assert nested_ori[0][0] is adjacent
            numpy.testing.assert_array_equal(adjacent, numpy.full(shape, -1, dtype=numpy.int32))
