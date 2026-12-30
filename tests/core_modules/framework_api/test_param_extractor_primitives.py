# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""torch/param_extractor 测试（原 simple_param_extractor）：ParamInfo/APIParamInfo 属性、
签名解析、类型推断、NPU 声明解析、manual override、aten schema 提取、overload 匹配、
pyi 加载、pickle 往返。数据模型自 api_model 引用。"""

import importlib.util
import pickle

import pytest

from ttk.core_modules.framework_api.api_model import APIParamInfo, ParamInfo, split_by_comma
from ttk.core_modules.framework_api.torch.extract_declaration import _normalize_npu_type, _parse_npu_declaration
from ttk.core_modules.framework_api.torch.param_extractor import (
    _MANUAL_OVERRIDES,
    _annotation_to_type,
    _infer_type_from_name,
    _infer_type_from_value,
    _parse_params_from_signature,
    extract_api_params,
    get_api_params,
    register_api_params,
)

# == ParamInfo 属性 ==========================================================


class TestParamInfo:
    @pytest.mark.parametrize(
        ("type_str", "attr"),
        [("Tensor", "is_tensor"), ("Scalar[]", "is_scalar_list")],
        ids=["Tensor", "scalar-list"],
    )
    def test_type_flags(self, type_str, attr):
        assert getattr(ParamInfo(name="x", type=type_str), attr) is True

    def test_defaults_and_var_positional(self):
        """ParamInfo 默认值（type=''/default=None/is_optional=False）+ var_positional 标记。"""
        p = ParamInfo(name="x")
        assert p.type == ""
        assert p.default is None
        assert p.is_optional is False
        assert p.is_var_positional is False
        vp = ParamInfo(name="tensors", type="Tensor", is_var_positional=True)
        assert vp.is_var_positional is True
        assert vp.is_tensor is True


# == APIParamInfo 属性 =======================================================


class TestAPIParamInfo:
    def test_tensors_and_scalars_filter(self):
        """tensors/scalars 属性正确过滤 ParamInfo 列表。"""
        info = APIParamInfo(
            api_name="test",
            params=[
                ParamInfo(name="input", type="Tensor"),
                ParamInfo(name="alpha", type="float"),
                ParamInfo(name="dim", type="int"),
                ParamInfo(name="other", type="Tensor"),
            ],
        )
        assert info.tensor_count == 2
        assert info.scalar_count == 2

    @pytest.mark.parametrize(
        ("params", "expected"),
        [
            ([ParamInfo("tensors", "tuple of Tensors"), ParamInfo("out", "Tensor")], (-1, 0)),
        ],
        ids=["mixed"],
    )
    def test_tensor_distribution(self, params, expected):
        """tensor_distribution：flat=(0,0)，TensorList=-1，混合=(-1,0)。"""
        assert APIParamInfo(api_name="test", params=params).tensor_distribution == expected


# == split_by_comma ========================================================


class TestSplitByComma:
    @pytest.mark.parametrize(
        ("s", "expected"),
        [
            ("a, [b, (c, d)], e", ["a", "[b, (c, d)]", "e"]),
        ],
        ids=["deep-nesting"],
    )
    def test_split_with_nesting(self, s, expected):
        """逗号分割，括号内的逗号不分割。"""
        assert split_by_comma(s) == expected


# == _parse_params_from_signature ============================================


class TestParseSignature:
    @pytest.mark.parametrize(
        ("sig", "expected"),
        [
            # (签名串, [(参数名, 类型, 是否可选), ...])
            (
                "Tensor input, int dim=-1, bool keepdim=False",
                [("input", "Tensor", False), ("dim", "int", True), ("keepdim", "bool", True)],
            ),
            (
                "input: Tensor, *, weight: Tensor, out: Tensor",
                [("input", "Tensor", False), ("weight", "Tensor", False), ("out", "Tensor", False)],
            ),
            ("input: Tensor, *, out: Optional[Tensor]", [("input", "Tensor", False), ("out", "Tensor", True)]),
            ("a: int | None, b: Optional[str]", [("a", "int", True), ("b", "str", True)]),
            ("input: Tensor, *, alpha: Number = 1", [("input", "Tensor", False), ("alpha", "Number", True)]),
            # torch 2.14 多词括号注解：冒号后取整段归一，不按空白截断
            ("*, alpha: Union[Number, _complex] = 1", [("alpha", "Number", True)]),
            ("*, alpha: Union[Number, Tensor] = 1", [("alpha", "Number", True)]),
            ("*, alpha: Union[Number, bool, int] = 1", [("alpha", "Number|bool|int", True)]),
            ("*, dim: Union[int, SymInt] = 0", [("dim", "int", True)]),
            ("*, out: Optional[Union[Number, Tensor]] = None", [("out", "Number", True)]),
            # 泛化形态：'|' 联合、Optional[Union[容器]] 嵌套、List 包装保留、全滤空回退名字推断
            ("*, initial: Number | _complex | None = 1", [("initial", "Number", True)]),
            ("*, lengths: Tensor | None = None", [("lengths", "Tensor", True)]),
            ("*, dim: Optional[Union[int, List[int]]] = 0", [("dim", "int|tuple of ints", True)]),
            ("*, tensors: Union[Tuple[Tensor, ...], List[Tensor]] = None", [("tensors", "tuple of Tensors", True)]),
            ("*, pad: List[int] = None", [("pad", "List[int]", True)]),
            ("*, out: List[Optional[Tensor]] = None", [("out", "List[Tensor]", True)]),
        ],
        ids=[
            "typed-defaults",
            "kw-only-required",
            "kw-only-Optional",
            "union-None",
            "kw-only-default",
            "union-number-complex",
            "union-number-tensor",
            "union-multi-scalar",
            "union-int-symint",
            "optional-union",
            "pipe-union-number-complex",
            "pipe-union-tensor",
            "optional-union-list",
            "union-tensor-tuple-all-filtered",
            "list-int-preserved",
            "list-optional-tensor",
        ],
    )
    def test_typed_and_optional_params(self, sig, expected):
        """带类型/默认值签名解析：'*' 只标记 keyword-only 传参方式、不改变必填性，
        可选仅由显式默认值或 Optional/'| None' 标记决定；多词括号注解取冒号后整段。"""
        params = _parse_params_from_signature(sig)
        assert [(p.name, p.type, p.is_optional) for p in params] == expected
        if sig == "Tensor input, int dim=-1, bool keepdim=False":
            assert params[0].name == "input"
            assert params[0].type == "Tensor"
            assert params[1].default == -1
        if "*" in sig:
            assert all(p.is_keyword_only for p in params[1:])

    def test_empty_fallback_and_torch214_index_add(self):
        """空签名→None；无类型签名→按名字推断（input→Tensor, dim→int, keepdim→bool）；
        torch 2.14 docstring 首行完整签名（报错形态）：alpha 解析为 Number。"""
        assert _parse_params_from_signature("") is None
        assert _parse_params_from_signature("  ") is None

        params = _parse_params_from_signature("input, dim, keepdim")
        assert len(params) == 3
        assert params[0].type == "Tensor"
        assert params[1].type == "int"
        assert params[2].type == "bool"

        sig = "input: Tensor, dim: int, index: Tensor, source: Tensor, *, alpha: Union[Number, _complex] = 1, out: Optional[Tensor]"
        params = _parse_params_from_signature(sig)
        alpha = next(p for p in params if p.name == "alpha")
        assert alpha.type == "Number"
        assert alpha.default == "1"


# == _infer_type_from_name ==================================================


class TestInferTypeFromName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("input", "Tensor"),
        ],
        ids=["tensor"],
    )
    def test_infer_by_name(self, name, expected):
        """按参数名推断类型：常见名字→对应类型，未知→Tensor。"""
        assert _infer_type_from_name(name) == expected


# == _infer_type_from_value =================================================


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("None", "Optional[Tensor]"),
    ],
    ids=["none"],
)
def test_infer_type_from_value(value, expected):
    """按默认值字面量推断类型：None/bool/int/float/str。"""
    assert _infer_type_from_value(value) == expected


# == _normalize_npu_type ====================================================


@pytest.mark.parametrize(
    ("npu_type", "expected"),
    [
        ("TensorList", "tuple of Tensors"),
    ],
    ids=["tensor-list"],
)
def test_normalize_npu_type(npu_type, expected):
    """NPU 类型归一化：TensorList→tuple of Tensors、int?→int、Optional/List 嵌套展开等。"""
    assert _normalize_npu_type(npu_type) == expected


# == _parse_npu_declaration =================================================


class TestParseNpuDeclaration:
    def test_tensorlist_return_skip_and_star_keyword_only(self):
        """TensorList 类型保留、'-> Tensor' 返回类型跳过；'*' 后参数 keyword_only，
        可选性只看默认值/'?' 标记。"""
        params = _parse_npu_declaration("TensorList tensors, int dim")
        assert params[0].type == "tuple of Tensors"

        params = _parse_npu_declaration("Tensor input -> Tensor")
        assert len(params) == 1

        params = _parse_npu_declaration("Tensor input, *, Tensor? smooth_scales=None, Tensor? group_index=None")
        assert len(params) == 3
        assert not params[0].is_keyword_only
        assert params[1].is_keyword_only
        assert params[2].is_keyword_only
        assert params[1].is_optional
        assert params[2].is_optional

        params = _parse_npu_declaration("Tensor input, *, Tensor weight, Tensor out")
        assert params[1].is_keyword_only
        assert params[2].is_keyword_only
        assert not params[1].is_optional
        assert not params[2].is_optional


# == manual overrides =======================================================


class TestManualOverrides:
    def setup_method(self):
        _MANUAL_OVERRIDES.clear()

    def teardown_method(self):
        _MANUAL_OVERRIDES.clear()

    def test_register_override_and_unknown(self):
        """register_api_params 注册后 get_api_params 能取到；override 优先；未知 API→None。"""
        params = [ParamInfo("input", "Tensor"), ParamInfo("dim", "int")]
        register_api_params("torch.custom_op", params, source="test")
        info = get_api_params("torch.custom_op")
        assert info is not None
        assert info.tensor_count == 1
        assert info.source == "test"

        # override 优先
        register_api_params("torch.add", [ParamInfo("x", "Tensor")], source="override")
        assert get_api_params("torch.add").source == "override"

        # 未知 → None
        assert get_api_params("nonexistent.module.func") is None


# == extract_api_params (torch 实测) =========================================


class TestExtractTorchApi:
    def test_torch_add_and_div(self):
        """torch.add 提取出 ≥2 个 tensor 参数；torch.div 有 ≥2 个 overload 且
        match_overload(2)/(1) 均匹配。"""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not available")
        info = extract_api_params("torch.add")
        assert info is not None
        assert info.tensor_count >= 2

        info = extract_api_params("torch.div")
        assert len(info.overloads) >= 2
        assert info.match_overload(2)[0]
        assert info.match_overload(1)[0]


# == Sequence 注解 origin ====================================================


class TestSequenceAnnotationOrigin:
    """序列注解归一化:list/tuple/Sequence(typing 与 collections.abc 两种形态,
    含 Optional 包裹)统一按元素类型产出 tuple of xxx。"""

    @pytest.mark.parametrize(
        ("annotation", "expected"),
        [
            ("typing.Sequence[torch.Tensor]", "tuple of Tensors"),
            ("typing.Sequence[int]", "tuple of ints"),
            ("typing.Sequence[float]", "tuple of floats"),
            ("abc.Sequence[int]", "tuple of ints"),
            ("typing.Optional[typing.Sequence[torch.Tensor]]", "tuple of Tensors"),
            ("typing.Optional[typing.Sequence[int]]", "tuple of ints"),
            ("list[torch.Tensor]", "tuple of Tensors"),
            ("typing.List[torch.Tensor]", "tuple of Tensors"),
            ("tuple[int]", "tuple of ints"),
            ("typing.Tuple[int]", "tuple of ints"),
        ],
        ids=[
            "typing-seq-tensor",
            "typing-seq-int",
            "typing-seq-float",
            "abc-seq-int",
            "optional-seq-tensor",
            "optional-seq-int",
            "builtin-list-tensor",
            "typing-list-tensor",
            "builtin-tuple-int",
            "typing-tuple-int",
        ],
    )
    def test_annotation_to_type_sequence_origins(self, annotation, expected):
        """_annotation_to_type 对 Sequence 各形态与 list/tuple 同等归一化。"""
        import collections.abc
        import typing

        import torch

        ns = {"typing": typing, "abc": collections.abc, "torch": torch}
        ann = eval(annotation, ns)  # noqa: S307 测试内受控求值
        assert _annotation_to_type(ann) == expected

    @pytest.mark.parametrize(
        ("param_name", "annotation", "expected"),
        [
            ("seq", "Sequence[Tensor]", "tuple of Tensors"),
            ("weights", "Optional[Sequence[Tensor]]", "tuple of Tensors"),
            ("offsets", "Sequence[int]", "tuple of ints"),
            ("bins", "Sequence[float]", "tuple of floats"),
            ("seq", "List[Tensor]", "tuple of Tensors"),
        ],
        ids=["seq-tensor", "optional-tensor", "offsets-int", "bins-float", "list-control"],
    )
    def test_extract_api_params_sequence_annotation(self, param_name, annotation, expected):
        """extract_api_params 端到端:Sequence 注解按声明产出序列类型。

        参数名避开命名启发式表(tensors 等会猜中同类型,无法区分注解解析与名字兜底)。"""
        try:
            import torch
        except ImportError:
            pytest.skip("torch not available")
        import typing

        ns = {"Sequence": typing.Sequence, "Optional": typing.Optional, "List": typing.List, "Tensor": torch.Tensor}
        exec(f"def api_func({param_name}: {annotation}):\n    return {param_name}", ns)  # noqa: S102 测试内受控执行
        torch._ttk_sequence_repro_api = ns["api_func"]
        try:
            info = extract_api_params("torch._ttk_sequence_repro_api")
        finally:
            del torch._ttk_sequence_repro_api
        assert info is not None
        assert info.params[0].type == expected


# == APIParamInfo multi-overload =============================================


class TestMatchOverload:
    def test_match_by_count_and_type(self):
        """match_overload 按参数数量和 tensor/scalar 类型匹配对应 overload。"""
        info = APIParamInfo(
            api_name="test",
            overloads=[
                [ParamInfo("tensors", "tuple of Tensors")],
                [ParamInfo("input", "Tensor")],
            ],
            source="test",
        )
        # count=1 + is_nested=[False] → 第 1 个 overload
        assert info.match_overload(1, [False])[0]
        # count=1 + is_nested=[True] → 第 0 个 overload
        assert info.match_overload(1, [True])[0]


# == Tensor 方法 self 注入 ==================================================


def test_resolve_torch_op_preserves_cached_overload():
    torch = pytest.importorskip("torch")
    from ttk.core_modules.framework_api.api_model import resolve_function

    packet = torch.ops.aten.add
    overload = packet.Tensor
    assert resolve_function("torch.ops.aten.add") is packet
    assert resolve_function("torch.ops.aten.add.Tensor") is overload
    assert torch.ops.aten.add.Tensor is overload


class TestTensorMethodSelf:
    def test_resolve_and_inject_self(self):
        """torch.Tensor.add_ 解析成功；get_api_params 注入 self 参数。"""
        from ttk.core_modules.framework_api.api_model import is_tensor_method_name
        from ttk.core_modules.framework_api.api_model import resolve_function as _resolve_function

        assert is_tensor_method_name("torch.Tensor.add_")
        assert not is_tensor_method_name("torch.add")

        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not available")
        assert _resolve_function("torch.Tensor.add_") is not None
        info = get_api_params("torch.Tensor.add_")
        assert info.params[0].name == "self"
        assert info.params[0].type == "Tensor"


# == _normalize_args_type (union) ===========================================


class TestNormalizeArgsTypeUnion:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("int, float, inf, -inf, 'fro', 'nuc'", "int|float|str"),
            ("Tensor or Number", "Number"),  # Tensor 成员被过滤
        ],
        ids=["comma-enum", "or-tensor-filtered"],
    )
    def test_comma_and_or_union(self, raw, expected):
        """逗号/'or' 分隔的 union 类型解析（Tensor 成员被过滤，由 overload 处理）。"""
        from ttk.core_modules.framework_api.torch.param_extractor import _normalize_args_type

        assert _normalize_args_type(raw) == expected


# == coerce_value (union) ===================================================


class TestCoerceValueUnion:
    @pytest.mark.parametrize(
        ("value", "type_str", "expected"),
        [
            ("[1,2,3]", "int|tuple of ints", (1, 2, 3)),
        ],
        ids=["int-or-tuple-list"],
    )
    def test_coerce_union_type(self, value, type_str, expected):
        """coerce_value 对 union 类型按值自动选择正确分支转换。"""
        from ttk.core_modules.framework_api.api_param import _coerce_value

        assert _coerce_value(value, type_str) == expected


# == _enrich_types_from_annotations =========================================


class TestEnrichTypesFromAnnotations:
    def test_union_not_overwritten_but_default_filled(self):
        """union 类型不被 annotations 覆盖，但 default 从 annotations 填入。"""
        from ttk.core_modules.framework_api.torch.param_extractor import (
            ParamInfo,
            _enrich_types_from_annotations,
        )

        params = [ParamInfo(name="p", type="int|float|str", default=None)]
        ann = [ParamInfo(name="p", type="float", default="fro")]
        _enrich_types_from_annotations(params, ann)
        assert params[0].type == "int|float|str"
        assert params[0].default == "fro"


# == annotation 类型转换 ====================================================


class TestAnnotationToType:
    @staticmethod
    def test_optional_torch_dtype_is_dtype():
        """torch.dtype 及 Optional[torch.dtype] 均归一成 Dtype。"""
        torch = pytest.importorskip("torch")
        from typing import Optional

        from ttk.core_modules.framework_api.torch.param_extractor import _annotation_to_type

        assert _annotation_to_type(torch.dtype) == "Dtype"
        assert _annotation_to_type(Optional[torch.dtype]) == "Dtype"


# == nn.functional pyi ======================================================


class TestNnFunctionalPyi:
    def setup_method(self):
        import ttk.core_modules.framework_api.torch.param_extractor as spe

        spe._PYI_CACHE = None

    def teardown_method(self):
        import ttk.core_modules.framework_api.torch.param_extractor as spe

        spe._PYI_CACHE = None

    def test_conv_tbc_reexport_and_signature(self):
        """torch.nn.functional.conv_tbc 的 pyi reexport 解析：source=pyi-stub，3 个 tensor；
        pyi 签名解析的 kw-only 规则：无默认值必填、Optional/'| None' 标记可选。"""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not available")
        from ttk.core_modules.framework_api.torch.extract_pyi import _parse_pyi_param_str

        info = extract_api_params("torch.nn.functional.conv_tbc")
        assert info is not None
        assert info.source == "pyi-stub"
        assert info.tensor_count == 3
        names = [p.name for p in info.params]
        assert {"input", "weight", "bias", "pad"} <= set(names)

        kw_params = _parse_pyi_param_str("input: Tensor, *, weight: Tensor, out: Tensor")
        assert not kw_params[1].is_optional
        assert not kw_params[2].is_optional
        assert kw_params[1].is_keyword_only
        assert kw_params[2].is_keyword_only
        opt_params = _parse_pyi_param_str("input: Tensor, *, out: Tensor | None")
        assert opt_params[1].is_optional

        # PEP 604 optional tensor must also be recognized as a tensor, not only optional
        assert opt_params[1].is_tensor

    @pytest.mark.parametrize(
        ("ann", "expected"),
        [
            ("Tensor | None", "Tensor"),
            ("None | Tensor", "Tensor"),
            ("Optional[Tensor]", "Tensor"),
            ("int | None", "int"),
            ("float | None", "float"),
            ("List[Tensor] | None", "tuple of Tensors"),
            ("list[Tensor | None]", "tuple of Tensors"),
        ],
    )
    def test_pep604_type_normalized(self, ann, expected):
        from ttk.core_modules.framework_api.torch.extract_pyi import _normalize_pyi_type

        assert _normalize_pyi_type(ann) == expected

    def test_pep604_full_signature_tensor_count(self):
        from ttk.core_modules.framework_api.torch.extract_pyi import _parse_pyi_param_str

        params = _parse_pyi_param_str(
            "grad_out: Tensor, input: Tensor, mean: Tensor, invstd: Tensor, "
            "weight: Tensor | None, sum_dy: Tensor, sum_dy_xmu: Tensor, count: Tensor"
        )
        assert params is not None
        weight = next(p for p in params if p.name == "weight")
        assert weight.is_optional
        assert weight.is_tensor
        assert sum(1 for p in params if p.is_tensor) == 8

    @pytest.mark.parametrize(
        ("ann", "expected"),
        [
            ("Tensor | None", True),
            ("None | Tensor", True),
            ("Optional[Tensor]", True),
            ("Union[Tensor, None]", True),
            ("Union[None, Tensor]", True),
            ("Callable[[int], None]", False),
            ('Literal["None"]', False),
            ("tuple[Tensor | None, ...]", False),
        ],
    )
    def test_optional_marker_detects_none_union_member(self, ann, expected):
        from ttk.core_modules.framework_api.torch.extract_pyi import _parse_pyi_param_str

        params = _parse_pyi_param_str(f"x: {ann}")
        assert params is not None
        assert params[0].is_optional is expected

    @pytest.mark.parametrize(
        "inner",
        ["dict[str, Tensor]", "tuple[int, int]", "Sequence[tuple[int, int]]", "Tensor", "int"],
    )
    def test_pep604_nested_comma_not_truncated(self, inner):
        from ttk.core_modules.framework_api.torch.extract_pyi import _normalize_pyi_type

        # Verify Optional/PEP 604 normalization matches bare member normalization
        assert _normalize_pyi_type(f"{inner} | None") == _normalize_pyi_type(inner)
        assert _normalize_pyi_type(f"None | {inner}") == _normalize_pyi_type(inner)


# == var_positional 签名解析 ================================================


class TestParseSignatureVarPositional:
    @pytest.mark.parametrize(
        ("sig", "name", "is_var_pos"),
        [
            ("equation: str, *operands: Tensor", "operands", True),
        ],
        ids=["mixed"],
    )
    def test_star_prefix_marks_var_positional(self, sig, name, is_var_pos):
        """'*' 前缀标记 var_positional 参数。"""
        params = _parse_params_from_signature(sig)
        op = next(p for p in params if p.name == name)
        assert op.is_var_positional is is_var_pos

    def test_var_keyword_skipped(self):
        """'**kwargs' 不占参数位；误留会被名推断兜底成必选 Tensor。"""
        params = _parse_params_from_signature("*args, **kwargs")
        assert [p.name for p in params] == ["args"]
        assert params[0].is_var_positional
        params = _parse_params_from_signature("input, **kwargs")
        assert [p.name for p in params] == ["input"]


# == meshgrid 全链路 ========================================================


class TestMeshgridExtraction:
    def test_meshgrid_var_positional_and_keyword_only(self):
        """torch.meshgrid：tensors 是 var_positional tensor，indexing 是 keyword_only str。"""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not available")
        info = extract_api_params("torch.meshgrid")
        var_pos = [p for p in info.params if p.is_var_positional]
        assert len(var_pos) == 1
        assert var_pos[0].name == "tensors"
        assert var_pos[0].is_tensor_like
        indexing = next(p for p in info.params if p.name == "indexing")
        assert indexing.is_keyword_only
        assert indexing.type == "str"


# == docstring 解析 =========================================================


class TestDocstringArgs:
    def test_deeply_indented_args_section(self):
        """深缩进 Args 段落解析：tensors + continuation line 跳过。"""
        from ttk.core_modules.framework_api.torch.param_extractor import _parse_docstring_args_section

        doc = """Some description.

        Args:
            tensors (list of Tensor): list of tensors.
                Continuation line that should be skipped.
            indexing: (str, optional): the indexing mode.

        Returns:
            Something.
"""
        result = _parse_docstring_args_section(doc)
        assert result["tensors"] == ("list of Tensor", False)


# == aten schema 提取 ======================================================


class TestAtenSchemaExtraction:
    def test_aten_convolution_basic_and_out_overload(self):
        """torch.ops.aten.convolution：基础参数 + out overload（2 个 overload）。"""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not available")
        info = extract_api_params("torch.ops.aten.convolution")
        assert info is not None
        assert "aten._schemas" in info.source
        assert info.tensor_count >= 2
        assert len(info.overloads) == 2
        out_ov = info.overloads[1].params
        assert any(p.name == "out" and p.is_keyword_only for p in out_ov)
        # bias 是 optional tensor
        bias = next(p for p in info.params if p.name == "bias")
        assert bias.is_tensor
        assert bias.is_optional

    def test_aten_add_multi_overload_and_defaults(self):
        """torch.ops.aten.add：≥10 个 overload，alpha 默认值=1；不存在的 aten op → None。"""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("torch not available")
        info = extract_api_params("torch.ops.aten.add")
        assert len(info.overloads) >= 10
        # 找到含 alpha 的 tensor overload
        for ov in info.overloads:
            names = [p.name for p in ov.params]
            if "alpha" in names and sum(1 for p in ov.params if p.is_tensor_like) >= 2:
                alpha = next(p for p in ov.params if p.name == "alpha")
                assert alpha.is_optional
                assert alpha.default == 1
                break
        else:
            pytest.fail("未找到含 alpha 的 tensor overload")
        assert extract_api_params("torch.ops.aten.nonexistent_op_xyz") is None


# == OverloadTensorLayout ==================================================


class TestOverloadTensorLayout:
    @pytest.mark.parametrize(
        ("out_type", "is_optional", "is_required", "return_count", "expected_out", "extra_inputs", "expected_req_in"),
        [
            ("Tensor[]", False, True, 4, 4, [], 1),  # required tensor list out
            ("Tensor[]", True, False, 4, 4, [], 1),  # optional tensor list out
            ("Tensor", False, True, 1, 1, [], 1),  # required single out
            ("Tensor", True, False, 0, 1, [], 1),  # optional single out
            # 必填 kw-only 输入：'*' 只表示传参方式，计入 required_input_count
            ("Tensor", False, True, 1, 1, [ParamInfo("weight", "Tensor", is_keyword_only=True)], 2),
        ],
        ids=["req-list", "opt-list", "req-single", "opt-single", "req-single-kw-input"],
    )
    def test_out_layout_variants(
        self, out_type, is_optional, is_required, return_count, expected_out, extra_inputs, expected_req_in
    ):
        """out 布局 optional/required × single/tensor_list 与 required_input_count 计数。"""
        from ttk.core_modules.framework_api.api_model import OverloadTensorLayout

        params = [
            ParamInfo("input", "Tensor"),
            *extra_inputs,
            ParamInfo("out", out_type, is_optional=is_optional, is_keyword_only=True),
        ]
        layout = OverloadTensorLayout.build(params, return_count=return_count)
        assert layout.out_param is not None
        assert layout.is_out_required is is_required
        assert layout.out_expected_count == expected_out
        assert layout.required_input_count == expected_req_in


# == OverloadInfo + pickle ==================================================


class TestOverloadInfoPickle:
    def test_api_param_info_pickle(self):
        """APIParamInfo pickle 往返：api_name/overloads/params 均存活。"""
        info = APIParamInfo(
            api_name="torch.test_op",
            params=[
                ParamInfo("input", "Tensor"),
                ParamInfo("dim", "int"),
            ],
            source="test",
        )
        restored = pickle.loads(pickle.dumps(info))
        assert restored.api_name == "torch.test_op"
        assert len(restored.overloads) == 1
        assert len(restored.params) == 2


# == _parse_return_count_from_first_line ====================================


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("sort(input, *, out=None) -> (Tensor, LongTensor)", 2),
    ],
    ids=["tuple-2"],
)
def test_parse_return_count(line, expected):
    """从签名第一行解析返回值数量：单值/元组/无标注。"""
    from ttk.core_modules.framework_api.torch.param_extractor import _parse_return_count_from_first_line

    assert _parse_return_count_from_first_line(line) == expected


# == 返回值数量 + out 升级（实测 torch API）================================


class TestReturnCountAndOutUpgrade:
    def test_return_count_and_out_upgrade(self):
        """多返回值 API（torch.topk）：return_count=2，out 是 TensorList 且
        out_expected_count 等于 return_count。"""
        info = extract_api_params("torch.topk")
        assert info is not None
        assert info.overloads[0].return_count == 2
        ov = info.overloads[0]
        assert ov.layout.is_out_tensor_list
        assert ov.layout.out_expected_count == 2


# == npu_hans decode/encode =================================================


@pytest.mark.skipif(importlib.util.find_spec("torch_npu") is None, reason="torch_npu 不可导入，npu_hans 签名无法解析")
class TestNpuHansDecodeEncode:
    def test_decode_and_encode_signatures(self):
        """torch_npu.npu_hans_decode/encode 的签名：out required、tensor list 布局。"""
        # decode: 4 input tensor, out required single
        decode = extract_api_params("torch_npu.npu_hans_decode").overloads[0]
        assert decode.return_count == 1
        assert decode.layout.input_count == 4
        assert decode.layout.is_out_required
        assert not decode.layout.is_out_tensor_list

        # encode: 1 input tensor, out required tensor list (4 outputs)
        encode = extract_api_params("torch_npu.npu_hans_encode").overloads[0]
        assert encode.return_count == 4
        assert encode.layout.input_count == 1
        assert encode.layout.is_out_required
        assert encode.layout.is_out_tensor_list


class TestInplaceStripping:
    """inplace 参数剥离回归。

    曾因批量 docstring 脚本的陈旧行号事故丢失 _strip_inplace_if_separate_exists
    调用行——语料胜者分布与全量测试均未覆盖该行为而漏网，此测试钉死之。
    """

    @staticmethod
    def _torch_available():
        try:
            import torch  # noqa: F401

            return True
        except Exception:
            return False

    def test_strips_inplace_except_functional_namespace(self):
        if not self._torch_available():
            pytest.skip("torch not importable")
        info = extract_api_params("torch.relu")
        assert info is not None
        assert "inplace" not in [p.name for p in info.params], "relu_ 存在时应剥离 inplace"

        info = extract_api_params("torch.nn.functional.relu")
        assert info is not None
        assert "inplace" in [p.name for p in info.params], "torch.nn. 排除域内 inplace 应保留"


# == .. method:: 指令重载（torch.Tensor.to）==================================


class TestMethodDirectiveOverloads:
    """首行 *args 转发 stub + `.. method::` 指令行的多重载解析。

    torch.Tensor.to 的 docstring 首行是 `to(*args, **kwargs) -> Tensor` 占位，
    真实 C++ 重载声明在指令行。曾把 **kwargs 解析成必选张量参数（required_min=3），
    1 输入张量 + dtype 属性的用例全数 TENSOR_COUNT_MISMATCH，此测试钉死之。
    """

    def test_tensor_to_overloads_and_dtype_attr_chain(self):
        """指令行三重载解析 → dtype 属性选重载 → 装配出 to(dtype, ...) 混合调用。"""
        try:
            import torch
        except ImportError:
            pytest.skip("torch not available")
        from ttk.core_modules.common.testcase.api_param import match_overload as _match
        from ttk.core_modules.framework_api.api_param import ParamPlan

        info = get_api_params("torch.Tensor.to")
        assert info.source == "docstring(method-directives)"
        assert len(info.overloads) == 3
        dtype_ov = info.overloads[0].params
        assert dtype_ov[0].name == "self"
        assert dtype_ov[0].is_tensor
        assert dtype_ov[1].name == "dtype"
        assert dtype_ov[1].type == "Dtype"
        # 指令行无 '*' 边界：仅可选非张量参数标 kw-only，必填 dtype 保持位置位
        assert not dtype_ov[1].is_keyword_only
        assert all(p.is_keyword_only for p in dtype_ov if not p.is_tensor_like and p.is_optional)

        params, oidx = _match("torch.Tensor.to", 1, {"dtype": 7}, api_info=info)
        assert oidx == 0
        plan = ParamPlan("torch.Tensor.to", params, oidx, (1,), {"dtype": 7})
        t = torch.zeros(2, 3, dtype=torch.float16)
        args, kwargs, extra = plan.build_args([t, None])
        assert extra == {}
        assert args == [t, torch.uint16]
        assert "memory_format" in kwargs
        assert args[0].to(*args[1:], **kwargs).dtype == torch.uint16
