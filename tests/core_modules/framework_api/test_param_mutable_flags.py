# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ParamInfo.is_mutable / is_resource 参数级可变性回归（共享字段 + 双框架填充）。

设计契约：可变性是接口确定即可知的静态事实，落在参数级模型上——
  - torch：aten schema alias_info.is_write（schema 源）/ 尾下划线命名投影
    （docstring/pyi 源，mark_inplace_mutable 兜底）；
  - tf：OpDef is_ref / DT_RESOURCE 按参数名落 flag（mutable_input_flags）。
torch 侧 in-process；TF 侧子进程运行——torch 进程后加载 TF 的 C 扩展会段错误
（torch_npu 与 TF 运行时冲突，参照 test_golden_generation 的子进程隔离模式）。
"""

import json
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch 不可导入")


def test_paraminfo_mutable_defaults():
    """共享字段默认 False（框架无关的纯模型行为）。"""
    from ttk.core_modules.framework_api.api_model import ParamInfo

    p = ParamInfo(name="x", type="Tensor")
    assert p.is_mutable is False
    assert p.is_resource is False


@requires_torch
def test_torch_schema_fills_is_mutable():
    """torch.ops.*（schema 源）：写别名逐参数落 is_mutable。"""
    from ttk.core_modules.framework_api.torch.param_extractor import get_api_params

    info = get_api_params("torch.ops.aten.add_")
    flags = {p.name: p.is_mutable for p in info.params}
    assert flags["self"] is True
    assert flags["other"] is False
    assert flags["alpha"] is False

    plain = get_api_params("torch.ops.aten.add")
    assert not any(p.is_mutable for p in plain.params)


@requires_torch
def test_torch_naming_projection_fills_first_tensor_param():
    """torch.Tensor.xxx_（docstring 源，无别名元数据）：命名投影到首张量参数。"""
    from ttk.core_modules.framework_api.torch.param_extractor import get_api_params

    info = get_api_params("torch.Tensor.add_")
    assert info.params[0].name == "self"
    assert info.params[0].is_mutable is True
    assert not any(p.is_mutable for p in info.params[1:])


def test_eager_mutable_keys_derivation():
    """execute 的克隆轮换键派生：mutable_slots 模型派生（位置+名字），解析降级回退槽 0。"""
    from ttk.core_modules.framework_api.utils import _eager_mutable_keys

    args = [object(), object(), object()]

    def _adapter(positions, names):
        return SimpleNamespace(mutable_slots=lambda _api: (frozenset(positions), frozenset(names)))

    # 模型被写位：位置下标 + kwargs 名字（运行期非 None 过滤）
    adapter = _adapter([0, 2], ["acc"])
    assert _eager_mutable_keys(adapter, "torch.fake", args, {"acc": object()}, False) == {0, 2, "acc"}
    assert _eager_mutable_keys(adapter, "torch.fake", args, {}, False) == {0, 2}
    # 位次越界 / 值为 None → 剔除
    assert _eager_mutable_keys(_adapter([5], []), "torch.fake", args, {}, False) == set()
    assert _eager_mutable_keys(_adapter([0], []), "torch.fake", [None, object()], {}, False) == set()

    # 模型空 + 命名为原地（torch 解析降级）→ 回退槽 0；args[0] 为 None 则不回退
    empty = _adapter([], [])
    assert _eager_mutable_keys(empty, "torch.fake_", args, {}, True) == {0}
    assert _eager_mutable_keys(empty, "torch.fake_", args, {}, False) == set()
    assert _eager_mutable_keys(empty, "torch.fake_", [None, object()], {}, True) == set()


def test_declared_inplace_keys():
    """CSV inplace_input_indexes 声明键：args 位优先；raw_ops 全走 kwargs 时按
    张量序名映射（adapter.tensor_param_names）；无该钩子（torch）仅走 args 位。"""
    from ttk.core_modules.framework_api.utils import _declared_inplace_keys

    adapter = SimpleNamespace(tensor_param_names=lambda _api: ("x", "i"))

    assert _declared_inplace_keys(adapter, "torch.fake", [object(), object()], {}, (0,)) == {0}
    assert _declared_inplace_keys(adapter, "tf.raw_ops.Fake", [], {"x": object()}, (0,)) == {"x"}
    assert _declared_inplace_keys(adapter, "tf.raw_ops.Fake", [], {}, (5,)) == set()
    assert _declared_inplace_keys(SimpleNamespace(), "torch.fake", [], {}, (0,)) == set()
    # 钩子存在但返回 None（torch/onnx 基类默认）：仅走 args 位，不报错
    none_hook = SimpleNamespace(tensor_param_names=lambda _api: None)
    assert _declared_inplace_keys(none_hook, "torch.fake", [], {}, (0,)) == set()
    # 负下标不入 args 位（防 args[-1] 误取末位参数）
    assert _declared_inplace_keys(adapter, "torch.fake", [object(), object()], {}, (-1,)) == set()


def test_mutable_model_reads_short_circuit_non_tf_names():
    """非 TF 前缀短路（不 import tensorflow）——mutability 钩子的进程隔离守卫。"""
    from ttk.core_modules.framework_api.adapter import get_adapter
    from ttk.core_modules.framework_api.tf.param_extractor import (
        mutable_flat_indexes,
        resource_param_names,
    )

    tf_adapter = get_adapter("tf")
    assert tf_adapter.is_mutable_api("torch.add") is False
    assert tf_adapter.is_mutable_api("") is False
    assert tf_adapter.mutable_slots("torch.ops.aten.add_") == (frozenset(), frozenset())
    assert mutable_flat_indexes("torch.add") == ()
    assert resource_param_names("torch.nn.functional.relu_") == frozenset()


def _tf_available():
    try:
        # 探针跟着用例真正用到的 API 走：镜像里 import 正常、建 tf.Variable 才 SIGSEGV
        probe = subprocess.run(
            [sys.executable, "-c", "import tensorflow as tf; tf.Variable([1.0, 2.0])"],
            capture_output=True,
            timeout=90,
            check=False,
        )
    except Exception:
        return False
    return probe.returncode == 0


def test_tf_param_flags_filled_from_opdef():
    """TF 侧 OpDef → ParamInfo flag + 模型读取（子进程：TF C 扩展进程隔离）。"""
    if not _tf_available():
        pytest.skip("tensorflow not importable")

    script = textwrap.dedent(
        """
        import json
        from types import SimpleNamespace

        import tensorflow as tf

        from ttk.core_modules.framework_api.adapter import get_adapter
        from ttk.core_modules.framework_api.info_keeper import FrameworkApiInfoKeeper
        from ttk.core_modules.framework_api.tf.param_extractor import (
            _inplace_builtin_input_names,
            declared_inplace_indexes,
            flat_tensor_param_names,
            mutable_flat_indexes,
        )

        keeper = FrameworkApiInfoKeeper()

        def flags(api):
            info = keeper.get(api)
            return None if info is None else [[p.name, p.is_mutable, p.is_resource] for p in info.params]

        def types(api):
            info = keeper.get(api)
            return None if info is None else [[p.name, p.type, p.is_tensor_list] for p in info.params]

        def tc(indexes, dist=(), api="tf.raw_ops.InplaceAdd"):
            return SimpleNamespace(
                api_name=api,
                inplace_input_indexes=indexes,
                tensor_list_dist=dist,
                flat_tensor_view_shapes=((8, 4), (1,), (1, 4)),
            )

        adapter = get_adapter("tf")
        v = tf.Variable([1.0, 2.0])
        out = {
            "resource_scatter_add": flags("tf.raw_ops.ResourceScatterAdd"),
            "scatter_div_raw": flags("tf.raw_ops.ScatterDiv"),
            "scatter_div_v1": flags("tf.compat.v1.scatter_div"),
            "relu": flags("tf.nn.relu"),
            "mutable_rsa": adapter.is_mutable_api("tf.raw_ops.ResourceScatterAdd"),
            "mutable_relu": adapter.is_mutable_api("tf.nn.relu"),
            "slots_v1": [sorted(list(x)) for x in adapter.mutable_slots("tf.compat.v1.scatter_div")],
            "flat_rsa": list(mutable_flat_indexes("tf.raw_ops.ResourceScatterAdd")),
            "flat_relu": list(mutable_flat_indexes("tf.nn.relu")),
            "readback_rsa": [
                [float(x) for x in row] for row in adapter.mutable_readback("tf.raw_ops.ResourceScatterAdd", [v], {})
            ],
            "readback_relu": adapter.mutable_readback("tf.nn.relu", [v], {}),
            "acc_nv2_types": types("tf.raw_ops.AccumulateNV2"),
            "relu_types": types("tf.nn.relu"),
            "d2d_types": types("tf.raw_ops.Dilation2DBackpropFilter"),
            "approx_types": types("tf.raw_ops.ApproximateEqual"),
            "inplaceadd": flags("tf.raw_ops.InplaceAdd"),
            "mutable_ia": adapter.is_mutable_api("tf.raw_ops.InplaceAdd"),
            "flat_ia": list(mutable_flat_indexes("tf.raw_ops.InplaceAdd")),
            "names_ia": list(flat_tensor_param_names("tf.raw_ops.InplaceAdd")),
            "alias_names_snake": sorted(_inplace_builtin_input_names("tf.inplace_add")),
            "declared_ok": list(declared_inplace_indexes(tc((0, 5)))),
            "declared_oob": list(declared_inplace_indexes(tc((9,)))),
            "declared_tl": list(declared_inplace_indexes(tc((0,), dist=(3, 0, 0)))),
        }
        print("RESULT:" + json.dumps(out))
        """
    )
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=300, check=False, text=True)
    assert run.returncode == 0, f"subprocess failed: {run.stderr[-2000:]}"
    line = next(ln for ln in run.stdout.splitlines() if ln.startswith("RESULT:"))
    out = json.loads(line[len("RESULT:") :])

    # Resource* raw op：DT_RESOURCE 位 mutable + resource
    assert out["resource_scatter_add"][0] == ["resource", True, True]
    assert out["resource_scatter_add"][1] == ["indices", False, False]
    assert out["resource_scatter_add"][2] == ["updates", False, False]
    # TF1 is_ref 位（raw）：mutable 非 resource
    assert out["scatter_div_raw"][0] == ["ref", True, False]
    # snake_case 封装（CamelCase 归一化代理查询）：mutable 非 resource
    assert out["scatter_div_v1"][0] == ["ref", True, False]
    # 普通 API：零可变位
    assert all(not f[1] for f in out["relu"])
    # 统一钩子：谓词 / 槽位 / 回读
    assert out["mutable_rsa"] is True
    assert out["mutable_relu"] is False
    assert out["slots_v1"] == [[0], ["ref"]]
    assert out["flat_rsa"] == [0]
    assert out["flat_relu"] == []
    assert out["readback_rsa"] == [[1.0, 2.0]]
    assert out["readback_relu"] == []
    # OpDef N*T 列表输入（AccumulateNV2 inputs）：tf_inspect 补列表位（Python 签名表不出列表）
    assert out["acc_nv2_types"] == [
        ["inputs", "list of Tensors", True],
        ["shape", "tuple of ints", False],  # shape 为 OpDef shape 型 attr，CSV 经 attributes 传值
        ["name", "Number", False],
    ]
    # 控制组：无列表输入的普通 API 不误标
    assert out["relu_types"] == [["features", "Tensor", False], ["name", "Number", False]]
    # OpDef 判型：input_arg 张量、attr 非张量，类型取 OpDef attr.type
    assert out["d2d_types"] == [
        ["input", "Tensor", False],
        ["filter", "Tensor", False],
        ["out_backprop", "Tensor", False],
        ["strides", "list of Numbers", False],
        ["rates", "list of Numbers", False],
        ["padding", "str", False],
        ["name", "Number", False],
    ]
    assert out["approx_types"] == [
        ["x", "Tensor", False],
        ["y", "Tensor", False],
        ["tolerance", "float", False],
        ["name", "Number", False],
    ]
    # kernel 别名写注册表：InplaceAdd 的 x 在 OpDef 里 is_ref=False，注册表补 mutable
    assert out["inplaceadd"] == [
        ["x", True, False],
        ["i", False, False],
        ["v", False, False],
        ["name", False, False],
    ]
    assert out["mutable_ia"] is True
    assert out["flat_ia"] == [0]
    assert out["names_ia"] == ["x", "i", "v"]
    # snake_case 封装名经 CamelCase 归一化命中注册表
    assert out["alias_names_snake"] == ["x"]
    # CSV 声明的被写位：过滤越界；TensorList 在场防御性不启用
    assert out["declared_ok"] == [0]
    assert out["declared_oob"] == []
    assert out["declared_tl"] == []
