# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""tf/node_naming 回归：节点名按用例唯一，tag 为空时不落回 TF 默认名。"""

import importlib.util
import re

import pytest

from ttk.core_modules.framework_api.tf.node_naming import unique_node_name

_TF_INSTALLED = importlib.util.find_spec("tensorflow") is not None
_TORCH_NPU_TF_CONFLICT = importlib.util.find_spec("torch_npu") is not None and _TF_INSTALLED
_requires_tf = pytest.mark.skipif(
    not _TF_INSTALLED or _TORCH_NPU_TF_CONFLICT,
    reason="tensorflow not installed"
    if not _TF_INSTALLED
    else "torch_npu._C + tensorflow C extension conflict → segfault",
)


def _raw_op(input, size, weights, binary_output=False, name=None):  # noqa: ARG001
    """签名对齐 tf.raw_ops.DenseBincount（含 name 参数）。"""


def test_api_without_name_param_gets_no_kwargs():
    assert unique_node_name(lambda x, y: None, "case") == {}


def test_tag_gives_stable_name():
    assert unique_node_name(_raw_op, "case_002") == {"name": "raw_op_tta_case_002"}


@pytest.mark.parametrize("empty_tag", [None, ""])
def test_empty_tag_yields_unique_names_instead_of_default(empty_tag):
    names = [unique_node_name(_raw_op, empty_tag)["name"] for _ in range(3)]
    assert len(set(names)) == 3


def test_leading_underscore_op_name_is_scope_safe():
    # 对齐 tf.raw_ops.Range.__name__
    def _range(start, limit, delta, name=None):  # noqa: ARG001
        """签名对齐 tf.raw_ops.Range。"""

    assert re.fullmatch(r"range_tta_auto\d+", unique_node_name(_range, None)["name"])


def test_tag_is_scope_safe():
    assert unique_node_name(_raw_op, "case[0]/x") == {"name": "raw_op_tta_case_0__x"}
    assert unique_node_name(_raw_op, "_case") == {"name": "raw_op_tta_case"}


@_requires_tf
def test_eager_npu_wrapper_no_longer_shares_default_node_name():
    """eager 两次包装的图不得共享默认节点名 ``DenseBincount/size``。"""
    import tensorflow as tf

    from ttk.core_modules.framework_api.tf.eager_runner import _wrap_eager_npu

    seen = []
    for size in (57, 1000):
        wrapped = _wrap_eager_npu(tf.raw_ops.DenseBincount, "tf.raw_ops.DenseBincount")
        graph = wrapped.get_concrete_function(tf.TensorSpec([4], tf.int64), size, tf.TensorSpec([4], tf.float32)).graph
        ops = {node.name.split(":")[0]: node.op for node in graph.as_graph_def().node}
        (node,) = [name for name, op in ops.items() if op == "DenseBincount"]
        assert node != "DenseBincount"
        assert ops[f"{node}/size"] == "Const"
        seen.append(node)
    assert seen[0] != seen[1]


@_requires_tf
def test_eager_npu_wrapper_accepts_op_with_leading_underscore_name():
    """__name__ 带前导下划线的 op 注入 name 后可正常 trace。"""
    import tensorflow as tf

    from ttk.core_modules.framework_api.tf.eager_runner import _wrap_eager_npu

    wrapped = _wrap_eager_npu(tf.raw_ops.Range, "tf.raw_ops.Range")
    graph = wrapped.get_concrete_function(0, 8, 3).graph
    ops = {node.name.split(":")[0]: node.op for node in graph.as_graph_def().node}
    (node,) = [name for name, op in ops.items() if op == "Range"]
    assert re.fullmatch(r"range_tta_auto\d+", node)
