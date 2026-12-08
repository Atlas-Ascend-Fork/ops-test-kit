#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TF 节点命名域 —— 算子节点名按用例唯一化，eager / cst / dyn 建图共用。

npu_device 下各 tf.function 共用一个 GE session，VarManager 加载常量时按节点名
判重、同名不再下发；批跑复用进程时跨用例同名的常量节点（TF 默认名 <Op>/size）
会命中前一用例已加载的常量导致串台。进 GE 的建图路径一律经此注入唯一 name。
"""

import inspect
import itertools
import re

_AUTO_TAG = itertools.count(1)


def _scope_safe(text):
    """非法字符换成 _、去首部下划线，满足 TF 根 scope 名 ^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$。"""
    return re.sub(r"[^A-Za-z0-9_.]", "_", str(text)).lstrip("_")


def unique_node_name(api_func, graph_tag):
    """按用例唯一化的算子节点 name kwargs；API 不接受 name 时为空。

    graph_tag 为空时取进程内自增 tag，不落回 TF 默认名。
    """
    if "name" not in inspect.signature(api_func).parameters:
        return {}
    # tf.raw_ops.Range 的 __name__ 是 _range（与内置函数重名），首字符不能是下划线
    op = _scope_safe(getattr(api_func, "__name__", None) or "op") or "op"
    tag = (_scope_safe(graph_tag) if graph_tag else "") or f"auto{next(_AUTO_TAG)}"
    return {"name": f"{op}_tta_{tag}"}
