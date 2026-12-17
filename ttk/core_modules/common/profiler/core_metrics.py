# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""主算子的 AI Core 指标。每个指标只统计同一 kernel 在采集窗口内的有效值。"""

import logging
import math
from decimal import Decimal, InvalidOperation

CORE_METRIC_COLUMNS = (
    "aicore_time(us)",
    "aic_total_cycles",
    "aic_mte2_ratio",
    "aiv_vec_ratio",
    "aic_mac_ratio",
    "cube_utilization(%)",
)


def core_metric_columns(switches):
    """按现有性能列的前缀命名，单独启用某一模式时也保持列名不变。"""
    if (
        not switches.task_profiling
        or switches.no_prof
        or switches.validate_only
        or switches.compile_only
        or switches.force_cpu
        or switches.backend != "npu"
        or switches.mode.is_model()
    ):
        return {}
    if switches.test_mode == "framework-api":
        modes = {
            "eager": switches.eager_enabled,
            "graph_cst": switches.cst_switches.enabled,
            "graph_dyn": switches.dyn_switches.enabled,
            "graph_aclgraph": switches.aclgraph_enabled,
        }
    elif switches.test_mode == "aclnn":
        return {key: ("aclnn", key) for key in CORE_METRIC_COLUMNS}
    elif switches.test_mode == "geir":
        modes = {"cst": switches.cst_switches.enabled, "dyn": switches.dyn_switches.enabled}
    elif switches.test_mode == "op":
        modes = {
            "dyn": switches.dyn_switches.enabled,
            "cst": switches.cst_switches.enabled,
            "bin": switches.bin_switches.enabled,
        }
    else:
        return {}
    suffix = "_bin" if switches.test_mode == "geir" and switches.geir_binary else ""
    return {
        f"{mode}{suffix}_{key}": (mode, key) for mode, active in modes.items() if active for key in CORE_METRIC_COLUMNS
    }


def _op_key(name):
    """对齐 Python API、ACLNN API 与 profiling 的算子类型名。"""
    if name.endswith(".default"):
        name = name[: -len(".default")]
    name = name.rsplit(".", 1)[-1]
    for prefix in ("aclnn", "npu_"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    return name.replace("_", "").lower()


class CoreMetrics:
    """按主算子名称或类型匹配，重名时不合并不同 kernel 的数据。"""

    def __init__(self, operator):
        self.target = operator or ""
        self.key = _op_key(self.target)
        self.by_name = {}

    def add(self, row):
        name = (row.get("Name") or row.get("Op Name") or row.get("OP Name") or "").strip()
        op_type = (row.get("Type") or row.get("OP Type") or row.get("Op Type") or "").strip()
        if not self.key or (self.target != name and self.key not in (_op_key(name), _op_key(op_type))):
            return
        fields = self.by_name.setdefault(name or op_type, {})
        for key in CORE_METRIC_COLUMNS:
            raw = row.get(key)
            if raw is None or raw == "":
                continue
            try:
                value = Decimal(raw)
                # 输出列转为 float，过滤转换后溢出的有限 Decimal。
                if not math.isfinite(value) or value < 0:
                    continue
            except (InvalidOperation, TypeError, ValueError):
                continue
            total, count = fields.get(key, (0, 0))
            fields[key] = (total + value, count + 1)

    def result(self, *, required_samples=0):
        if self.target in self.by_name:
            fields = self.by_name[self.target]
        elif len(self.by_name) == 1:
            fields = next(iter(self.by_name.values()))
        else:
            if self.by_name:
                logging.warning(
                    "Ambiguous main kernel for %s: %s; counters left empty", self.target, sorted(self.by_name)
                )
            return {}
        return {key: float(total / count) for key, (total, count) in fields.items() if count >= required_samples}
