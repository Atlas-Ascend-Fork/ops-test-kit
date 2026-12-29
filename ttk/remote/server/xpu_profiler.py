#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""XPU profiler pass——server _run_perf 的采集层。

- torch_xpu_profiler_pass：torch.profiler Self device time（schedule wait/
  warmup/active=runtime）——activities 解析与事件聚合复用 common/profiler/
  torch_profiler 的 resolve_activities / summarize_events 共享引擎（与 E2E
  TorchProfiler 同源）；device_us 仅统计 record_function 标注的 call 阶段，
  标注缺失时回退整轮窗口
- tf_xpu_profiler_pass：tf.profiler.experimental + xplane.pb device plane 解析

错误策略：OP 执行失败 **propagate**（→ FAIL）；仅 profiler 机制失败
（start/stop/readout）degrade 为 NA 并 log——错误分类属 _run_perf 的 HTTP
handler 编排契约，不属采集语义。

peak_memory 不在此层——reset_peak 再执行一遍取峰值是编排动作，由 _run_perf
的 pass 2 完成。"""

__all__ = ["torch_xpu_profiler_pass", "tf_xpu_profiler_pass"]

# Standard Packages
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from ttk.core_modules.common.profiler.torch_profiler import resolve_activities, summarize_events

_CALL_PHASE_ANNOTATION = "ttk_third_party_call"


def _subtree_device_us(evt) -> float:
    """Sum device kernel durations under an event subtree (µs)."""
    total = 0.0
    stack = [evt]
    while stack:
        node = stack.pop()
        for kernel in getattr(node, "kernels", None) or ():
            total += float(getattr(kernel, "duration", 0.0) or 0.0)
        stack.extend(getattr(node, "cpu_children", None) or ())
    return total


def _sum_annotated_device_us(events, annotation):
    """汇总标注子树下的设备内核时长；无标注返回 None（调用方回退整轮窗口）。"""
    total = None
    for evt in events:
        if getattr(evt, "is_user_annotation", False) and getattr(evt, "key", None) == annotation:
            total = (total or 0.0) + _subtree_device_us(evt)
    return total


def torch_xpu_profiler_pass(
    prepare, call, runtime: int, device: str, activities_cfg: list, torch_lib: Optional[str] = None
):
    """torch.profiler Self device time（仅 call 阶段）. Returns (outputs, device_us).

    prepare(): 构造/复位（函数形式 no-op）；call(inst): 执行 __call__，OP 错误传播。
    device_us = 标注子树内 device 内核时长均值；无标注（CPU activity 未开/
    旧 torch）时回退整轮窗口并 log。

    torch_lib='npu' 时走 torch_npu.profiler（torch.profiler 采不到 NPU 内核；
    解析复用 E2E TorchNpuProfiler 的共享实现，单一实现防漂移）。

    配置错误（activities 缺失/未知）raise ValueError（共享 resolve_activities）——
    server config error → 500，非 NA degrade；profiler 机制失败
    （start/stop/readout）→ NA + log。
    """
    if torch_lib == "npu":
        return _torch_npu_profiler_pass(prepare, call, runtime)

    import torch

    activities = resolve_activities(activities_cfg)
    device_us = 0.0
    outputs = None

    def invoke():
        inst = prepare()
        with torch.profiler.record_function(_CALL_PHASE_ANNOTATION):
            return call(inst)

    try:
        _ctx = torch.profiler.profile(
            activities=activities, schedule=torch.profiler.schedule(wait=1, warmup=1, active=runtime, repeat=1)
        )
        prof = _ctx.__enter__()
    except Exception:
        logging.exception("torch.profiler start failed; device_us=NA")
        return outputs, device_us
    try:
        for _ in range(runtime + 2):
            outputs = invoke()
            prof.step()
    finally:
        try:
            _ctx.__exit__(None, None, None)
        except Exception:
            logging.exception("torch.profiler stop failed")
    try:
        call_device_us = _sum_annotated_device_us(prof.events(), _CALL_PHASE_ANNOTATION)
        if call_device_us is None:
            logging.warning(
                "call-phase annotation %r not found in profiler events; device_us falls back to the whole window",
                _CALL_PHASE_ANNOTATION,
            )
            _, call_device_us, _ = summarize_events(prof.key_averages(), device)
        if runtime > 0:
            call_device_us /= runtime
        device_us = call_device_us
    except Exception:
        logging.exception("torch.profiler event aggregation failed; device_us=NA")
    return outputs, device_us


def _torch_npu_profiler_pass(prepare, call, runtime: int):
    """torch_npu.profiler 采集窗（kernel_details.csv 解析与 E2E 共享）。

    语义对齐 torch pass：warmup×1 + runtime 轮 active，per-iteration 平均。
    kernel_details.csv 无标注归属，device_us 仍为整轮窗口。
    OP 执行错误由 invoke 内部传播（→ FAIL，与 torch pass 同契约）；仅
    profiler 机制失败（start/stop/readout）degrade 为 NA + log。
    """
    from ttk.core_modules.common.profiler.torch_profiler import (
        find_npu_profile_csv,
        parse_kernel_details_csv,
        torch_npu_profile_start,
    )

    outdir = tempfile.mkdtemp(prefix="ttk_xpu_npu_prof_")
    outputs = None
    device_us = 0.0

    def invoke():
        return call(prepare())

    try:
        try:
            prof, start_ns = torch_npu_profile_start(outdir, warmup_count=1, active_steps=runtime)
        except Exception:
            # 采集窗起不来不拦数据：回退裸执行保住 outputs（device_us 保持 NA）
            logging.exception("torch_npu.profiler start failed; device_us=NA")
            for _ in range(runtime + 1):
                outputs = invoke()
            return outputs, device_us
        try:
            for _ in range(runtime + 1):
                outputs = invoke()
                prof.step()
        finally:
            try:
                prof.stop()
            except Exception:
                logging.exception("torch_npu.profiler stop failed")
        kernel_csv = find_npu_profile_csv(outdir, start_ns, "kernel_details.csv")
        if kernel_csv:
            kernels, total_device_us = parse_kernel_details_csv(kernel_csv)
            if not kernels:
                logging.warning("NPU performance unavailable: no device kernel records in %s", kernel_csv)
            elif runtime > 0:
                device_us = total_device_us / runtime
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
    return outputs, device_us


_TF_XPLANE_EVENT_CAP = 100000


def _tf_profile_window(invoke, runtime: int, logdir: str):
    """采集窗口：warmup×2（丢弃）→ start → runtime 轮 → stop。

    返回 (started, outputs)：started=False 表示 profiler 启动失败（device_us
    置 NA，跳过解析）；OP 执行错误 propagate（→ FAIL）；stop 失败仅 log。
    """
    import tensorflow as tf

    for _ in range(2):  # warmup (dropped) — errors propagate
        invoke()
    try:
        tf.profiler.experimental.start(logdir)
    except Exception:
        logging.exception("tf.profiler start failed; device_us=NA")
        return False, None
    try:
        outputs = None
        for _ in range(runtime):
            outputs = invoke()
        return True, outputs
    finally:
        try:
            tf.profiler.experimental.stop()
        except Exception:
            logging.exception("tf.profiler stop failed")


def _sum_xplane_device_us(pb_path, xplane_pb2) -> float:
    """device plane 事件 duration_ps/1e6 求和（copy/memcpy 拷贝事件剔除）。

    num_occurrences 不乘（proto3 unset = 0）；扫描有安全上限（病态 proto 防爆）。"""
    xs = xplane_pb2.XSpace()
    xs.ParseFromString(pb_path.read_bytes())
    total = 0.0
    seen = 0
    truncated = False
    for plane in xs.planes:
        if not plane.name.startswith("/device"):
            continue
        meta = {mid: m.name for mid, m in plane.event_metadata.items()}
        for line in plane.lines:
            for ev in line.events:
                if seen >= _TF_XPLANE_EVENT_CAP:
                    truncated = True
                    break
                ev_name = meta.get(ev.metadata_id, "").lower()
                if "copy" in ev_name or "memcpy" in ev_name:
                    continue
                total += ev.duration_ps / 1e6
                seen += 1
            if truncated:
                break
        if truncated:
            break
    if truncated:
        logging.warning("TF xplane event count exceeded %d, truncating", _TF_XPLANE_EVENT_CAP)
    return total


def _load_xplane_pb2():
    """Import xplane_pb2 from the legacy or TSL profiler protobuf layout."""
    try:
        from tensorflow.core.profiler.protobuf import xplane_pb2

        return xplane_pb2
    except ImportError:
        try:
            from tensorflow.tsl.profiler.protobuf import xplane_pb2

            return xplane_pb2
        except ImportError:
            return None


def tf_xpu_profiler_pass(invoke, runtime: int):
    """tf.profiler.experimental + xplane.pb. Returns (outputs, device_us).

    device_us = per-iteration average（device plane events duration_ps/1e6 总和
    / runtime）。两次 warmup 先于 profiled runtime invokes；logdir finally 清理。"""
    xplane_pb2 = _load_xplane_pb2()

    device_us = 0.0
    logdir = tempfile.mkdtemp(prefix="tfprof_")
    try:
        started, outputs = _tf_profile_window(invoke, runtime, logdir)
        if not started:
            return outputs, device_us
        pb_path = next(Path(logdir).rglob("*.xplane.pb"), None)
        if pb_path is None:
            logging.warning("TF profiler wrote no xplane.pb under %s; device_us=NA", logdir)
        elif xplane_pb2 is None:
            logging.warning(
                "xplane_pb2 not importable from tensorflow.core.profiler.protobuf or "
                "tensorflow.tsl.profiler.protobuf; cannot parse %s; device_us=NA",
                pb_path,
            )
        if pb_path and xplane_pb2:
            try:
                total = _sum_xplane_device_us(pb_path, xplane_pb2)
                if runtime > 0:
                    total /= runtime
                device_us = total
            except Exception:
                logging.exception("tf xplane parse failed; device_us=NA")
        return outputs, device_us
    finally:
        shutil.rmtree(logdir, ignore_errors=True)
