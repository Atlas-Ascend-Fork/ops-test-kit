#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""torch 系 profiler。

torch 生态的两个互斥分支（factory 按 torch.* 前缀二选一，永不独立被选，
故同族同居一文件）+ 共享引擎函数：

- TorchProfiler：torch.profiler（torch.* 非 NPU——CPU 本地 / 远端加速卡同构）
- TorchNpuProfiler：torch_npu.profiler（torch.*/torch_npu.* × NPU——dispatcher
  可见、schedule 采集时 step 过滤、图模式 Model ID 过滤）
- resolve_activities / summarize_events / _is_device_kernel：共享引擎，
  E2E TorchProfiler 与 server 的 torch_xpu_profiler_pass 同源消费
  （activities 数据驱动解析 + key_averages 事件树拍平聚合）
"""

import csv
import json
import logging
import math
import os
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from typing import Optional

from .base import (
    FrameworkProfiler,
    KernelDetails,
    KernelInfo,
    ProfileResult,
    _self_device_time,
)
from .core_metrics import CoreMetrics


def _is_device_kernel(evt) -> bool:
    """只保留真实设备内核条目，供 device_us 求和使用。

    key_averages() 是把 profiler 的**事件树拍平**后的列表。树上同一段设备
    时间会以三种不同身份各出现一次，若不加区分地全部相加，等于把它重复计入：

        key_averages()
        │
        ├─ ProfilerStep*        容器 span（schedule() 每轮自动插入，覆盖整轮）
        │                       剔除：量纲不同（跨度≠忙碌）且层级上已包住下面两类
        ├─ aten::xxx            CPU 侧算子（主机端记录）
        │                       剔除：与内核条目是同一段时间的两种视角
        └─ xxx（内核名）         真正的设备内核条目
                                保留：唯一应该求和的对象
    """
    name = getattr(evt, "key", "")
    return not name.startswith(("ProfilerStep", "aten::", "cuda"))


def resolve_activities(activities_cfg):
    """Data-driven ProfilerActivity resolution（属性名列表 → 枚举列表）。

    未知名 raise ValueError 并列出合法值——E2E TorchProfiler 与 server
    torch pass 的配置错误同型（config error 上抛，非 NA 降级）。
    """
    from torch.profiler import ProfilerActivity

    activities = []
    for name in activities_cfg:
        try:
            activities.append(getattr(ProfilerActivity, name))
        except AttributeError:
            valid = [n for n in dir(ProfilerActivity) if not n.startswith("_")]
            raise ValueError(f"unknown ProfilerActivity '{name}'; valid: {valid}") from None
    return activities


def summarize_events(events, device: str, device_time_attr: Optional[str] = None):
    """Flatten torch.profiler key_averages() into KernelInfo aggregates.

    过滤：_is_device_kernel 剔除容器 span / CPU 算子 / host API 的重复
    视角；self_* 纯自身时间经 _self_device_time 三候选回退（见 base）。
    device_us == 0 的条目不入列（对总和贡献亦为 0）。

    Returns (kernels, total_device_us, total_cpu_us)。total_cpu_us 对
    **所有**事件求和（含非内核条目——CPU 时间不按设备身份剔除）。
    """
    kernels = []
    total_device_us = 0.0
    total_cpu_us = 0.0
    for evt in events:
        total_cpu_us += getattr(evt, "cpu_time_total", 0.0)
        if not _is_device_kernel(evt):
            continue
        device_us = _self_device_time(evt, device, device_time_attr)
        if device_us > 0:
            kernels.append(
                KernelInfo(
                    name=evt.key,
                    device_us=device_us,
                    calls=evt.count,
                    avg_us=device_us / max(evt.count, 1),
                )
            )
            total_device_us += device_us
    return kernels, total_device_us, total_cpu_us


class TorchProfiler(FrameworkProfiler):
    """Profiler for torch using torch.profiler. Works on both CPU and accelerators.

    Hardware-neutral: activities come from
    ``backend.profile["profiler"]["activities"]`` (a list of ProfilerActivity
    attribute names like "CPU"/"CUDA"/"MLU"/"MUSA") rather than a string compare
    on torch_lib. ``_device_acts`` is the non-CPU subset; ``result`` reports
    device kernels via the shared ``summarize_events`` engine.
    """

    def __init__(self, backend):
        from torch.profiler import profile

        cfg = backend.profile["profiler"]
        self._prof = profile(activities=resolve_activities(cfg["activities"]), record_shapes=True)
        # Non-CPU activity names (e.g. ["MLU"]); empty for CPU-only profiles.
        self._device_acts = [a for a in cfg["activities"] if a != "CPU"]
        self._device_time_attr = cfg.get("device_time_attr")
        # device key for _self_device_time legacy fallback (self_{device}_time_total).
        # device = profile["torch_lib"] (mlu/musa/...), NOT the activity name
        # (activity name is a ProfilerActivity enum; torch_lib is the torch module attr).
        self._device = backend.profile["torch_lib"]

    def __enter__(self):
        self._prof.__enter__()
        return self

    def __exit__(self, *exc):
        return self._prof.__exit__(*exc)

    def result(self, repeat_count) -> ProfileResult:
        events = self._prof.key_averages()
        kernels, total_device_us, total_cpu_us = summarize_events(events, self._device, self._device_time_attr)

        if self._device_acts:
            return ProfileResult(
                elapsed_us=total_device_us / max(repeat_count, 1),
                kernel_details=KernelDetails(
                    kernels=kernels,
                    total_device_us=total_device_us,
                    total_cpu_us=total_cpu_us,
                ),
                source="torch",
            )

        # CPU backend: no device timing, only CPU wall-clock
        return ProfileResult(
            elapsed_us=0.0,
            kernel_details=KernelDetails(
                kernels=[],
                total_device_us=0.0,
                total_cpu_us=total_cpu_us / max(repeat_count, 1),
            ),
            source="torch",
        )


def torch_npu_profile_start(outdir: str, warmup_count: int = 0, active_steps: int = 1):
    """Start a torch_npu.profiler session; returns (prof, start_time_ns).

    E2E TorchNpuProfiler 与 remote server torch pass（torch_lib=npu 分支）
    共享——单一实现防漂移。schedule: wait=0, warmup=warmup_count,
    active=active_steps, repeat=1（每轮 prof.step() 推进；prof.stop() 由
    调用方负责）。导出走 tensorboard_trace_handler(outdir)。
    """
    from torch_npu.profiler import (
        AiCMetrics,
        ExportType,
        ProfilerActivity,
        ProfilerLevel,
        _ExperimentalConfig,
        profile,
        schedule,
        tensorboard_trace_handler,
    )

    experimental_config = _ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1,
        aic_metrics=AiCMetrics.PipeUtilization,
        export_type=ExportType.Text,
    )
    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        record_shapes=True,
        experimental_config=experimental_config,
        schedule=schedule(wait=0, warmup=warmup_count, active=active_steps, repeat=1),
        on_trace_ready=tensorboard_trace_handler(outdir),
    )
    start_time_ns = time.time_ns()
    prof.start()
    return prof, start_time_ns


def find_npu_profile_csv(outdir: str, start_time_ns: int, filename: str, context_name: str = "unknown"):
    """Only consider CSVs written since start_time_ns, never old traces.

    E2E TorchNpuProfiler 与 remote server torch pass 共享的查找逻辑
    （mtime ≥ start 过滤，多 trace 子目录取最新 mtime）。
    """
    matches = []
    for root, _, files in os.walk(outdir):
        if filename in files:
            path = os.path.join(root, filename)
            try:
                if os.stat(path).st_mtime_ns >= start_time_ns:
                    matches.append(path)
            except FileNotFoundError:
                continue  # removed between listdir and stat (concurrent cleanup)
    if not matches:
        logging.warning(
            "NPU profiler has no new %s for %s in %s; historical traces are not reused. "
            "Check profiler export logs and directory permissions.",
            filename,
            context_name,
            outdir,
        )
        return None
    return max(matches, key=os.path.getmtime)


def _kernel_row_value(row, graph=False):
    """Return (name, duration_us) for a row worth counting, else None.

    eager 丢弃预热逃逸的空 Step 行。图模式按 Model ID 排除图外任务。
    提前启动采集的图模式还需在汇总前排除首调和预热。
    """
    if graph:
        try:
            model_id = int(row.get("Model ID", ""))
        except (ValueError, TypeError):
            return None
        if not 0 <= model_id < 0xFFFFFFFF:
            return None
    elif not row.get("Step Id", "").strip():
        return None
    name = row.get("Name", "").strip()
    try:
        duration = float(row.get("Duration(us)", 0))
    except (ValueError, TypeError):
        return None
    return (name, duration) if name and duration > 0 else None


def _read_graph_trace(csv_path, replay_count):
    """仅缺步时读取同目录 trace，保留微秒时间戳中的纳秒位。"""
    logging.info("Resolving missing graph steps from the trace for %s", csv_path)
    with open(os.path.join(os.path.dirname(csv_path), "trace_view.json"), encoding="utf-8-sig") as stream:
        events = json.load(stream, parse_float=Decimal)
    if isinstance(events, dict):
        events = events["traceEvents"]

    # TorchAir 和 ACLGraph 的提交接口不同，按 CANN 主机事件与 MODEL_EXECUTE 的连接号配对。
    cann_pids = {
        e["pid"] for e in events if e.get("name") == "process_name" and (e.get("args") or {}).get("name") == "CANN"
    }
    steps, launches, models = [], defaultdict(list), defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        args = event.get("args") or {}
        connection = args.get("connection_id")
        if name.startswith("ProfilerStep#"):
            start = Decimal(event["ts"])
            steps.append((int(name.split("#", 1)[1]), start, start + Decimal(event["dur"])))
        elif connection is not None and (event.get("pid") in cann_pids or name.endswith("aclmdlRIExecuteAsync")):
            launches[connection].append(event.get("ts"))
        elif name == "MODEL_EXECUTE":
            models[str(args.get("Model Id"))].append((event.get("ts"), connection))

    if sorted(i for i, _, _ in steps) != list(range(replay_count + 1)):
        raise ValueError("incomplete or duplicate graph profiler steps")
    counts = Counter(conn for records in models.values() for _, conn in records)
    return steps, launches, models, counts


def _model_replays(trace, model):
    """只校验待补步号的模型。按连接号找提交所在的主机步，按设备执行起点划分各轮。"""
    steps, launches, models, counts = trace
    starts, indices = [], []
    for start, connection in sorted((Decimal(ts), conn) for ts, conn in models[model]):
        if counts[connection] != 1 or len(launches[connection]) != 1:
            raise ValueError(f"missing or ambiguous graph launch for model {model}")
        launch = Decimal(launches[connection][0])
        matches = [step for step, begin, end in steps if begin <= launch < end]
        if len(matches) != 1:
            raise ValueError("Graph launch has no unique profiler step")
        step = matches[0]
        if not start.is_finite() or (starts and (start <= starts[-1] or step < indices[-1])):
            raise ValueError("inconsistent graph execution order")
        starts.append(start)
        indices.append(step)
    # 缺失整次执行时，不能把本轮的核误归到上一轮或预热。
    if not set(range(1, len(steps))).issubset(indices):
        raise ValueError(f"incomplete graph model executions for model {model}")
    return starts, indices


def _kernel_samples(reader, graph, replay_count, csv_path):
    """首调和预热在第 0 步，正式回放的图内核及次数须一致。"""
    replays = [Counter() for _ in range(replay_count)]
    trace, models = None, {}
    for row in reader:
        value = _kernel_row_value(row, graph)
        if value is None:
            continue
        name, duration = value
        if replays:
            model = row["Model ID"].strip()
            step = (row.get("Step Id") or "").strip()
            if not step:
                trace = trace or _read_graph_trace(csv_path, replay_count)
                if model not in models:
                    models[model] = _model_replays(trace, model)
                step = _missing_replay_step(row, *models[model])
            if step == "0":
                continue
            if not step.isdecimal() or not 1 <= int(step) <= replay_count or not math.isfinite(duration):
                raise ValueError(f"invalid graph replay sample at step {step!r}")
            replays[int(step) - 1][(model, name)] += 1
        yield row, name, duration
    if replays and any(step != replays[0] for step in replays[1:]):
        raise ValueError("incomplete or inconsistent graph replay steps")


def _missing_replay_step(row, starts, indices):
    start = Decimal(row["Start Time(us)"])
    index = bisect_right(starts, start) - 1
    if not start.is_finite() or index < 0:
        raise ValueError("Graph kernel has no matching model execution")
    return str(indices[index])


def parse_kernel_details_csv(csv_path, aclgraph=False, graph=False, *, core_metrics=None, repeat_count=0):
    """Parse kernel_details.csv for per-kernel device timing.

    过滤规则见 _kernel_row_value（eager 丢空 Step Id / graph 统一丢图外
    Model ID，aclgraph 归 graph 规则）。Graph timing includes all
    captured models, but not graph-external input copies.

    E2E TorchNpuProfiler 与 remote server torch pass 共享（单一实现防漂移）。
    """
    use_graph = graph or aclgraph
    kernels_map = {}  # name -> {total_us, calls, max_us, min_us}
    total_device_us = 0.0
    replay_count = repeat_count if use_graph else 0

    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if replay_count and reader.fieldnames:
                aliases = {"Step ID": "Step Id", "Model Id": "Model ID"}
                aliases = {k: v for k, v in aliases.items() if v not in reader.fieldnames}
                reader.fieldnames = [aliases.get(h, h) for h in reader.fieldnames]
            if use_graph and "Model ID" not in (reader.fieldnames or ()):
                label = "ACLGraph" if aclgraph else "Graph-mode"
                logging.warning("%s performance unavailable: Model ID missing in %s", label, csv_path)
                return [], 0.0
            for row, name, duration in _kernel_samples(reader, use_graph, replay_count, csv_path):
                if core_metrics is not None:
                    core_metrics.add(row)
                total_device_us += duration
                info = kernels_map.get(name)
                if info is None:
                    kernels_map[name] = {
                        "total_us": duration,
                        "calls": 1,
                        "max_us": duration,
                        "min_us": duration,
                    }
                else:
                    info["total_us"] += duration
                    info["calls"] += 1
                    info["max_us"] = max(info["max_us"], duration)
                    info["min_us"] = min(info["min_us"], duration)
    except Exception as e:
        logging.warning(f"Failed to parse {csv_path}: {e}")
        if replay_count:
            return [], 0.0

    if aclgraph:
        if kernels_map:
            logging.info(
                "ACLGraph device performance includes captured graph kernels only; "
                "graph-external tasks are excluded. Full trace: %s",
                csv_path,
            )
        else:
            logging.warning(
                "ACLGraph performance unavailable: no captured graph kernels with valid Step Id/Model ID in %s; "
                "check graph capture and profiler output",
                csv_path,
            )
    kernels = [
        KernelInfo(
            name=name,
            device_us=info["total_us"],
            calls=info["calls"],
            avg_us=info["total_us"] / info["calls"],
            max_us=info["max_us"],
            min_us=info["min_us"],
        )
        for name, info in kernels_map.items()
    ]
    return kernels, total_device_us


# operator_details.csv 没有 Step Id，用两个空标记框定回放，避免把编译和预热计入 Host 耗时。
_REPLAY_BEGIN = "TTK:GraphBegin"
_REPLAY_END = "TTK:GraphEnd"


def _mark_replay_boundary(name):
    from torch.autograd.profiler import record_function

    with record_function(name):
        pass


def parse_operator_cpu_time(csv_path, *, capture_replays=False):
    """Parse operator_details.csv for total CPU time."""
    total_cpu_us = 0.0
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            active = not capture_replays
            for row in reader:
                if capture_replays:
                    if row.get("Name") == _REPLAY_BEGIN:
                        active = True
                        continue
                    if row.get("Name") == _REPLAY_END:
                        if active:
                            return total_cpu_us
                        break
                    if not active:
                        continue
                try:
                    cpu_us = float(row.get("Host Self Duration(us)", 0))
                except (ValueError, TypeError):
                    continue
                total_cpu_us += cpu_us
    except Exception as e:
        logging.warning(f"Failed to parse {csv_path}: {e}")
    if capture_replays:
        logging.warning("Graph host performance unavailable: missing replay boundaries in %s", csv_path)
        return None
    return total_cpu_us


class TorchNpuProfiler(FrameworkProfiler):
    """Profiler for NPU using torch_npu.profiler.

    Uses torch_npu.profiler.profile (start/step/stop) and parses the exported
    kernel_details.csv / operator_details.csv for device-side timing.
    采集/解析内核已提为模块级共享函数（torch_npu_profile_start /
    find_npu_profile_csv / parse_kernel_details_csv / parse_operator_cpu_time），
    供 remote server torch pass（torch_lib=npu）复用。
    """

    def __init__(self, backend, config):
        """config: ProfilerConfig（工厂已就绪；enabled 分支在工厂先行裁决）。"""
        self._testcase_name = config.testcase_name or "unknown"
        self._outdir = os.path.join(config.root_path, "msprof", "e2e", self._testcase_name)
        os.makedirs(self._outdir, exist_ok=True)
        self._warmup_count = config.warmup_count
        self._api_name = config.api_name
        self._aclgraph = config.aclgraph
        # aclgraph 是图模式的子集（torch.compile + npugraph_ex），过滤规则共用 graph
        self._graph = config.graph or config.aclgraph
        self.capture_replays = config.graph_replays if self._graph else 0
        self._start_time_ns = 0
        self._prof = None

    def __enter__(self):
        self._replaying = False
        # 图模式采集第 0 步以保留首调信息，汇总只计其后的正式执行。
        warmup = 0 if self.capture_replays else self._warmup_count
        self._prof, self._start_time_ns = torch_npu_profile_start(
            self._outdir, warmup, active_steps=self.capture_replays + 1
        )
        return self

    def step(self):
        if self._prof:
            self._prof.step()
            if self.capture_replays and not self._replaying:
                _mark_replay_boundary(_REPLAY_BEGIN)
                self._replaying = True

    def __exit__(self, *exc):
        if self._prof:
            try:
                if self._replaying:
                    _mark_replay_boundary(_REPLAY_END)
                self._prof.step()
            finally:
                self._prof.stop()

    def result(self, repeat_count) -> ProfileResult:
        kernel_csv = self._find_csv("kernel_details.csv")
        operator_csv = self._find_csv("operator_details.csv")

        kernels = []
        total_device_us = 0.0
        total_cpu_us = None if self.capture_replays else 0.0
        core_metrics = CoreMetrics(self._api_name)

        if kernel_csv:
            kernels, total_device_us = parse_kernel_details_csv(
                kernel_csv,
                aclgraph=self._aclgraph,
                graph=self._graph,
                core_metrics=core_metrics,
                repeat_count=self.capture_replays,
            )
            if not kernels and not self._aclgraph:
                logging.warning(
                    "NPU performance unavailable: no device kernel records with valid Step Id in %s", kernel_csv
                )
        if operator_csv:
            total_cpu_us = parse_operator_cpu_time(operator_csv, capture_replays=bool(self.capture_replays))

        return ProfileResult(
            elapsed_us=total_device_us / max(repeat_count, 1),
            kernel_details=KernelDetails(
                kernels=kernels,
                total_device_us=total_device_us,
                total_cpu_us=total_cpu_us,
            ),
            source="torch_npu",
            core_metrics=core_metrics.result() if kernels else {},
        )

    def _find_csv(self, filename):
        return find_npu_profile_csv(self._outdir, self._start_time_ns, filename, self._testcase_name)

    # ── 兼容封装：历史调用点/测试直接以类方法消费（语义与模块级共享函数一致）──
    @staticmethod
    def _kernel_row_value(row, graph=False):
        return _kernel_row_value(row, graph)

    @classmethod
    def _parse_kernel_details(cls, csv_path, aclgraph=False, graph=False):
        return parse_kernel_details_csv(csv_path, aclgraph=aclgraph, graph=graph)

    @staticmethod
    def _parse_operator_cpu_time(csv_path):
        return parse_operator_cpu_time(csv_path)
