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
E2E golden 生成。

- generate_golden_data：模式分发入口（worker 消费），按 XPU/NPU/Disable/Enable 分发
- generate_golden：四级回退——CSV golden_api 列 → e2e 插件 → 同 API 跑 NPU
  （exec_backend 就绪时）→ 同 API 跑 CPU
- _run_api：按 API 名字执行，CPU/NPU 由 backend 参数决定

设备由调用方经 exec_backend 指定（None = CPU；NPU 后端 = 上板），不读
golden_mode。

onnx 域（api_name/golden_api 为 onnx.<OpType>）：Priority 1/3 经
_run_onnx_reference 分发——同一 model_builder 组模 + ReferenceEvaluator
参照，不走 resolve_api/CPU 直调。

All paths use testcase.get_param_plan() to get consistent arg ordering
with profiling.py — same plan, same (*args, **kwargs) layout.
"""

import functools
import logging

import numpy as np

from ttk.core_modules.framework_api.api_param import build_positional_args
from ttk.utilities import DTYPE_PROMOTE_MAP
from ttk.utilities.container import nest_by_distribution
from ttk.utilities.dtypes import DTYPE_MAP

from ..common.backend import detect_framework, resolve_api
from ..common.invoke import Invoke, golden_mode
from ..common.plugin import SpecResolver, get_plugin_function
from ..common.process import process_context
from .adapter import adapter_for_api_name
from .info_keeper import FrameworkApiInfoKeeper
from .utils import backward_inputs, build_plugin_call


def _promote_raw_inputs(testcase, raw_inputs, switches=None):
    """golden_mode=Promote 时按 DTYPE_PROMOTE_MAP 抬高浮点输入精度（fp16/bf16/float8→fp32、
    fp32→fp64），整型不动。

    提升为精确转换、不改值，仅抬高高精度 golden 的中间计算精度——cross_check /
    mix_tolerance 判据要求 golden 是独立于被测双方的高精度真值。对任意 API 一致
    适用（mutable/有状态算子的输出以赋值语义为主，提升后与被测逐位一致）。
    """
    # 模式判定放在此处而非调用点:让 generate_golden 少一层分支。
    # golden_mode_override 由 profiling 侧在 cross_check/mix_tolerance 判据下设置。
    if golden_mode(testcase, switches) != "Promote":
        return raw_inputs
    # TestcaseE2e 暴露的是 flat_tensor_dtypes(与 raw_inputs 一一对齐);
    # flat_input_dtypes 在该类上并不存在,取到 None 会让本函数直接原样返回、Promote 空转。
    flat_dtypes = getattr(testcase, "flat_tensor_dtypes", None)
    if not flat_dtypes:
        return raw_inputs
    promoted = list(raw_inputs)
    for idx, array in enumerate(promoted):
        if array is None or idx >= len(flat_dtypes):
            continue
        dtype = flat_dtypes[idx]
        target = DTYPE_PROMOTE_MAP.get(dtype)
        if (
            DTYPE_MAP.get(dtype) == "complex32"
            and array.dtype == np.float16
            and detect_framework(testcase.api_name) == "torch"
        ):
            # Promote the two lanes before reinterpreting each pair as one complex64 element.
            target = "float32"
        if target is None:
            continue
        try:
            promoted[idx] = array.astype(target)
        except (TypeError, ValueError):
            # 只兜 numpy astype 实际会抛的两类:目标 dtype 非法(TypeError)、值无法转换(ValueError)。
            # 其余异常(如 array 非 ndarray)属调用方传参错误,不在此吞掉。
            logging.warning(f"[golden] promote input#{idx} {flat_dtypes[idx]}->{target} failed, keep original")
    return promoted


def _promote_numpy_tensor(value, target, source_dtype):
    """numpy 载体：astype 升精度副本。"""
    try:
        return value.astype(np.dtype(target))
    except (TypeError, ValueError):
        # 只兜 numpy astype 实际会抛的两类:目标 dtype 非法(TypeError)、值无法转换(ValueError)。
        # 其余异常(如 array 非 ndarray)属调用方传参错误,不在此吞掉。
        logging.warning(f"[golden] promote tensor {source_dtype}->{target} failed, keep original")
        return value


def _promote_tf_tensor(value, target, source_dtype):
    """tf 载体：tf.cast 升精度副本。"""
    import tensorflow as tf

    from ttk.utilities.dtypes import str_to_tf_dtype

    tgt = str_to_tf_dtype(target)
    if tgt is None or value.dtype == tgt:
        return value
    try:
        casted = tf.cast(value, tgt)
        # 载体类型不变：mutable/ref 位保持 Variable（handle 转换/回读均按 isinstance 定位）
        return tf.Variable(casted) if isinstance(value, tf.Variable) else casted
    except (tf.errors.OpError, RuntimeError, TypeError, ValueError, AttributeError):
        # OpError 兜 resource/variant 等不可 cast 的 dtype（UnimplementedError）
        logging.warning(f"[golden] promote tensor {source_dtype}->{target} failed, keep original")
        return value


def _promote_torch_tensor(value, target, source_dtype):
    """torch 载体：.to() 升精度副本。"""
    try:
        from ttk.utilities import str_to_torch_dtype

        tgt = str_to_torch_dtype(target)
    except ImportError:
        return value
    if tgt is None or value.dtype == tgt:
        return value
    try:
        return value.to(tgt)
    except (RuntimeError, TypeError, ValueError, AttributeError):
        logging.warning(f"[golden] promote tensor {source_dtype}->{target} failed, keep original")
        return value


def _promote_tensor_value(value, target, source_dtype):
    """单张量升精度副本：按载体分派 numpy / tf / torch，载体类型不变。

    tf 判型查类级 as_numpy_dtype 属性，不 import tensorflow（torch 进程触达
    TF C 扩展会段错误）；实例级访问在 resource/variant 上会抛 KeyError。
    转换失败告警后原样返回。
    """
    if isinstance(value, np.ndarray):
        return _promote_numpy_tensor(value, target, source_dtype)
    if not hasattr(value, "dtype"):
        return value
    # 查类不查实例：resource/variant 的 as_numpy_dtype getter 抛 KeyError，hasattr 会往外冒。
    if hasattr(type(value.dtype), "as_numpy_dtype"):
        return _promote_tf_tensor(value, target, source_dtype)
    return _promote_torch_tensor(value, target, source_dtype)


def _promoted_golden_inputs(testcase, switches):
    """Promote 时插件 golden 的升精度输入（与 kernel/aclnn 同语义）。

    golden_mode=="Promote"（含判据隐式 override）时，flat 输入张量按
    DTYPE_PROMOTE_MAP 升精度、按 tensor_list_dist 重新嵌套；纯输出槽
    （pure_output_indexes）与 None 槽不动。新建副本，不改 testcase 上的
    共享张量；标量为 python 原生值不升。无可升槽位返回 None。"""
    if golden_mode(testcase, switches) != "Promote":
        return None
    flat = getattr(testcase, "flat_tensors", None)
    dtypes = getattr(testcase, "flat_tensor_dtypes", None)
    if not flat or not dtypes:
        return None
    out_flat = set(getattr(testcase, "pure_output_indexes", None) or ())
    new_flat = list(flat)
    changed = False
    for idx, tensor in enumerate(new_flat):
        if tensor is None or idx >= len(dtypes) or idx in out_flat:
            continue
        target = DTYPE_PROMOTE_MAP.get(dtypes[idx])
        if target is None:
            continue
        promoted = _promote_tensor_value(tensor, target, dtypes[idx])
        if promoted is not tensor:
            new_flat[idx] = promoted
            changed = True
    if not changed:
        return None
    dist = testcase.tensor_list_dist
    return nest_by_distribution(new_flat, dist) if dist else new_flat


def _reset_mutable_inputs(api_name, testcase, raw_inputs):
    """复位 mutable-ref 算子的输入变量：golden 与被测共用同一个 tf.Variable，
    不复位会在被测改写后的状态上计算。复位经 adapter 钩子实现（tf 有效，
    torch 为 no-op）。"""
    try:
        adapter_for_api_name(api_name).reset_mutable_inputs(
            testcase, getattr(testcase, "flat_tensors", None), raw_inputs
        )
    except Exception as _e:  # pragma: no cover
        logging.warning(f"[golden] mutable-ref reset skipped: {_e}")


def _cpu_fast_fail(testcase, api_target, cpu_backend):
    """CPU 执行前置检查：API 无 CPU kernel 或 dtype 不受支持时返回原因串，
    可执行返回 None。"""
    if cpu_backend.is_npu_only(api_target):
        return f"{api_target} is NPU-only (no CPU kernel)"
    if not testcase.is_dtype_support():
        return f"{api_target} skipped: non-native dtype detected"
    return None


def _golden_from_csv_api(testcase, golden_api, raw_inputs, exec_backend, dev_id):
    """按 CSV golden_api 列指定的 API 计算真值。

    exec_backend 为 NPU 后端时在 NPU 上执行（跳过 CPU 前置检查，NPU-only
    的 API 可用）；否则在 CPU 上执行。api_info：golden_api 等于被测 API 时
    复用本例信息，否则独立匹配 overload。
    """
    if golden_api.lower() == "disable":
        return ["SUPPRESSED"]
    if detect_framework(golden_api) == "onnx":
        # onnx golden_api：不走 resolve_api/CPU 直调（onnx.<OpType> 非模块属性，
        # 必抛 ValueError），直接分发 ReferenceEvaluator
        return _run_onnx_reference(golden_api, raw_inputs, testcase)
    api_info = testcase.get_api_info() if golden_api == testcase.api_name else FrameworkApiInfoKeeper().get(golden_api)
    if exec_backend is not None and exec_backend.is_npu():
        return _run_api(golden_api, raw_inputs, testcase, exec_backend, dev_id, api_info=api_info)
    cpu_backend = _get_cpu_backend(detect_framework(testcase.api_name))
    reason = _cpu_fast_fail(testcase, golden_api, cpu_backend)
    if reason:
        logging.warning(f"[golden] golden_api {reason}")
        return ["UNSUPPORTED"]
    return _run_api(golden_api, raw_inputs, testcase, cpu_backend, api_info=api_info)


def _run_onnx_reference(api_name, raw_inputs, testcase):
    """onnx golden：ReferenceEvaluator 跑同一 model_builder 产物（与被测同构）。

    - 参数位经 build_positional_args 重建（与被测侧 plan.build_args 同一装配机器；
      golden_api=onnx.<Op> 时按目标 op 匹配重载）；
    - opset 段随 api_name 透传（onnx.<opset>.<OpType>）：golden 模型与被测 om
      声明同一 opset，ReferenceEvaluator 按声明版本分派实现；
    - 输入 specs 从实际数组重建（dtype 随数组走：Promote 时 raw_inputs 已被
      _promote_raw_inputs 抬精度，ReferenceEvaluator 以 fp32/fp64 计算高精度真值）；
    - attrs 从 testcase.attributes（kw-only 装配，与被测侧 kwargs 同源）；
    - ReferenceEvaluator 不支持的算子/dtype：异常上抛 → Invoke.golden 既有
      GOLDEN_FAILURE 占位（不拖累执行与 perf）。
    """
    import numpy as np

    from .onnx.model_builder import build_input_specs, build_model_proto
    from .onnx.param_extractor import parse_onnx_api_name

    parsed = parse_onnx_api_name(api_name)
    if parsed is None:
        raise RuntimeError(f"onnx golden: cannot parse {api_name}")
    op_type, opset = parsed
    dist = testcase.tensor_list_dist
    nested = nest_by_distribution(list(raw_inputs), dist) if dist else list(raw_inputs)
    golden_info = FrameworkApiInfoKeeper().get(api_name)
    if golden_info is None:
        raise RuntimeError(f"onnx golden: cannot parse {api_name} (schema not in the environment registry)")
    args, kwargs, _ = build_positional_args(
        api_name,
        nested,
        testcase.attributes or {},
        testcase.output_tensor_indexes,
        tensor_distribution=[d > 0 for d in dist] if dist else None,
        api_info=golden_info,
    )
    input_specs, host_inputs = build_input_specs(golden_info, args)
    model = build_model_proto(op_type, input_specs, kwargs, opset=opset)
    from onnx.reference import ReferenceEvaluator

    feed = {name: np.ascontiguousarray(arr) for (name, _shape, _dtype), arr in zip(input_specs, host_inputs)}
    outputs = ReferenceEvaluator(model).run(None, feed)
    return [np.asarray(o) for o in outputs]


def invoke_golden_api(api_name, matched_oidx, resolved, args, kwargs):
    """golden 真值执行的统一调用点：带 TypeError 细节日志的直调包装。

    落点由调用方决定（args 已按 backend 放置，外层 device_scope 控 CPU/NPU），
    本函数不关心设备。被测侧 eager 不走这里（adapter.eager_call）。"""
    try:
        return resolved(*args, **kwargs)
    except TypeError as e:
        from .object_spec import GeneratorSpec

        if any(isinstance(v, GeneratorSpec) for v in list(args) + list(kwargs.values())):
            e = TypeError(
                f"{e} [GENERATOR_SPEC_REQUIRES_CUSTOM_GOLDEN: golden 收到未物化的 "
                "generator spec，默认 API golden 无法消费，需插件 golden 读 spec 复刻随机流]"
            )
        logging.warning(
            f"golden API call {api_name}(oidx={matched_oidx}) failed with TypeError: {e}. "
            f"args={len(args)}, kwargs={list(kwargs.keys())}"
        )
        raise


def generate_golden(testcase, raw_inputs, plugin_path=None, switches=None, backend="cpu", exec_backend=None, dev_id=0):
    """
    Generate golden data using three-level fallback.

    Args:
        testcase: TestcaseE2e
        raw_inputs: list of numpy arrays (flat, one per tensor)
        plugin_path: custom plugin path from SWITCHES
        switches: SWITCHES object
        backend: backend name string (e.g. 'cpu', 'npu')，按字符串透传给插件
        exec_backend: 执行后端对象，设备由它决定：None = 全程 CPU；NPU 后端 =
            插件收 device 串、无插件时同 API 改跑 NPU
        dev_id: NPU 执行时的设备 id（可与被测不同卡）

    Returns:
        list of numpy arrays (golden outputs)
    """
    golden_api = getattr(testcase, "golden_api", None)
    api_name = testcase.api_name

    _reset_mutable_inputs(api_name, testcase, raw_inputs)
    cpu_backend = _get_cpu_backend(detect_framework(api_name))
    # exec_backend 决定设备：传入 NPU 后端则上板，否则全程 CPU
    run_on_npu = exec_backend is not None and exec_backend.is_npu()

    # Promote：抬高浮点输入精度。golden_api 与同 API 路径共用 raw_inputs；
    # 插件路径（func/class）经 _promoted_golden_inputs 收升精度副本；
    # Promote 与 NPU/XPU 模式互斥
    raw_inputs = _promote_raw_inputs(testcase, raw_inputs, switches)

    # --- Priority 1: CSV golden_api column ---
    if golden_api:
        return _golden_from_csv_api(testcase, golden_api, raw_inputs, exec_backend, dev_id)

    # --- Priority 2: Custom plugin via plugin_loader ---
    func = SpecResolver(api_name, "e2e", plugin_path).resolve_golden()
    if func is not None:
        # NPU 时插件收 device 串（输入由框架上板），CPU 时 device=None
        device = f"npu:{dev_id}" if run_on_npu else None
        return _call_plugin_with_plan(testcase, func, switches, backend, device=device)

    # onnx 域：无独立 NPU/CPU 直调语义——ReferenceEvaluator 即 CPU 参照
    # （resolve_api 解析 onnx.<OpType> 必抛 ValueError；om 执行即被测腿本身，
    # 无独立 NPU golden 可言），插件未命中即分发
    if detect_framework(api_name) == "onnx":
        return _run_onnx_reference(api_name, raw_inputs, testcase)

    # --- Priority 2.5: run_on_npu → same API on NPU ---
    if run_on_npu:
        return _run_api(api_name, raw_inputs, testcase, exec_backend, dev_id)

    # --- Priority 3: Same API on CPU ---
    # 前置检查失败返回 UNSUPPORTED（比对按真值缺失落 FAIL，不执行整链）
    reason = _cpu_fast_fail(testcase, api_name, cpu_backend)
    if reason:
        logging.warning(f"[golden] {reason}; provide a custom plugin via --plugin or specify golden_api in CSV")
        return ["UNSUPPORTED"]
    try:
        return _run_api(api_name, raw_inputs, testcase, cpu_backend)
    except Exception as e:
        raise RuntimeError(
            f"{api_name} cannot run on CPU and has no e2e custom plugin. "
            f"Please provide a custom plugin via --plugin or specify golden_api in CSV."
        ) from e


def generate_golden_data(testcase, raw_inputs, switches, backend, dev_id=0, return_struct=None):
    """golden 生成入口（worker 消费）：按模式分发——XPU 占位（真值由三方
    回填）、NPU 设备执行（含性能采集，失败回落 CPU）、Disable 抑制、其余
    CPU 生成；产出后统一 dump_goldens。

    dev_id/return_struct 仅 NPU 分支使用。dump 由 dump_goldens → DataDumper
    统一门控（dump_golden 开关 + no-prof 豁免）。
    """
    from .compare import dump_goldens

    process_ctx = process_context()
    process_ctx.notify_status("OnGenGolden")
    if golden_mode(testcase, switches) == "XPU":
        # XPU：真值由三方执行产出，此处占位；三方采集后回填，缺失整例 FAIL
        golden_nps = ["GOLDEN_FAILURE"]
    elif golden_mode(testcase, switches) == "NPU":
        golden_nps = _generate_npu_golden_with_perf(testcase, raw_inputs, switches, backend, dev_id, return_struct)
    elif switches.golden_mode == "Disable":
        # override=Promote 叠加全局 Disable 时仍抑制
        golden_nps = ["SUPPRESSED"]
    else:
        # Invoke.golden 收敛占位与异常语义（含 golden_api="disable" → SUPPRESSED）
        golden_nps = Invoke.golden(
            testcase,
            functools.partial(
                generate_golden, testcase, raw_inputs, switches.plugin_path, switches, backend.device_type()
            ),
            switches,
        )
    process_ctx.notify_status("OnDumpGolden")
    dump_goldens(testcase, golden_nps, switches)
    return golden_nps


def _generate_npu_golden_with_perf(testcase, raw_inputs, switches, backend, dev_id, return_struct):
    """golden-mode NPU：golden 在设备上执行并采集性能。

    _form 传 exec_backend 时在 NPU 上执行（msprof 采集窗内，经 Invoke.golden），
    不传时在 CPU 上执行；NPU 执行或采集失败回落 CPU。性能经
    testcase.golden_perf/golden_source 回写 return_struct。无 NPU 设备时
    直接在 CPU 上执行。
    """
    from ..common.golden import has_npu_device

    def _form(exec_backend=None, dev_id=0):
        # exec_backend 决定执行设备（None = CPU）
        return generate_golden(
            testcase,
            raw_inputs,
            switches.plugin_path,
            switches,
            backend.device_type(),
            exec_backend=exec_backend,
            dev_id=dev_id,
        )

    def _cpu_placeholder():
        # CPU 执行；包一层 Invoke.golden 把异常转为占位串（无卡路径没有
        # 外层转换点）
        return Invoke.golden(testcase, functools.partial(_form), switches)

    if not has_npu_device():
        # 无 NPU 设备：直接 CPU 生成，不采性能
        logging.warning(
            "[%s] golden-mode NPU: no NPU device capability (torch_npu device detection "
            "failed); CPU golden used, device perf unavailable",
            testcase.testcase_name,
        )
        golden_nps = _cpu_placeholder()
        if return_struct is not None:
            return_struct.set_golden_perf(None, source="cpu")
        return golden_nps

    npu_form = functools.partial(_form, exec_backend=backend, dev_id=dev_id)
    golden_nps = Invoke.golden(
        testcase,
        npu_form,
        switches,
        invoke=lambda _func: _cpu_placeholder(),
        npu_invoke=npu_form,
        dev_id=dev_id,
    )
    if return_struct is not None:
        return_struct.set_golden_perf(getattr(testcase, "golden_perf", None), getattr(testcase, "golden_source", None))
    return golden_nps


def has_dynamic_golden_source(testcase, switches, manual_case=None):
    """Return whether a dynamic-slot case can avoid the CPU default Golden."""
    if switches.golden_mode == "Disable" or str(testcase.golden_api or "").lower() == "disable":
        return True
    if manual_case is not None and manual_case.has_goldens:
        return True
    # A non-disabled golden_api takes priority over plugins and receives the
    # unresolved None slot, so it is not a valid dynamic-slot Golden source.
    if testcase.golden_api:
        return False
    return get_plugin_function(testcase.api_name, "golden", "e2e", switches.plugin_path) is not None


def _call_plugin_with_plan(testcase, func, switches=None, backend="cpu", device=None):
    """Call golden plugin using testcase's param plan — same arg order as profiling.
    Interface is identical to input plugin, except golden returns values.
    Uses testcase.tensors (CPU nested tensors)；Promote 时经 _promoted_golden_inputs
    换升精度副本。

    device 非 None 时（NPU）：args/kwargs 中 torch 张量 .to(device) 上板，
    extra 注入 device 字符串（声明 device 形参或 **kwargs 的插件才收到）；
    返回值经 result_to_numpy 回转。cpu_backend 按本例框架自取（模块级缓存）。

    TF 域 CPU 计划（device=None）套 cpu_device_context：npu_device.open 后
    其 as_default patch 令进程内裸 tf.function 恒路由 NPU，golden 的 CPU
    图（如 fp64 promote 域）在 NPU 无引擎会被 GE 拒绝；context.device
    原语不受该 patch 影响（见 cpu_tf_backend），与输入生成路径同法隔离。"""
    plan = testcase.get_param_plan()
    if plan is None:
        raise RuntimeError(f"No param plan for {testcase.api_name}, cannot call golden plugin")
    cpu_backend = _get_cpu_backend(detect_framework(testcase.api_name))
    use_numpy = cpu_backend.needs_numpy_fallback(testcase)

    if device is None and detect_framework(testcase.api_name) == "tf":
        from ..common.backend.cpu_tf_backend import cpu_device_context

        with cpu_device_context():
            return _call_plugin_body(testcase, func, switches, backend, device, plan, cpu_backend, use_numpy)
    return _call_plugin_body(testcase, func, switches, backend, device, plan, cpu_backend, use_numpy)


def _plugin_tensor_tree(value, device, *, detach=False):
    import torch

    if isinstance(value, (list, tuple)):
        return type(value)(_plugin_tensor_tree(item, device, detach=detach) for item in value)
    if not isinstance(value, torch.Tensor):
        return value
    if detach:
        value = value.detach()
    return value.to(device) if device is not None else value


def _call_plugin_body(testcase, func, switches, backend, device, plan, cpu_backend, use_numpy):
    promoted = _promoted_golden_inputs(testcase, switches)
    nested_inputs = promoted if promoted is not None else testcase.tensors
    backward = getattr(testcase, "backward_mode", False) and detect_framework(testcase.api_name) == "torch"
    if backward:
        # Enable gradients only on private tensor handles, not testcase.tensors.
        nested_inputs = _plugin_tensor_tree(nested_inputs, device, detach=True)
        adapter = adapter_for_api_name(testcase.api_name)
        adapter.eager_prepare_backward(cpu_backend, nested_inputs)
    if isinstance(func, type):
        result = _call_class_golden(testcase, func, plan, switches, nested_inputs, device=device)
    else:
        args, kwargs = build_plugin_call(
            func, testcase, switches, plan, nested_inputs, backend=backend, use_numpy=use_numpy, device=device or "cpu"
        )
        if device is not None:
            args = _plugin_tensor_tree(args, device)
            kwargs = {k: _plugin_tensor_tree(v, device) for k, v in kwargs.items()}
        result = func(*args, **kwargs)
    arrays = cpu_backend.result_to_numpy(result)
    # A plugin returning an explicit sequence owns its output/gradient slots.
    if backward and getattr(result, "requires_grad", False):
        grads = adapter.eager_backward(cpu_backend, result, nested_inputs)
        if grads:
            arrays.extend(cpu_backend.result_to_numpy(grads))
    return arrays


def _call_class_golden(testcase, func, plan, switches, nested_inputs, device=None):
    """按名称绑定类插件，复用函数插件的升精度、设备搬运和反向准备。"""
    from ttk.core_modules.common.invoke import class_accepts_device, instantiate_and_call

    args, kwargs, _extra = plan.build_args(nested_inputs)
    pool = {}
    for name, entries in plan.tensor_param_bindings(nested_inputs).items():
        vals = [kwargs[key] if container == "kwargs" else args[key] for _top_index, container, key, _vararg in entries]
        pool[name] = vals[0] if len(vals) == 1 else vals
    pool.update(testcase.attributes or {})
    pool["test_options"] = getattr(testcase, "test_options", {})
    pool["golden_mode"] = golden_mode(testcase, switches)
    if device is not None:
        pool = {k: _plugin_tensor_tree(v, device) for k, v in pool.items()}
    if class_accepts_device(func):
        pool["device"] = device or "cpu"
    return instantiate_and_call(func, pool)


_cpu_backend_cache = {}


def _get_cpu_backend(framework="torch"):
    """按框架取 CPU 后端（进程内缓存）。"""
    if framework not in _cpu_backend_cache:
        if framework == "tf":
            from ..common.backend.cpu_tf_backend import CpuTfBackend

            _cpu_backend_cache[framework] = CpuTfBackend()
        elif framework == "onnx":
            from ..common.backend.onnx_backend import CpuOnnxBackend

            _cpu_backend_cache[framework] = CpuOnnxBackend()
        else:
            from ..common.backend.cpu_torch_backend import CpuTorchBackend

            _cpu_backend_cache[framework] = CpuTorchBackend()
    return _cpu_backend_cache[framework]


def _complex32_view(tensor, testcase, idx):
    """Restore the complex element layout from the real/imaginary storage used by NumPy."""
    import torch

    storage = torch.view_as_complex(tensor)
    return torch.as_strided(
        storage, testcase.flat_tensor_view_shapes[idx], testcase.flat_view_stride(idx), testcase.flat_view_offset(idx)
    )


def _run_api(api_name, raw_inputs, testcase, backend, dev_id=0, api_info=None):
    """按 API 名字执行并返回 numpy 列表；backend 决定 CPU/NPU 落点。

    - NPU：先 set_device(dev_id)（TF 侧会 open npu_device 并设为默认设备，
      此后 TF 张量落在 NPU；torch 幂等），torch 输入 to_device 拷贝上板，
      执行在 device_scope(dev_id) 内
    - CPU：device_scope(0) 显式落 CPU（TF 侧进程默认设备可能是 NPU，不
      钉住时 mutable 变量会被 placer 连带上板）
    - TF 量化 dtype 须显式转换；mutable 槽转 tf.Variable；TF 裸 eager 落
      CPU，NPU 执行经 adapter.wrap_eager 用 tf.function 触发 GE 分发
    - api_info 给定时按指定 API 的签名绑定参数（golden_api 路径），否则用
      本例 param plan（同 API 路径）；TensorList 嵌套以本例声明为准
    """
    from ttk.utilities import get
    from ttk.utilities.container import nest_by_distribution

    from .api_param import build_positional_args
    from .tf.param_extractor import mutable_flat_indexes

    dist = testcase.tensor_list_dist
    on_npu = backend.is_npu()
    scope_dev = dev_id if on_npu else 0
    mutable_idx = mutable_flat_indexes(api_name) if not any(d > 0 for d in (dist or ())) else ()
    flat_dtypes = getattr(testcase, "flat_tensor_dtypes", None) or ()
    if on_npu:
        backend.set_device(dev_id)
    with backend.device_scope(scope_dev):
        inputs = []
        for idx, x in enumerate(raw_inputs):
            if x is None:
                inputs.append(None)
                continue
            if hasattr(backend, "tf_device_type"):
                # TF：量化 dtype 的 numpy 存储是普通整型，须按声明 dtype 显式
                # 转换；落点随 backend 的默认设备
                from ttk.utilities.dtypes import tf_quantized_dtype

                tf_dtype = tf_quantized_dtype(get(flat_dtypes, idx))
                if tf_dtype is not None:
                    import tensorflow as tf

                    inputs.append(tf.convert_to_tensor(x.copy(), dtype=tf_dtype))
                    continue
                inputs.append(backend.from_numpy(x.copy()))
                continue
            # torch：to_device 收 numpy 数组（内部 from_numpy + 上板）；
            # CPU 直接 from_numpy
            tensor = backend.to_device(x.copy(), dev_id) if on_npu else backend.from_numpy(x.copy())
            if DTYPE_MAP.get(get(flat_dtypes, idx)) == "complex32" and x.dtype in (np.float16, np.float32):
                tensor = _complex32_view(tensor, testcase, idx)
            inputs.append(tensor)
        # mutable 槽与张量参数按位对位；TensorList 会造成 flat 下标偏移，此时
        # 不启用（mutable-ref 算子没有 TensorList 参数；dist 编码：0=普通张量，
        # >0=TensorList）
        # 非 TF 前缀在 _api_info 内短路：torch 进程后加载 TF 的 C 扩展会段错误
        if mutable_idx:
            import tensorflow as tf

            for idx in mutable_idx:
                if idx < len(inputs) and inputs[idx] is not None:
                    inputs[idx] = tf.Variable(inputs[idx])
    nested = nest_by_distribution(inputs, dist) if dist else inputs

    if api_info is not None:
        # 按指定 API 的签名绑定参数
        args, kwargs, oidx = build_positional_args(
            api_name,
            nested,
            testcase.attributes or {},
            testcase.output_tensor_indexes,
            tensor_distribution=[d > 0 for d in dist] if dist else None,
            api_info=api_info,
        )
    else:
        plan = testcase.get_param_plan()
        args, kwargs, _ = plan.build_args(nested)
        oidx = plan.overload_index

    return _exec_and_convert(
        api_name, args, kwargs, oidx, backend, dev_id=scope_dev, backward_mode=getattr(testcase, "backward_mode", False)
    )


def _exec_and_convert(api_name, args, kwargs, overload_index=0, cpu_backend=None, dev_id=0, backward_mode=False):
    """Execute API and convert result to list of numpy arrays.

    dev_id 仅 NPU 分支使用（CPU 恒 0）；backend 为 NPU 时经
    adapter.wrap_eager 包装（TF 裸 eager 落 CPU，GE 分发须 tf.function），
    调用在 backend.device_scope(dev_id) 内进行。
    """
    from ..common.backend import detect_framework

    resolved, is_tensor_method = resolve_api(api_name)
    if cpu_backend is None:
        cpu_backend = _get_cpu_backend(detect_framework(api_name))
    if cpu_backend.is_npu():
        resolved = adapter_for_api_name(api_name).wrap_eager(resolved, api_name, cpu_backend)
    # tf.raw_ops.Resource* 的 DT_RESOURCE 位: tf.Variable 须显式传 .handle
    # (op 边界会自动解引用为值); args 按下标、kwargs 按名对位, 就地替换。
    # 无输出有状态算子的输出回读: 须在替换前快照变量(替换后 args/kwargs 里
    # 只剩 handle, Variable 引用丢失), 调用后读取更新值 —— 与设备侧回读同序
    from .tf.param_extractor import collect_mutable_variables, convert_variables_to_handles, read_mutable_values

    mutable_vars = collect_mutable_variables(api_name, args, kwargs)
    convert_variables_to_handles(api_name, args, kwargs)
    from .golden import invoke_golden_api  # 惰性：execute↔golden 调用链方向

    backward_adapter = (
        adapter_for_api_name(api_name) if backward_mode and detect_framework(api_name) == "torch" else None
    )
    grad_inputs = backward_inputs(args, kwargs) if backward_mode else ()
    with cpu_backend.device_scope(dev_id):
        if backward_adapter is not None:
            from .utils import _eager_mutable_keys

            backward_adapter.eager_prepare_backward(cpu_backend, grad_inputs)
            inplace = backward_adapter.is_inplace(resolved, is_tensor_method)
            keys = _eager_mutable_keys(backward_adapter, api_name, args, kwargs, inplace)
            if keys:
                args = list(args)
                cpu_backend.prepare_mutable_rounds(args, kwargs, keys, 1)(0)
        if is_tensor_method:
            if args[0] is None:
                return [None]
            result = invoke_golden_api(api_name, overload_index, getattr(args[0], resolved), args[1:], kwargs)
        else:
            result = invoke_golden_api(api_name, overload_index, resolved, args, kwargs)
        grads = (
            backward_adapter.eager_backward(cpu_backend, result, grad_inputs) if backward_adapter is not None else None
        )
    nps = cpu_backend.result_to_numpy(result)
    if grads:
        nps.extend(cpu_backend.result_to_numpy(grads))
    if result is None and mutable_vars:
        nps = read_mutable_values(mutable_vars)
    return nps
