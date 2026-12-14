#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TF 图模式执行器：tf.function 原生图编译，npu_device 内部处理 NPU 分发
（无独立编译器后端；对应 torch 侧 graph_runner.py 的 torch.compile + torchair）。"""

import logging

from ttk.core_modules.common.testcase.batch import resolve_deterministic_level
from ttk.utilities.container import nest_by_distribution

from ...common.invoke import Invoke
from ..utils import compute_output_md5, finalize_det_status, prepare_device_args, resolve_npu_preprocess_hook
from .node_naming import unique_node_name

WARMUP_COUNT = 1


def _build_input_signature(testcase, dynamic):
    """Build tf.TensorSpec list from testcase tensor_view_shapes/dtypes.

    static (dynamic=False): fixed shapes → corresponds to -c/--const
    dynamic (dynamic=True):  None dimensions → corresponds to -d/--dynamic
    complex32: TF 无原生类型，签名为 fp16 + 尾维 [2]（与 eager 喂入的
    lanes 形态一致，数据量等于声明 shape 的 complex32 元素）。

    Returns (signature, sig_idx): signature is the TensorSpec list (or None),
    sig_idx lists the flat tensor index each signature entry binds to.
    Raises ValueError when a dtype cannot be mapped to tf.dtype — fail-fast,
    不静默降级为无签名自动 trace（否则静态模式语义变成动态、对外仍报 static）。
    """
    import tensorflow as tf

    from ttk.utilities.dtypes import DTYPE_MAP, str_to_tf_dtype

    from .param_extractor import declared_inplace_indexes, mutable_flat_indexes

    sig = []
    sig_idx = []
    flat_shapes = testcase.flat_tensor_view_shapes
    flat_dtypes = testcase.flat_tensor_dtypes
    # const 来源的 0-D 位不进 signature：GE infershape 要求其以 Const 节点
    # 进入图，由 TfGraphWrapper 闭包（Python 标量）而非 Placeholder 提供
    const_indexes = getattr(testcase, "const_input_indexes", None) or set()
    # mutable-ref 位不进 signature：tf.function 按 TensorSpec 追踪会把
    # tf.Variable 降级为 SymbolicTensor，state_ops.*scatter 系列随即在
    # ref.handle/_lazy_read 上崩溃；ref 只能经闭包捕获保持 Variable 身份
    # (见 param_extractor.py 与 TfGraphWrapper._build_kw_function)。
    # CSV 声明的被写位（inplace_input_indexes）同样按闭包捕获处理
    dist = testcase.tensor_list_dist or ()
    mutable_idx = set(mutable_flat_indexes(testcase.api_name)) if not any(d > 0 for d in dist) else set()
    mutable_idx |= set(declared_inplace_indexes(testcase))
    for idx, (shape, dtype_str) in enumerate(zip(flat_shapes, flat_dtypes)):
        if shape is None or idx in const_indexes or idx in mutable_idx:
            continue
        dims = list(shape) if not dynamic else [None] * len(shape)
        if DTYPE_MAP.get(dtype_str, dtype_str) == "complex32":
            tf_dtype = tf.float16
            dims = [*dims, 2]
        else:
            tf_dtype = str_to_tf_dtype(dtype_str)
            if tf_dtype is None:
                raise ValueError(f"Cannot map dtype {dtype_str} to tf.dtype for input_signature")
        sig.append(tf.TensorSpec(dims, tf_dtype))
        sig_idx.append(idx)
    return (sig if sig else None), sig_idx


def execute_tf_graph(
    testcase,
    backend,
    dev_id,
    switches,
    plan,
    resolved,
    is_tensor_method,
    is_inplace,
    raw_inputs,
    dynamic,
    is_aclgraph=False,
    deterministic_level=None,
):
    """TF 图模式执行（tf.function + profiling）。

    is_tensor_method/is_inplace 恒 False（与 torch execute_graph 签名对齐，
    调用方可用同一 graph_fn）；dynamic=True 用动态 shape input_signature。
    返回 (nps, ProfileResult, det_status, err_msg)，失败时 nps=[]。"""
    if is_aclgraph:
        logging.warning("aclgraph mode not supported for TF, skipping")
        return [], None, None, None
    if tuple(getattr(testcase, "dyn_input_slot_indexes", ()) or ()):
        logging.error(f"TF graph mode does not support -1 dynamic slots: {testcase.testcase_name}")
        return [], None, None, f"TF graph mode does not support -1 dynamic slots: {testcase.testcase_name}"

    mode_str = "dynamic" if dynamic else "static"
    logging.info(f"Executing TF graph mode: {mode_str}")

    try:
        args, kwargs = prepare_device_args(testcase, backend, dev_id, plan, raw_inputs)
        if backend.is_npu():
            preprocess_result = Invoke.npu_preprocess(
                testcase,
                resolve_npu_preprocess_hook(testcase, switches),
                switches,
                device_args=(args, kwargs),
                device_scope=lambda: backend.device_scope(dev_id),
            )
            if preprocess_result is not None:
                raise RuntimeError(
                    "NPU_PREPROCESS_FAILURE: TF graph mode does not support npu_preprocess tensor materialization"
                )

        wrapper = TfGraphWrapper(
            resolved,
            testcase,
            plan,
            dynamic,
            call_args=args,
            call_kwargs=kwargs,
            graph_tag=testcase.testcase_name,
        )

        from .param_extractor import (
            collect_mutable_variables,
            is_tf_variable,
            read_mutable_values,
        )

        # mutable-ref 变量经闭包捕获，resource 句柄在 trace 时固化，无法像 eager
        # 路径那样在窗口外换新克隆、窗口内纯引用替换。改为两阶段(基准测试常规
        # 模式)：Phase 1 带复位跑正确性(窗口外)，Phase 2 纯图执行跑计时(窗口内
        # 无复位 op，采集天然干净，无需事后按 op 名剔除)。计时有效性依据：kernel
        # 耗时只与 shape/dtype 相关，与数据值无关，Phase 2 的状态累积不影响计时
        # 备份取 numpy 快照: read_value() 与变量 buffer 零拷贝共享, 直接存
        # tensor 的备份会被 kernel 原地写连带修改, 复位退化为 no-op
        mutable_backups = [(v, v.read_value().numpy().copy()) for v in (*args, *kwargs.values()) if is_tf_variable(v)]

        def reset_mutable_refs():
            for var, backup in mutable_backups:
                var.assign(backup)

        profiling_enabled = bool(getattr(switches, "task_profiling", True))

        def _collect_outputs(res, call_args, call_kwargs):
            # 无输出有状态算子(TF raw Resource*): 输出 = mutable 变量位的更新后值
            # (对齐 torch inplace 的"原地位即输出位"); 与 eager/golden 路径同序
            # (mutable 下标升序)。有返回值时不回读(snake_case 封装已含 lazy-read)
            nps = backend.result_to_numpy(res)
            if res is None:
                readbacks = read_mutable_values(collect_mutable_variables(testcase.api_name, call_args, call_kwargs))
                if readbacks:
                    nps = readbacks
            return nps

        if deterministic_level is None:
            deterministic_level = resolve_deterministic_level(switches, testcase)
        deterministic = deterministic_level > 0
        run_count = switches.run_time
        if switches.warmup and profiling_enabled:
            for _ in range(WARMUP_COUNT):
                reset_mutable_refs()
                wrapper(*args, **kwargs)
            backend.synchronize(dev_id)

        from ...common.profiler import ProfilerConfig, get_profiler

        profiler = get_profiler(
            testcase.api_name,
            backend,
            ProfilerConfig(
                testcase_name=testcase.testcase_name,
                root_path=switches.root_path,
                dev_id=dev_id,
                enabled=profiling_enabled,
            ),
        )
        md5_list = []
        result = None
        result_nps = None
        if mutable_backups:
            # Phase 1 正确性: 每轮复位回初值, 产出比对结果与确定性 MD5
            for _ in range(run_count):
                reset_mutable_refs()
                result = wrapper(*args, **kwargs)
                if deterministic:
                    backend.synchronize(dev_id)
                    md5_list.append(compute_output_md5(_collect_outputs(result, args, kwargs)))
            backend.synchronize(dev_id)
            # 比对结果定格于 Phase 1 末尾: 无输出有状态算子的回读取变量当前值,
            # Phase 2(窗口内不复位)会在其上继续累积, 事后回读必被污染
            result_nps = _collect_outputs(result, args, kwargs)
            # Phase 2 性能: 窗口内仅图执行
            if profiling_enabled and run_count:
                with profiler:
                    for _ in range(run_count):
                        wrapper(*args, **kwargs)
                    backend.synchronize(dev_id)
        else:
            with profiler:
                for _ in range(run_count):
                    result = wrapper(*args, **kwargs)
                    if deterministic:
                        backend.synchronize(dev_id)
                        run_nps = _collect_outputs(result, args, kwargs)
                        md5_list.append(compute_output_md5(run_nps))
                backend.synchronize(dev_id)

        perf = profiler.result(run_count)
        if result_nps is None:
            result_nps = _collect_outputs(result, args, kwargs)
        det_status = finalize_det_status(md5_list, testcase.testcase_name)
    except Exception as e:
        logging.error(f"TF graph {mode_str} execution failed: {e}", exc_info=True)
        return [], None, None, f"TF graph {mode_str} execution failed: {e}"

    del args, kwargs
    return result_nps, perf, det_status, None


# ── 图网络构造与执行 ────────────────────────────────────────────


def _param_layout(plan):
    """参数布局表 [(name, pos_index, is_kw_only), ...]（重载参数序）。

    pos_index 为参数在位置实参 args 中的下标（kw-only 为 None）；
    plan._build_args 对每个非 kw-only 参数恒占一个 args 位（缺值 None 占位）。
    """
    layout = []
    pos = 0
    for p in plan.overload_params:
        if p.is_keyword_only:
            layout.append((p.name, None, True))
        else:
            layout.append((p.name, pos, False))
            pos += 1
    return layout


def _make_getter(name, pos):
    """参数取值器：(args, kwargs) → eager 值；位置位优先、回落 kwargs
    （out 参数的值落在 kwargs["out"]）。"""
    if pos is None:

        def getter(args, kwargs):
            return kwargs.get(name)

    else:

        def getter(args, kwargs):
            if pos < len(args) and args[pos] is not None:
                return args[pos]
            return kwargs.get(name)

    return getter


def _param_getters(layout):
    """参数名 → 取值器。"""
    return {name: _make_getter(name, pos) for name, pos, _is_kw_only in layout}


class _SigSlot:
    """参数的签名槽绑定。

    flat_indexes: 参数消费的 flat 张量下标（TensorList 参数为多个）
    sig_indexes: flat_indexes 中进 input_signature 的子集（const/mutable/None 位剔除）
    baked: TensorList 组内不进签名的成员 flat 下标 → eager 初值（混合组重组）
    """

    __slots__ = ("name", "is_tensor_list", "flat_indexes", "sig_indexes", "sig_index_set", "getter", "baked")

    def __init__(self, name, is_tensor_list, flat_indexes, sig_indexes, getter):
        self.name = name
        self.is_tensor_list = is_tensor_list
        self.flat_indexes = flat_indexes
        self.sig_indexes = sig_indexes
        self.sig_index_set = frozenset(sig_indexes)
        self.getter = getter
        self.baked = {}


def _param_slots(testcase, plan, specs, getters):
    """参数 → 消费的 flat 张量下标（按 eager 装配顺序）。

    flat 下标按 tensor_list_dist 折成槽位（与 prepare_device_args 交给
    plan.build_args 的结构同构），参数 → 槽位绑定经 plan.tensor_param_bindings
    的哨兵走查得到。TensorList 参数（N 个 flat 张量同属一个参数位，如
    AddN 的 inputs）不能按签名下标 1:1 对位，必须走本表。

    Returns: 按重载参数序的 _SigSlot 列表，只含有签名位的参数——标量
    attr / const / mutable / 未提供位走闭包。
    """
    flat_shapes = testcase.flat_tensor_view_shapes or ()
    dist = testcase.tensor_list_dist or ()
    groups = nest_by_distribution(list(range(len(flat_shapes))), dist)
    # 哨兵嵌套：结构同构即可（tensor_param_bindings 只做 None / list 判断）
    nested = [[object() for _ in g] if isinstance(g, list) else object() for g in groups]
    bindings = plan.tensor_param_bindings(nested)
    slots = []
    for param in plan.overload_params:
        entries = bindings.get(param.name) or ()
        if not entries:
            continue
        if any(e[3] for e in entries):
            raise ValueError(
                f"TF graph mode does not support var_positional param '{param.name}' "
                f"of {testcase.api_name}: flat signature cannot express vararg slots"
            )
        flat_indexes = []
        for top_index, _container, _key, _is_vararg in entries:
            if top_index < len(groups):
                g = groups[top_index]
                flat_indexes.extend(g if isinstance(g, list) else [g])
        sig_indexes = [i for i in flat_indexes if i in specs]
        if not sig_indexes:
            continue
        slots.append(_SigSlot(param.name, param.is_tensor_list, flat_indexes, sig_indexes, getters[param.name]))
    return slots


class TfGraphWrapper:
    """tf.function 图包装：-c 静态 / -d 动态 input_signature（固定 shape /
    None 维）。

    签名结构与 eager 调用结构同构：TensorList 参数占一个嵌套槽
    [TensorSpec, ...]（N 个 flat 张量同属一个参数位，trace 后在 wrapper 内
    组回 list），单张量参数占一个 TensorSpec 槽；raw_ops 按参数名绑 kwargs
    传入 trace。参数与 flat 张量的对应关系经 tensor_list_dist 分组 +
    plan.tensor_param_bindings 走查得到。非签名参数以 eager 值烘进闭包：
    attr 标量 trace 成 Const 节点（GE infershape 要求，tf.constant 在
    tf.function 下只会 trace 成 Placeholder），tf.Variable 经 resource
    capture 保身份（mutable-ref 算子要求）。
    """

    def __init__(
        self,
        api_func,
        testcase,
        plan,
        dynamic,
        call_args=None,
        call_kwargs=None,
        graph_tag=None,
    ):
        import tensorflow as tf

        from .param_extractor import resource_param_names

        self._api_func = api_func
        self._api_name = testcase.api_name
        self._resource_names = set(resource_param_names(self._api_name)) if self._api_name else set()
        self._layout = _param_layout(plan)
        self._getters = _param_getters(self._layout)
        sig, sig_idx = _build_input_signature(testcase, dynamic)
        specs = dict(zip(sig_idx or (), sig or ()))
        self._sig_slots = _param_slots(testcase, plan, specs, self._getters) if specs else []

        if self._sig_slots:
            self._tf_func = self._build_kw_function(specs, call_args, call_kwargs, graph_tag)
        else:
            # 无签名位（全部 const/mutable/None 槽）：无签名自动 trace
            self._tf_func = tf.function(api_func, autograph=False)

    @staticmethod
    def _closure_values(layout, sig_names, call_args, call_kwargs):
        """非签名参数的 eager 值表：位置位从 args 对位（None 占位原样传）；
        kw-only 位须值确实出现在 kwargs。"""
        closure = {}
        for name, pos, _is_kw_only in layout:
            if name in sig_names:
                continue
            if pos is not None and pos < len(call_args):
                closure[name] = call_args[pos]
            elif name in call_kwargs:
                closure[name] = call_kwargs[name]
        return closure

    @staticmethod
    def _bake_group_members(sig_slots, call_args, call_kwargs):
        """TensorList 组内不进签名的成员（const/None 位）记 eager 初值，
        trace 时按成员序与签名成员重组回完整 list。"""
        for slot in sig_slots:
            if not slot.is_tensor_list:
                continue
            value = slot.getter(call_args, call_kwargs)
            values = value if isinstance(value, (list, tuple)) else [value]
            for idx, val in zip(slot.flat_indexes, values):
                if idx not in slot.sig_index_set:
                    slot.baked[idx] = val

    @staticmethod
    def _nested_signature(specs, sig_slots):
        """嵌套 input_signature：TensorList 槽为 [TensorSpec, ...]。"""
        return [
            [specs[i] for i in slot.sig_indexes] if slot.is_tensor_list else specs[slot.sig_indexes[0]]
            for slot in sig_slots
        ]

    def _build_kw_function(self, specs, call_args, call_kwargs, graph_tag):
        """Build tf.function with explicit named params matching input_signature.

        签名槽（self._sig_slots）按参数名重组：TensorList 槽在 wrapper 内
        组回完整 list（组内 const/None 成员以 eager 初值按成员序回填）；槽外
        参数以 eager 值烘进闭包。

        graph_tag: 算子节点名注入 (name=) — npu_device 动态 shape 图的 GE
        会话模型缓存按节点名复用, 同名节点会错误命中其它用例编译过的模型
        (常量串台, 如 paddings/block_shape)。按用例名唯一化节点名规避。
        """
        import tensorflow as tf

        call_args = list(call_args or [])
        call_kwargs = call_kwargs or {}
        node_kwargs = unique_node_name(self._api_func, graph_tag)
        resource_names = self._resource_names
        sig_slots = self._sig_slots

        closure_values = self._closure_values(self._layout, {s.name for s in sig_slots}, call_args, call_kwargs)
        self._bake_group_members(sig_slots, call_args, call_kwargs)

        def wrapper(*args):
            kwargs = dict(closure_values)
            for slot, val in zip(sig_slots, args):
                if slot.baked:
                    baked, it = slot.baked, iter(val)
                    kwargs[slot.name] = [baked[i] if i in baked else next(it) for i in slot.flat_indexes]
                else:
                    kwargs[slot.name] = val
            kwargs.update(node_kwargs)
            if resource_names:
                for name in resource_names:
                    v = kwargs.get(name)
                    if isinstance(v, tf.Variable):
                        kwargs[name] = v.handle
            r = self._api_func(**kwargs)
            return None if isinstance(r, tf.Operation) else r

        signature = self._nested_signature(specs, sig_slots)
        tf_func = tf.function(wrapper, input_signature=signature, autograph=False)
        tf_func.get_concrete_function()
        return tf_func

    def __call__(self, *args, **kwargs):
        if not self._sig_slots:
            return self._tf_func(*args, **kwargs)
        sig_args = []
        for slot in self._sig_slots:
            value = slot.getter(args, kwargs)
            if slot.baked:
                values = value if isinstance(value, (list, tuple)) else [value]
                sig_args.append([v for i, v in zip(slot.flat_indexes, values) if i in slot.sig_index_set])
            else:
                sig_args.append(value)
        return self._tf_func(*sig_args)
