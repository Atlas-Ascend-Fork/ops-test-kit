#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
torch 框架子包 —— Adapter + 域文件（api_loader / param_extractor / tensor_binding /
eager_runner / graph_runner / hccl_apis / multi_device）。

模块加载均为惰性（方法内 import）：TF 运行经 adapter 只触达本 __init__，
不加载 torch 域实现（torch_npu 与 TF C 扩展同进程冲突）。
"""

from ..adapter import FrameworkAdapter


def _backward_inputs(args):
    """按输入槽顺序展开 TensorList，仅用于梯度准备和采集，保留正向调用的分组。"""
    for arg in args:
        if isinstance(arg, (list, tuple)):
            yield from _backward_inputs(arg)
        else:
            yield arg


class TorchAdapter(FrameworkAdapter):
    """torch/torch_npu 框架适配器。"""

    framework = "torch"

    # ── 三件套 ──

    def load_api(self, api_name: str):
        from .api_loader import load_api

        return load_api(api_name)

    def extract_params(self, api_name: str):
        from .api_loader import ensure_registered
        from .param_extractor import get_api_params

        ensure_registered(api_name)
        return get_api_params(api_name)

    def bind_tensors(self, testcase, backend, dev_tensors, raw_inputs):
        from .tensor_binding import bind_tensors

        return bind_tensors(testcase, backend, dev_tensors, raw_inputs)

    # ── 执行器 ──

    def configure_eager_compile_mode(self, backend, switches):
        """eager 算子编译模式：-b 默认二进制复用（jitCompile=disable），
        -b=false 在线编译。进程级全局、幂等；仅 NPU 生效。"""
        if not backend.is_npu():
            return
        import logging

        import torch_npu

        binary = getattr(switches, "e2e_binary", False)
        logging.info("[E2E] eager aclnn compile mode: %s", "binary reuse (-b)" if binary else "online (-b=false)")
        torch_npu.npu.set_compile_mode(jit_compile=not binary)

    def run_eager(self, ctx, **kwargs):
        limit = getattr(ctx.switches, "core_limit", None)
        if not limit or not ctx.backend.is_npu():
            return super().run_eager(ctx, **kwargs)

        from .graph_runner import core_limit_context

        with core_limit_context(limit, ctx.dev_id):
            return super().run_eager(ctx, **kwargs)

    def run_graph(
        self,
        ctx,
        *,
        testcase,
        plan,
        is_inplace,
        raw_inputs,
        dynamic,
        is_aclgraph=False,
    ):
        from .graph_runner import execute_graph

        return execute_graph(
            testcase,
            ctx.backend,
            ctx.dev_id,
            ctx.switches,
            plan,
            ctx.resolved,
            ctx.is_tensor_method,
            is_inplace,
            raw_inputs,
            dynamic,
            is_aclgraph=is_aclgraph,
            deterministic_level=ctx.deterministic_level,
        )

    # ── eager 模式钩子 ──

    def eager_call(self, resolved, args, kwargs, is_tensor_method):
        from .eager_runner import call

        return call(resolved, args, kwargs, is_tensor_method)

    def eager_rounds(
        self,
        ctx,
        *,
        api_name,
        args,
        kwargs,
        inplace_input_indexes,
        mutable_loader,
        profiler,
        backward_mode,
    ):
        from .eager_runner import run_torch_eager_rounds

        return run_torch_eager_rounds(
            self,
            ctx,
            api_name=api_name,
            args=args,
            kwargs=kwargs,
            inplace_input_indexes=inplace_input_indexes,
            mutable_loader=mutable_loader,
            profiler=profiler,
            backward_mode=backward_mode,
        )

    def eager_prepare_backward(self, backend, args):
        from .eager_runner import enable_requires_grad

        enable_requires_grad(backend, _backward_inputs(args))

    def eager_backward(self, backend, output, args):
        from .eager_runner import run_backward

        return run_backward(backend, output, _backward_inputs(args))

    # ── 手工签名登记（manual 表属 torch 域：hccl 生态） ──

    def register_params(self, api_name: str, params, source: str = "manual"):
        from .param_extractor import get_api_params, register_api_params

        register_api_params(api_name, params, source)
        return get_api_params(api_name)

    # ── 设备态 ──

    def setup_device_state(self, backend, testcase, process_ctx):
        from .cube_math_type import setup_cube_math_type

        setup_cube_math_type(backend, testcase, process_ctx)


ADAPTER = TorchAdapter()
