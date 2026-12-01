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
output generation method for Universal testcases
"""

__all__ = ["GoldenGenerator"]


# Standard Packages
import contextlib
import copy
import logging
from collections.abc import Callable

from ttk.core_modules.common.dump.loader import DataLoader

# Third-party Packages
from ttk.switches import get_global_storage

from ...utilities import (
    DTYPE_PROMOTE_MAP,
    acl_to_torch_dtype,
    camel_to_snake,
    get,
    resolve_numpy_dtypes,
    str_to_torch_dtype,
)
from ...utilities.container import deep_flatten, nest_by_distribution
from ..common.invoke import (
    Invoke,
    accepts_device,
    class_accepts_device,
    golden_flatten,
    golden_mode,
    instantiate_and_call,
    resolve_callable_str,
)
from ..common.invoke import _framework_of as framework_of
from ..common.plugin import SpecResolver
from ..common.testcase.batch import batch_relation_kwargs
from . import OpApiInfo, OpApiInfoKeeper
from .testcase import TestcaseAclnn

ACLNN_GOLDEN: dict = {
    "aclnnInplaceOne": "torch.ops.aten.ones_like",
    "aclnnInplaceZero": "torch.ops.aten.zeros_like",
    "aclnnMaxDim": "torch.ops.aten.max",
    "aclnnMax": "torch.ops.aten.amax",
    "aclnnVarCorrection": "torch.ops.aten.var",
    "aclnnStdMeanCorrection": "torch.ops.aten.std_mean",
    "aclnnIsFinite": "torch.ops.aten.isfinite",
    "aclnnIsInf": "torch.ops.aten.isinf",
    "aclnnIsClose": "torch.ops.aten.isclose",
    "aclnnMatmul": "torch.mm",
    "aclnnBatchMatMul": "torch.bmm",
    "aclnnArgMax": "torch.argmax",
    "aclnnAminmaxAll": "torch.aminmax",
    "aclnnAminmaxDim": "torch.aminmax",
    "aclnnLogSumExp": "torch.logsumexp",
}


def _promote_tensor(t, tgt_dt):
    """torch 张量提升：strided 视图（存储>视图/非零offset/非连续，如 FRACTAL_NZ 逻辑视图）
    整存储元素级提升并按原视图几何重建，视图外的分形尾块数据在 cast 后存活；
    普通 contiguous 张量直接 .to()。"""
    storage_numel = t.untyped_storage().nbytes() // t.element_size()
    if storage_numel > t.numel() or t.storage_offset() != 0 or not t.is_contiguous():
        whole = t.as_strided((storage_numel,), (1,), 0)
        promoted = whole.to(tgt_dt)
        return promoted.as_strided(tuple(t.shape), t.stride(), t.storage_offset())
    return t.to(tgt_dt)


def _promote_numpy(t, tgt):
    """numpy 数组提升：对齐 _promote_tensor 的同款契约——strided 视图（存储>视图/
    非零 offset/非连续，如 numpy 通道 make_storage_view 切出的 NZ 类逻辑视图）整
    存储逐元素 astype 并按原视图几何重建，视图外的分形尾块数据在 cast 后存活；
    自持存储的普通数组直接 astype（astype 仅拷贝逻辑视图，会丢视图几何与尾块）。

    视图几何按元素计数随整存储逐元素对应而保留：目标恒为 numpy 内建 dtype
    （DTYPE_PROMOTE_MAP 目标域），重建不涉第三方 dtype 的 as_strided 兼容问题；
    根存储非连续时无指针-元素对应关系，退化为视图内 astype（aclnn 通道存储
    恒为 C 连续新分配，该分支仅作防御）。"""
    import numpy as np

    # base 属性链走到根存储（as_strided 结果经由 DummyArray 持有者挂载原数组）
    storage = t
    while getattr(storage, "base", None) is not None:
        storage = storage.base
    if storage is t or not storage.flags["C_CONTIGUOUS"]:
        return t.astype(tgt)
    src_item = t.dtype.itemsize
    byte_off = t.__array_interface__["data"][0] - storage.__array_interface__["data"][0]
    elem_strides = tuple(s // src_item for s in t.strides)
    promoted = storage.astype(tgt)
    tgt_item = promoted.dtype.itemsize
    base = promoted.ravel()
    if byte_off:
        base = base[byte_off // src_item :]
    return np.lib.stride_tricks.as_strided(
        base, shape=tuple(t.shape), strides=tuple(s * tgt_item for s in elem_strides)
    )


def _upload_tensor(t, device):
    """张量上板：strided 视图（存储>视图/非零 offset/非连续，如 FRACTAL_NZ 逻辑视图）
    整存储拷贝到 device 并按原视图几何重建，视图外的分形尾块数据在拷贝后存活；
    普通 contiguous 张量直接 .to(device)。

    拷贝语义与被测数据隔离（与 .to() 一致）：重建视图的 storage 由本次拷贝
    独占，回填不触及源张量。"""
    storage_numel = t.untyped_storage().nbytes() // t.element_size()
    if storage_numel > t.numel() or t.storage_offset() != 0 or not t.is_contiguous():
        whole = t.as_strided((storage_numel,), (1,), 0)
        moved = whole.to(device)
        return moved.as_strided(tuple(t.shape), t.stride(), t.storage_offset())
    return t.to(device)


def _golden_value_to_device(value, device):
    """输入上板：torch 张量 → 整存储拷贝到 device（_upload_tensor，与被测数据
    隔离），嵌套 Sequence 递归，其余原样。

    strided 视图（如 FRACTAL_NZ 逻辑视图）上板后仍保留视图外的整块物理存储，
    插件 golden 按 untyped_storage() 解码 NZ 布局时拿得到声明的元素数。

    仅在 gen_npu 内使用：此时 dtype 均为 torch 原生（is_torch_dtype_support
    已判定），不做 numpy 转换。
    """
    import torch

    if isinstance(value, torch.Tensor):
        return _upload_tensor(value, device)
    if isinstance(value, (list, tuple)):
        return type(value)(_golden_value_to_device(v, device) for v in value)
    return value


class GoldenGenerator:
    def __init__(self, context: TestcaseAclnn):
        self._ctx = context
        self._switch = get_global_storage()

    def gen(self, dev_id=None):
        if golden_mode(self._ctx, self._switch) == "Disable":
            golden_arrays = ("SUPPRESSED",)
            count = len(self._ctx.flat_output_tensor_indexes)
        elif self._ctx.manual_golden_binaries:
            golden_arrays = self._load_golden_from_file()
            # 手动 golden 整槽单文件声明，保持槽位语义
            count = len(self._ctx.output_tensor_indexes)
        elif golden_mode(self._ctx, self._switch) == "NPU":
            if dev_id is None:
                # 无锁上下文（延迟形态）：golden_tensors 留空，由调用方后续回填
                golden_arrays = []
                count = len(self._ctx.output_tensor_indexes)
            else:
                self.gen_npu(dev_id)
                return
        else:
            golden_arrays = self._generate_golden()
            count = len(self._ctx.flat_output_tensor_indexes)

        # golden_arrays now is flatten.
        # maybe torch or numpy arrays.
        self._ctx.golden_tensors = golden_arrays[:count]

    def _load_golden_from_file(self):
        """manual_golden_binaries：按 CSV 声明的文件路径装载 golden。

        声明与输出槽（output_tensor_indexes 序）一一对齐；未声明/None 的
        槽位回退自动生成（golden 与输入分开提供——未给的槽由已装载的输入
        推导，比对不缺席；整字段空声明即走纯自动路径）。dtype 取该槽首个
        flat 输出的声明 dtype，shape 取其 view shape（load_array 按 shape
        重排，4-bit 做打包后处理）。TensorList 输出槽按整槽单文件（存储连续）。
        """
        binaries = self._ctx.manual_golden_binaries or ()
        dtypes = resolve_numpy_dtypes(self._ctx.flat_output_dtypes)
        auto_goldens = None
        goldens = []
        for slot, nested_idx in enumerate(self._ctx.output_tensor_indexes):
            fp = binaries[slot] if slot < len(binaries) else None
            if fp is None:
                if auto_goldens is None:
                    auto_goldens = self._generate_golden()
                goldens.append(auto_goldens[slot] if slot < len(auto_goldens) else None)
                continue
            flat_idx = self._ctx.flat_index_of(nested_idx)
            view_shape = get(self._ctx.flat_output_view_shapes, flat_idx)
            goldens.append(DataLoader.read_array(fp, get(dtypes, flat_idx), view_shape))
        return goldens

    def _call_torch_api(self, gf, device=None):
        """ACLNN torch API golden：按 C 形参序打包张量 + torch 惯例 kwargs 调用。

        device 非 None 时输入张量上板（_golden_value_to_device，拷贝语义）；
        声明 device 形参或 **kwargs 的 golden 额外收到 device 字符串（原生
        torch 函数不声明、不注入，避免非法关键字）；返回值统一回转 numpy。
        torch 标量重载（如 _foreach_* 的 scalar 分支）要求 0-dim 张量，而
        ACLNN 侧 "scalar" aclTensor 槽常被声明为 (1,)。命中该类报错时，把
        1 元素张量数值等价地 reshape 成 0-dim 重试一次（仅此一类报错触发，
        广播语义不变）。"""
        import torch

        tensors = self._package_golden_tensors()
        kwargs = self._package_golden_torch_kwargs()
        if device is not None:
            # 输入张量上板；device 串留给声明它的 golden 创建新张量用
            tensors = [_golden_value_to_device(t, device) for t in tensors]
            if accepts_device(gf):
                kwargs["device"] = device
        try:
            raw = gf(*tensors, **kwargs)
        except RuntimeError as err:
            if "expected to be 0 dim" not in str(err):
                raise
            changed = False

            def _as_scalar(t):
                nonlocal changed
                if isinstance(t, torch.Tensor) and t.numel() == 1 and t.dim() > 0:
                    changed = True
                    return t.reshape(())
                if isinstance(t, (list, tuple)):
                    return type(t)(_as_scalar(x) for x in t)
                return t

            adapted = tuple(_as_scalar(t) for t in tensors)
            if not changed:
                raise
            raw = gf(*adapted, **kwargs)
        if device is not None:
            return [r.detach().cpu().numpy() if isinstance(r, torch.Tensor) else r for r in golden_flatten(raw)]
        return raw

    def _call_custom_golden(self, gf, device=None):
        """aclnn 自定义 golden：按 param-plan 参数序调用。

        device 非 None 时：输入张量上板（_golden_value_to_device，拷贝语义）、
        注入 device 字符串（accepts_device 声明才给）、返回值回转 numpy；
        CPU 时注入 "cpu"、返回原样。"""
        plan = self._ctx.get_param_plan()
        args, extra_attrs = plan.build_args(self._ctx.tensors, self._ctx.scalars, self._ctx.attributes)
        kwargs = {
            "short_soc_version": self._switch.short_soc_version,
            "testcase_name": self._ctx.testcase_name,
            "tensor_dtypes": self._ctx.tensor_dtypes,
            "tensor_formats": self._ctx.tensor_formats,
            "scalar_dtypes": self._ctx.scalar_dtypes,
            "use_numpy": not self._ctx.is_torch_dtype_support(),
        }
        kwargs.update(batch_relation_kwargs(self._ctx))
        kwargs.update(extra_attrs)
        if device is not None:
            # 输入上板；device 串留给 golden 创建新张量用
            args = [_golden_value_to_device(a, device) for a in args]
        if accepts_device(gf):
            kwargs["device"] = device or "cpu"
        results = gf(*args, **kwargs)
        if device is None:
            return results
        import torch

        return [r.detach().cpu().numpy() if isinstance(r, torch.Tensor) else r for r in golden_flatten(results)]

    def _named_values(self):
        """Build a name→value pool (input tensors + scalars + attrs) for class-form bind_by_name.

        Pool is built in C header parameter order (from op_api_info.params OrderedDict),
        preserving tensor/scalar interleaving — critical for *args / positional fallback.
        """
        pool = {}
        op_api_info = OpApiInfoKeeper().info_of(self._ctx.api_name)
        tensors = self._package_golden_tensors()  # input tensors only (pure outputs skipped)
        if op_api_info is not None:
            tensor_names = op_api_info.tensors
            pure_output_names = {tensor_names[i] for i in self._ctx.pure_output_slot_indexes if i < len(tensor_names)}
            tensor_queue = list(tensors)
            scalar_queue = list(self._ctx.flat_scalars or ())
            for name, info in op_api_info.params.items():
                if name in pure_output_names:
                    continue
                ptype = info["type"]
                if ptype in ("aclTensor*", "aclTensorList*"):
                    if tensor_queue:
                        pool[name] = tensor_queue.pop(0)
                elif ptype in ("aclScalar*", "aclScalarList*"):
                    if scalar_queue:
                        pool[name] = scalar_queue.pop(0)
                else:
                    attrs = self._ctx.attributes or {}
                    if name in attrs:
                        pool[name] = attrs[name]
            # 显式 ValueError（非 assert）：-O 下 assert 被剥除会静默失去防护；
            # 异常经 Invoke.golden 收敛为 GOLDEN_FAILURE 占位，用例 FAIL 可见。
            if tensor_queue:
                raise ValueError(
                    f"[{self._ctx.api_name}] _named_values: {len(tensor_queue)} tensors not consumed by params "
                    f"(possible TensorList nesting or pure_output_indexes mismatch)"
                )
            if scalar_queue:
                raise ValueError(
                    f"[{self._ctx.api_name}] _named_values: {len(scalar_queue)} scalars not consumed by params "
                    f"(possible ScalarList nesting or scalar count mismatch)"
                )
        pool.update(self._ctx.attributes or {})
        return pool

    def _invoke_class(self, cls, device=None):
        # Promote-context wrap is now applied at the outer _invoke_golden dispatch.
        pool = self._named_values()
        if device is not None:
            import torch

            pool = {k: (_upload_tensor(v, device) if isinstance(v, torch.Tensor) else v) for k, v in pool.items()}
        if class_accepts_device(cls):
            pool["device"] = device or "cpu"
        results = instantiate_and_call(cls, pool)
        if device is None:
            return results
        import torch

        return [r.detach().cpu().numpy() if isinstance(r, torch.Tensor) else r for r in golden_flatten(results)]

    def _invoke_golden(self, golden_func, device=None):
        """golden 执行分发（str 已由 Invoke.golden 解析）：Promote 包裹 +
        class/torch/custom 三分支。device 非 None 时在 NPU 上执行（torch 载体
        和自定义 golden 的输入由框架上板），返回值回转 numpy；device 为 None
        时在 CPU 上执行。
        """
        with self._golden_mode():
            if isinstance(golden_func, type):
                return self._invoke_class(golden_func, device=device)
            if framework_of(golden_func) == "torch":
                return self._call_torch_api(golden_func, device=device)
            return self._call_custom_golden(golden_func, device=device)

    def _generate_golden(self):
        golden_func = self._import_golden_funcs()
        if golden_func is None:
            logging.warning(f"Golden data generation method for [{self._ctx.api_name}] is not registered!")
        return golden_flatten(Invoke.golden(self._ctx, golden_func, self._switch, self._invoke_golden))

    def gen_npu(self, dev_id):
        """golden-mode NPU：golden 在设备上执行并采集性能（经 Invoke.golden，
        含采集窗与 CPU 回落），回写 ctx.golden_tensors / ctx.golden_perf /
        ctx.golden_source；golden dump 由 worker 在本方法返回后执行。
        """
        golden_func = self._import_golden_funcs()
        if isinstance(golden_func, str):
            # ACLNN_GOLDEN 映射值为点路径字符串，先解析为 callable
            golden_func = resolve_callable_str(golden_func)
        if golden_func is not None and self._ctx.is_torch_dtype_support():
            # torch_npu 注册 "npu" 设备类型并设定当前设备（.to("npu:X") 依赖；
            # aclnn worker 走 C API，不 import torch_npu 则设备串无法解析）
            import torch_npu

            torch_npu.npu.set_device(dev_id)
            # 回落 CPU 时 _invoke_golden 返回值未展平（裸 Tensor/嵌套），
            # 与 _generate_golden 同款在此统一 flatten
            results = golden_flatten(
                Invoke.golden(
                    self._ctx,
                    golden_func,
                    self._switch,
                    invoke=self._invoke_golden,
                    npu_invoke=lambda: self._invoke_golden(golden_func, device=f"npu:{dev_id}"),
                    dev_id=dev_id,
                )
            )
        else:
            carrier = type(golden_func).__name__ if golden_func is not None else None
            logging.warning(
                "[%s] golden-mode NPU: golden %s cannot run in the device closure (non-torch dtype); "
                "CPU golden used, device perf unavailable",
                self._ctx.api_name,
                carrier,
            )
            results = self._generate_golden()
            self._ctx.golden_source = "cpu"
        self._ctx.golden_tensors = results[: len(self._ctx.output_tensor_indexes)]

    def _import_golden_funcs(self):
        """resolve 链：spec/插件 golden → ACLNN_GOLDEN 映射 → torch 同名自动导入。"""
        return SpecResolver(self._ctx.api_name, "aclnn", self._switch.plugin_path).resolve_golden(
            self._builtin_golden_fallback
        )

    def _builtin_golden_fallback(self):
        golden_func = ACLNN_GOLDEN.get(self._ctx.api_name)
        if golden_func:
            return golden_func
        snake_api_name = camel_to_snake(self._ctx.api_name[5:])
        return self._auto_import_from_torch(snake_api_name)

    def _find_torch_api(self, torch_module, snake_name: str):
        # find torch.snake_name
        try:
            torch_api = getattr(torch_module, snake_name, None)
        except RuntimeError:
            # older torch version, 1.11.0 for exp,
            # will throw RuntimeError when absent.
            torch_api = None
        if torch_api and isinstance(torch_api, Callable):
            logging.debug(
                f"Using function [{torch_module.__name__}.{snake_name}] "
                f"for api {self._ctx.api_name} to generate golden."
            )
            return torch_api
        if snake_name.startswith("inplace_"):
            return self._find_torch_api(torch_module, snake_name[len("inplace_") :])
        if snake_name.endswith("_scalar"):
            return self._find_torch_api(torch_module, snake_name[: -len("_scalar")])
        if snake_name.endswith("_tensor"):
            return self._find_torch_api(torch_module, snake_name[: -len("_tensor")])
        if snake_name.endswith("_v2"):
            return self._find_torch_api(torch_module, snake_name[: -len("_v2")])
        if snake_name.endswith("s"):
            return self._find_torch_api(torch_module, snake_name[: -len("s")])
        if not snake_name.startswith("_"):  # _add_relu
            return self._find_torch_api(torch_module, "_" + snake_name)
        return None

    def _auto_import_from_torch(self, snake_name: str):
        import torch

        # torch api first
        torch_api = self._find_torch_api(torch, snake_name)
        if torch_api is not None:
            return torch_api
        torch_nn_api = self._find_torch_api(torch.nn.functional, snake_name)
        if torch_nn_api is not None:
            return torch_nn_api
        return self._find_torch_api(torch.ops.aten, snake_name)

    @contextlib.contextmanager
    def _golden_mode(self):
        if golden_mode(self._ctx, self._switch) != "Promote":
            yield
        else:
            yield from self._promote_dtype()

    def _promote_dtype(self):
        """Promote low-precision input tensors+scalars to higher precision for golden (true value), restore after.

        ctx.tensors may be numpy or torch (decided by input_generation) — promoted in-place
        via .to() (torch) or .astype() (numpy), type preserved.
        Strided torch views (storage larger than the logical view, non-zero offset or
        non-contiguous — e.g. FRACTAL_NZ logical views over ceil-aligned fractal storage)
        are promoted whole-storage elementwise with the original view geometry rebuilt,
        so bytes beyond the logical view (fractal tail padding) survive the cast.
        Pure output slots (ctx.pure_output_indexes) are NOT promoted: they are
        result containers whose dtype is the CSV/API-declared output dtype, not
        operands of the golden computation.
        Carrier assumption (locked by test_aclnn_input_carrier_uniformity):
        input generation normalizes every non-None flat slot to a single carrier
        per case — torch.Tensor when all declared dtypes are torch-native,
        numpy ndarray otherwise — so each promote branch below sees exactly the
        carrier it was written for; no pre-check is needed at the entry.
        Bare generator (no @contextlib.contextmanager) — _golden_mode uses yield from."""
        import torch

        ctx = self._ctx
        t_dtypes = list(ctx.flat_tensor_dtypes)
        s_dtypes = list(ctx.flat_scalar_dtypes or ())
        pure_outputs = set(ctx.pure_output_indexes)
        t_need = [d in DTYPE_PROMOTE_MAP and i not in pure_outputs for i, d in enumerate(t_dtypes)]
        s_need = [d in DTYPE_PROMOTE_MAP for d in s_dtypes]
        if not (any(t_need) or any(s_need)):
            yield
            return
        # backup nested attrs (flat caches go through invalidate, not backup)
        bak = (ctx.tensors, ctx.tensor_dtypes, ctx.scalars, ctx.scalar_dtypes)
        try:
            # promote tensors: flat → .to/.astype → re-nest
            flat_t = list(deep_flatten(ctx.tensors))
            new_t_dtypes = list(t_dtypes)
            for i, t in enumerate(flat_t):
                if t_need[i] and t is not None:
                    tgt = DTYPE_PROMOTE_MAP[t_dtypes[i]]
                    if isinstance(t, torch.Tensor):
                        flat_t[i] = _promote_tensor(t, str_to_torch_dtype(tgt))
                    else:
                        # numpy 载体：astype 一步解码升精度（hifloat8 等非原生低比特
                        # 类型的值在目标 dtype 中全部精确可表示），全程不经过 torch；
                        # strided 视图经 _promote_numpy 整存储提升并重建几何，分形
                        # 尾块存活（对齐 torch 侧 _promote_tensor 契约）。
                        flat_t[i] = _promote_numpy(t, tgt)
                    new_t_dtypes[i] = tgt
            dist = ctx.tensor_list_dist
            ctx.tensors = tuple(nest_by_distribution(flat_t, dist))
            ctx.tensor_dtypes = tuple(nest_by_distribution(new_t_dtypes, dist))
            # promote scalars
            flat_s = list(deep_flatten(ctx.scalars)) if ctx.scalars else []
            new_s_dtypes = list(s_dtypes)
            for i, s in enumerate(flat_s):
                if i < len(s_need) and s_need[i] and s is not None:
                    tgt = DTYPE_PROMOTE_MAP[s_dtypes[i]]
                    flat_s[i] = s.to(str_to_torch_dtype(tgt)) if isinstance(s, torch.Tensor) else s.astype(tgt)
                    new_s_dtypes[i] = tgt
            sdist = ctx.scalar_list_dist
            ctx.scalars = tuple(nest_by_distribution(flat_s, sdist))
            ctx.scalar_dtypes = tuple(nest_by_distribution(new_s_dtypes, sdist))
            ctx.invalidate_flat_cache("tensors", "tensor_dtypes", "scalars", "scalar_dtypes")
            yield
        finally:
            ctx.tensors, ctx.tensor_dtypes, ctx.scalars, ctx.scalar_dtypes = bak
            ctx.invalidate_flat_cache("tensors", "tensor_dtypes", "scalars", "scalar_dtypes")

    def _package_golden_torch_kwargs(self):
        DEL_KWARG = ("impl_mode", "cube_math_type")
        # torch api both support keepdims & keepdim.
        # but dim / dims diffs.
        RENAME_KWARG = {
            "keep_dim": "keepdim",
            "keep_dims": "keepdims",
            "keepDims": "keepdims",
            "keepDim": "keepdim",
        }
        kwargs_camel = copy.deepcopy(self._ctx.attributes)
        op_api_info: OpApiInfo = OpApiInfoKeeper().info_of(self._ctx.api_name)
        for idx, s in enumerate(self._ctx.flat_scalars or ()):
            s_name = op_api_info.scalars[idx]
            kwargs_camel.update({s_name: s})
        # camel -> snake
        kwargs_snake = {}
        for k, v in kwargs_camel.items():
            k_snake = camel_to_snake(k)
            kwargs_snake.update({k_snake: v})
        for k, v in RENAME_KWARG.items():
            if k in kwargs_snake:
                kwargs_snake[v] = kwargs_snake[k]
                del kwargs_snake[k]
        for ele in DEL_KWARG:
            if ele in kwargs_snake:
                del kwargs_snake[ele]
        # dtype from aclDType to torchDtype automatically
        if "dtype" in kwargs_snake and isinstance(kwargs_snake["dtype"], int):
            kwargs_snake["dtype"] = acl_to_torch_dtype([kwargs_snake["dtype"]])[0]
        if "dim" in kwargs_snake and isinstance(kwargs_snake["dim"], list):
            kwargs_snake["dim"] = tuple(kwargs_snake["dim"])
        if "dims" in kwargs_snake and isinstance(kwargs_snake["dims"], list):
            kwargs_snake["dims"] = tuple(kwargs_snake["dims"])
        return kwargs_snake

    def _package_golden_tensors(self) -> list:
        golden_tensors = []
        case_tensors = self._ctx.tensors
        real_idx = 0
        for ct in case_tensors:
            # pure output 位只跳过装载，索引照常推进
            if real_idx not in self._ctx.pure_output_indexes:
                golden_tensors.append(ct)
            real_idx += len(ct) if isinstance(ct, (list, tuple)) else 1
        return golden_tensors
