#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""aclnn worker: per-testcase orchestration of the staged pipeline.

Stage order for the single-device path: input generation -> tolerance
resolution -> golden generation (ahead of execution; the tolerance anchor
is the CSV-declared output dtype, so nothing depends on execution
results) -> npu preprocess hook + two-phase execution under the device
lock -> dynamic replay golden reload when the API returned shapes the CSV
could not declare -> output dump -> third-party collection -> comparison.

Multi-device (HCCL) cases keep golden after execution: the multi-device
golden consumes each rank's execution result by construction.
"""

__all__ = ["run"]


# Standard Packages
import logging
import os
from types import SimpleNamespace

# Third-Party Packages
from ttk.switches import get_global_storage

from ...utilities import (
    get,
    nest_by_distribution,
    render_table,
    resolve_numpy_dtypes,
)
from ...utilities.dtypes import DTYPE_MAP
from ..common.comparison.batch_consistency import assemble_batch_summary
from ..common.comparison.resolve import resolve_tolerance, should_promote_golden
from ..common.dump import (
    DataDumper,
    dump_manual_dataset,
    load_manual_goldens,
    manual_data_dump_case,
    resolve_manual_case,
    snapshot_manual_values,
)
from ..common.invoke import Invoke
from ..common.logging import build_single_log_dir, default_logging_config
from ..common.plugin import SpecResolver
from ..common.process import DeviceLock, MultiDeviceLock, gate_host_memory, process_context
from ..common.result import NO_PROF_DETAIL, format_xpu_metrics
from ..common.testcase.batch import resolve_deterministic_level
from ..common.testcase.input_data import reseed_per_testcase
from ..common.testcase.tensor import make_storage_view
from ..common.xpu import preparing_outputs_only
from .compare import Comparator
from .execute import execute_on_device
from .golden import GoldenGenerator
from .hccl_multi_device import compare_multi_device, profile_multi_device, release_retained_multi_device_resources
from .info_keeper import OpApiInfoKeeper
from .input_generate import InputGenerator
from .result import AclnnReturnStructure, ApiComparisonResult, ApiProfilingResult
from .testcase import TestcaseAclnn


def _memory_check_status(oob) -> str:
    """STATUS 行内存检查格：仅明确含 FAIL 的越界结论判 FAIL，UNKNOWN/缺失视为 PASS。"""
    if not oob:
        return "PASS"
    return "FAIL" if "FAIL" in oob.split(",") else "PASS"


def _profiling_end_print(context: TestcaseAclnn, return_structure: AclnnReturnStructure):
    prof_result = getattr(context, "prof_result", None)
    oob = getattr(prof_result, "oob", None)
    lines = [
        ("MODE", "Performance", "Comparison", "Memory check"),
        ("API", str(return_structure.op_perf_us), str(return_structure.precision), str(oob)),
        (
            "STATUS",
            return_structure.perf_status,
            str(return_structure.precision_status),
            _memory_check_status(oob),
        ),
    ]
    logging.info("\n" + render_table(lines))


def _profiling_print(context: TestcaseAclnn, dev_id: int):
    attr_list = []
    for k, v in context.pure_attrs.items():
        attr_list.append(f"{k}: {v}")
    attrs = "\n".join(attr_list)
    scalars = context.scalars or ()
    scalar_values = []
    for group in scalars:
        if isinstance(group, (list, tuple)):
            scalar_values.append(tuple(s.item() if s is not None else None for s in group))
        else:
            scalar_values.append(group.item() if group is not None else None)
    scalar_values = tuple(scalar_values)
    logging.info(
        "\n"
        "====================================================================\n"
        "=======================================================\n"
        "==================================\n"
        f"Op Api Name: {context.api_name}\n"
        f"////////////////// Tensors //////////////\n"
        f"View Shape: {context.tensor_view_shapes}\n"
        f"View Stride: {context.tensor_view_strides}\n"
        f"View Offset: {context.tensor_view_offsets}\n"
        f"Storage Shape: {context.tensor_storage_shapes}\n"
        f"Format: {context.tensor_formats}\n"
        f"Dtype: {context.tensor_dtypes}\n"
        f"////////////////// Scalars //////////////\n"
        f"Value: {scalar_values}\n"
        f"Dtype: {context.scalar_dtypes}\n"
        f"//////////// Attributes/Arrays //////////\n"
        f"{attrs}\n"
        f"/////////////////////////////////////////\n"
        f"Output Shape: {context.flat_output_view_shapes}\n"
        f"Output Dtype: {context.flat_output_dtypes}\n"
        f"Tensor Data Range: {context.actual_input_data_ranges}\n"
        f"Scalar Data Range: {context.full_scalar_data_ranges}\n"
        f"Precision Tolerance: {context.precision_tolerances}\n"
        f"Mode: {get_global_storage().mode.name}\n"
        f"PID: {os.getpid()}\n"
        f"Device: {dev_id}\n"
        "==================================\n"
        "=======================================================\n"
        "===================================================================="
    )


def early_end(context, print_content):
    compare_result = ApiComparisonResult(print_content)
    return_structure = AclnnReturnStructure()
    return_structure.construct(context, compare_result)
    _profiling_end_print(context, return_structure)
    return return_structure


def _xpu_view_arrays(context: TestcaseAclnn) -> list:
    """np_storages → XPU 派发数组：按视图声明切出逻辑张量。

    非连续输入下 storage 与逻辑视图不同构（broadcast 连元素数都不同），直接
    派发会让三方参考按存储形态计算，cross_check 无有效结论。统一走
    make_storage_view 重建视图，连续槽只是多一层零拷贝 as_strided；不设"连续
    保持原数组"分支——flat_view_stride/offset 对非 None view_shape 必返回有效
    几何，该条件恒真。声明几何无法重建时告警并回退存储形态，不让单个槽位
    拖垮整条用例（与 XPU 通路其余"warning + 降级"语义一致）。
    """
    flat_shapes = context.flat_tensor_view_shapes
    flat_dtypes = context.flat_tensor_dtypes or ()
    arrays = []
    for idx, storage in enumerate(context.np_storages):
        if storage is None:
            arrays.append(None)
            continue
        dtype = get(flat_dtypes, idx)
        if dtype and DTYPE_MAP.get(dtype, dtype) == "complex32":
            # complex32 存储是 fp16(shape+[2])，numpy 切不了逻辑视图，保持存储
            # 直通（声明非连续的 complex32 槽也按存储派发，已知局限，同 E2E）
            arrays.append(storage)
            continue
        view_shape = get(flat_shapes, idx)
        v_stride = context.flat_view_stride(idx)
        v_offset = context.flat_view_offset(idx)
        try:
            arrays.append(make_storage_view(storage, view_shape, v_stride, v_offset))
        except (TypeError, ValueError) as exc:
            logging.warning(
                "[%s] slot %d xpu view rebuild failed (view=%s stride=%s offset=%s): %s; fallback to storage",
                context.testcase_name,
                idx,
                view_shape,
                v_stride,
                v_offset,
                exc,
            )
            arrays.append(storage)
    return arrays


def _aclnn_xpu_inputs(context: TestcaseAclnn) -> list:
    """视图派发数组 re-nested，剔纯输出 → XPU 顶层输入槽。

    flat（每 flat 张量一个）按 tensor_list_dist 重嵌，剔除 pure_output_indexes
    （inplace 输出按输入参与）。数据源为 _xpu_view_arrays 的逻辑视图。
    """
    arrays = _xpu_view_arrays(context)
    dist = context.tensor_list_dist
    nested = nest_by_distribution(list(arrays), dist) if dist else list(arrays)
    inputs = []
    real_idx = 0
    for slot in nested:
        if real_idx not in context.pure_output_indexes:
            inputs.append(slot)
        real_idx += len(slot) if isinstance(slot, (list, tuple)) else 1
    return inputs


def _aclnn_xpu_input_dtypes(context: TestcaseAclnn) -> list:
    """Logical tensor dtypes (pure outputs filtered) for XPU schema.

    与 _aclnn_xpu_inputs 同款过滤（pure outputs 剔除、TensorList 保持嵌套），
    保证 dtype 列表与 inputs 槽位一一对应。dtype 为 CSV 声明值（如 complex32），
    嵌套结构与 np_storages 的 tensor_list_dist 重排一致。
    """
    dist = context.tensor_list_dist
    flat_dtypes = context.flat_tensor_dtypes or ()
    nested = nest_by_distribution(list(flat_dtypes), dist) if dist else list(flat_dtypes)
    dtypes = []
    real_idx = 0
    for slot in nested:
        if real_idx not in context.pure_output_indexes:
            dtypes.append(slot)
        real_idx += len(slot) if isinstance(slot, (list, tuple)) else 1
    return dtypes


def _aclnn_xpu_output_dtypes(context: TestcaseAclnn) -> list:
    """逐输出槽 dtype（CSV 声明值，TensorList 输出保持嵌套）。"""
    return list(context.output_dtypes or ())


def _aclnn_xpu_input_names(context: TestcaseAclnn) -> list:
    """Input tensor param names (pure outputs filtered) for XPU schema.

    纯输出按 pure_output_slot_indexes 顶层槽位整槽剔除，与 _aclnn_xpu_inputs
    的槽位一一对应。
    """
    op_api_info = OpApiInfoKeeper().info_of(context.api_name)
    if op_api_info is None:
        return []
    pure_slots = context.pure_output_slot_indexes
    return [n for i, n in enumerate(op_api_info.tensors) if i not in pure_slots]


def _aclnn_param_order(context: TestcaseAclnn) -> list:
    """C header param order (excluding pure outputs) for server-side pool merge.

    纯输出名按 pure_output_slot_indexes 顶层槽位求取，与 input_names 同口径。
    """
    op_api_info = OpApiInfoKeeper().info_of(context.api_name)
    if op_api_info is None:
        return []
    pure_output_names = {
        op_api_info.tensors[i] for i in context.pure_output_slot_indexes if i < len(op_api_info.tensors)
    }
    return [
        name
        for name in op_api_info.params
        if name not in pure_output_names and name not in ("workspaceSize", "executor")
    ]


def _make_dumper(context: TestcaseAclnn) -> "DataDumper":
    return DataDumper(get_global_storage(), context.dump_file_prefix or context.testcase_name)


def _dump_input(context: TestcaseAclnn):
    dumper = _make_dumper(context)
    # 纯输出位不是真输入，不落 input 槽；动态 -1 槽是 NPU 侧值，
    # CPU/golden/dump 路径保持 None 标记（upstream !281）
    inputs = [
        t for idx, t in enumerate(context.flat_tensors) if t is not None and idx not in context.pure_output_indexes
    ]
    dumper.dump_inputs(inputs)


def _dump_output(context: TestcaseAclnn):
    dumper = _make_dumper(context)
    output_dtypes = resolve_numpy_dtypes(context.flat_output_dtypes)
    dumper.dump_outputs(context.prof_result.output_bytes, dtypes=output_dtypes)


def _dump_golden(context: TestcaseAclnn):
    _make_dumper(context).dump_goldens(context.golden_tensors)


def _dump_on_fail(context: TestcaseAclnn):
    dumper = _make_dumper(context)
    inputs = [t for idx, t in enumerate(context.flat_tensors) if idx not in context.pure_output_indexes]
    dumper.dump_on_fail(
        inputs,
        context.prof_result.output_bytes,
        context.golden_tensors,
        dtypes=resolve_numpy_dtypes(context.flat_output_dtypes),
    )


def _invoke_aclnn_npu_preprocess(context, switches, process_ctx, dev_id):
    """Run the optional hook inside the device lock before the main API.

    invoke 只管执行与形态校验；物化结果经 testcase.absorb_preprocess 落地
    （显式通道回填 / 隐式通道核验）。"""
    func = SpecResolver(context.api_name, "aclnn", switches.plugin_path).resolve_npu_preprocess()
    if func is None:
        return None
    if getattr(switches, "backend", None) != "npusim":
        import torch_npu

        torch_npu.npu.set_device(dev_id)
    process_ctx.notify_status("OnNpuPreprocess")
    result = Invoke.npu_preprocess(context, func, switches)
    return context.absorb_preprocess(result, context.get_param_plan())


def _run_aclnn_npu_preprocess(context, switches, process_ctx, dev_id):
    try:
        _invoke_aclnn_npu_preprocess(context, switches, process_ctx, dev_id)
    except RuntimeError as exc:
        if not str(exc).startswith(Invoke.NPU_PREPROCESS_FAILURE):
            raise
        logging.exception("[%s] NPU preprocess failure", context.testcase_name)
        return str(exc)
    return None


def _resolve_tolerance(context, switches):
    """Tolerance standards for the case, anchored on CSV-declared output dtypes.

    The anchor never depends on execution results, so resolution can run
    before device execution. cross_check standards additionally request a
    third-party reference and promote golden input precision
    （golden_mode_override=Promote；XPU golden 三方产出与 NPU golden 设备原生
    dtype 执行均与 Promote 互斥）。override 由 _prepare_golden 的 finally 回收。
    """
    plugin_path = getattr(switches, "plugin_path", None)
    tolerance = SpecResolver(context.api_name, "aclnn", plugin_path).resolve_tolerance()
    output_dtypes = resolve_numpy_dtypes(context.flat_output_dtypes)
    standards = resolve_tolerance(
        tolerance,
        context.flat_precision_tolerances,
        context.flat_absolute_precision,
        output_dtypes,
        switches.compare_method,
    )
    need_3party = any(s.token == "cross_check" for s in standards)  # noqa: S105  # token 为精度标准类型名，非凭据
    if should_promote_golden(standards, switches.golden_mode):
        context.golden_mode_override = "Promote"
    return SimpleNamespace(standards=standards, need_3party=need_3party)


def _prepare_golden(
    context,
    process_ctx,
    manual_case,
    switches,
    is_multi_device,
    device_ids,
    dev_id,
    device_grant_events,
    device_granted_indices,
):
    """golden 准备（DUT 前，对齐 kernel 同阶段编排）：回放装载 / XPU 占位 / 现算 /
    NPU 设备生成（自起设备锁；设备能力由启动预检 + runner 回落兜底）。

    Golden generation failure leaves a placeholder and does not block
    execution; replay load failure → FAIL 行 early_result。Multi-device
    cases keep golden after execution (see the multi-device branch below).
    """
    if preparing_outputs_only(switches) and not switches.dump_config.dump_golden:
        return None
    try:
        if not (is_multi_device and device_ids):
            if manual_case is not None and manual_case.has_goldens:
                process_ctx.notify_status("OnLoadManualGolden")
                context.golden_tensors = load_manual_goldens(
                    manual_case,
                    shapes=context.flat_output_view_shapes,
                    dtypes=context.flat_output_dtypes,
                )
                _dump_golden(context)
            elif switches.golden_mode == "XPU":
                # Golden is assembled from the third-party output after execution.
                pass
            elif switches.golden_mode == "NPU" and not (is_multi_device and device_ids):
                # 单卡 NPU：自起设备锁、DUT 前一步生成（gen(dev_id) 内联 gen_npu，
                # 与 kernel gen_output(dev_id) 同款单步编排）
                with DeviceLock(
                    process_ctx,
                    dev_id,
                    use_device=switches.mode.has_device(),
                    grant_event=(device_grant_events or {}).get(dev_id),
                    granted_idx=(device_granted_indices or {}).get(dev_id),
                ):
                    process_ctx.notify_status("OnGenGolden")
                    # noinspection PyBroadException
                    try:
                        GoldenGenerator(context).gen(dev_id=dev_id)
                        process_ctx.notify_status("OnDumpGoldenDataIfRequired")
                        _dump_golden(context)
                    except Exception:
                        logging.exception("Golden data generation failure")
                        context.golden_tensors = ["GOLDEN_FAILURE"]
            else:
                process_ctx.notify_status("OnGenGolden")
                # noinspection PyBroadException
                try:
                    GoldenGenerator(context).gen()
                    process_ctx.notify_status("OnDumpGoldenDataIfRequired")
                    _dump_golden(context)
                except Exception:
                    logging.exception("Golden data generation failure")
                    context.golden_tensors = ["GOLDEN_FAILURE"]
    except Exception as exc:
        logging.exception("Manual golden loading failure")
        return early_end(context, f"MANUAL_DATA_READ_FAILURE: {exc}")
    finally:
        if hasattr(context, "golden_mode_override"):
            del context.golden_mode_override
    return None


def _return_row(context, process_ctx, compare_result):
    process_ctx.notify_status("OnReturning")
    return_structure = AclnnReturnStructure()
    return_structure.construct(context, compare_result)
    _profiling_end_print(context, return_structure)
    return return_structure


def _no_prof_end(context, process_ctx, xpu_results=None):
    """不上板的成功收尾，不做精度比对。"""
    context.xpu_metrics = format_xpu_metrics(xpu_results) if xpu_results else {}
    compare_result = ApiComparisonResult(None).set(NO_PROF_DETAIL, "PASS")
    return _return_row(context, process_ctx, compare_result)


def _setup_profiling_env(context: TestcaseAclnn):
    """日志环境 + 进程命名 + 首个状态点。"""
    switches = get_global_storage()
    process_ctx = process_context()
    process_ctx.change_name(context.testcase_name)
    _log_dir = build_single_log_dir(switches.test_mode, context.testcase_name, switches.root_path)
    default_logging_config(file_handler=switches.logging_to_file, testcase_name=context.testcase_name, log_dir=_log_dir)
    process_ctx.notify_status("OnParseParameters")
    return switches, process_ctx


def _check_preconditions(context: TestcaseAclnn, switches, is_multi_device):
    """前置校验：用例合法性 / API 登记 / 动态 shape 约束。返回值非 None = 整行早退。"""
    if not context.is_valid:
        return early_end(context, context.fail_reason)
    if not OpApiInfoKeeper().has_api(context.api_name):
        return early_end(context, "OP_API_NOT_FOUND")
    dyn_indexes = context.dyn_input_slot_indexes
    # dump/prepare（--no-prof）方向允许动态槽记录 None（钩子留待 NPU 重放执行）；
    # 执行方向仍要求已注册 npu_preprocess 钩子。
    if (
        dyn_indexes
        and not switches.no_prof
        and SpecResolver(context.api_name, "aclnn", switches.plugin_path).resolve_npu_preprocess() is None
    ):
        return early_end(context, "DYN_SHAPE_REQUIRES_NPU_PREPROCESS")
    if dyn_indexes and is_multi_device:
        return early_end(context, "MULTI_DEVICE_UNSUPPORTED_FOR_DYN_SHAPE")
    if switches.no_prof and is_multi_device:
        # 多卡输入由 rank 线程在设备段生成、golden 延后到执行段——no-prof 跳过
        # 设备后无产物可落盘，报 PREPARED 会让回放拿到空数据集
        logging.error(
            "[%s] --no-prof cannot prepare multi-device cases (inputs are generated during the skipped device stage)",
            context.testcase_name,
        )
        return early_end(context, "MANUAL_DATA_PREPARE_FAILURE: --no-prof does not support multi-device cases")
    return None


def _open_dump_only_store(context: TestcaseAclnn, switches):
    """dump 方向（--no-prof）开仓；full-flow 返回 None（load/首跑落盘在加载侧决出）。"""
    if not switches.no_prof:
        return None, None
    # -1 动态槽以 None 空标记落盘（input_N_none.bin），物化钩子留待重放执行
    # dump 方向：--no-prof 落盘（bridge 已保证写方向激活时设置 manual_data_dirs）
    try:
        return manual_data_dump_case(context, switches), None
    except Exception as exc:
        logging.exception("Manual data dump store failure")
        return None, early_end(context, f"MANUAL_DATA_PREPARE_FAILURE: {exc}")


def _resolve_manual_stores(context: TestcaseAclnn, switches, process_ctx, dump_case):
    """load 方向：加载已存用例；目录全空首跑 → 返回落盘 store（生成后写入）。

    返回 (manual_case, dump_case, early_result)；early_result 非 None = 提前结束。
    """
    if not switches.manual_data_dirs or (switches.no_prof and switches.dump_config.dump_input):
        return None, dump_case, None
    try:
        manual_case = resolve_manual_case(
            context,
            "aclnn",
            switches,
            notify_before_load=lambda: process_ctx.notify_status("OnLoadManualData"),
            require_goldens=False,
        )
    except Exception as exc:
        logging.exception("Manual data loading failure")
        return None, dump_case, early_end(context, f"MANUAL_DATA_READ_FAILURE: {exc}")
    if manual_case is not None or not switches.dump_config.dump_input:
        return manual_case, dump_case, None
    # load 方向目录全空的首跑：正常生成并落盘（后续运行即可加载）
    try:
        dump_case = manual_data_dump_case(context, switches)
    except Exception as exc:
        logging.exception("Manual data dump store failure")
        return None, dump_case, early_end(context, f"MANUAL_DATA_PREPARE_FAILURE: {exc}")
    return manual_case, dump_case, None


def _generate_input(context, process_ctx, manual_case, dump_case, dev_id, is_multi_device, device_ids):
    """输入生成（多卡跳过：逐 rank 线程自行生成）+ dump 快照/落盘。

    返回 (prepared_inputs, prepared_scalars, early_result)。
    """
    process_ctx.notify_status("OnGenInput")
    if is_multi_device and device_ids:
        context.my_rank = dev_id
        context.device_ids = tuple(device_ids)
        return None, None, None
    # noinspection PyBroadException
    try:
        input_generator = InputGenerator(context)
        if manual_case is not None:
            input_generator.gen(
                stored_inputs=manual_case.inputs,
                stored_scalars=manual_case.scalars,
            )
        else:
            input_generator.gen()
    except Exception as exc:
        logging.exception("Input data generation failure:")
        if manual_case is not None:
            return None, None, early_end(context, f"MANUAL_DATA_READ_FAILURE: {exc}")
        return None, None, early_end(context, "INPUT_GEN_FAILURE")

    prepared_inputs = None
    prepared_scalars = None
    if dump_case is not None and get_global_storage().dump_config.dump_input:
        # 生成态数据将写入 store：先快照（设备执行可能原地改动 backing storage）
        try:
            prepared_inputs = snapshot_manual_values(context.np_storages, "input")
            prepared_scalars = snapshot_manual_values(context.flat_scalars or (), "scalar")
        except Exception as exc:
            logging.exception("Manual data snapshot failure")
            return None, None, early_end(context, f"MANUAL_DATA_PREPARE_FAILURE: {exc}")

    if dump_case is None:
        process_ctx.notify_status("OnDumpInputDataIfRequired")
        _dump_input(context)
    return prepared_inputs, prepared_scalars, None


def _device_profiling(
    context, switches, process_ctx, dev_id, device_grant_events, device_granted_indices, is_multi_device, device_ids
):
    """设备执行（设备锁内）：多卡线程组 / 单卡（npusim / 真机 + npu 预处理）。"""
    if switches.no_prof:
        # 跳过 device 执行（多卡 no-prof 已在 _check_preconditions 拒绝）
        return None
    process_ctx.notify_status("OnAcquireLock")
    use_device = switches.mode.has_device()
    if is_multi_device and device_ids:
        with MultiDeviceLock(
            process_ctx,
            device_ids,
            use_device=use_device,
            grant_events=device_grant_events,
            granted_indices=device_granted_indices,
        ):
            process_ctx.notify_status("OnProfilingPrint")
            _profiling_print(context, dev_id)
            process_ctx.notify_status("OnProfiling")
            try:
                context.prof_result = profile_multi_device(context, list(device_ids), dev_id)
            except Exception:
                logging.exception("Multi-device profiling failed:")
                context.prof_result = ApiProfilingResult.fail("MULTI_DEVICE_FAILED")
        return None
    with DeviceLock(
        process_ctx,
        dev_id,
        use_device=use_device,
        grant_event=device_grant_events.get(dev_id),
        granted_idx=device_granted_indices.get(dev_id),
    ):
        preprocess_error = _run_aclnn_npu_preprocess(context, switches, process_ctx, dev_id)
        if preprocess_error:
            return early_end(context, preprocess_error)
        process_ctx.notify_status("OnProfilingPrint")
        _profiling_print(context, dev_id)
        process_ctx.notify_status("OnProfiling")
        if get_global_storage().backend == "npusim":
            from ..common.simulator import run_aclnn_sim

            context.prof_result = run_aclnn_sim(context, dev_id)
        else:
            context.prof_result = execute_on_device(context, dev_id)
    return None


def _execute_failure_row(context, process_ctx):
    """执行失败行：plog 详情或失败原因透传精度列（对齐 kernel），FAIL 落行。"""
    compare_result = ApiComparisonResult(None)
    execute_error = getattr(context.prof_result, "execute_error", None)
    if execute_error:
        one_line_error = " | ".join(line for line in execute_error.splitlines() if line.strip())
        compare_result.set(f"ACLNN_EXECUTE_FAILED: {one_line_error}", "FAIL")
    else:
        # 失败原因透传进精度列（对齐 kernel：失败串 ∉ PLACEHOLDER_PASS → FAIL），
        # 避免 "N/A" 吞掉 MULTI_DEVICE_FAILED/THREAD_EXECUTION_FAILED 等可追溯信息。
        # api_prof 非 str（失败但 profiler 行仍解析出）时用短原因，防止整表 CSV 塞爆。
        api_prof = context.prof_result.api_prof
        reason = api_prof if isinstance(api_prof, str) else "ACLNN_EXECUTE_FAILED"
        compare_result.set(reason, "FAIL")
    return _return_row(context, process_ctx, compare_result)


def _multi_device_row_or_none(context, switches, process_ctx, is_multi_device, device_ids):
    """多卡收尾行：golden 关闭 → EXECUTED 汇总；线程上下文在 → 多卡 golden 比对。"""
    if not (is_multi_device and device_ids):
        return None
    if switches.golden_mode == "Disable":
        thread_contexts = getattr(context, "_multi_device_thread_contexts", {})
        all_passed = all(did in thread_contexts and not thread_contexts[did].prof_result.failed() for did in device_ids)
        release_retained_multi_device_resources(context, device_ids)
        compare_result = ApiComparisonResult(None)
        # golden Disable：未做比对，执行正常呈现 SKIP 而非 PASS（对齐单卡路径）
        compare_result.set(
            "EXECUTED" if all_passed else "MULTI_DEVICE_EXECUTION_FAILURE",
            "SKIP" if all_passed else "FAIL",
        )
        return _return_row(context, process_ctx, compare_result)
    if hasattr(context, "_multi_device_thread_contexts"):
        compare_result = compare_multi_device(context, device_ids)
        return _return_row(context, process_ctx, compare_result)
    return None


def _manual_data_dump(
    context,
    switches,
    process_ctx,
    dump_case,
    prepared_inputs,
    prepared_scalars,
):
    """in+golden 落盘——golden 生成后、设备执行前（对齐 kernel 时序）。

    full-flow 首跑（空目录回落）落当次实际产物（判据要求 Promote 时即升精度
    标杆），文件名 dtype 自描述、回放按其装载；golden 占位串跳过 golden 位。
    XPU golden 由三方产出，仅落 input；NPU golden 已在 golden 准备段（自起
    锁段）生成，首跑落盘后 replay 可直接复用。no-prof（dump 方向）不在此
    收尾——不上板但仍走远端三方采集，dump-only 收尾由 _finalize 统一承担
    （多卡 + no-prof 已在 _check_preconditions 拒绝）。返回值非 None = 提前结束。
    """
    if dump_case is None:
        return None
    goldens = context.golden_tensors or ()
    try:
        process_ctx.notify_status("OnWriteManualData")
        dump_manual_dataset(
            dump_case,
            context,
            "aclnn",
            prepared_inputs,
            goldens,
            switches,
            scalars=prepared_scalars,
        )
    except Exception as exc:
        logging.exception("Manual data dump failure")
        return early_end(context, f"MANUAL_DATA_PREPARE_FAILURE: {exc}")
    return None


def _aclnn_xpu_derived(context, inputs=None, need_3party=False):
    """aclnn XPU 采集参数派生（同步/重叠共用；重叠路径传快照 inputs）。

    need_3party 驱动 cross_check 无三方输出的告警。"""
    return {
        "inputs": inputs if inputs is not None else _aclnn_xpu_inputs(context),
        "input_names": _aclnn_xpu_input_names(context),
        "attrs": dict(context.xpu_attrs or {}),
        "param_order": _aclnn_param_order(context),
        "input_dtypes": _aclnn_xpu_input_dtypes(context),
        "output_dtypes": _aclnn_xpu_output_dtypes(context),
        "need_3party": need_3party,
    }


def _dispatch_xpu(context, switches, process_ctx, need_3party, manual_case=None):
    """aclnn 三方采集统一入口（dispatch/collect 两段式）。

    aclnn 无执行前三方依赖（golden-XPU 的 golden 回填也在执行后比对前）——
    重叠形态 collect 一次（NPU 后）。分流：manual 源 / golden-XPU / 自动降级 /
    总闸关闭 → ready（内联同步完成）；否则 cross_check / PERF / dump_xpu →
    background（NPU 执行期重叠）。collect 统一返回 (third_parties, xpu_results, provider)。
    """
    from ..common.xpu import (
        MANUAL_XPU_PROVIDER,
        XPU_DATA,
        XpuDispatch,
        load_third_parties,
        manual_xpu_results,
        overlap_deadline_s,
        snapshot_xpu_inputs,
        xpu_join_timeout,
        xpu_mode,
        xpu_overlap_enabled,
    )

    golden_is_xpu = switches.golden_mode == "XPU"
    mode = xpu_mode(switches, need_3party)
    if mode & XPU_DATA and not preparing_outputs_only(switches):
        # DATA 位（cross_check / golden-XPU / --dump xpu）才走 manual 源短路
        manual = load_third_parties(context, manual_case)
        if manual is not None:
            process_ctx.notify_status("OnLoadManualXpu")
            return XpuDispatch.ready((manual, manual_xpu_results(), MANUAL_XPU_PROVIDER))
    if not mode:
        return XpuDispatch.ready((None, None, None))
    if golden_is_xpu or preparing_outputs_only(switches) or not xpu_overlap_enabled():
        process_ctx.notify_status("OnXpuProfiling")
        return XpuDispatch.ready(
            _collect_xpu_remote(context, switches, need_3party, _aclnn_xpu_derived(context, need_3party=need_3party))
        )
    # 重叠：主线程派生+快照（attrs 取 dict copy 防 NPU 执行期改写）
    inputs = snapshot_xpu_inputs(_aclnn_xpu_inputs(context))
    derived = _aclnn_xpu_derived(context, inputs=inputs, need_3party=need_3party)
    budget = overlap_deadline_s(switches)
    process_ctx.notify_status("OnXpuDispatch")
    return XpuDispatch.background(
        _collect_xpu_remote, context, switches, need_3party, derived, budget, join_timeout=xpu_join_timeout(budget)
    )


def _collect_xpu(context, switches, xpu, dump_case=None) -> tuple:
    """NPU 执行完毕的三方收割（ready 即取/幂等；重叠形态 join）+ case 目录槽位落盘。"""
    process_ctx = process_context()
    if xpu.pending:
        process_ctx.notify_status("OnXpuCollect")
    third_parties, xpu_results, xpu_provider = xpu.collect()
    from ..common.xpu import dump_xpu_slot_files

    dump_xpu_slot_files(context, switches, third_parties, xpu_provider, dump_case=dump_case)
    return third_parties, xpu_results


def _collect_xpu_remote(context, switches, need_xpu_data, derived=None, deadline_s=None):
    """aclnn 远端采集（同步形态 = 现状语义；重叠形态由 _dispatch_xpu 以快照
    derived 参数调起——inputs/input_names/attrs/param_order/input_dtypes/
    output_dtypes/need_3party 均经 derived 携带，5 参内聚）。"""
    from ..common.xpu import collect_third_party

    if derived is None:
        derived = _aclnn_xpu_derived(context)
    priority, third_parties, xpu_results = collect_third_party(
        op_name=context.api_name,
        inputs=derived["inputs"],
        input_names=derived["input_names"],
        op_type=None,
        attributes=derived["attrs"],
        testcase_name=context.testcase_name,
        switches=switches,
        need_xpu_data=need_xpu_data,
        param_order=derived["param_order"],
        input_dtypes=derived["input_dtypes"],
        output_dtypes=derived["output_dtypes"],
        deadline_s=deadline_s,
    )
    if derived["need_3party"] and third_parties is None:
        logging.warning(
            "[%s] cross_check configured but no third_party output "
            "(no XPU / endpoint down); cross_check outputs will GOLDEN_FAILURE",
            context.testcase_name,
        )
    return third_parties, xpu_results, (priority or "xpu")


def _compare_and_finalize(context, switches, process_ctx, standards, third_parties, xpu_results):
    """比对 → dump_on_fail → 结果行（确定性状态 + dl=3 批摘要）。

    golden-XPU 的 golden 装配与缺失 FAIL 已在设备前收割（_run_profile 内对齐
    kernel/geir），此处只用三方输出做 cross_check 比对。
    """
    context.xpu_metrics = format_xpu_metrics(xpu_results) if xpu_results else {}
    process_ctx.notify_status("OnComparison")
    compare_result = Comparator(context, standards, third_parties).compare()
    if compare_result.passed != "PASS" and switches.dump_config.dump_on_fail:
        _dump_on_fail(context)
    process_ctx.notify_status("OnReturning")
    return_structure = AclnnReturnStructure()
    return_structure.construct(context, compare_result)
    return_structure.deterministic_status = getattr(context.prof_result, "deterministic_status", None)
    if resolve_deterministic_level(switches, context) == 3:
        # dl=3 batch 一致性：比对后切 output 0 逐样本 MD5 → batch_summary
        # （随 ReturnStructure 回传，主进程 cleanup 按 bcid 分组比对）
        return_structure.batch_summary = assemble_batch_summary(
            context.prof_result.output_bytes, context, context.batch_consistency_id
        )
    _profiling_end_print(context, return_structure)
    return return_structure


def _xpu_promote_golden(context, xpu, process_ctx):
    """golden-XPU 装配（设备前收割，对齐 kernel/geir）：三方即 golden，缺失整例 FAIL 提前返回。"""
    third_parties, xpu_results, _provider = xpu.collect()
    if third_parties is None:
        logging.error(
            "[%s] golden-mode XPU: no third_party output (no third_party declaration / XPU down); case FAIL",
            context.testcase_name,
        )
        compare_result = ApiComparisonResult(None)
        compare_result.set("GOLDEN_FAILURE", "FAIL")
        return _return_row(context, process_ctx, compare_result)
    context.golden_tensors = list(third_parties)
    # golden 性能回填：三方执行即 golden 真值，device_us 进 golden_* 列
    from ..common.golden import xpu_golden_perf

    context.golden_perf = xpu_golden_perf(xpu_results)
    context.golden_source = "xpu"
    return None


def run(
    context: TestcaseAclnn,
    device_grant_events: dict,
    device_granted_indices: dict,
    dev_id: int,
    is_multi_device: bool = False,
    device_ids: list = None,
):
    """
    Op Api Testcase Profiling Entrance (module-level, pickled as Task.func)
    """
    return _run_profile(context, device_grant_events, device_granted_indices, dev_id, is_multi_device, device_ids)


def _run_profile(
    context: TestcaseAclnn,
    device_grant_events: dict,
    device_granted_indices: dict,
    dev_id: int,
    is_multi_device: bool,
    device_ids,
):
    """单卡/多卡测试编排：阶段函数各带显式失败出口（early_result 约定，对齐 kernel worker）。"""
    switches, process_ctx = _setup_profiling_env(context)
    # --seed 用例级播种先于一切数据生成（输入/golden/workspace），与派发解耦；
    # 多卡路径的 per-rank 重播种在其后生效，不受影响
    reseed_per_testcase(context, switches)

    ####################
    # Check whether there is need to do further test
    ####################
    early_result = _check_preconditions(context, switches, is_multi_device)
    if early_result is not None:
        return early_result

    # host 内存闸门：入口位（校验早退之后的首个重负载前）——manual 落盘加载、
    # 输入生成、golden、设备执行全在闸门之后
    gate_host_memory(switches.no_memory_check, process_ctx)
    logging.debug(f"Expecting {context.tensor_bytes} bytes memory usage")

    dump_case, early_result = _open_dump_only_store(context, switches)
    if early_result is not None:
        return early_result

    manual_case, dump_case, early_result = _resolve_manual_stores(context, switches, process_ctx, dump_case)
    if early_result is not None:
        return early_result

    prepared_inputs, prepared_scalars, early_result = _generate_input(
        context, process_ctx, manual_case, dump_case, dev_id, is_multi_device, device_ids
    )
    if early_result is not None:
        return early_result

    # ═══ Tolerance standards + golden, ahead of device execution ═══
    tol_state = _resolve_tolerance(context, switches)
    xpu = None
    if preparing_outputs_only(switches):
        xpu = _dispatch_xpu(context, switches, process_ctx, tol_state.need_3party, manual_case)
    early_result = _prepare_golden(
        context,
        process_ctx,
        manual_case,
        switches,
        is_multi_device,
        device_ids,
        dev_id,
        device_grant_events,
        device_granted_indices,
    )
    if early_result is not None:
        return early_result
    if switches.golden_mode == "NPU" and is_multi_device and device_ids:
        logging.warning(
            "[%s] golden-mode NPU is not supported for multi-device (HCCL) cases; "
            "golden uses the default per-rank plugin path",
            context.api_name,
        )

    # ═══ in+golden 落盘（golden 后、设备前）═══
    early_result = _manual_data_dump(
        context,
        switches,
        process_ctx,
        dump_case,
        prepared_inputs,
        prepared_scalars,
    )
    if early_result is not None:
        return early_result

    # ═══ XPU 三方 dispatch（NPU 执行期重叠；golden-XPU/降级形态为内联同步）═══
    golden_is_xpu = switches.golden_mode == "XPU"
    if xpu is None:
        xpu = _dispatch_xpu(context, switches, process_ctx, tol_state.need_3party, manual_case)
    if golden_is_xpu:
        # golden-XPU：三方即 golden，设备前收割（FAIL 不空跑设备——对齐 kernel/geir）
        early_result = _xpu_promote_golden(context, xpu, process_ctx)
        if early_result is not None:
            return early_result

    # ═══ Device execution under the device lock（no-prof 在函数内早退）═══
    early_result = _device_profiling(
        context, switches, process_ctx, dev_id, device_grant_events, device_granted_indices, is_multi_device, device_ids
    )
    if early_result is not None:
        xpu.discard()
        return early_result
    return _finalize(context, switches, process_ctx, xpu, dump_case, tol_state.standards, is_multi_device, device_ids)


def _finalize(context, switches, process_ctx, xpu, dump_case, standards, is_multi_device, device_ids):
    """执行后收尾。no-prof：收割远端三方后 dump-only 收尾；正常：失败行、
    多卡行、dump out、三方收割、比对依次执行。"""
    if switches.no_prof:
        # 无设备输出可比对，收割远端三方（落 xpu 槽位）后 dump-only 收尾；
        # --xpu-perf 的指标随返回行回传（对齐 kernel/geir/e2e）
        _third_parties, xpu_results = _collect_xpu(context, switches, xpu, dump_case)
        return _no_prof_end(context, process_ctx, xpu_results)

    if context.prof_result.failed():
        xpu.discard()
        return _execute_failure_row(context, process_ctx)

    early_result = _multi_device_row_or_none(context, switches, process_ctx, is_multi_device, device_ids)
    if early_result is not None:
        xpu.discard()
        return early_result

    # ═══ dump out（NPU 执行后）═══
    process_ctx.notify_status("OnDumpOutputDataIfRequired")
    _dump_output(context)

    third_parties, xpu_results = _collect_xpu(context, switches, xpu, dump_case)

    return _compare_and_finalize(context, switches, process_ctx, standards, third_parties, xpu_results)
