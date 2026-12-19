#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""common/instance.py：InstanceBase 模板方法 + 通路注册表。

- run() 模板方法（子类不可覆盖阶段序）：prepare_env → detect_platform →
  [--validate 早退] → detect_device_count → parse_cases → setup → open_output
  → prepare_workers → create_tasks → run_loop → cleanup
  （switches 经构造期全局存储注入，run 无参）
- 通路子类契约：类属性 name / testcase_class + 5 个 abstract hook
  （setup / build_tasks / handle_result / result_titles / get_device_info），
  @register_instance("xxx") 注册，get_instance_by_name 首查惰性单例
- handle_error(task, kind, detail)：worker 错误统一三分支（crash/fail/none；
  编译 task 失败 apply 到 testcase 后返回 None）
- recycle_worker(task, result)：结果后 worker 回收判定（kernel 执行失败清
  错误态；多卡/proc_no_reuse 由调度器另行强制）
- teardown()：setup 的对称收尾钩子（kernel：KB server 退出）
"""

__all__ = ["InstanceBase", "register_instance", "get_instance_by_name"]

# Standard Packages
import copy
import csv
import logging
import math
import multiprocessing
import os
import re
import shutil
import subprocess
import time
from abc import ABCMeta, abstractmethod
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from typing import IO, Any, Dict, List, Optional, Tuple, Union

import numpy

from ttk.switches import get_global_storage

from ...utilities import VERSION, cpu_count, render_table
from .comparison import compare_batch_consistency
from .comparison.recheck import RecheckCollector
from .comparison.registry import FAIL_REASONS
from .comparison.ulp import COMPARE_DETAIL_HEADER, iter_detail_rows, pop_ulp_payloads
from .device import DSMI_HEALTH_STATE, DSMIInterface
from .process import ProcessGroup, SimpleCommandProcess, Task, TaskKeeper
from .profiler.core_metrics import core_metric_columns
from .testcase import TestcaseBase
from .testcase.batch import BATCH_RELATION_FIELDS, resolve_deterministic_level
from .testcase.factory import UniversalTestcaseFactory
from .testcase.reader import iter_tables

# ═══ 通路注册表（bridge 经 get_instance_by_name 分发，无 if-else）═══

_INSTANCE_REGISTRY: Dict[str, "InstanceBase"] = {}


@dataclass
class _CompareDetailContext:
    """三方 ULP 明细（compare_detail.csv）的上下文状态（检视意见：按功能模块封装）。

    按功能模块封装而非平铺在 InstanceBase.__init__（检视意见：避免散弹式扩展），
    生命周期由 _open_compare_detail_context / _ensure_compare_detail_writer 管理。
    惰性创建：首个携带 metrics["ulp"] 的结果行才建文件；close 随 cleanup 收尾。
    """

    path: str = ""  # 明细文件路径（完整 stem 派生 + 冲突守卫）
    file: Optional[IO[Any]] = None  # 写入句柄（惰性打开）
    writer: Optional[csv.writer] = None  # CSV writer
    name_idx: Optional[int] = None  # testcase_name 列定位（表头解析一次）
    metrics_idx: Optional[int] = None  # precision_metrics 列定位

    def close(self) -> None:
        """关闭写入句柄（cleanup 收尾调用；未打开时零副作用）。"""
        if self.file:
            self.file.close()
            self.file = None
            self.writer = None


def register_instance(name: str):
    """类装饰器：注册通路。name 即 CLI 子命令名与 switches.test_mode 值。

    注册存类（不实例化）——InstanceBase.__init__ 读 get_global_storage()，
    bridge set_global_storage 之前不可构造；单例在 get_instance_by_name
    首查时惰性实例化（彼时 switches 已就绪）。"""

    def decorator(cls):
        if name in _INSTANCE_REGISTRY:
            raise ValueError(f"instance name {name!r} already registered: {_INSTANCE_REGISTRY[name]!r}")
        _INSTANCE_REGISTRY[name] = cls
        return cls

    return decorator


_INSTANCE_SINGLETONS: Dict[str, "InstanceBase"] = {}


def get_instance_by_name(name: str) -> "InstanceBase":
    """按名称获取通路单例（首查惰性实例化）。未注册抛 KeyError（列出已注册名）。"""
    if name in _INSTANCE_SINGLETONS:
        return _INSTANCE_SINGLETONS[name]
    try:
        cls = _INSTANCE_REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown test mode {name!r}; registered: {sorted(_INSTANCE_REGISTRY)}") from None
    _INSTANCE_SINGLETONS[name] = cls()
    return _INSTANCE_SINGLETONS[name]


# 跑批 worker 是 forkserver 子进程，不继承父进程已导入的模块——重模块由
# worker 在用例路径上惰性导入（不再预载：预载曾把 torch/tbe/te 无差别塞进
# 每个 worker，TF golden 在同一进程再 import tensorflow 会撞 libstdc++
# 弱符号合并冲突而 SIGSEGV，见 ttk/remote/server/_framework_preload.py）。


def intersect_device_ids(requested, grantable):
    """CSV device_ids ∩ 可用池（保序）。返回 (effective, failure_reason)。

    - 全部可用 → (requested, None)
    - 部分交集且剩余 ≥2 → (交集, None)（调用方截断继续并记 warning）
    - 交集为空 / 仅剩 1 台 → (交集, 明确失败原因)——多卡用例不降级单卡
      （hccl 通信域在单卡上无意义）
    """
    requested = list(requested)
    effective = [d for d in requested if d in grantable]
    if len(effective) == len(requested):
        return effective, None
    if not effective:
        return effective, (
            f"device_ids {requested} ∩ available devices {sorted(grantable)} = ∅ "
            "(check CSV 'device_ids' vs --devices/--dev and device health)"
        )
    if len(effective) == 1:
        return effective, (
            f"multi-device case requires >= 2 devices; device_ids {requested} ∩ "
            f"available devices {sorted(grantable)} = {effective} (only 1 device left)"
        )
    return effective, None


class InstanceBase(metaclass=ABCMeta):
    """所有测试通路的基类。子类要求：
      1. 设置类属性 name / testcase_class
      2. 实现 5 个 @abstractmethod hook（setup / build_tasks / handle_result /
         result_titles / get_device_info），按需 override 通用方法与探测 hook
      3. 用 @register_instance("xxx") 注册
      4. 单例由 get_instance_by_name 首查惰性保证
    worker 逻辑不在此类——Task.func 引用各通路 worker.py 的模块级函数。
    """

    # 通路身份（子类必须设置）
    name: str = ""
    testcase_class: type = None  # TestcaseBase 子类——聚合层 Factory 参数化来源

    def __init__(self):
        self.switches = get_global_storage()
        self.flatten_testcases: List[TestcaseBase] = []
        self.total_case_count = 0
        self.completed_case_count = 0
        # build_tasks 期间计数的跳过用例（无任务产出：geir invalid / kernel 无编译模式）
        self.skipped_cases: int = 0
        # Final summary counters (driven by precision_status in result rows)
        self.pass_count = 0
        self.fail_count = 0
        self.other_count = 0
        self._header_flushed = False
        self._precision_status_idx: Optional[int] = None
        # Test Result CSV Storage
        self.result_csv_writer = None
        self.result_csv_file: Optional[IO[Any]] = None
        self.result_path: str = ""
        # Compare Detail CSV Storage（三方 ULP 明细，compare_detail.csv）：
        # 按功能模块封装为 _CompareDetailContext（检视意见：不平铺散弹），
        # 惰性创建——首个携带 metrics["ulp"] 的结果行才建文件
        self._detail = _CompareDetailContext()
        # Testcase
        self.case_original_headers: List[str] = []
        self.case_result_titles: Tuple[str] = ()
        self._core_metric_columns = {}
        self.case_input_title: Tuple[str] = ()
        self._front_input_count: int = 0
        # Multiprocessing
        self.mp_context: BaseContext = multiprocessing.get_context("forkserver")
        self.mp_manager = None
        self.device_locks = ()
        self.used_device = []
        self._health_excluded_devices: tuple = ()
        # dev_id → 执行池组（pool="profile"）；"compile" → 编译池组（Kernel 双池）
        self.process_groups: Dict[Union[int, str], ProcessGroup] = {}
        # Tasks
        self.task_keeper: TaskKeeper = TaskKeeper()
        # Multi-device task tracking
        self._multi_device_completed: Dict[str, dict] = {}
        self._multi_device_running = False
        # DFX
        self.start_timestamp = time.time()
        self.last_print_timestamp = time.time() - 20
        self.print_cycle = 10
        if self.switches.random_seed:
            numpy.random.seed(self.switches.random_seed)
        self._commit_id: Optional[str] = None
        self.heartbeat_manager = None  # HeartbeatManager or None
        # dl=3 batch 一致性：worker 回传的 BatchSummary 收集（cleanup 组装比对）
        self._batch_summaries: Dict[str, Any] = {}
        # dl=3 缺字段提示的按例去重（派发期逐 case 打，deferred 重派/双池不重复）
        self._batch_relation_warned: set = set()
        # -t/--ti 圈选时的传入序 key（None = 未圈选，按 CSV 行序）
        self._selection_order_key = None
        # 统计复检（--rerun 多轮）：明细恒直写，逐轮 metrics 采样，组到齐后
        # 终判行写 {原始文件名}_rc_summary.csv。仅 cross_check 比对产物含三比值
        # （--compare 与 Spec tolerance 路由均可），无样本时判 SKIP 不产终判行。
        # isinstance 守卫对齐 CLI 契约（int），跳过 MagicMock 自动属性
        _rerun_rounds = getattr(self.switches, "rerun_rounds", 1)
        self._rerun_groups: Dict[str, dict] = {}
        self._rc_deferred: Dict[str, list] = {}
        self._recheck_suggest: Dict[str, float] = {}
        self._recheck_summary_file = None
        self._recheck_summary_writer = None
        self._recheck_summary_path = ""
        self._rerun_stat_mode = bool(isinstance(_rerun_rounds, int) and _rerun_rounds > 1)

    @staticmethod
    def _read_existing_header(path: str):
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                return next(reader, None)
        except (UnicodeDecodeError, csv.Error, OSError):
            return None

    # ═══ Abstract hooks（通路必须实现）═══

    @abstractmethod
    def prepare_env(self):
        """环境检查（Kernel/ACLNN：ASCEND_OPP_PATH；GEIR：ascend root）。
        E2E 无需环境前置——hccl 手工表已改 param_extractor 惰性装载。"""

    @abstractmethod
    def detect_platform(self):
        """SoC 探测：写 switches.dev_plat / short_soc_version（E2E 经 Backend）。"""

    @abstractmethod
    def detect_device_count(self):
        """设备数探测：写 switches.device_count（E2E 经 Backend）。"""

    @abstractmethod
    def setup(self):
        """通路初始化。Kernel：KB server 启动 + helper kernel 预编译；
        其余通路：注册/环境类动作。"""

    @abstractmethod
    def build_tasks(self, testcases: List[TestcaseBase]) -> List[Task]:
        """testcase 列表 → Task 列表（Task.func 引用本通路 worker.py 模块级函数）。
        无任务产出的用例自行累加 self.skipped_cases。Kernel 在此实现编译分组
        去重 + compile/profile 双池 Task；其余通路每用例一个 profile task。"""

    @abstractmethod
    def handle_result(self, task: Task, result: Any) -> Optional[Tuple]:
        """worker 结果 → CSV 行 tuple；None = 暂不输出（如 compile task 完成，
        结果已 apply 到 testcase）。"""

    @abstractmethod
    def result_titles(self) -> tuple:
        """该通路结果 CSV 的结果列 tuple（open_output 写表头/取数用）。"""

    @abstractmethod
    def get_device_info(self, dev_id: int) -> str:
        """设备信息字符串（进度打印用），如温度/利用率/频率。"""

    # ═══ 模板方法（基类实现，子类不可覆盖）═══

    def run(self):
        """主入口，CLI 调用。完整测试生命周期编排——阶段序不可覆盖。"""
        logging.info("TTK Profiling Start!")
        logging.info(f"Mode: {self.switches.mode.name}")
        self.prepare_env()
        self.detect_platform()
        logging.info(f"Device Platform: {self.switches.dev_plat}")
        if self.switches.validate_only:
            self._validate_only()
            return
        self._resolve_device_count()
        if self.switches.device_count <= 0:
            raise RuntimeError(f"Device count is invalid: {self.switches.device_count}")
        logging.info(f"Device Count: {self.switches.device_count}")
        self.parse_cases()
        self._start_heartbeat_process()  # after validate_only early-return, before setup
        self.setup()
        self.open_output()
        self.prepare_workers()
        self.create_tasks()
        self._reset_xpu_breaker()
        self.run_loop()
        self.cleanup()

    def _reset_xpu_breaker(self):
        from ttk.remote import xpu_breaker

        try:
            xpu_breaker.reset(self.switches.root_path)
        except OSError as e:
            logging.warning("xpu breaker reset failed (ignored): %s", e)

    def _xpu_breaker_reason(self) -> str:
        from ttk.remote import xpu_breaker

        try:
            return xpu_breaker.tripped(self.switches.root_path)[1]
        except OSError as e:
            logging.warning("xpu breaker check failed (ignored): %s", e)
            return ""

    # ═══ 通用方法（基类实现，通路可 override）═══

    def parse_cases(self):
        """用例解析：iter_tables → UniversalTestcaseFactory(testcase_class) →
        去重/筛选 → 逐例校验 → self.flatten_testcases / case_original_headers。

        校验后置于筛选：selector（-t/--op/--priority/--ti/rerun/enabled）只消费
        解析期就绪的原始字段（testcase_name/op_name/priority/_csv_row_index），
        而校验可能触发重导入（如 e2e 的 torch.ops 扩展包签名探测会 import
        扩展包并 JIT 编译其携带的全部算子）——未选中的行不该付这笔代价。"""
        logging.info("Preparing testcases ...")
        for case_file in self.switches.input_files:
            logging.info(f"Reading testcase file {case_file} ...")
            self._load_cases(case_file)
        if len(self.flatten_testcases) <= 0:
            raise RuntimeError(
                "No testcases left after parsing and filtering. Check input CSV content and filter options."
            )
        logging.info("Filtering testcases ...")
        self._filter_testcases()
        logging.info("Checking testcase name...")
        self._check_duplicate_case()
        logging.info("Validating testcases ...")
        self._validate_testcases()
        self._expand_recheck_cases()
        self.total_case_count = len(self.flatten_testcases)
        logging.info(f"Case number: {self.total_case_count}")

    def _validate_testcases(self):
        """筛选后的逐例校验（skip_validate 延迟到此）。"""
        from ttk.utilities import set_thread_name

        for testcase in self.flatten_testcases:
            set_thread_name(testcase.testcase_name)
            testcase.validate()

    def _expand_recheck_cases(self):
        """复检展开：每条存活用例复制成 rounds 份，全部带 __rc{k} 后缀（k=0..N-1）。

        命名：轮 0 原地改名、轮 1..N-1 deepcopy；行名全局唯一（seen 断言兜底
        重名原件，正常由 _check_duplicate_case 前置拦截），case log / dump
        目录按名分轮互不覆盖。
        种子：reseed 按 testcase_name 全名派生，后缀进哈希——带 --seed 时各轮
        输入确定且互异（轮 0 亦为新采样，种子与原名不同），不带 --seed 各轮
        真随机（input_data.py 无需改动）。
        执行序：[__rc0, __rc1, ...] 逐例交错；_csv_row_index 继承原值。
        rounds=1 直通：不改名，与不带轮数的历史写法行为一致。
        """
        rounds = getattr(self.switches, "rerun_rounds", 1) or 1
        if rounds <= 1:
            return
        seed_mode = "deterministic-per-round" if self.switches.random_seed else "random-per-round"
        logging.info("Recheck rounds=%d, seed mode: %s", rounds, seed_mode)
        expanded, seen = [], set()
        for tc in self.flatten_testcases:
            base_name = tc.testcase_name
            for k in range(rounds):
                row = tc if k == 0 else copy.deepcopy(tc)
                row.testcase_name = f"{base_name}__rc{k}"
                if row.testcase_name in seen:
                    raise RuntimeError(f"recheck copy name collision: {row.testcase_name}")
                seen.add(row.testcase_name)
                expanded.append(row)
        before = len(self.flatten_testcases)
        self.flatten_testcases = expanded
        logging.info(f"Recheck expanded: {before} cases x {rounds} rounds = {len(expanded)} tasks")

    def prepare_workers(self):
        """建 ProcessGroup。基类默认单池（pool="profile"，每卡一组）；
        Kernel override 为编译池 + 执行池双池。"""
        self._prepare_device_locks()
        # Create process for every usable device
        if self.switches.process_per_device is None:
            # Use 80% of total cpu cores, not exceed 4
            self.switches.process_per_device = min(max(int(cpu_count() * 0.8) // len(self.used_device), 1), 4)
        # Not exceed testcase count
        self.switches.process_per_device = min(self.switches.process_per_device, len(self.flatten_testcases))
        self.used_device = self.used_device[: len(self.flatten_testcases)]
        logging.info(f"Process per device: {self.switches.process_per_device}")
        # Prepare SubProcesses（执行池，每卡一组；Kernel 另建编译池——见 KernelInstance）
        logging.info(
            f"Starting worker processes: {len(self.used_device)} device group(s), "
            f"{self.switches.process_per_device} process(es) per device"
        )
        for dev_id in self.used_device:
            self.process_groups[dev_id] = ProcessGroup(
                "profile",
                dev_id,
                self.switches.process_per_device,
                self.mp_context,
                timeout=self.switches.proc_timeout,
            )
        for pg in self.process_groups.values():
            while not pg.is_ready():
                pg.update()

    def create_tasks(self):
        """调通路 build_tasks() → TaskKeeper（扁平入队，组内顺序即派发优先序）。"""
        self._reset_case_logs()
        tasks = self.build_tasks(self.flatten_testcases)
        self.task_keeper.append(tasks)
        self.completed_case_count += self.skipped_cases

    def _reset_case_logs(self):
        """运行前重置各用例 ttk.log——worker 追加写（编译/执行多任务共写），
        复跑覆写语义由本重置实现；compare 档是跨复跑历史，不重置。"""
        from .logging import build_single_log_dir, reset_case_log

        for tc in self.flatten_testcases:
            reset_case_log(build_single_log_dir(self.switches.test_mode, tc.testcase_name, self.switches.root_path))

    def run_loop(self):
        """调度主循环：收结果（handle_error 三分支 / handle_result）→ 按池派发
        （pop(pool) 路由）→ 进度，直至 all_done。"""
        while True:
            self._supervise_heartbeat()  # respawn HB if it died; None-safe + throttled ~1s
            self._update_processes()
            self._handle_completed_process()
            self._push_task_to_process()
            self._close_idle_processes()
            self._summary_print(self.print_cycle)
            if self.total_case_count == self.completed_case_count:
                logging.info("All testcases completed")
                break
            time.sleep(
                0.01
            )  # pacing before next iteration; avoids busy-spin 100% CPU on one core. Placed after the break-check so we don't sleep on the exiting iteration.

    def handle_error(self, task: Task, kind: str, detail) -> Optional[Tuple]:
        """worker 错误统一 hook（三分支默认实现，通路可 override）。

        kind: "crash"=SystemError（detail=(last_stage, pid, result)）；
              "fail"=RuntimeError（detail=(pid, result)）；"none"=结果为 None。
        编译 task（compile_* 前缀）失败 apply 到 testcase 后返回 None（不落行，
        依赖它的 profile task 分发时短路）；执行 task 返回错误结果行；
        "none" 默认无行（防御路径——kernel 覆写为 raise/编译 invalid 分支）。"""
        if task.task_type.startswith("compile"):
            if kind == "crash":
                last_stage, pid, result = detail
                logging.fatal(
                    f"Compilation process of mode {task.compile_mode} crashed at stage {last_stage} "
                    f"for testcase {task.testcase.testcase_name} with pid {pid}. "
                    f"System error: {result}"
                )
                self.apply_compile_fail_result(
                    task.testcase, f"Crashed at stage {last_stage}: {result}", task.compile_mode
                )
            elif kind == "fail":
                pid, result = detail
                logging.error(
                    f"Compilation process of mode {task.compile_mode} failed "
                    f"for testcase {task.testcase.testcase_name} with pid {pid}, "
                    f"fail reason: \n{result.args[0]}"
                )
                self.apply_compile_fail_result(task.testcase, "COMPILE_FAILURE", task.compile_mode)
            return self.compile_done(task.testcase)
        if kind == "crash":
            last_stage, pid, result = detail
            logging.fatal(
                f"Profile process crashed at stage {last_stage} "
                f"for testcase {task.testcase.testcase_name} with pid {pid}. "
                f"System error: {result}"
            )
            return self._error_row(task, "PROFILE_CRASH", f"Crashed at profiling stage: {result}")
        if kind == "fail":
            pid, result = detail
            logging.error(
                f"Profiling process failed "
                f"for testcase {task.testcase.testcase_name} with pid {pid}, "
                f"fail reason:\n{result.args[0]}"
            )
            return self._error_row(task, "FAILURE", str(result.args[0]))
        return None

    def recycle_worker(self, task: Task, result: Any) -> bool:  # noqa: B027
        """结果后 worker 回收判定（默认不复用即 False）。Kernel override：
        profile 结果 kernel_execute_failed 时回收 worker 进程清 ErrorMessage。"""
        return False

    def teardown(self):  # noqa: B027
        """setup 的对称收尾钩子（默认 no-op；Kernel：KB server 轮询退出）。"""

    def cleanup(self):
        """关池 + dl=3 batch 一致性组装比对 + 按需停止心跳 + teardown + 进度落盘 + CSV 关闭 + 最终摘要。"""
        self.close_subprocesses()
        self._log_incomplete_rerun_groups()
        self._compare_batch_summaries()
        self.teardown()
        if self.switches.progress_output:
            self._output_progress()
        if self._recheck_summary_file:
            self._recheck_summary_file.close()
        if self.result_csv_file:
            self.result_csv_file.close()
        if self._detail.file:
            self._detail.close()
        self._print_final_summary()

    def _collect_batch_summary(self, task: Task, result: Any) -> None:
        """dl=3 worker 回传的 BatchSummary 收集（worker 侧 assemble 已按
        deterministic_level==3 门控，此处无摘要即跳过）。"""
        summary = getattr(result, "batch_summary", None)
        if summary is not None:
            self._batch_summaries[task.testcase.testcase_name] = summary

    def _compare_batch_summaries(self) -> None:
        """batch 一致性组装比对：按 (api_name, seed, 切片长度) 跨用例分组 →
        同 key 片段 hash 集合基数判定（四通路共同尾巴；无收集即 no-op）。

        batch 一致性是确定性的一种：组比对失败时，在收尾对结果 CSV 做一次
        重写，把涉及用例的 deterministic_status 置 FAIL（热路径零改动）。
        """
        if not self._batch_summaries:
            return
        consistent, failures, compared_groups, failed_cases = compare_batch_consistency(self._batch_summaries)
        if consistent:
            logging.info(
                "batch consistency PASS: %d case(s), %d relation group(s) compared",
                len(self._batch_summaries),
                compared_groups,
            )
        else:
            logging.error("batch consistency FAIL: %s", failures)
            self._mark_batch_consistency_fail(failed_cases)
        logging.info(
            "Level-3 phase one compared declared batch samples by (seed, slice length) across "
            "cases (see the batch consistency summary above). For raw-dump slice comparison of "
            "relations declared with different seeds, run with --dump out --dump-format bin and "
            "NPU_DUMP_PATH set, then run scripts/compare_batch_consistency.py with this result CSV."
        )

    def _mark_batch_consistency_fail(self, failed_cases) -> None:
        """组比对失败 → 结果 CSV 的 deterministic_status 置 FAIL。

        收尾一次性重写：流式读改写（不驻留全量行），列定位用文件自身的
        表头行，改写后原子替换（临时文件 + os.replace 后重开句柄，异常
        清理临时文件）。
        无结果文件/无相关列/无改写则静默跳过——batch 一致性是辅助校验，
        不阻断主流程。
        """
        if not failed_cases or not self.result_path or not os.path.isfile(self.result_path):
            return
        if self.result_csv_file is not None:
            self.result_csv_file.flush()
        temporary = f"{self.result_path}.tmp"
        try:
            with open(self.result_path, newline="") as source:
                reader = csv.reader(source)
                try:
                    header = next(reader)
                except StopIteration:
                    return
                try:
                    name_idx = header.index("testcase_name")
                    det_idx = header.index("deterministic_status")
                except ValueError:
                    return
                with open(temporary, "w", newline="") as destination:
                    writer = csv.writer(destination)
                    writer.writerow(header)
                    changed = False
                    for row in reader:
                        if (
                            len(row) > max(name_idx, det_idx)
                            and row[name_idx] in failed_cases
                            and row[det_idx] != "FAIL"
                        ):
                            row[det_idx] = "FAIL"
                            changed = True
                        writer.writerow(row)
            if changed:
                os.replace(temporary, self.result_path)
                self._reopen_result_csv()
                logging.info(
                    "batch consistency FAIL marked case(s) as deterministic_status=FAIL in %s",
                    self.result_path,
                )
        except OSError as exc:
            logging.warning(
                "batch consistency FAIL: cannot rewrite %s deterministic_status: %s",
                self.result_path,
                exc,
            )
        finally:
            with suppress(OSError):
                os.remove(temporary)

    def _reopen_result_csv(self):
        """os.replace 重写后重开结果 CSV：旧句柄指向已 unlink 的 inode，续写会静默丢失。"""
        if self.result_csv_file is not None:
            with suppress(OSError):
                self.result_csv_file.close()
        try:
            self.result_csv_file = open(self.result_path, newline="", mode="a+")  # noqa: SIM115
        except OSError:
            self.result_csv_file = None
            self.result_csv_writer = None
            return
        self.result_csv_writer = csv.writer(self.result_csv_file)

    def _warn_incomplete_batch_relation(self, testcase) -> None:
        """dl=3 但 batch 三字段缺一：派发期按用例提示一次。

        挂在 run_loop 的任务派发点（_push_task_to_process 的 pop choke point），
        不做解析后全量扫描——缺字段是用例级信息，随派发打印即可；deferred
        重派 / kernel 双池（compile+profile 同 case）经名字去重不重复打。
        --validate-only 不经 run_loop，按文档约定不输出该执行提示。"""
        name = getattr(testcase, "testcase_name", None)
        if name is None or name in self._batch_relation_warned:
            return
        self._batch_relation_warned.add(name)
        if self.switches.no_prof and self.switches.manual_data_dirs:
            return
        if not testcase.is_enabled or not testcase.is_valid:
            return
        try:
            level = resolve_deterministic_level(self.switches, testcase)
        except ValueError:
            # The worker reports malformed levels through the normal case failure path.
            return
        if level != 3:
            return
        missing = [n for n in BATCH_RELATION_FIELDS if getattr(testcase, n, None) is None]
        if missing:
            logging.warning(
                "%s: deterministic level 3 without complete batch metadata (missing: %s); "
                "continuing ordinary level-3 execution without batch consistency comparison.",
                name,
                ", ".join(missing),
            )

    def open_output(self):
        """结果 CSV 打开 + 列名计算 + 写表头（append 模式表头对账）。"""
        logging.info("Initialize output csv file...")
        self.result_path = self.switches.output_file_name
        if not self.switches.input_files:
            raise RuntimeError("No input testcase files specified. Pass -i/--input.")
        if not self.result_path:
            root, _ = os.path.splitext(self.switches.input_files[0])
            sheet = self._resolved_output_sheet()
            tag = ""
            if sheet:
                # Escape the escape marker too, so distinct legal sheet names cannot collapse to one path.
                tag = "_" + sheet.translate(str.maketrans({char: f"%{ord(char):02X}" for char in '\\/:*?"<>| %'}))
            self.result_path = root + tag + "_result.csv"
            logging.info(f"Output csv file is not specified. It will be set as {self.result_path}")
        if not self.result_path.endswith(".csv"):
            self.result_path += ".csv"
        parent_dir = os.path.dirname(self.result_path)
        if parent_dir and not os.path.isdir(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)
            logging.info(f"Created output directory: {parent_dir}")
        append_mode = self.switches.append_mode
        file_exists = os.path.exists(self.result_path) and os.path.getsize(self.result_path) > 0
        main_continued = False  # 主表是否为"续写既有文件"（决定明细上轮数据去留）
        if append_mode and file_exists:
            self._prepare_output_titles()
            existing_header = self._read_existing_header(self.result_path)
            header_match = existing_header is not None and tuple(existing_header) == self.case_result_titles
            if header_match:
                self.result_csv_file = open(self.result_path, newline="", mode="a+")  # noqa: SIM115
                self.result_csv_writer = csv.writer(self.result_csv_file)
                self._header_flushed = True
                self._precision_status_idx = self._resolve_precision_status_idx(self.case_result_titles)
                logging.info(f"Append mode: appending to existing {self.result_path}")
                main_continued = True
            else:
                logging.warning(
                    f"Append mode: existing file header does not match "
                    f"(file has {len(existing_header) if existing_header else 0} columns, "
                    f"current expects {len(self.case_result_titles)}). "
                    f"Overwriting {self.result_path}"
                )
                self.result_csv_file = open(self.result_path, newline="", mode="w+")  # noqa: SIM115
                self.result_csv_writer = csv.writer(self.result_csv_file)
                self.write_row(self.case_result_titles)
        else:
            self.result_csv_file = open(self.result_path, newline="", mode="w+")  # noqa: SIM115
            self.result_csv_writer = csv.writer(self.result_csv_file)
            self._prepare_output_titles()
            self.write_row(self.case_result_titles)
        # 三方 ULP 明细上下文：路径 + 摘出钩子的列定位 + 生命周期跟随主表
        # （两分支均已算好 case_result_titles；文件不预创建——首行惰性）
        self._open_compare_detail_context(main_continued)

    def write_row(self, row: tuple) -> None:
        """写 CSV 行 + 摘要计数（首行为表头只落盘不计数）。

        数据行先经 _emit_compare_detail 摘出 ulp 子树再落盘：precision_metrics
        单元格保持纯判定指标（result.csv 对既有消费方逐字节等价），摘出载荷
        写 compare_detail.csv；非 cross_check 行零扰动。
        """
        if self._header_flushed:
            self._emit_compare_detail(row)
        self.result_csv_writer.writerow(row)
        self.result_csv_file.flush()
        if not self._header_flushed:
            self._header_flushed = True
            self._precision_status_idx = self._resolve_precision_status_idx(row)
            return
        self._update_summary(row)

    # ═══ 统计复检（--rerun 多轮）：明细恒直写，终判行写 {原始文件名}_rc_summary.csv ═══

    def _dispatch_result_row(self, task: Task, row: tuple, metrics=None) -> None:
        """结果行统一出口：明细行恒直写；--rerun 多轮时按用例采样，组到齐后
        由 _finalize_rerun_group 写终判行。

        getattr 门控兼容不经 __init__ 的调度桩（_DispatchHarness 直接绑定基类方法）。"""
        self.write_row(row)
        # 调度桩只绑定部分方法：提示候选收集属增强能力，缺方法时静默跳过
        mark_candidate = getattr(self, "_maybe_mark_recheck_candidate", None)
        if mark_candidate is not None:
            mark_candidate(row, metrics)
        if not getattr(self, "_rerun_stat_mode", False):
            return
        match = _RC_ROUND_RE.match(getattr(task.testcase, "testcase_name", "") or "")
        if match is None:
            return
        group = self._rerun_groups.setdefault(
            match.group("base"), {"count": 0, "collector": RecheckCollector(), "last_row": None}
        )
        group["count"] += 1
        group["last_row"] = row
        # 逐轮原生状态暂存（供 SKIP/中断回退入账），与 write_row 计数解耦
        idx = getattr(self, "_precision_status_idx", None)
        if idx is not None and idx < len(row):
            self._rc_deferred.setdefault(match.group("base"), []).append(str(row[idx]).upper())
        if metrics is not None:
            group["collector"].add_run(metrics)
        else:
            group["collector"].add_failed_run(self._row_status_marker(row))
        if group["count"] >= (getattr(self.switches, "rerun_rounds", 1) or 1):
            self._finalize_rerun_group(match.group("base"))

    def _maybe_mark_recheck_candidate(self, row: tuple, metrics) -> None:
        """主测阶段标记统计复检（新精度 2.1）候选：cross_check 标准且精度失败、
        非 NaN/Inf 与三方不可用的用例，记下其最大归一化比值供摘要区分级提示。
        复检轮自身（统计模式）不入候选。"""
        if getattr(self, "_rerun_stat_mode", False):
            return
        idx = getattr(self, "_precision_status_idx", None)
        if idx is None or idx >= len(row) or metrics is None:
            return
        if str(row[idx]).upper() not in {"FAIL", "FAILURE"}:
            return
        name = str(row[0]) if row else ""
        if not name or _RC_ROUND_RE.match(name):
            return
        max_excess = _cross_check_max_excess(metrics)
        if max_excess is not None and max_excess >= 0:
            self._recheck_suggest[name] = max(self._recheck_suggest.get(name, 0.0), max_excess)

    def _print_recheck_suggestion(self) -> None:
        """摘要后提示统计复检（新精度 2.1）：贴阈 FAIL 疑似抽样噪声 → 建议 200 轮
        复检；远超阈 → 系统性劣化嫌疑，建议优先查实现。纯日志文本，不动任何
        结构化输出（结果 csv 列 / 摘要表均不变）。"""
        if not getattr(self, "_recheck_suggest", None):
            return
        borderline = sorted(n for n, r in self._recheck_suggest.items() if r <= _RECHECK_NOISE_RATIO)
        suspect = sorted(n for n, r in self._recheck_suggest.items() if r > _RECHECK_NOISE_RATIO)
        seed = getattr(self.switches, "random_seed", None)
        out_path = self.result_path or "<result.csv>"
        stem, ext = os.path.splitext(out_path)
        recheck_out = f"{stem}_recheck{ext or '.csv'}"
        cli_name = {"framework-api": "e2e"}.get(self.name, self.name)
        cmd = (
            f"python3 -m ttk {cli_name} -i {out_path} --rerun=precision_status:200"
            + (f" --seed {seed}" if seed is not None else "")
            + f" -o {recheck_out}"
        )
        lines = [
            f"[RECHECK-SUGGEST] {len(self._recheck_suggest)} case(s) failed precision check (cross_check). "
            "Assessment & suggested action:",
        ]
        for name in borderline:
            lines.append(
                f"  {name}: most likely sampling noise (reduction-order rounding, "
                f"{self._recheck_suggest[name]:.3g}x over threshold), not an operator defect "
                "-- run a statistical recheck to confirm"
            )
        for name in suspect:
            lines.append(
                f"  {name}: most likely a real operator issue ({self._recheck_suggest[name]:.3g}x over "
                "threshold) -- debug the implementation directly; a statistical recheck can rule out noise first"
            )
        lines += [
            f"  Recheck command (200 rounds, distinct inputs, Bootstrap median-CI verdict): {cmd}",
            f"  Verdict: see {os.path.basename(stem)}_rc_summary.csv -- CI lower bound <= 1.0 means cleared "
            "(RECHECK_PASS). This hint is navigation only; the recheck verdict is the decision.",
        ]
        logging.warning("\n" + "\n".join(lines))

    def _finalize_rerun_group(self, base: str) -> None:
        """全轮到齐后终判：{原始文件名}_rc_summary.csv 落统计行，主结果 csv 落
        收敛行（base 名 + RECHECK_PASS/FAIL）统一入账。

        终判语义（新精度 2.1 复检）：PASS（含执行零失败轮）→ 销账，逐轮噪声 FAIL
        豁免；FAIL → 收敛行计入 fail_count。无比值样本（SKIP）时不改变判定语义，
        延迟的逐轮状态回退按原生逐轮入账。明细行恒直写（审计留痕）。"""
        group = self._rerun_groups.pop(base)
        verdict = group["collector"].finish(getattr(self.switches, "random_seed", None), base)
        deferred = self._rc_deferred.pop(base, [])
        if verdict.status == "SKIP":
            logging.debug("[%s] rerun recheck no samples: %s", base, verdict.reason)
            for status in deferred:
                self._account_status(status, (base,))
            return
        self._write_recheck_summary_row(
            (
                base,
                verdict.status,
                verdict.reason or "",
                verdict.total_rounds,
                verdict.valid_rounds,
                verdict.failed_rounds,
                verdict.fail_markers or "",
                verdict.metrics_payload(),
            )
        )
        self._write_verdict_row(base, group.get("last_row"), verdict)
        logging.info("[%s] rerun recheck verdict: %s", base, verdict.summary_line())

    def _write_verdict_row(self, base: str, last_row, verdict) -> None:
        """主结果 csv 的收敛行：base 名 + RECHECK_PASS（销账）或 FAIL。

        入账与写盘分离：入账由本函数直接 _account_status（RECHECK_PASS→pass、
        FAIL→fail，退出码收口），写盘经 write_row 但借 _writing_verdict_row
        免计数——既保证计数唯一来源，也让不写盘的调度桩（UT harness）仍入账。"""
        status = "RECHECK_PASS" if verdict.status == "PASS" else "FAIL"
        if last_row is None or self._precision_status_idx is None:
            self._account_status(status, (base,))
            return
        row = list(last_row)
        row[0] = base
        row[self._precision_status_idx] = status
        self._account_status(status, tuple(row))
        self._writing_verdict_row = True
        try:
            self.write_row(tuple(row))
        finally:
            self._writing_verdict_row = False

    def _write_recheck_summary_row(self, row: tuple) -> None:
        """终判行落 {原始文件名}_rc_summary.csv（首个终判到达时惰性建文件）。"""
        if self._recheck_summary_file is None:
            self._open_recheck_summary()
        self._recheck_summary_writer.writerow(row)
        self._recheck_summary_file.flush()

    def _open_recheck_summary(self) -> None:
        """summary 文件打开：文件名 = 输入文件名 + `_rc_summary`（同 result 默认
        名 {输入}_result.csv 的拼接规则，含 sheet 标签转义）；append 模式表头
        对账，不一致降级覆盖（同 open_output 行为）。"""
        root, _ = os.path.splitext(self.switches.input_files[0])
        sheet = self._resolved_output_sheet()
        tag = ""
        if sheet:
            # Escape the escape marker too, so distinct legal sheet names cannot collapse to one path.
            tag = "_" + sheet.translate(str.maketrans({char: f"%{ord(char):02X}" for char in '\\/:*?"<>| %'}))
        self._recheck_summary_path = root + tag + "_rc_summary.csv"
        file_exists = os.path.exists(self._recheck_summary_path) and os.path.getsize(self._recheck_summary_path) > 0
        if self.switches.append_mode and file_exists:
            existing_header = self._read_existing_header(self._recheck_summary_path)
            if existing_header is not None and tuple(existing_header) == _RECHECK_SUMMARY_TITLES:
                self._recheck_summary_file = open(self._recheck_summary_path, newline="", mode="a+")  # noqa: SIM115
                self._recheck_summary_writer = csv.writer(self._recheck_summary_file)
                logging.info(f"Append mode: appending to existing {self._recheck_summary_path}")
                return
            logging.warning(
                f"Append mode: existing file header does not match. Overwriting {self._recheck_summary_path}"
            )
        self._recheck_summary_file = open(self._recheck_summary_path, newline="", mode="w+")  # noqa: SIM115
        self._recheck_summary_writer = csv.writer(self._recheck_summary_file)
        self._recheck_summary_writer.writerow(_RECHECK_SUMMARY_TITLES)

    def _row_status_marker(self, row: tuple) -> str:
        """错误行的失败标记（复检失败计数直方图）：取 precision_status 单元格。"""
        idx = self._precision_status_idx
        if idx is not None and idx < len(row):
            return str(row[idx]) or "RUN_FAILURE"
        return "RUN_FAILURE"

    def _log_incomplete_rerun_groups(self) -> None:
        """cleanup 提示：轮数不齐的组无统计终判；延迟的逐轮状态回退按原生逐轮
        入账（明细行已正常落盘），保证摘要计数不漏。"""
        for base in list(self._rerun_groups):
            group = self._rerun_groups.pop(base)
            logging.warning(
                "rerun recheck group %s incomplete (%d rounds done) — no statistical verdict",
                base,
                group["count"],
            )
        for base, statuses in self._rc_deferred.items():
            for status in statuses:
                self._account_status(status, (base,))
        self._rc_deferred.clear()

    def _resolve_column_idx(self, name: str) -> Optional[int]:
        """按结果表头定位列索引（open_output 后 case_result_titles 恒就绪）。"""
        try:
            return self.case_result_titles.index(name)
        except (ValueError, AttributeError):
            return None

    def _derive_compare_detail_path(self) -> str:
        """compare_detail 路径：从主结果完整文件名派生专属名，不与输入/主结果撞车。

        恒用主结果完整 stem（含 _result 等后缀部分）：`<完整stem>_compare_detail.csv`。
        检视意见 P1：不再用同目录固定名 compare_detail.csv——`-i compare_detail.csv
        -o report.csv` 会覆写输入、`-o compare_detail.csv` 两个 writer 写同一文件。
        检视意见 P2：不剥 _result 等后缀——`jobs_result.csv` 与 `jobs.csv` 剥后
        同为 jobs，两份合法主表会共用同一份明细，后写覆盖先写。
        派生名若仍与主结果或任一输入指向同一文件，追加 _1/_2… 直到独立。
        """
        if not self.result_path:
            return ""
        # 恒用主结果完整 stem（不剥 _result 后缀——检视意见 P2：jobs_result.csv
        # 与 jobs.csv 剥后同为 jobs，两份合法主表会共用同一份明细导致先写被覆盖）
        stem, _ = os.path.splitext(self.result_path)
        taken = {os.path.abspath(self.result_path)}
        taken |= {os.path.abspath(f) for f in (getattr(self.switches, "input_files", None) or []) if f}
        candidate = stem + "_compare_detail.csv"
        n = 1
        while os.path.abspath(candidate) in taken:
            candidate = f"{stem}_compare_detail_{n}.csv"
            n += 1
        return candidate

    def _open_compare_detail_context(self, main_continued: bool) -> None:
        """明细上下文初始化：路径 + 列定位 + 生命周期跟随主表（检视意见 P2）。

        主表续写（--append 且表头一致）→ 明细文件保留待续（惰性追加）；
        主表重建/新建 → 上一轮遗留的明细一并删除——否则主表只含本轮数据、
        明细却残留上轮用例，且"本轮无 ULP 行"时旧明细文件仍留在新主表旁。
        """
        self._detail.path = self._derive_compare_detail_path()
        if not main_continued and self._detail.path and os.path.exists(self._detail.path):
            with suppress(OSError):
                os.remove(self._detail.path)
        self._detail.name_idx = self._resolve_column_idx("testcase_name")
        self._detail.metrics_idx = self._resolve_column_idx("precision_metrics")

    def _emit_compare_detail(self, row: tuple) -> None:
        """write_row 单点钩子：行内 precision_metrics 摘出 ulp 子树 → 明细文件。

        原地 pop（嵌套 dict 可变，writerow 序列化的即是摘出后内容——行 tuple
        无需重建）；摘出为空（非 cross_check 判据 / 占位行 / 错误行）零副作用。
        四通路结果行都经 write_row，通路专属代码零散改。
        """
        if self._detail.metrics_idx is None or self._detail.metrics_idx >= len(row):
            return
        metrics = row[self._detail.metrics_idx]
        if not isinstance(metrics, dict):
            return
        payloads = pop_ulp_payloads(metrics)
        if not payloads:
            return
        name_idx = self._detail.name_idx
        name = row[name_idx] if name_idx is not None and name_idx < len(row) else ""
        self._write_compare_detail_rows(name, payloads)

    def _write_compare_detail_rows(self, testcase_name, payloads: dict) -> None:
        """逐 (mode, out_idx) 载荷渲染宽表行（三对 max_ulp 作列 + cross_check
        参数并入）并逐次 flush。payloads 值为 (ulp_payload, leaf_metrics) 二元组。"""
        self._ensure_compare_detail_writer()
        if self._detail.writer is None:
            return
        for (mode, out_idx), (payload, metrics) in payloads.items():
            for detail in iter_detail_rows(payload, metrics, testcase_name, mode, out_idx):
                self._detail.writer.writerow(detail)
        self._detail.file.flush()

    def _ensure_compare_detail_writer(self):
        """惰性打开 compare_detail.csv：首个明细行才建文件。

        append 语义与结果 CSV 同款：--append 且文件存在且表头对账一致 → 续写；
        其余（首建 / 非 append / 表头不一致）→ 覆写并打告警（复用
        _read_existing_header 的对账逻辑）。
        """
        if self._detail.writer is not None or not self._detail.path:
            return
        exists = os.path.exists(self._detail.path) and os.path.getsize(self._detail.path) > 0
        header_match = False
        if exists:
            existing = self._read_existing_header(self._detail.path)
            header_match = existing is not None and tuple(existing) == tuple(COMPARE_DETAIL_HEADER)
            if not header_match:
                logging.warning(f"compare_detail.csv header does not match, overwriting {self._detail.path}")
        append = bool(getattr(self.switches, "append_mode", False)) and exists and header_match
        self._detail.file = open(  # noqa: SIM115
            self._detail.path, newline="", mode="a" if append else "w"
        )
        self._detail.writer = csv.writer(self._detail.file)
        if not append:
            self._detail.writer.writerow(COMPARE_DETAIL_HEADER)

    def close_subprocesses(self):
        self._stop_heartbeat_process()
        for pg in self.process_groups.values():
            pg.close_all()

    def testcase_complete(self):
        self.completed_case_count += 1

    # ═══ 编译 task 通用 apply 语义（默认 no-op；Kernel 覆写——其余通路无编译 task）═══

    def apply_compile_fail_result(self, testcase: TestcaseBase, crash_info: str, compile_mode: str):  # noqa: B027
        pass

    def apply_compile_success_result(self, testcase: TestcaseBase, result: Any):  # noqa: B027
        pass

    def compile_done(self, testcase: TestcaseBase) -> Optional[tuple]:  # noqa: B027
        return None

    # ═══ 心跳（远端 XPU 配置时）═══

    def _start_heartbeat_process(self) -> None:
        """Spawn heartbeat subprocess if remote execution is configured.

        Called from run() before setup. Heartbeat starts sending GET
        /v1/heartbeat (merged health+detect+register) to all configured
        endpoints; writes health state to TTK_XPU_HEALTH_PATH.
        """
        try:
            from ttk.remote import get_tenant_id, is_remote_configured, no_prof_without_dump
            from ttk.remote.config import get_remote_config
            from ttk.remote.heartbeat import heartbeat_loop
            from ttk.remote.heartbeat_manager import HeartbeatManager
        except ImportError:
            return  # ttk.remote not available

        if no_prof_without_dump(self.switches) or not is_remote_configured():
            return

        config = get_remote_config()
        if not config or not config.endpoints:
            return

        # Shared TLS module (same source as dispatcher): tls_from_config does the
        # cert/key pair check (raises on mismatch, fail-loud); returns {} when no
        # TLS configured — build_tls_connection treats {} as plain HTTP.
        # NB: tls_from_config call is OUTSIDE the ImportError try/except above so a
        # cert/key mismatch raises as a loud startup failure (not swallowed).
        from ttk.remote.tls import tls_from_config

        tls = tls_from_config(config)
        self.heartbeat_manager = HeartbeatManager(
            heartbeat_target=heartbeat_loop,
            root_path=self.switches.root_path,
            tenant_id=get_tenant_id(),
            endpoints=config.endpoints,
            tls=tls,
        )
        self.heartbeat_manager.start()

    def _stop_heartbeat_process(self) -> None:
        """Terminate heartbeat subprocess and cleanup state.

        Called from close_subprocesses(). The subprocess sends DELETE to all
        endpoints before exiting, cleaning up tenant state on the server.
        """
        if self.heartbeat_manager is not None:
            self.heartbeat_manager.stop()
            self.heartbeat_manager = None

    def _supervise_heartbeat(self) -> None:
        """Respawn HB if it died. None-safe + throttled (~1s, not every 10ms loop tick).

        Called at the top of the run_loop() before _update_processes.
        heartbeat_manager is None when remote execution is off — guarded.
        """
        if self.heartbeat_manager is None:
            return
        now = time.time()
        if now - getattr(self, "_last_supervise_ts", 0.0) < 1.0:
            return
        self._last_supervise_ts = now
        self.heartbeat_manager.supervise()

    # ═══ 进度与摘要 ═══

    def _summary_print(self, print_cycle: int = 0):
        now = time.time()
        if now - self.last_print_timestamp > print_cycle:
            self.last_print_timestamp = now
            self._output_progress()
            if self.switches.summary_print:
                self._get_head_commit_id()
                try:
                    percentage = int(self.completed_case_count / self.total_case_count * 100)
                except Exception:
                    percentage = "?"
                title = (
                    f"Version: {VERSION} "
                    f"Summary (Device Total: {self.switches.device_count}) "
                    f"Progress: {percentage}% "
                    f"{self.completed_case_count} / {self.total_case_count} "
                    f"ET: {int(now - self.start_timestamp)}s "
                    f"Rev: {self._commit_id}",
                )

                loop_count = len(self.used_device) // 2 if self.used_device else self.switches.device_count // 2
                remain_count = len(self.used_device) % 2 if self.used_device else self.switches.device_count % 2
                lines = [title]
                # 编译池行（Kernel 双池）：不绑卡不占设备位，独立成行——长编译阶段
                # 执行 worker 全 idle，没有此行时表格无可观测信息
                compile_pg = self.process_groups.get("compile")
                if compile_pg is not None:
                    compile_info = compile_pg.info()
                    if compile_info:
                        lines.append(("CompilePool", compile_info))
                for loop in range(loop_count):
                    if self.used_device:
                        dev_id_0 = self.used_device[loop * 2]
                        dev_id_1 = self.used_device[loop * 2 + 1]
                    else:
                        dev_id_0, dev_id_1 = loop * 2, loop * 2 + 1
                    lines.append(
                        (
                            *(
                                self.get_device_info(dev_id_0),
                                self.process_groups[dev_id_0].info() if dev_id_0 in self.process_groups else "",
                            ),
                            *(
                                self.get_device_info(dev_id_1),
                                self.process_groups[dev_id_1].info() if dev_id_1 in self.process_groups else "",
                            ),
                        )
                    )
                if remain_count:
                    dev_id = self.used_device[-1] if self.used_device else loop_count * 2
                    lines.append(
                        (
                            *(
                                self.get_device_info(dev_id),
                                self.process_groups[dev_id].info() if dev_id in self.process_groups else "",
                            ),
                        )
                    )
                logging.info("\n" + render_table(lines))

    def _print_final_summary(self):
        total = self.pass_count + self.fail_count + self.other_count
        if total <= 0:
            return
        pass_rate = (self.pass_count / total * 100) if total else 0.0
        # Total 是**载入条数**。喂入多于载入时把差额显式列出来——
        # 喂 200 跑 181 也报 PassRate 98.34%，覆盖被砍掉却看不出来。
        from ..common.testcase.factory import LOAD_STATS

        dropped = LOAD_STATS.get("dropped", 0)
        lines = [
            ("Total", "PASS", "FAIL", "SKIP/NA", "PassRate"),
            (
                str(total),
                str(self.pass_count),
                str(self.fail_count),
                str(self.other_count),
                f"{pass_rate:.2f}% ({self.pass_count}/{total})",
            ),
        ]
        if dropped:
            lines.append(
                (
                    f"FED {LOAD_STATS.get('fed', 0)}",
                    f"DROPPED {dropped}",
                    "(未载入未执行; 原因见 'Testcase load:' 行)",
                    "",
                    "",
                )
            )
        logging.info("\n" + render_table(lines))
        self._print_recheck_suggestion()

    def _log_batch_execution_mode(self, *, before_execution=False):
        """Warn before dispatch; leave the phase-two handoff at the end of execution."""
        from ttk.core_modules.common.testcase.batch import BATCH_RELATION_FIELDS, resolve_deterministic_level

        if self.switches.no_prof and self.switches.manual_data_dirs:
            return
        needs_comparison = False
        for testcase in self.flatten_testcases:
            if not testcase.is_enabled or not testcase.is_valid:
                continue
            try:
                level = resolve_deterministic_level(self.switches, testcase)
            except ValueError:
                # The worker reports malformed levels through the normal case failure path.
                continue
            if level != 3:
                continue
            missing = [name for name in BATCH_RELATION_FIELDS if getattr(testcase, name, None) is None]
            if missing and before_execution:
                logging.warning(
                    "%s: deterministic level 3 without complete batch metadata (missing: %s); "
                    "continuing ordinary level-3 execution without batch consistency comparison.",
                    testcase.testcase_name,
                    ", ".join(missing),
                )
            elif not missing:
                needs_comparison = True
        if needs_comparison and not before_execution:
            logging.info(
                "Level-3 phase one compared batch relations by per-sample output hashes (see the "
                "batch consistency summary above). For raw-dump slice comparison across cases with "
                "different relation sets, run with --dump out --dump-format bin and NPU_DUMP_PATH "
                "set, then run scripts/compare_batch_consistency.py with this result CSV."
            )

    # ═══ 设备锁与建池前置 ═══

    def _resolve_device_count(self):
        if self.switches.no_prof:
            # One host-only group for preparation; --pc still controls its parallelism.
            self.switches.device_count = 1
            self.switches.device_blacklist = ()
        else:
            self.detect_device_count()

    def _prepare_device_locks(self):
        # TODO: device-id not start from 0 to max-count in docker.
        # Prepare device locks
        self._validate_device_count_against_hardware()
        self.device_locks = self._initialize_device_lock()
        for dev_id, dev_lock in enumerate(self.device_locks):
            if dev_lock is not None:
                self.used_device.append(dev_id)
        if len(self.used_device) <= 0:
            health_part = (
                f", unhealthy: {sorted(self._health_excluded_devices)}" if self._health_excluded_devices else ""
            )
            raise RuntimeError(
                f"No available device: total {self.switches.device_count}, "
                f"excluded by --devices: {sorted(self.switches.device_blacklist)}{health_part}. "
                f"Adjust --devices or check device health (npu-smi info)."
            )

    def _validate_device_count_against_hardware(self):
        """请求的设备数量与本机物理卡数对账。

        语义分开：`--dev N` 是数量上限，物理卡不足时压缩到实际卡数（告警留痕）；
        `--devices` 的点名/正选 ID 是显式请求，越界物理卡数按配置错误启动即报错。
        容错边界：模型/仿真/编译态和 no-prof 不依赖真卡；DSMI 探测失败或探得 0 卡
        （无驱动容器、远端执行）时跳过——只在"本机确有卡且确实不够"时处理。
        """
        if not self.switches.mode.is_online_board():
            return
        if getattr(self.switches, "no_prof", False):
            return
        if getattr(self.switches, "compile_only", False) or getattr(self.switches, "backend", None) == "npusim":
            return
        if self.switches.device_count <= 0:
            return
        try:
            physical = DSMIInterface().get_device_count()
        except Exception:
            return
        if not 0 < physical < self.switches.device_count:
            return
        if getattr(self.switches, "device_count_is_limit", False):
            logging.warning(
                f"--dev {self.switches.device_count} exceeds {physical} physical Ascend device(s); "
                f"scheduling on {physical} device(s) instead"
            )
            self.switches.device_count = physical
            return
        raise RuntimeError(
            f"--dev/--devices resolve to device IDs 0-{self.switches.device_count - 1}, but only {physical} "
            f"Ascend device(s) are present on this machine (valid device IDs: 0-{physical - 1})"
        )

    def _initialize_device_lock(self) -> tuple:
        self.mp_manager = self.mp_context.Manager()
        # --devices 表达式已在 bridge 解析为黑名单
        if self.switches.device_blacklist:
            logging.info(f"Device {self.switches.device_blacklist} has been blacklisted, removing...")
        available = tuple(
            True if n not in self.switches.device_blacklist else None for n in range(self.switches.device_count)
        )
        available_devices = [i for i, v in enumerate(available) if v is not None]
        self._health_excluded_devices = self._filter_unhealthy_devices(available_devices)
        if self._health_excluded_devices:
            available = tuple(None if i in self._health_excluded_devices else v for i, v in enumerate(available))
            available_devices = [i for i, v in enumerate(available) if v is not None]
        SimpleCommandProcess.initialize_device_locks(available_devices, self.mp_manager)
        return available

    def _filter_unhealthy_devices(self, device_ids):
        """DSMI 健康态过滤（仅在线板态）：OFF 及未知健康码的卡不进调度池
        （授权域/派发池/CSV 校验域同步收缩）；OK/WARNING 直接可用，
        IMPORTANT/CRITICAL 打告警放行（结果可信度由告警留痕）；单卡查询失败
        保留该卡；查询能力缺失（无驱动/.so——asys 同源层）打告警不做检查。
        CPU 运行（--backend cpu 或 torch_npu 缺失回落）时池内是 CPU 槽位而非
        NPU id，不做健康检查。"""
        if not device_ids:
            return ()
        if not self.switches.mode.is_online_board():
            return ()
        if getattr(self.switches, "compile_only", False) or getattr(self.switches, "backend", None) == "npusim":
            return ()
        if getattr(self.switches, "force_cpu", False):
            return ()
        if self.switches.no_prof:
            return ()
        states = DSMIInterface().get_device_health_states(device_ids)
        if states is None:
            logging.warning("Device health check skipped (DSMI unavailable); all detected devices scheduled")
            return ()
        _ALARM_STATES = (DSMI_HEALTH_STATE.IMPORTANT, DSMI_HEALTH_STATE.CRITICAL)
        alarmed = {d: h for d, h in states.items() if h in _ALARM_STATES}
        if alarmed:
            detail = {d: getattr(h, "name", h) for d, h in sorted(alarmed.items())}
            logging.warning(
                f"Device(s) with health alarm scheduled anyway: {detail}; "
                f"results may be unreliable (check dsmi_get_device_error)"
            )
        schedulable = (
            DSMI_HEALTH_STATE.OK,
            DSMI_HEALTH_STATE.WARNING,
            DSMI_HEALTH_STATE.IMPORTANT,
            DSMI_HEALTH_STATE.CRITICAL,
        )
        unhealthy = {d: h for d, h in states.items() if h is not None and h not in schedulable}
        if unhealthy:
            detail = {d: getattr(h, "name", h) for d, h in sorted(unhealthy.items())}
            logging.warning(f"Unhealthy device(s) excluded from scheduling: {detail}")
            return tuple(sorted(unhealthy))
        return ()

    # ═══ 多卡 task 派发 ═══

    def _try_push_multi_device_task(self, task: Task) -> bool:
        """多卡任务派发：先做用例级设备解析（CSV device_ids ∩ 可用池），再按
        主卡路由到对应池。

        交集语义：CSV 声明与 CLI 池（--dev/--devices）+ 健康剔除取交集——
        剩余 ≥2 按交集截断继续；剩余 ≤1 判失败（多卡用例不降级单卡，
        hccl 通信域在单卡上无意义）。True=已派发至 worker；False=暂无空闲
        （已回队）或已判死。
        """
        grantable = {i for i, locked in enumerate(self.device_locks) if locked is not None}
        effective, failure = intersect_device_ids(task.device_ids, grantable)
        if failure:
            self._fail_task_without_worker(task, failure)
            return False
        if len(effective) != len(task.device_ids):
            logging.warning(
                f"Task {task.label}: device_ids {list(task.device_ids)} ∩ available devices "
                f"{sorted(grantable)} = {effective}; proceeding with {len(effective)} devices"
            )
            task.device_ids = effective
            # 结果 CSV 回显实跑设备集（截断前的声明值只留在 warning 日志）
            task.testcase.device_ids = tuple(effective)
        primary = task.device_ids[0]
        pg = self.process_groups.get(primary)
        if pg is None:
            self._fail_task_without_worker(
                task,
                f"primary device {primary} outside dispatch pool {sorted(self.process_groups)}",
            )
            return False
        if pg.idle_count() <= 0:
            self.task_keeper.insert(task)
            return False
        pg.push(task)
        return True

    def _fail_task_without_worker(self, task: Task, reason: str) -> None:
        """调度期判死：不占用 worker，走运行期失败同路径落结果行并计数。"""
        message = f"Unavailable device(s) requested via CSV 'device_ids' field: {reason}"
        logging.error(f"Task {task.label} failed at dispatch: {message}")
        output = self.handle_error(task, "fail", (0, RuntimeError(message)))
        if output:
            self._dispatch_result_row(task, output)
        self.task_keeper.done(task.task_id)
        self.testcase_complete()

    # ═══ 用例解析 ═══

    def _filter_testcases(self):
        """聚合层筛选：enabled/soc、名称、索引、
        算子、优先级、rerun；count 抽样。选择器状态天然在 instance（全局视角），
        跨表重名在 _check_duplicate_case。"""
        kept = []
        for testcase_idx, tc in enumerate(self.flatten_testcases):
            if not _check_testcase_enabled(tc):
                continue
            if not _check_testcase_name_selection(tc.testcase_name):
                continue
            if not _check_testcase_indexes_selection(getattr(tc, "_csv_row_index", testcase_idx)):
                continue
            if not _check_testcase_operator_selection(tc.op_name):
                continue
            if not _check_testcase_priority_selection(tc.priority):
                continue
            if not _check_testcase_rerun(tc):
                continue
            kept.append(tc)
        self.flatten_testcases = kept
        self._apply_selection_order()
        count = getattr(self.switches, "selected_testcase_count", -1)
        if 0 < count < len(self.flatten_testcases):
            import random

            logging.info(f"Selecting {count} cases from all testcases")
            all_indexes = random.sample(tuple(range(len(self.flatten_testcases))), k=count)
            self.flatten_testcases = [tc for idx, tc in enumerate(self.flatten_testcases) if idx in all_indexes]

    def _apply_selection_order(self):
        """-t/--ti 圈选时按传入参数顺序重排执行序（其余选择器仍按 CSV 序）。

        key 同时存于 self._selection_order_key——通路 build_tasks 经
        _execution_sorted 消费（aclnn/e2e 原先固定按 _csv_row_index 重排会抵消此处重排）。"""
        names = list(get_global_storage().selected_testcases or [])
        indexes = list(get_global_storage().selected_testcase_indexes or [])
        if names:
            order = {name: pos for pos, name in enumerate(names)}
            self._selection_order_key = lambda tc: order.get(tc.testcase_name, len(order))
            self.flatten_testcases.sort(key=self._selection_order_key)
            logging.info("Testcases reordered by -t argument order")
        elif indexes:
            order = {idx: pos for pos, idx in enumerate(indexes)}
            self._selection_order_key = lambda tc: order.get(getattr(tc, "_csv_row_index", -1), len(order))
            self.flatten_testcases.sort(key=self._selection_order_key)
            logging.info("Testcases reordered by --ti argument order")

    def _execution_sorted(self, testcases):
        """通路 build_tasks 统一排序入口：-t/--ti 圈选时按传入序，否则按 CSV 行序。"""
        return execution_sorted(self._selection_order_key, testcases)

    def _validate_only(self):
        self.parse_cases()
        valid_count = 0
        invalid_cases = []
        reason_counts = {}
        for tc in sorted(self.flatten_testcases, key=lambda t: t.testcase_name):
            if tc.is_valid:
                valid_count += 1
            else:
                reason = tc.fail_reason or "UNKNOWN"
                invalid_cases.append((tc.testcase_name, getattr(tc, "api_name", ""), reason))
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        invalid_count = len(invalid_cases)
        total = valid_count + invalid_count
        logging.info(f"Validate Complete: {total} total, {valid_count} valid, {invalid_count} invalid")
        if reason_counts:
            logging.info("Invalid reasons:")
            for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
                logging.info(f"  {reason}: {count}")
        if invalid_cases:
            logging.info("Invalid cases:")
            for name, api, reason in invalid_cases:
                api_str = f" ({api})" if api else ""
                logging.info(f"  {name}{api_str}: {reason}")
        if self.switches.output_file_name:
            self._write_validate_result(invalid_cases, valid_count, invalid_count)
        if invalid_count > 0:
            logging.warning(f"{invalid_count} testcase(s) have validation errors")
        else:
            logging.info("All testcases passed validation")

    def _write_validate_result(self, invalid_cases, valid_count, invalid_count):
        result_path = self.switches.output_file_name
        if not result_path.endswith(".csv"):
            result_path += ".csv"
        header = ("testcase_name", "api_name", "status", "fail_reason")
        append = False
        if self.switches.append_mode and os.path.exists(result_path) and os.path.getsize(result_path) > 0:
            existing_header = self._read_existing_header(result_path)
            append = existing_header is not None and tuple(existing_header) == header
            if not append:
                logging.warning(f"Append mode: existing file header does not match, overwriting {result_path}")
        with open(result_path, "a" if append else "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not append:
                writer.writerow(header)
            for tc in sorted(self.flatten_testcases, key=lambda t: t.testcase_name):
                api = getattr(tc, "api_name", "")
                if tc.is_valid:
                    writer.writerow((tc.testcase_name, api, "VALID", ""))
                else:
                    writer.writerow((tc.testcase_name, api, "INVALID", tc.fail_reason or ""))
        logging.info(f"Validate result written to {result_path}")

    def _load_cases(self, testcase_file: str):
        self._load_case_from_table(testcase_file)

    def _check_duplicate_case(self):
        testcase_names = set()
        duplicates = set()
        for t in self.flatten_testcases:
            if t.testcase_name in testcase_names:
                duplicates.add(t)
            else:
                testcase_names.add(t.testcase_name)
        for t in duplicates:
            logging.warning(f"Testcase duplicate: {t.testcase_name}. Skip it ...")
            self.flatten_testcases.remove(t)

    def _load_case_from_table(self, testcase_path: str):
        # iter_tables 统一分发（.xlsx/.zip/.csv——zip 展开为 N 张 Table，唯一入口）；
        # Factory 参数化：testcase_class 经 _testcase_class_for_mode 解析；
        # skip_validate：校验后置于 parse_cases 的筛选之后（未选中行不付
        # 校验代价，如 torch.ops 扩展包的 import + JIT 编译）。
        testcase_class = self._testcase_class_for_mode()
        for table in iter_tables(testcase_path, getattr(self.switches, "sheet", None)):
            factory = UniversalTestcaseFactory(table, testcase_class, skip_validate=True)
            self.flatten_testcases.extend(factory.get())
            self.case_original_headers = list(dict.fromkeys(self.case_original_headers + factory.header))

    def _testcase_class_for_mode(self) -> type:
        """testcase_class 解析（类属性契约）：实例属性优先（类属性或
        property——通路按 test_mode 动态切）；未声明时经注册表查
        （common 不 import 通路——通路注册时声明）。"""
        tc_class = getattr(self, "testcase_class", None)
        if tc_class is not None:
            return tc_class
        entry = _INSTANCE_REGISTRY.get(self.switches.test_mode)
        tc_class = getattr(entry, "testcase_class", None) if entry else None
        if tc_class is None:
            raise RuntimeError(
                f"pathway {type(self).__name__} must set class attribute testcase_class "
                "(TestcaseBase subclass) for the aggregation layer"
            )
        return tc_class

    # ═══ 结果 CSV ═══

    def _resolved_output_sheet(self):
        """Worksheet name to embed in the default output name (xlsx only)."""
        src = self.switches.input_files[0] if self.switches.input_files else ""
        if not src.lower().endswith((".xlsx", ".xlsm")):
            return None
        from .testcase import resolved_sheet

        return resolved_sheet(src, getattr(self.switches, "sheet", None))

    def _prepare_output_titles(self):
        first_testcase = next(iter(self.flatten_testcases))
        self.case_result_titles = self.output_titles(first_testcase, self.case_original_headers)

    def output_titles(self, testcase: TestcaseBase, case_original_headers: list) -> tuple:
        """结果列组装：可见输入 header（身份列前置）+ 通路 result_titles()。"""
        input_titles = testcase.get_all_visible_headers()

        result_titles = self.result_titles()
        input_titles = self._reorder_input_titles(input_titles)
        self.case_input_title = tuple(input_titles)
        self.case_result_title = tuple(result_titles)
        self._core_metric_columns = core_metric_columns(self.switches)
        return self._compose_header()

    _FRONT_IDENTITY_HEADERS = ("testcase_name", "op_name", "api_name")

    def _reorder_input_titles(self, input_titles: tuple) -> tuple:
        """Move identity headers (testcase_name, op_name/api_name) to the front,
        preserving the relative order of the remaining titles. Returns a tuple;
        caller reads ``self._front_input_count`` for the count of moved headers."""
        self._front_input_count = 0
        if not input_titles or input_titles[0] != "testcase_name":
            return input_titles
        front = ["testcase_name"]
        rest = list(input_titles[1:])
        for h in self._FRONT_IDENTITY_HEADERS[1:]:
            if h in rest:
                rest.remove(h)
                front.append(h)
        self._front_input_count = len(front)
        return tuple(front + rest)

    def _compose_header(self) -> tuple:
        return self._assemble_row(self.case_input_title, (*self.case_result_title, *self._core_metric_columns))

    def _assemble_row(self, inputs: tuple, results: tuple) -> tuple:
        n = self._front_input_count
        if n > 0 and len(inputs) > n:
            return (*inputs[:n], *results, *inputs[n:])
        return (*inputs, *results)

    def _error_row(self, task: Task, main: str, details: str) -> tuple:
        """执行 task 错误行（主列失败态 + 明细，其余列占位）。"""
        if not issubclass(task.testcase.__class__, TestcaseBase):
            raise RuntimeError(f"Only subclass of TestcaseBase instance is valid. But got {task.testcase.__class__}")
        results = [main] * len(self.case_result_title)
        if len(results) > 0:
            results[0] = details  # store details.
        return self._assemble_result_row(task, tuple(results))

    def _resolve_precision_status_idx(self, header: tuple) -> Optional[int]:
        try:
            return header.index("precision_status")
        except ValueError:
            return None

    def _update_summary(self, row: tuple):
        idx = self._precision_status_idx
        if idx is None or idx >= len(row):
            return
        status = str(row[idx]).upper()
        # 统计复检（--rerun 多轮）的逐轮明细行是判定素材而非结论：不计数（状态暂存
        # 在 _dispatch_result_row 进 _rc_deferred），组终判时统一入账（RECHECK_PASS
        # 销账 / FAIL 收敛行 / SKIP 回退逐轮原生入账），避免噪声轮直接打红退出码
        # 并与终判重复计数。
        if getattr(self, "_rerun_stat_mode", False):
            if getattr(self, "_writing_verdict_row", False):
                # 收敛终判行：入账已在 _write_verdict_row 完成，此处只留日志锚点
                logging.info(f"Testcase {row[0]} finished: precision_status={status}")
                return
            if self._rc_base_of_row(row) is not None:
                name = (
                    str(row[0])
                    if self.case_input_title and self.case_input_title[0] == "testcase_name"
                    else "<unknown>"
                )
                logging.info(f"Testcase {name} finished: precision_status={status} (recheck round, deferred)")
                return
        self._account_status(status, row)

    def _rc_base_of_row(self, row: tuple):
        """识别复检逐轮明细行（{base}__rc{k} 命名），返回 base 名；非复检行返回 None。"""
        if not self.case_input_title or self.case_input_title[0] != "testcase_name" or not row:
            return None
        match = _RC_ROUND_RE.match(str(row[0]))
        return match.group("base") if match else None

    def _account_status(self, status: str, row: tuple) -> None:
        """摘要计数 + 主日志锚点。RECHECK_PASS 为复检销账行：计入 PASS 但状态列
        与原生 PASS 可区分（csv 审计可追溯）。"""
        if status in _PASS_STATUSES:
            self.pass_count += 1
        elif status in {"FAIL", "FAILURE", "PROFILE_CRASH", "COMPILE_FAILURE", "TIMEOUT"} or status.startswith(
            ("CRASHED AT PROFILING STAGE:", "ERROR:")
        ):
            self.fail_count += 1
        else:
            self.other_count += 1
        # 用例完成行（主日志检索锚点：grep 用例名即得结论）
        name = (
            str(row[0])
            if row and self.case_input_title and self.case_input_title[0] == "testcase_name"
            else "<unknown>"
        )
        logging.info(f"Testcase {name} finished: precision_status={status}")

    # ═══ 调度循环内件 ═══

    def _update_processes(self):
        for pg in self.process_groups.values():
            pg.update()

    def _close_idle_processes(self):
        if self.task_keeper.empty():
            for pg in self.process_groups.values():
                pg.close_idles()

    def _output_progress(self):
        if self.switches.progress_output:
            parent = os.path.dirname(self.switches.progress_output)
            if parent:
                os.makedirs(parent, exist_ok=True)
            now = time.time()
            with open(self.switches.progress_output, "w") as f:
                f.write(
                    f"StartAt:{str(self.start_timestamp)}\n"
                    f"ElapsedTime:{str(now - self.start_timestamp)}\n"
                    f"TotalCases:{self.total_case_count}\n"
                    f"CompletedCases:{self.completed_case_count}"
                )

    def _most_idle_group_in_pool(self, pool: str) -> Optional[ProcessGroup]:
        """池内最空闲组（无空闲返回 None）。"""
        max_idle, max_pg = 0, None
        for pg in self.process_groups.values():
            if pg.pool != pool:
                continue
            idles = pg.idle_count()
            if idles > max_idle:
                max_idle, max_pg = idles, pg
        return max_pg

    def _push_task_to_process(self):
        """按池分发：每池独立填本池空闲 worker（pop(pool=) 池键路由，编译/
        执行 task 不进对方进程池）。执行池优先派发；多卡 task 派发成功即置
        闸门，本轮不再派发其它池。

        单值 device_ids（CSV "3" 指定单卡）：路由到指定设备组而非最闲组
        （文档语义恢复）；指定组无空闲时延后（deferred 回队首，不阻塞同池
        其它 task），指定设备不在池内 → 调度期判死。
        """
        if self._multi_device_running:
            return
        pools = list(dict.fromkeys(pg.pool for pg in self.process_groups.values()))
        pools.sort(key=lambda pool: pool != "profile")
        for pool in pools:
            deferred = []
            while True:
                target = self._most_idle_group_in_pool(pool)
                if target is None:
                    break
                task = self.task_keeper.pop(target.pool)
                if task is None:
                    break
                # dl=3 缺字段提示：派发 choke point 逐 case 打（名字去重，含
                # 多卡/pin/普通三条 push 路径与 kernel 双池）
                self._warn_incomplete_batch_relation(task.testcase)
                if task.is_multi_device:
                    if self._try_push_multi_device_task(task):
                        self._multi_device_running = True
                        for t in reversed(deferred):
                            self.task_keeper.insert(t)
                        return
                    break
                if task.device_ids and not self.switches.no_prof:
                    # CSV 单值 pin：device_ids=[d] 固定路由到 d 的设备组
                    pinned = self.process_groups.get(task.device_ids[0])
                    if pinned is None or pinned.pool != task.pool:
                        self._fail_task_without_worker(
                            task,
                            f"pinned device {task.device_ids[0]} not present or excluded by "
                            f"--devices/health check (available devices: {self._grantable_devices()})",
                        )
                        continue
                    if pinned.idle_count() <= 0:
                        deferred.append(task)
                        continue
                    pinned.push(task)
                    continue
                target.push(task)
            for t in reversed(deferred):
                self.task_keeper.insert(t)

    def _grantable_devices(self):
        """调度期可用设备集（device_locks 全量，供报错信息引用）。"""
        return sorted(i for i, locked in enumerate(self.device_locks) if locked is not None)

    def _handle_completed_process(self):
        completed_process = []
        for pg in self.process_groups.values():
            completed_process.extend(pg.completed())
        for pt_pair in completed_process:
            proc, task = pt_pair
            if task.is_multi_device:
                self._multi_device_running = False
                self._handle_multi_device_task_result(task, proc)
            else:
                self._handle_task_result(task, proc)
                if task.is_final:
                    self.testcase_complete()
            self.task_keeper.done(task.task_id)  # 解锁 depends_on 它的 task

    def _handle_task_result(self, task: Task, proc: SimpleCommandProcess):
        result = proc.get_result()
        pid = proc.get_pid()
        metrics = None
        if result is None:
            output_data = self.handle_error(task, "none", None)
        elif isinstance(result, SystemError):
            last_stage = proc.current_stage()  # recycle 会重置 data，崩溃 stage 须先取
            proc.recycle()
            output_data = self.handle_error(task, "crash", (last_stage, pid, result))
        elif isinstance(result, RuntimeError):
            proc.recycle()
            output_data = self.handle_error(task, "fail", (pid, result))
        else:
            self._collect_batch_summary(task, result)
            output_data = self._assemble_result_row(task, self.handle_result(task, result), result)
            metrics = getattr(result, "precision_metrics", None)
            if self.switches.proc_no_reuse or self.recycle_worker(task, result):
                proc.close()
                proc.resurrect()
        if output_data:
            self._dispatch_result_row(task, output_data, metrics)

    def _handle_multi_device_task_result(self, task: Task, proc: SimpleCommandProcess):
        result = proc.get_result()
        pid = proc.get_pid()
        metrics = None
        if isinstance(result, (SystemError, RuntimeError)):
            proc.recycle()
            if isinstance(result, SystemError):
                output_data = self.handle_error(task, "crash", ("MultiDevice", pid, result))
            else:
                output_data = self.handle_error(task, "fail", (pid, result))
        elif result is not None:
            self._collect_batch_summary(task, result)
            output_data = self._assemble_result_row(task, self.handle_result(task, result), result)
            metrics = getattr(result, "precision_metrics", None)
            # 多卡 worker 不复用（跨卡资源随进程退出统一回收）
            proc.close()
            proc.resurrect()
        else:
            output_data = self.handle_error(task, "none", None)
        if output_data:
            self._dispatch_result_row(task, output_data, metrics)
        self.testcase_complete()

    def _assemble_result_row(self, task: Task, results: Optional[tuple], worker_result=None) -> Optional[tuple]:
        """结果列 + 输入列组装：handle_result 产出结果列，输入列（用例身份与
        声明字段）由基类统一拼装——通路 hook 只关心结果。"""
        if results is None:
            return None

        if self._core_metric_columns:
            by_mode = getattr(worker_result, "core_metrics_by_mode", {})
            results += tuple(by_mode.get(mode, {}).get(key) for mode, key in self._core_metric_columns.values())
        inputs = task.testcase.pick_data(self.case_input_title)
        return self._assemble_row(inputs, results)

    def _get_head_commit_id(self):
        if self._commit_id is not None:
            return
        if shutil.which("git") is None:
            self._commit_id = "UNKNOWN"
            return

        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, shell=False, check=False
            )
            if result.returncode != 0:
                self._commit_id = "UNKNOWN"
            else:
                self._commit_id = result.stdout.split("\n")[0]
        finally:
            if self._commit_id is None:
                self._commit_id = "UNKNOWN"
        return


# ── 聚合层选择器（parse_cases 侧消费）──


_RC_ROUND_RE = re.compile(r"^(?P<base>.+)__rc(?P<k>\d+)$")
# 归一化比值 ≤ 该值视为贴阈（抽样噪声嫌疑大）；超过则疑似系统性劣化
_RECHECK_NOISE_RATIO = 2.0
# "已通过"状态集合（RECHECK_PASS=复检销账通过）：_account_status 入账与
# _check_testcase_rerun 圈选共用，避免两处分叉
_PASS_STATUSES = ("PASS", "RECHECK_PASS")


def _cross_check_max_excess(metrics):
    """从一轮比对 metrics 提取 cross_check 最大**超阈倍数**（比值/配置阈值）。

    阈值无关的分级会误判：cross_check 各级阈值 mare 5.0/2.0(L1/L2)，比值 6 在
    L1 刚贴阈 FAIL、在 L2 已是远超——按"超阈几倍"分级才对齐"贴阈"语义。
    返回：None=无 cross_check 比值（不入候选）；-1.0=否决项（NaN/Inf 不匹配或
    三方不可用，非噪声形态）；否则为最大超阈倍数（缺 config 时按阈值 1.0 即
    原生比值）。提示性能力，结构异常返回 None。"""
    from .comparison.recheck import RATIO_KEYS, iter_output_metrics

    try:
        max_excess = None
        for _mode, _out_idx, metric in iter_output_metrics(metrics):
            if metric.get("standard") != "cross_check":
                continue
            if metric.get("reason") in (FAIL_REASONS["nan_inf_mismatch"], "third_party unavailable"):
                return -1.0
            result = metric.get("result") or {}
            config = metric.get("config") or {}
            for key in RATIO_KEYS:
                value = result.get(key)
                if not isinstance(value, (int, float)) or math.isnan(value):
                    continue
                threshold = config.get(key) or 1.0
                excess = value / threshold
                max_excess = excess if max_excess is None else max(max_excess, excess)
        return max_excess
    except Exception:  # noqa: BLE001  # 结构异常不入候选
        return None


# rc_summary.csv 固定统计列（统计口径自洽，不借用 result schema）
_RECHECK_SUMMARY_TITLES = (
    "testcase_name",
    "precision_status",
    "reason",
    "total_rounds",
    "valid_rounds",
    "failed_rounds",
    "fail_markers",
    "recheck_metrics",
)


def execution_sorted(selection_order_key, testcases):
    """通路 build_tasks 统一排序——-t/--ti 圈选时按传入参数序，否则按 CSV 行序。

    selection_order_key 为 None（未圈选/伪实例）时回退 CSV 行序，供 build_tasks
    以 getattr(self, "_selection_order_key", None) 免实例化调用。"""
    if selection_order_key is not None:
        return sorted(testcases, key=selection_order_key)
    return sorted(testcases, key=lambda t: getattr(t, "_csv_row_index", -1))


def _check_testcase_rerun(testcase_struct: TestcaseBase) -> bool:
    re_run_titles = testcase_struct.supported_rerun_title()
    if get_global_storage().rerun_targets:
        for title in get_global_storage().rerun_targets:
            if title in re_run_titles:
                original_result = testcase_struct.original_dict[title]
                try:
                    float(original_result)
                except Exception:
                    if original_result not in _PASS_STATUSES:
                        return True
            else:
                raise RuntimeError(f"Unsupported rerun targets: {title}")
    else:
        return True
    return False


def _check_testcase_enabled(testcase_struct: TestcaseBase) -> bool:
    if not testcase_struct.is_enabled:
        logging.debug(f"Testcase {testcase_struct.testcase_name} skipped bcz it's disabled")
        return False
    current_soc = get_global_storage().short_soc_version
    if testcase_struct.soc_series and current_soc:
        enabled_soc = [s for s in testcase_struct.soc_series if not s.startswith("-")]
        disabled_soc = [s[1:] for s in testcase_struct.soc_series if s.startswith("-")]
        if not enabled_soc and not disabled_soc:
            enabled = True
        elif not disabled_soc:
            enabled = current_soc in enabled_soc
        elif not enabled_soc:
            enabled = current_soc not in disabled_soc
        else:
            enabled = current_soc in enabled_soc and current_soc not in disabled_soc
        if not enabled:
            logging.debug(
                f"Testcase {testcase_struct.testcase_name} skipped bcz it's disabled in current soc {current_soc}."
            )
        return enabled
    return True


def _check_testcase_name_selection(testcase_name: str) -> bool:
    if get_global_storage().selected_testcases:
        return testcase_name in list(get_global_storage().selected_testcases)
    return True


def _check_testcase_indexes_selection(testcase_idx: int) -> bool:
    if get_global_storage().selected_testcase_indexes:
        return testcase_idx in get_global_storage().selected_testcase_indexes
    return True


def _check_testcase_operator_selection(testcase_op_name: str) -> bool:
    storage = get_global_storage()
    selected = storage.selected_operators
    excluded = storage.excluded_operators
    return (not selected or testcase_op_name in selected) and (not excluded or testcase_op_name not in excluded)


def _check_testcase_priority_selection(priority: int) -> bool:
    if not get_global_storage().priorities:
        return True
    return any(p[0] <= priority <= p[1] for p in get_global_storage().priorities)


def _rename_duplicate_case_name(ori_name: str, op_name: str, conflict_names: set):
    i = 0
    while True:
        new_name = f"{ori_name}_{op_name}_dup{i}"
        if new_name in conflict_names:
            i = i + 1
            continue
        logging.warning(f"Detected duplicate testcase name: {ori_name}. Rename it to {new_name}")
        return new_name
