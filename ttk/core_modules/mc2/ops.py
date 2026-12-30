#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Operator construction and per-scene execution.

The operator classes are the reference implementation: this module only decides which of
their methods to call for a scene, plus the one thing the reference cannot express --
binding a rank to an arbitrary device instead of ``rank - server_index * dev_num``.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List

from .opclass import load_op_class

__all__ = ["build_op", "RankSession", "RunContext", "SCENE_LEGS"]


def build_op(case: Dict[str, Any], rank: int, dist=None, hcomm_info=None) -> Any:
    """Instantiate the reference operator class for ``case``."""
    from . import reffunc

    reffunc.install()
    op_name = case.get("op_name")
    if not op_name:
        raise KeyError(f"case {case.get('case_name')!r} has no op_name")
    return load_op_class(op_name)(case, rank, dist, hcomm_info)


def _bind_device(device_id: int) -> None:
    """Pin the operator to ``device_id``.

    ``MC2_OP.get_hcomm`` calls ``torch_npu.npu.set_device(rank - server_index * dev_num)``
    itself.  Overriding the two fields it derives that from keeps the operator's own code
    untouched while letting the run choose the cards.
    """
    import torch_npu

    torch_npu.npu.set_device(device_id)


def _gloo_group(rank: int, ctx: "RunContext"):
    """CPU-side communication domain, as ``run_mc2_performance_onehccl`` builds it."""
    import torch
    import torch.distributed as dist

    from . import reffunc

    reffunc.install()
    from script import func

    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=ctx.world_size,
        init_method=f"tcp://127.0.0.1:{ctx.port}",
    )
    info = {
        "default_pg_info": None,
        "ep_hcomm_info": None,
        "group_ep": None,
        "tp_hcomm_info": None,
        "group_tp": None,
    }
    if ctx.ep and ctx.tp:
        info["group_ep"], info["group_tp"] = func.setup_ep_tp(rank, ctx.tp, ctx.ep, "gloo")
    del torch
    return dist, info


def _hccl_group(op: Any, device_id: int) -> None:
    """Reference ``get_hcomm``: sets up the HCCL domain this rank talks over."""
    _bind_device(op, device_id)
    op.get_hcomm()


#: scene -> the legs it runs, in order.  ``cpu`` means the CPU reference leg, ``npu`` the
#: eager fused-op leg and ``graph`` the compiled one.
SCENE_LEGS: Dict[str, List[str]] = {
    # ── multi-rank precision (P1) ──
    "one_hccl_cpu": ["cpu"],
    "one_hccl_npu": ["npu", "cascade", "compare"],
    "one_hccl_graph": ["cascade_graph", "graph", "compare"],
    # ── single-card precision (P4): the reference's run_mc2_npu ──
    "npu": ["cascade", "npu", "compare"],
    "graph": ["cascade_graph", "graph", "compare"],
    "cpu": ["cpu"],
    # ── baseline comparison: skip the cascade when the stored md5 matches ──
    "one_hccl_npu_baseline": ["cascade", "npu", "compare"],
    "one_hccl_graph_baseline": ["cascade_graph", "graph", "compare"],
    # ── save the reference output for the aclnn path ──
    "aclnn_golden": ["save_cascade"],
    "one_hccl_aclnn_golden": ["save_cascade"],
    # ── determinism: run twice, compare md5 ──
    "determin": ["determin"],
    "determin_graph": ["determin_graph"],
    # ── DFX: collect plog/device logs ──
    "dfx": ["dfx"],
    "dfx_graph": ["dfx_graph"],
    "one_hccl_dfx": ["dfx"],
    # ── performance ──
    "performance": ["performance"],
    "one_hccl": ["performance"],
    # ── precision recheck -> P4b ──
    "recheck_save": ["recheck"],
    "recheck_graph": ["recheck_graph"],
}


@dataclass(frozen=True)
class RunContext:
    """What every case in one run shares."""

    world_size: int
    scene: str
    port: int
    ep: int = 0
    tp: int = 0
    weight_same: int = 0
    comm_engine: int = 0
    soc: str = "910B"
    recheck_num: int = 0
    recheck_base_seed: int = 1000


def _dist_module():
    import torch.distributed as dist

    return dist


def _create_hccl_domain(rank: int, ctx: "RunContext"):
    """HCCL domain for this rank, mirroring ``func.get_hcomm_info``."""
    from . import reffunc

    reffunc.install()
    from script import func

    _dist, info = func.get_hcomm_info(
        ctx.world_size,
        rank,
        ep_size=ctx.ep,
        tp_size=ctx.tp,
        master_ip="127.0.0.1",
        master_port=str(ctx.port),
        comm_engine=ctx.comm_engine,
        comm_type=0,
    )
    return info


def _leg_cascade(session, op, case):
    logging.info("[mc2 rank=%d] %s: reference cascade", session.rank, case.get("case_name"))
    op.get_hccl_mm()


def _leg_npu(session, op, case):
    logging.info("[mc2 rank=%d] %s: fused eager call", session.rank, case.get("case_name"))
    op.get_npu()


def _leg_graph(session, op, case):
    logging.info("[mc2 rank=%d] %s: fused graph call", session.rank, case.get("case_name"))
    op.get_graph()


def _leg_cascade_graph(session, op, case):
    logging.info("[mc2 rank=%d] %s: reference cascade (graph)", session.rank, case.get("case_name"))
    op.get_graph("hccl_mm")
    _sync()


class ComparisonFailed(AssertionError):
    """The adapter already wrote the failed verdict to its result CSV."""


def _leg_compare(session, op, case):
    if op.check_baseline():
        logging.info("[mc2 rank=%d] baseline matches, skipping the compare", session.rank)
        op.record_result("PASS")
    else:
        verdict = op.compare(check_md5=session.ctx.weight_same)
        # Existing adapters can return (status, percentage) or report to CSV only.
        status = verdict[0] if isinstance(verdict, tuple) and verdict else verdict
        if status is False or (isinstance(status, str) and status.strip().upper() == "FAIL"):
            raise ComparisonFailed(f"{case.get('case_name')} rank {session.rank}: compare failed")


def _leg_save_cascade(session, op, case):
    """Save the reference output for the aclnn path, as ``one_hccl_aclnn_golden`` does."""
    from script import func

    output = op.get_hccl_mm()
    if not isinstance(output, tuple):
        output = (output,)
    folder = f"bin_path/{case['op_name']}/{case['case_name']}/output/{session.rank}"
    for index, value in enumerate(output):
        name = ACLNN_INDEX_MAP.get(index)
        if value is None or name is None:
            continue
        func.save_file(folder, value, value.dtype, name, "None", session.rank)


def _leg_performance(session, op, case):
    if callable(getattr(op, "run_performance", None)):
        op.run_performance()
        return
    op.get_performace("golden", session.ctx.soc)
    op.get_performace("npu", session.ctx.soc)
    op.compare(check_md5=session.ctx.weight_same)
    if session.rank == case.get("save_rank", 0):
        from script import func

        func.save_performance_result_csv(case)


def _leg_determin(session, op, case, graph: bool = False):
    """Run twice and compare md5: the reference's ``check_determin``."""
    import hashlib

    import torch

    digests = []
    for _ in range(2):
        result = op.get_graph() if graph else op.get_npu()
        if not torch.any(result):
            logging.warning("[mc2 rank=%d] determinism: empty output", session.rank)
            break
        # md5 is the reference fingerprint for comparing two runs, not a security digest.
        digests.append(hashlib.md5(result.cpu().to(torch.float32).numpy()).hexdigest())  # noqa: S324
    passed = bool(digests) and all(d == digests[0] for d in digests)
    _write_row(case, session.rank, "PASS" if passed else "FAIL", suffix="_determin")


def _leg_determin_graph(session, op, case):
    _leg_determin(session, op, case, graph=True)


def _leg_dfx(session, op, case, graph: bool = False):
    """Run once with plog capture; the verdict is the absence of device errors."""
    import os

    # The runner exports ASCEND_PROCESS_LOG_PATH before the rank processes start; the
    # device runtime reads it once at init, so setting it here would be too late.
    log_path = os.environ.get("ASCEND_PROCESS_LOG_PATH") or os.path.join(os.getcwd(), "log")
    try:
        op.comm_engine = case.get("comm_engine", 0)
        if graph:
            op.get_graph()
        else:
            op.get_npu()
    except Exception as exc:  # noqa: BLE001 - the reference records the message and moves on
        logging.error("[mc2 rank=%d] dfx run failed: %s", session.rank, exc)
        _write_row(case, session.rank, f"FAIL({exc})"[:200], suffix="_dfx")
        return
    if session.rank == case.get("save_rank", 0):
        plog_error, device_error = op.check_log(log_path)
        _write_row(case, session.rank, (plog_error + device_error)[:200] or "PASS", suffix="_dfx")


def _leg_dfx_graph(session, op, case):
    _leg_dfx(session, op, case, graph=True)


def _leg_recheck(session, op, case, graph: bool = False):
    """Precision recheck: ``--recheck-num`` rounds with different seeds."""
    rounds = max(1, int(getattr(session.ctx, "recheck_num", 0) or 1))
    for index in range(rounds):
        seed = int(getattr(session.ctx, "recheck_base_seed", 1000)) + index
        case["seed"] = seed
        op.get_input_weight(session.ctx.weight_same)
        op.get_tmp_tensor()
        if graph:
            op.get_graph("hccl_mm")
            _sync()
            op.get_graph()
        else:
            op.get_npu()
        op.compare(check_md5=session.ctx.weight_same)


def _leg_recheck_graph(session, op, case):
    _leg_recheck(session, op, case, graph=True)


_LEGS = {
    "cascade": _leg_cascade,
    "npu": _leg_npu,
    "graph": _leg_graph,
    "cascade_graph": _leg_cascade_graph,
    "compare": _leg_compare,
    "save_cascade": _leg_save_cascade,
    "performance": _leg_performance,
    "determin": _leg_determin,
    "determin_graph": _leg_determin_graph,
    "dfx": _leg_dfx,
    "dfx_graph": _leg_dfx_graph,
    "recheck": _leg_recheck,
    "recheck_graph": _leg_recheck_graph,
}


def _write_row(case: Dict[str, Any], rank: int, verdict: str, suffix: str = "") -> None:
    op_name = case.get("op_name") or "unknown"
    try:
        with open(f"{op_name}{suffix}_result.csv", "a", encoding="utf-8") as handle:
            handle.write(f"{case.get('case_name')},{rank},{verdict}\n")
    except OSError:
        logging.debug("could not append the %s row", suffix, exc_info=True)


ACLNN_INDEX_MAP = {
    0: "output_hccl",
    1: "gatherout_hccl",
    2: "bmmout_hccl",
    3: "mm_out_hccl",
    4: "permute_out_hccl",
    5: "alltoall_output_hccl",
}


class RankSession:
    """One rank's communication domain, built once and reused by every case.

    The reference builds the domain outside the case loop as well: a second
    ``init_process_group`` on the same process raises.
    """

    __slots__ = ("rank", "device_id", "ctx", "_gloo", "_gloo_info", "_hccl_ready", "_hccl_domain")

    def __init__(self, rank: int, device_id: int, ctx: RunContext):
        self.rank = rank
        self.device_id = device_id
        self.ctx = ctx
        self._gloo = None
        self._gloo_info = None
        self._hccl_ready = False
        self._hccl_domain = None

    def run(self, case: Dict[str, Any]) -> None:
        if self.ctx.scene == "one_hccl_cpu":
            self._run_cpu(case)
        else:
            self._run_device(case)

    # ── CPU leg ──

    def _run_cpu(self, case: Dict[str, Any]) -> None:
        if self._gloo is None:
            self._gloo, self._gloo_info = _gloo_group(self.rank, self.ctx)
        op = build_op(case, self.rank, dist=self._gloo, hcomm_info=self._gloo_info)
        op.get_input_weight()
        op.get_tmp_tensor()
        op.get_cpu()

    # ── device legs ──

    def _run_device(self, case: Dict[str, Any]) -> None:
        # The communication domain is built by the runner and injected, exactly as the
        # reference does for the one_hccl scenes -- it never calls op.get_hcomm() there
        # (that path re-inits the process group and deadlocks a second collective).
        if not self._hccl_ready:
            _bind_device(self.device_id)
            self._hccl_domain = _create_hccl_domain(self.rank, self.ctx)
            self._hccl_ready = True
        _bind_device(self.device_id)
        op = build_op(case, self.rank, dist=_dist_module(), hcomm_info=self._hccl_domain)
        op.comm_engine = case.get("comm_engine", 0)
        op.get_input_weight(self.ctx.weight_same)
        op.get_tmp_tensor()

        legs = SCENE_LEGS.get(self.ctx.scene, [])
        for leg in legs:
            _LEGS[leg](self, op, case)

    def close(self) -> None:
        if self._gloo is not None:
            import contextlib

            with contextlib.suppress(Exception):
                self._gloo.destroy_process_group()


def _apply_hcomm(op: Any, info: Dict[str, Any]) -> None:
    """Re-attach a domain created earlier in this process."""
    op.hcomm_info = info["default_pg_info"]
    op.ep_hcomm_info = info["ep_hcomm_info"]
    op.tp_hcomm_info = info["tp_hcomm_info"]
    op.group_ep = info["group_ep"]
    op.group_tp = info["group_tp"]


def _sync() -> None:
    import torch

    torch.npu.synchronize()
    torch.distributed.barrier()
    torch.npu.synchronize()
