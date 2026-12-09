#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Per-rank process orchestration.

One process per rank, exactly like the reference: the HCCL communicator lives for the
whole case list so batch runs pay the setup once.  The only deliberate difference is the
device each rank binds to -- it comes from ``resolve_device_ids`` instead of
``rank - server_index * dev_num``, so a run can use any free cards.
"""

import logging
import os
import random
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

__all__ = ["RankRunner", "run_by_scene"]

#: How long a rank waits for its peers before giving up, in seconds.
PEER_WAIT_TIMEOUT_S = 500


def _free_port(attempts: int = 20) -> int:
    """A TCP port that is free right now, in the range the reference draws from."""
    import socket

    for _ in range(attempts):
        port = 29500 + random.randint(0, 10000)  # noqa: S311
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    # Every probe lost: fall back to an ephemeral port the kernel picks.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class RankRunner:
    """Launch one process per rank and collect per-rank failures."""

    def __init__(self, device_ids: Sequence[int], world_size: int, scene: str, port: int = 0):
        self.device_ids = list(device_ids)
        self.world_size = world_size
        self.scene = scene
        # The rendezvous port is shared by every rank in this run, so it has to be free at
        # the moment the first rank binds it. On a shared host a random pick collides with
        # other people's runs, which surfaced as ``EADDRINUSE`` and a dead 500s wait.
        self.port = port or _free_port()
        self.errors: Dict[int, str] = {}

    def start_method(self) -> str:
        """Multiprocessing start method for this scene.

        Graph scenes must use ``fork``: TBE spawns its own compile subprocesses and under
        ``forkserver`` they lose their parent ("main process disappeared"), which looked
        like a hung compile.
        """
        override = os.environ.get("TTK_MC2_START_METHOD")
        if override:
            return override
        return "fork" if "graph" in self.scene else "forkserver"

    # ── public ──

    def run(self, target: Callable[..., None], run: "SceneRun") -> Dict[int, str]:
        """Run ``target(rank, device_id, ...)`` in one process per rank.

        Returns ``{rank: traceback}`` for ranks that raised.  An empty dict means every
        rank finished without an exception (the verdict itself is in the result CSV).
        """
        import torch.multiprocessing as mp

        mp.set_start_method(self.start_method(), force=True)
        # The device scenes issue non-blocking collectives; the ranks then enter the next
        # collective milliseconds apart and the two HCCL sequences interleave into a
        # deadlock. Launch-blocking serialises them, which is what the reference relies on.
        os.environ.setdefault("ASCEND_LAUNCH_BLOCKING", "1")
        if "dfx" in self.scene:
            # Read once by the device runtime at init, so it has to be set before the fork.
            os.environ.setdefault("ASCEND_PROCESS_LOG_PATH", os.path.join(os.getcwd(), "log"))
        shared_counters, lock = self._peer_counters(len(run.cases))
        # A child cannot write into this process's memory, so failures travel through a queue.
        queue = mp.Queue()
        processes = []
        for rank in range(self.world_size):
            process = mp.Process(
                target=self._run_rank,
                args=(rank, target, run, shared_counters, lock, queue),
                name=f"mc2-rank{rank}",
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        while not queue.empty():
            rank, detail = queue.get()
            self.errors[rank] = detail
        return dict(self.errors)

    # ── internals ──

    def _peer_counters(self, case_count: int):
        """Shared counters that let an eager leg wait for its peers, as the reference does."""
        import torch.multiprocessing as mp

        if "one_hccl" not in self.scene or case_count <= 0:
            return None, None
        counters = [mp.Value("i", 0) for _ in range(case_count)]
        return counters, mp.Lock()

    def _run_rank(  # noqa: PLR0913
        self, rank: int, target: Callable[..., None], run, shared_counters, lock, queue
    ) -> None:
        device_id = self.device_ids[rank]
        try:
            import torch_npu

            torch_npu.npu.set_device(device_id)
            logging.info("[mc2 rank=%d] bound to device %d", rank, device_id)
            target(
                rank=rank,
                device_id=device_id,
                case_ctx={
                    "port": self.port,
                    "run": run,
                    "counters": shared_counters,
                    "lock": lock,
                },
            )
        except Exception:  # noqa: BLE001 - one rank failing must not hide the others
            detail = traceback.format_exc()
            logging.error("[mc2 rank=%d] failed:\n%s", rank, detail)
            try:
                queue.put((rank, detail))
            except Exception:  # noqa: BLE001 - a dead queue must not mask the original error
                logging.debug("[mc2 rank=%d] could not report failure to the parent", rank, exc_info=True)


@dataclass(frozen=True)
class SceneRun:
    """One scene to execute over a case list."""

    scene: str
    cases: List[Dict[str, Any]]
    device_ids: Sequence[int]
    world_size: int
    weight_same: int = 0
    ep: int = 0
    tp: int = 0
    comm_engine: int = 0
    soc: str = "910B"
    recheck_num: int = 0
    recheck_base_seed: int = 1000


def run_by_scene(run: SceneRun) -> Dict[int, str]:
    """Dispatch one scene: one process per rank, then the peer-count sync per case."""
    from .scenes import is_implemented

    if not is_implemented(run.scene):
        raise NotImplementedError(
            f"scene {run.scene!r} is not implemented yet (P1 covers one_hccl_cpu, one_hccl_npu, one_hccl_graph)"
        )
    runner = RankRunner(run.device_ids, run.world_size, run.scene)
    # A forkserver child is built by unpickling, so the entry point must be a module-level
    # function -- a closure over ``run`` cannot be serialised.
    return runner.run(_run_rank_cases, run)


def _run_rank_cases(*, rank: int, device_id: int, case_ctx: Dict[str, Any]) -> None:
    """Per-rank entry point: run every case of the scene, then sync with the peers."""
    from .ops import RankSession, RunContext

    run: SceneRun = case_ctx["run"]
    ctx = RunContext(
        run.world_size,
        run.scene,
        case_ctx["port"],
        ep=run.ep,
        tp=run.tp,
        weight_same=run.weight_same,
        comm_engine=run.comm_engine,
        soc=run.soc,
        recheck_num=run.recheck_num,
        recheck_base_seed=run.recheck_base_seed,
    )
    shared_counters, lock = case_ctx["counters"], case_ctx["lock"]
    # One communication domain per rank, reused by every case (a second
    # init_process_group in the same process raises).
    session = RankSession(rank, device_id, ctx)
    for index, case in enumerate(run.cases):
        try:
            session.run(case)
        except Exception:  # noqa: BLE001 - the reference records FAIL and moves on
            logging.error(
                "[mc2 rank=%d] case %s failed:\n%s",
                rank,
                case.get("case_name"),
                traceback.format_exc(),
            )
            _record_fail(case, rank)
        _wait_for_peers(index, shared_counters, lock, rank, run.world_size)
    session.close()


def _record_fail(case: Dict[str, Any], rank: int) -> None:
    """Write a FAIL row so a crashed case is visible in the result CSV, as the reference does."""
    op_name = case.get("op_name") or "unknown"
    try:
        with open(f"{op_name}_result.csv", "a", encoding="utf-8") as handle:
            handle.write(f"{case.get('case_name')},{rank},FAIL, output\n")
    except OSError:
        logging.debug("[mc2 rank=%d] could not append the FAIL row", rank, exc_info=True)


def _record_fail(case: Dict[str, Any], rank: int) -> None:
    """Append a FAIL row so a crashed case is visible, as the reference does on exception."""
    op_name = case.get("op_name") or "unknown"
    try:
        with open(f"{op_name}_result.csv", "a", encoding="utf-8") as handle:
            handle.write(f"{case.get('case_name')},{rank},FAIL, output\n")
    except OSError:
        logging.debug("[mc2 rank=%d] could not append the FAIL row", rank, exc_info=True)


def _wait_for_peers(index: int, shared_counters, lock, rank: int, world_size: int) -> None:
    """Batch runs wait for every rank before the next case, so verdicts stay aligned."""
    if shared_counters is None or lock is None:
        return
    with lock:
        shared_counters[index].value += 1
        arrived = shared_counters[index].value
    if arrived >= world_size:
        return
    deadline = time.time() + PEER_WAIT_TIMEOUT_S
    while time.time() < deadline:
        with lock:
            if shared_counters[index].value >= world_size:
                return
        time.sleep(0.01)
    logging.warning("[mc2 rank=%d] case %d: peers did not finish within %ds", rank, index, PEER_WAIT_TIMEOUT_S)
