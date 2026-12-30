#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only tests for external MC2 adapters, process isolation and verdicts."""

import sys
from types import SimpleNamespace

import pytest

from ttk.core_modules.mc2 import opclass, ops, runner


@pytest.mark.parametrize("broken_peer", [False, True])
def test_external_operator_and_golden(tmp_path, monkeypatch, broken_peer):
    root = tmp_path / "mc2" / "example" / "tests" / "assets" / "impl"
    directory = root / "operators"
    directory.mkdir(parents=True)
    if broken_peer:
        # An unrelated module can raise an import error without a message.
        (directory / "optionalAdapter.py").write_text("raise ImportError()\n")
    (root / "golden.py").write_text("def reference(): return 42\n")
    (directory / "testAdapter.py").write_text(
        "from .registry import class_registry\n"
        "from mc2.example.tests.assets.impl.golden import reference\n"
        "@class_registry('external_test')\n"
        "class Adapter:\n"
        "    get_cpu = staticmethod(reference)\n"
    )
    monkeypatch.setenv("TTK_MC2_OP_REPO", str(tmp_path))
    monkeypatch.setattr(opclass, "_REGISTRY", {})
    # Isolate synthetic packages from imports already performed by other tests.
    monkeypatch.setattr(opclass.reffunc, "_installed", False)
    monkeypatch.setattr(sys, "path", sys.path[:])
    packages = ("mc2", "op_class")

    def modules():
        return [key for key in sys.modules if key.partition(".")[0] in packages]

    for key in modules():
        monkeypatch.delitem(sys.modules, key)
    try:
        assert opclass.load_op_class("external_test").get_cpu() == 42
        (directory / "common.py").touch()
        with pytest.raises(ImportError, match="ambiguous"):
            opclass._seed_package()
    finally:
        for key in modules():
            sys.modules.pop(key, None)


def test_explicit_repository_never_falls_back_to_a_sibling(tmp_path, monkeypatch):
    monkeypatch.setenv("TTK_MC2_OP_REPO", str(tmp_path / "missing"))
    monkeypatch.setattr(opclass, "__file__", str(tmp_path / "ttk" / "opclass.py"))
    (tmp_path / "ops-transformer" / "mc2").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="TTK_MC2_OP_REPO"):
        opclass.op_repo()
    monkeypatch.delenv("TTK_MC2_OP_REPO")
    assert opclass.op_repo() == tmp_path / "ops-transformer"


def test_topology_checked_before_cli_overrides_table(tmp_path):
    from ttk.core_modules.mc2.xlsx_case import load_cases

    path = tmp_path / "cases.csv"
    path.write_text("op_name,case_name,world_size,ttk_scene\ntest,ep,8,one_hccl_npu\ntest,legacy,8,\n")
    with pytest.raises(ValueError, match="ep requires world_size=8"):
        load_cases(str(path), None, [0], flags={"world_size": 2})
    assert load_cases(str(path), None, [0], flags={"world_size": 8})[0]["world_size"] == 8
    assert load_cases(str(path), None, [1], flags={"world_size": 2})[0]["world_size"] == 2


def test_performance_uses_adapter_hook():
    calls = []
    adapter = SimpleNamespace(run_performance=lambda: calls.append("run"))
    ops._leg_performance(None, adapter, {"op_name": "external_op"})
    assert calls == ["run"]


@pytest.mark.parametrize("verdict", ["FAIL", False, ("FAIL", 80.0)])
def test_compare_rejects_failure(verdict):
    op = SimpleNamespace(check_baseline=lambda: False, compare=lambda **_: verdict)
    session = SimpleNamespace(ctx=SimpleNamespace(weight_same=0), rank=1)
    with pytest.raises(ops.ComparisonFailed, match="rank 1"):
        ops._leg_compare(session, op, {"case_name": "negative"})


@pytest.mark.parametrize("precision", [False, True])
def test_failure_keeps_batch_only_if_communication_finished(monkeypatch, tmp_path, precision):
    seen = []

    class Session:
        def __init__(self, *args):
            pass

        def run(self, case):
            seen.append(case["case_name"])
            if case["case_name"] == "bad":
                if precision:
                    runner._record_fail(case, 0)
                    raise ops.ComparisonFailed("precision failure")
                raise ValueError("invalid case")

        def close(self):
            seen.append("close")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ops, "RankSession", Session)
    cases = [{"op_name": "toy", "case_name": name} for name in ("bad", "ok")]
    run = runner.SceneRun("one_hccl_npu", cases, [0, 1], 2)
    ctx = {"run": run, "port": 12345, "counters": None, "lock": None}
    with pytest.raises(RuntimeError if precision else ValueError):
        runner._run_rank_cases(rank=0, device_id=0, case_ctx=ctx)
    assert seen == (["bad", "ok", "close"] if precision else ["bad", "close"])
    assert (tmp_path / "toy_result.csv").read_text().count("FAIL") == 1


def test_process_mode_preserves_case_order_and_failures(monkeypatch):
    calls = []

    def run_rank(self, target, run):
        calls.append((run.ep, run.cases))
        return {1: "first failed"} if len(calls) == 1 else {}

    monkeypatch.setattr(runner.RankRunner, "run", run_rank)
    cases = [{"case_name": name} for name in ("first", "second")]
    run = runner.SceneRun("one_hccl_npu", cases, [0, 1], 2, ep=2, case_isolation="process")
    assert runner.run_by_scene(run) == {1: "first failed"}
    assert calls == [(2, [case]) for case in cases]


class _CpuRankRunner(runner.RankRunner):
    def _run_rank(self, rank, target, run, shared_counters, lock):
        import time

        if rank == 0:
            raise ValueError("rank failed before joining the collective")
        time.sleep(30)


def test_dead_rank_does_not_wait_for_blocked_peer(monkeypatch):
    import multiprocessing
    import time

    pytest.importorskip("torch.multiprocessing")
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("fork required")
    monkeypatch.setenv("TTK_MC2_START_METHOD", "fork")
    previous = multiprocessing.get_start_method(allow_none=True)
    run = runner.SceneRun("one_hccl_npu", [{"case_name": "bad"}], [0, 1], 2)
    start = time.monotonic()
    try:
        errors = _CpuRankRunner([0, 1], 2, run.scene).run(None, run)
    finally:
        multiprocessing.set_start_method(previous, force=True)
    assert "rank failed" in errors[0]
    assert time.monotonic() - start < 20


def test_isolated_graph_starts_with_fresh_interpreter(monkeypatch):
    monkeypatch.delenv("TTK_MC2_START_METHOD", raising=False)
    graph = runner.RankRunner([0, 1], 2, "one_hccl_graph")
    assert graph.start_method("process") == "spawn"
    assert graph.start_method("shared") == "fork"
    assert runner.RankRunner([0, 1], 2, "one_hccl_npu").start_method("process") == "forkserver"
    monkeypatch.setenv("TTK_MC2_START_METHOD", "fork")
    assert graph.start_method("process") == "fork"
