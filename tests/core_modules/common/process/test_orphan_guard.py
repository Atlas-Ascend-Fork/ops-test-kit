# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""orphan-guard 主进程判活单测。

回归点：worker 经 forkserver 拉起时 ppid 是 forkserver 而非 TTK 主进程，
主进程死亡不改变 ppid（forkserver 因 worker 持有 alive fd 而存活），仅看 ppid
无法识别主进程退出，worker/forkserver 会长期残留。
须同时监控显式传入的主进程 pid（含僵尸态与 pid 复用识别）。
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ttk.core_modules.common.process.simple_command import (
    _parent_is_gone,
    _process_stat,
    _ttk_parent_pid,
)


class TestProcessStat:
    def test_live_process_has_state_and_starttime(self):
        stat = _process_stat(os.getpid())
        assert stat is not None
        assert stat[0] not in (b"Z", b"X", b"x")

    def test_missing_process_returns_none(self):
        assert _process_stat(2**31 - 1) is None


class TestParentIsGone:
    def test_live_process_is_not_gone(self):
        stat = _process_stat(os.getpid())
        assert _parent_is_gone(os.getpid(), stat[1]) is False

    def test_missing_process_is_gone(self):
        assert _parent_is_gone(2**31 - 1, None) is True

    def test_zombie_child_is_gone(self):
        """已退出但未被回收的子进程（Z）须判死：kill(pid, 0) 对僵尸仍成功。"""
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                stat = _process_stat(child.pid)
                if stat is not None and stat[0] == b"Z":
                    break
                time.sleep(0.02)
            else:
                pytest.fail("child did not become a zombie in time")
            assert _parent_is_gone(child.pid, stat[1]) is True
        finally:
            child.wait()

    def test_reused_pid_starttime_mismatch_is_gone(self):
        """pid 被无关进程复用时 starttime 不同，须判死而非误判存活。"""
        assert _process_stat(os.getpid()) is not None
        assert _parent_is_gone(os.getpid(), b"0") is True


class TestTtkParentPid:
    def test_parses_parent_pid(self, monkeypatch):
        monkeypatch.setenv("TTK_PARENT_PID", str(os.getpid() + 1))
        assert _ttk_parent_pid() == os.getpid() + 1

    def test_self_is_not_parent(self, monkeypatch):
        monkeypatch.setenv("TTK_PARENT_PID", str(os.getpid()))
        assert _ttk_parent_pid() is None

    @pytest.mark.parametrize("raw", ["", "not-a-pid", "0", "-5"])
    def test_invalid_returns_none(self, monkeypatch, raw):
        monkeypatch.setenv("TTK_PARENT_PID", raw)
        assert _ttk_parent_pid() is None


_HELPER = """
import os, sys, time
sys.path.insert(0, sys.argv[2])
from ttk.core_modules.common.process.simple_command import _start_orphan_guard
_start_orphan_guard(int(sys.argv[1]))
time.sleep(120)
"""


def _repo_root() -> str:
    return str(Path(__file__).resolve().parents[4])


class TestOrphanGuardReactsToParentDeath:
    def test_guard_exits_when_monitored_parent_dies(self):
        """监控的“主进程”被 kill -9 后，worker 须在数个守护周期内退出。

        用独立进程承载 guard，避免 os._exit 波及 pytest 本身；被监控进程与
        guard 进程不是父子关系，模拟 forkserver 下 ppid 不可靠的情形。
        """
        parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        guard = subprocess.Popen(
            [sys.executable, "-c", _HELPER, str(parent.pid), str(_repo_root())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(0.5)
            assert guard.poll() is None  # 主进程尚在，guard 存活
            parent.kill()
            parent.wait()
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and guard.poll() is None:
                time.sleep(0.1)
            assert guard.poll() is not None, "orphan guard did not exit after parent death"
        finally:
            for p in (parent, guard):
                if p.poll() is None:
                    p.kill()
                    p.wait()
