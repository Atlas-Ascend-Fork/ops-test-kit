#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# SPDX-License-Identifier: CANN-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from ttk.utilities import plog


def _write_plog(root, pid, lines):
    log_dir = root / "debug" / "plog"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"plog-{pid}_001.log").write_text("\n".join(lines), encoding="utf-8")


def test_extract_plog_errors_uses_process_log_path(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(tmp_path))
    _write_plog(tmp_path, 1234, ["[INFO] ignored", "[ERROR] custom path"])

    assert plog.extract_plog_errors(pid=1234) == ["[ERROR] custom path"]


def test_extract_plog_errors_process_log_path_takes_precedence(tmp_path, monkeypatch):
    process_log_path = tmp_path / "process-log"
    work_path = tmp_path / "work"
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(process_log_path))
    monkeypatch.setenv("ASCEND_WORK_PATH", str(work_path))
    _write_plog(process_log_path, 1235, ["[ERROR] process path"])
    _write_plog(work_path / "log", 1235, ["[ERROR] work path"])

    assert plog.extract_plog_errors(pid=1235) == ["[ERROR] process path"]


def test_extract_plog_errors_uses_work_path(tmp_path, monkeypatch):
    monkeypatch.delenv("ASCEND_PROCESS_LOG_PATH", raising=False)
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    _write_plog(tmp_path / "log", 1236, ["[ERROR] work path"])

    assert plog.extract_plog_errors(pid=1236) == ["[ERROR] work path"]


def test_extract_plog_errors_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", "~/custom-log")
    monkeypatch.delenv("ASCEND_WORK_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_plog(tmp_path / "custom-log", 1237, ["[ERROR] expanded path"])

    assert plog.extract_plog_errors(pid=1237) == ["[ERROR] expanded path"]


def test_extract_plog_errors_resolves_relative_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", "relative-log")
    monkeypatch.delenv("ASCEND_WORK_PATH", raising=False)
    _write_plog(tmp_path / "relative-log", 1238, ["[ERROR] relative path"])

    assert plog.extract_plog_errors(pid=1238) == ["[ERROR] relative path"]


def test_extract_plog_errors_falls_back_to_home(tmp_path, monkeypatch):
    monkeypatch.delenv("ASCEND_PROCESS_LOG_PATH", raising=False)
    monkeypatch.delenv("ASCEND_WORK_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_plog(tmp_path / "ascend" / "log", 2345, ["[ERROR] default path"])

    assert plog.extract_plog_errors(pid=2345) == ["[ERROR] default path"]


def test_extract_plog_errors_uses_explicit_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(tmp_path))
    _write_plog(tmp_path, 3456, ["[ERROR] requested process"])
    _write_plog(tmp_path, 6543, ["[ERROR] another process"])

    assert plog.extract_plog_errors(pid=3456) == ["[ERROR] requested process"]


def test_extract_plog_errors_returns_last_twenty_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(tmp_path))
    lines = [f"[ERROR] line-{idx}" for idx in range(1, 34)]
    _write_plog(tmp_path, 4567, lines)

    assert plog.extract_plog_errors(max_lines=20, pid=4567) == lines[-20:]


def test_extract_plog_errors_zero_lines_returns_empty():
    assert plog.extract_plog_errors(max_lines=0, pid=1) == []


def test_extract_plog_errors_negative_lines_returns_empty():
    assert plog.extract_plog_errors(max_lines=-1, pid=1) == []
