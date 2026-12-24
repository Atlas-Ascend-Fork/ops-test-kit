# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""output_path 重写单测：容器 stdout 里的 output_path 不可信。

untrusted spec code 与 executor 共享容器 stdout，可伪造 JSON 信封把
output_path 指向宿主机任意路径（任意文件读）。_rewrite_output_path 必须
无视线上路径，按 host_req_dir 确定性重建，并拒绝越界 symlink。
"""

import os

from ttk.remote.server.container import _rewrite_output_path


def _write_out(req_dir: str) -> str:
    out = os.path.join(req_dir, "out.npz")
    with open(out, "wb") as f:
        f.write(b"fake-npz")
    return out


def _envelope(**over):
    env = {
        "ok": True,
        "http_status": 200,
        "output_path": "/work/out.npz",
        "output_count": 1,
        "shapes": [[1]],
        "dtypes": None,
        "perf": None,
        "missing": None,
        "error": None,
        "api": "torch.add",
        "schema": [],
    }
    env.update(over)
    return env


def test_forged_output_path_ignored(tmp_path):
    """伪造宿主机路径（绝对 / 含 .. 越界）→ 统一重写为 host_req_dir/out.npz。"""
    real_out = _write_out(str(tmp_path))
    for forged in ("/etc/passwd", "/work/../../../../etc/passwd"):
        env = _envelope(output_path=forged)
        _rewrite_output_path(env, str(tmp_path))
        assert env["ok"] is True
        assert env["output_path"] == real_out


def test_escaping_symlink_refused(tmp_path):
    """out.npz 为越界 symlink（绝对 / 相对含 ..）→ 拒绝并置 500。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_bytes(b"top-secret")
    for name, target in (("req_abs", str(secret)), ("req_dotdot", "../outside/secret.txt")):
        req_dir = tmp_path / name
        req_dir.mkdir()
        os.symlink(target, req_dir / "out.npz")
        env = _envelope(output_path="/work/out.npz")
        _rewrite_output_path(env, str(req_dir))
        assert env["ok"] is False
        assert env["http_status"] == 500
        assert env["output_path"] is None


def test_ok_without_output_file_clears_path(tmp_path):
    """ok=True 但 out.npz 不存在 / ok=False → output_path=None。"""
    env = _envelope(output_path="/etc/passwd", output_count=0)
    _rewrite_output_path(env, str(tmp_path))
    assert env["output_path"] is None

    _write_out(str(tmp_path))
    env2 = _envelope(ok=False, http_status=500, output_path="/etc/passwd")
    _rewrite_output_path(env2, str(tmp_path))
    assert env2["output_path"] is None
