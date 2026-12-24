#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Docker sandbox backend for xpu-server.

Deployment constraint: stdlib + subprocess only. No ttk.* imports.
"""

import json
import logging
import os
import subprocess
import tempfile
import time


def _rewrite_output_path(envelope: dict, host_req_dir: str) -> None:
    """Rebind ``envelope["output_path"]`` to a trusted host path, in place.

    The value the container sent on stdout is untrusted: spec code runs inside
    the container and shares its stdout, so it can forge the JSON envelope and
    point output_path at any host path (arbitrary host-file read by the caller,
    which opens and streams whatever path it is given). The output location is a
    fixed contract — execute_request always writes out.npz into output_dir
    (=/work) — so the path is rebuilt from host_req_dir and the wire value is
    ignored.
    """
    out_path = os.path.join(host_req_dir, "out.npz")
    if not (envelope.get("ok") and os.path.isfile(out_path)):
        envelope["output_path"] = None
        return
    # Defense-in-depth: /work is bind-mounted rw, so the spec could plant
    # out.npz as a symlink escaping host_req_dir. Refuse to hand back anything
    # that resolves outside it (mirrors TenantManager._safe_rmtree containment).
    base = os.path.realpath(host_req_dir)
    if os.path.realpath(out_path).startswith(base + os.sep):
        envelope["output_path"] = out_path
    else:
        envelope.update(
            {
                "ok": False,
                "http_status": 500,
                "output_path": None,
                "output_count": 0,
                "error": "output path escaped sandbox",
            }
        )


def _run_in_container(
    kwargs: dict,
    deadline: float,
    image: str,
    memory: str = "8g",
    network: str = "none",
    use_device: bool = False,
    docker_args=None,
) -> dict:
    """Run execute_request in a Docker container (per-Container isolation).

    Bind-mounts req_dir (rw, tmp_in + out) + tenant_sync_dir (ro, specs) at
    fixed container paths, rewrites the 3 path fields in kwargs to those paths,
    runs `python -m ttk.remote.server.executor_main`, rebuilds the output path
    server-side (never trusts envelope.output_path from the container).
    """
    host_req_dir = kwargs["output_dir"]
    host_sync_dir = kwargs["tenant_sync_dir"]
    _api = kwargs.get("api") or kwargs.get("spec_class")

    # Shallow copy; rebind ONLY the 3 path fields to container paths (allowlist,
    # not a loop — avoids mangling api/attrs string values).
    ckwargs = dict(kwargs)
    ckwargs["output_dir"] = "/work"
    ckwargs["tenant_sync_dir"] = "/sync"
    if ckwargs.get("tmp_in_path"):
        ckwargs["tmp_in_path"] = "/work/" + os.path.basename(kwargs["tmp_in_path"])

    fd, kwargs_path = tempfile.mkstemp(suffix=".json", prefix="xpu_kwargs_")
    timeout_s = max(1, int(deadline - time.monotonic()))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(ckwargs, f)

        if os.getuid() == 0:
            logging.warning(
                "_run_in_container: server running as root — container will be "
                "root, C3 symlink-escape protection inactive"
            )
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{host_req_dir}:/work",  # rw: tmp_in + out.npz
            "-v",
            f"{host_sync_dir}:/sync:ro",  # ro: specs
            "--tmpfs",
            "/tmp",  # writable tmp (--read-only root)
            "-e",
            "HOME=/tmp",  # torch ~/.cache → tmpfs
            "--read-only",
            "--network",
            network,
            "--memory",
            memory,
            "--user",
            f"{os.getuid()}:{os.getgid()}",  # non-root: blocks symlink escape
            "-v",
            f"{kwargs_path}:/kwargs.json:ro",
            "-w",
            "/executor",  # ttk 包根（显式指定，不依赖镜像 WORKDIR）
        ]
        if use_device:
            cmd.extend(docker_args or [])
            cmd.extend(["--security-opt", "no-new-privileges"])
        else:
            cmd.append("--cap-drop=ALL")
        # -m 模块形态与镜像 ENTRYPOINT 一致（-w 已显式指向 ttk 包根）
        cmd.extend([image, "python", "-m", "ttk.remote.server.executor_main", "/kwargs.json"])

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)

        if result.returncode == 0 and result.stdout.strip():
            try:
                envelope = json.loads(result.stdout.strip())
            except json.JSONDecodeError:
                return {
                    "ok": False,
                    "http_status": 500,
                    "error": f"invalid envelope JSON: {result.stdout[:200]}",
                    "api": _api,
                }
            # Rebind the output path to a trusted host path (see
            # _rewrite_output_path); never trust the container-sent value.
            _rewrite_output_path(envelope, host_req_dir)
            return envelope
        return {
            "ok": False,
            "http_status": 500,
            "error": (f"container execution failed (exit {result.returncode}): {(result.stderr or '').strip()[-500:]}"),
            "api": _api,
        }

    except subprocess.TimeoutExpired:
        return {"ok": False, "http_status": 500, "error": f"container timed out after {timeout_s}s", "api": _api}
    except FileNotFoundError:
        return {"ok": False, "http_status": 500, "error": "docker not found", "api": _api}
    except Exception as e:
        return {"ok": False, "http_status": 500, "error": str(e), "api": _api}
    finally:
        if os.path.exists(kwargs_path):
            os.unlink(kwargs_path)
