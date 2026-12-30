#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""``ttk mc2``: the mc2 case table path.

The argument names match ``mc2_test.py`` so an existing run script only needs its
command prefix replaced; ``--devices``, ``--case-isolation`` and ``--dry-run`` are extensions.
"""

import logging

from ttk.cli.bridge import _parse_indexes
from ttk.cli.common import add_input_arg, add_sheet_arg
from ttk.cli.device import add_platform_arg
from ttk.core_modules.mc2.instance import Mc2Instance, Mc2RunConfig

__all__ = ["register_mc2_command"]


def register_mc2_command(subparsers):
    parser = subparsers.add_parser(
        "mc2",
        usage="ttk mc2 -i FILE [--sheet SHEET] --ti LIST --scene SCENE",
        help="MC2 operator test: case table, scene dispatch, multi-rank HCCL",
    )
    _add_case_args(parser)
    _add_scene_args(parser)
    _add_comm_args(parser)
    _add_recheck_args(parser)
    _add_extra_args(parser)
    parser.set_defaults(handler=_handle_mc2)
    return parser


def _add_case_args(parser):
    group = parser.add_argument_group("case table")
    add_input_arg(group, help_text="Case table (CSV or XLSX)")
    add_sheet_arg(group)
    group.add_argument(
        "--ti",
        "--testcase-index",
        dest="testcase_index",
        required=True,
        metavar="LIST",
        help="0-based case indexes, as in the other TTK pathways: '0-9' for a range, "
        "'0,2,6' for a pick, or a mix like '0-2,7,10-11'",
    )


def _add_scene_args(parser):
    group = parser.add_argument_group("scene")
    group.add_argument(
        "--scene",
        default="one_hccl_npu",
        help="one_hccl_cpu / one_hccl_npu / one_hccl_graph (P1); see `ttk mc2 --help` for the rest",
    )
    group.add_argument(
        "--world-size",
        dest="world_size",
        type=int,
        default=0,
        metavar="N",
        help="ranks in the communication domain; required by one_hccl* scenes",
    )
    add_platform_arg(group)


def _add_comm_args(parser):
    group = parser.add_argument_group("communication")
    group.add_argument("--ep", type=int, default=0, help="EP domain size (dual-domain cases)")
    group.add_argument("--tp", type=int, default=0, help="TP domain size (dual-domain cases)")
    group.add_argument("--master-ip", dest="master_ip", default="127.0.0.1", help="master node IP")
    group.add_argument("--master-port", dest="master_port", default="50001", help="master node port")
    group.add_argument("--server-num", dest="server_num", type=int, default=1, help="number of servers")
    group.add_argument("--server-index", dest="server_index", type=int, default=0, help="this server's index")
    group.add_argument("--dev-num", dest="dev_num", type=int, default=0, help="devices per server")
    group.add_argument(
        "--comm-mode",
        dest="comm_mode",
        default="",
        choices=["", "ccu", "ai_cpu", "None"],
        help="communication engine selection",
    )
    group.add_argument(
        "--weight-same",
        dest="weight_same",
        type=int,
        default=0,
        help="1 = every device carries the same weight; allgather cases then also check md5",
    )


def _add_recheck_args(parser):
    group = parser.add_argument_group("precision recheck")
    group.add_argument("--recheck-num", dest="recheck_num", type=int, default=0, help="rounds for recheck_* scenes")
    group.add_argument("--recheck-base-seed", dest="recheck_base_seed", type=int, default=1000)
    group.add_argument("--recheck-level", dest="recheck_level", default="L1", choices=["L0", "L1", "L2"])


def _add_extra_args(parser):
    group = parser.add_argument_group("ttk extensions")
    group.add_argument(
        "--devices",
        default=None,
        metavar="IDS",
        help="physical device ids for rank 0..N-1 ('2,3' / '0-3' / '0-7,^3'); "
        "omit to use 0..world_size-1 like mc2_test",
    )
    group.add_argument(
        "--case-isolation",
        dest="case_isolation",
        default="shared",
        choices=["shared", "process"],
        help="shared: reuse one worker/domain for all cases; process: one fresh rank-process group per case",
    )
    group.add_argument("--dry-run", dest="dry_run", action="store_true", help="parse and validate only; run nothing")


def _handle_mc2(args):
    config = Mc2RunConfig(
        table=args.input,
        sheet=args.sheet,
        indexes=_parse_indexes(args.testcase_index),
        scene=args.scene,
        world_size=args.world_size,
        platform=args.platform or _detect_soc(),
        ep=args.ep,
        tp=args.tp,
        master_ip=args.master_ip,
        master_port=args.master_port,
        server_num=args.server_num,
        server_index=args.server_index,
        dev_num=args.dev_num,
        weight_same=args.weight_same,
        comm_mode=args.comm_mode,
        recheck_num=args.recheck_num,
        recheck_base_seed=args.recheck_base_seed,
        recheck_level=args.recheck_level,
        devices=args.devices,
        case_isolation=args.case_isolation,
        dry_run=args.dry_run,
    )
    instance = Mc2Instance(config)
    instance.prepare()
    raise SystemExit(instance.execute())


def _detect_soc() -> str:
    """Host platform name, spelled as CANN does (e.g. ``Ascend910B2``).

    Returned as-is rather than pre-mapped: ``--plat`` means the same thing here as
    on the other pathways, and the reference's short label is derived from it once,
    in ``Mc2RunConfig``.
    """
    try:
        import ctypes

        runtime = ctypes.CDLL("libruntime.so")
        buffer = ctypes.create_string_buffer(b"\xff" * 256, 256)
        runtime.rtGetSocVersion(buffer, ctypes.c_uint32(256))
        return buffer.value.decode("utf-8")
    except Exception:  # noqa: BLE001 - detection is best effort; 910B is the safe default
        logging.debug("soc detection failed, assuming Ascend910B", exc_info=True)
        return "Ascend910B"
