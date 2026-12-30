#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MC2 run orchestration: parse the table, map devices, dispatch one scene."""

import logging
import os
from typing import Any, Dict, List, Optional

from .devices import resolve_device_ids
from .scenes import get_scene, is_implemented
from .xlsx_case import load_cases

__all__ = ["Mc2Instance", "Mc2RunConfig", "short_soc"]


class Mc2RunConfig:
    """Everything one ``ttk mc2`` invocation needs, mirroring the reference CLI."""

    __slots__ = (
        "table",
        "sheet",
        "indexes",
        "scene",
        "world_size",
        "platform",
        "ep",
        "tp",
        "master_ip",
        "master_port",
        "server_num",
        "server_index",
        "dev_num",
        "weight_same",
        "comm_mode",
        "recheck_num",
        "recheck_base_seed",
        "recheck_level",
        "devices",
        "case_isolation",
        "dry_run",
    )

    def __init__(self, **kwargs: Any):
        for name in self.__slots__:
            setattr(self, name, kwargs.get(name))

    @property
    def soc(self) -> str:
        """The reference implementation's short label, derived from ``platform``.

        Read-only on purpose: the operator code switches on this value, so it must
        stay in lockstep with ``platform`` rather than being settable separately.
        """
        return short_soc(self.platform)

    def flag_fields(self) -> Dict[str, Any]:
        """The CLI-derived fields the reference copies onto every case."""
        return {
            "soc": self.soc,
            "master_ip": self.master_ip,
            "master_port": self.master_port,
            "server_num": self.server_num,
            "server_index": self.server_index,
            "dev_num": self.dev_num,
            "weight_same": self.weight_same,
            "scene": self.scene,
            "world_size": self.world_size,
            "ep_size": self.ep,
            "tp_size": self.tp,
            "comm_engine": _comm_engine(self.scene, self.soc, self.comm_mode or ""),
            "comm_type": 0,
        }


#: CANN platform family -> the reference implementation's short label. The
#: operator code compares against these, so ``--plat Ascend910B2`` has to reach it
#: as ``910B``. Ascend950 is the David generation, which the reference calls 910D.
#: Longest prefix first: ``Ascend910_93`` must win over ``Ascend910``.
_SHORT_SOC_FAMILIES = (
    ("Ascend950", "910D"),
    ("Ascend910_93", "910C"),
    ("Ascend910", "910B"),
    ("Ascend310", "310P"),
)


def short_soc(platform: Optional[str]) -> str:
    """CANN platform name -> the short label the operator code switches on.

    Accepts either spelling: the full platform (``Ascend910B2``) or the bare label
    the mc2 tables already carry (``910B``).

    Unknown values pass through unchanged, which keeps an unlisted platform usable
    but means the operator code sees the full name where it expects a short label --
    its ``== '910D'`` style comparisons then silently take the wrong branch. Add the
    family to ``_SHORT_SOC_FAMILIES`` before relying on a new platform here.
    """
    if not platform:
        return "910B"
    for prefix, label in _SHORT_SOC_FAMILIES:
        if platform.startswith(prefix):
            return label
    return platform


def _comm_engine(scene: str, soc: str, comm_mode: str = "") -> int:
    """Communication engine id, mirroring the reference's ``get_comm_engine``.

    The reference defaults to 2 on 910D (AI CPU) and 0 elsewhere; using 0 on 910D
    hangs the fused call rather than failing, so this has to match.
    """
    default = 2 if soc == "910D" else 0
    if not comm_mode or comm_mode == "None":
        return default
    if comm_mode in ("ccu", "aiv_urma"):
        return 6
    if comm_mode in ("aicpu", "ai_cpu"):
        return 2
    return default


#: comm_mode values the engine table below knows about. Anything else falls back
#: to the platform default (as the reference did), with a warning so a typo does
#: not silently build the wrong domain.
_KNOWN_COMM_MODES = ("ccu", "aiv_urma", "ai_cpu", "aicpu", "None")


def _table_comm_mode(cases: List[Dict[str, Any]]) -> str:
    """The single comm_mode the selected cases agree on, or "" when they carry none.

    The reference took ``data[0]``'s ``comm_mode`` and ignored the rest, so a table
    that mixed engines silently ran the remaining rows on the first row's domain
    (an ``ai_cpu`` domain fails the ``ccu`` rows with EZ9999 / 561000 deep in the
    device call). Report the conflict here instead, and let the caller split the
    table or pin one engine with ``--comm-mode``.
    """
    modes: List[str] = []
    for case in cases:
        mode = case.get("comm_mode")
        # parse_cell turns a numeric cell into a number; compare as text.
        mode = "" if mode is None else str(mode).strip()
        # "" / None / "None" all mean "no preference": the platform default applies.
        if mode in ("", "None"):
            continue
        if mode not in modes:
            modes.append(mode)
    if len(modes) > 1:
        raise ValueError(
            "selected cases mix comm_mode values "
            f"({', '.join(sorted(modes))}); one run builds one HCCL domain -- "
            "split the table or pass --comm-mode to pin one engine"
        )
    return modes[0] if modes else ""


class Mc2Instance:
    """One mc2 run."""

    def __init__(self, config: Mc2RunConfig):
        self.config = config
        self.cases: List[Dict[str, Any]] = []
        self.device_ids: List[int] = []
        self.comm_engine: int = 0

    # ── stages ──

    def prepare(self) -> None:
        """Validate the scene, read the table and resolve rank -> device."""
        scene = get_scene(self.config.scene)
        if scene.multi_rank and int(self.config.world_size or 0) < 2:
            raise ValueError(f"scene {scene.name!r} needs --world-size >= 2")
        if not os.path.isfile(self.config.table):
            raise FileNotFoundError(f"case table not found: {self.config.table}")

        from ttk.core_modules.common.testcase.reader import resolved_sheet

        # --sheet is optional, as on the other pathways; an omitted name means the
        # workbook's first page, and csv has no page at all.
        self.config.sheet = resolved_sheet(self.config.table, self.config.sheet)
        op_name = os.path.basename(self.config.table).split(".")[0]
        self.cases = load_cases(
            self.config.table,
            self.config.sheet,
            self.config.indexes,
            op_name=op_name,
            flags=self.config.flag_fields(),
        )
        logging.info("[mc2] %d case(s) from %s/%s", len(self.cases), self.config.table, self.config.sheet)
        # An empty run must never reach execute() and exit 0 as if it had passed.
        if not self.cases:
            raise RuntimeError(
                f"no case selected from {self.config.table} (sheet {self.config.sheet!r}); check the table and --ti"
            )

        # --comm-mode pins the engine; otherwise take it from the table's comm_mode
        # column, as the reference's get_comm_engine did. Either way one run builds
        # one HCCL domain, so every case in it agrees on the engine -- both the
        # domain and the ``comm_mode`` the operator adapter passes to the op, or the
        # two disagree and the device call fails with EZ9999 / 561000.
        cli_comm_mode = (self.config.comm_mode or "").strip()
        comm_mode = cli_comm_mode if cli_comm_mode else _table_comm_mode(self.cases)
        if comm_mode and comm_mode not in _KNOWN_COMM_MODES:
            logging.warning(
                "[mc2] unknown comm_mode %r; falling back to the platform default engine (known: %s)",
                comm_mode,
                ", ".join(_KNOWN_COMM_MODES),
            )
        self.comm_engine = _comm_engine(self.config.scene, self.config.soc, comm_mode)
        for case in self.cases:
            case["comm_engine"] = self.comm_engine
            if comm_mode:
                case["comm_mode"] = comm_mode
        logging.info("[mc2] comm_mode=%s -> comm_engine=%d", comm_mode or "<default>", self.comm_engine)

        world_size = int(self.config.world_size or 1)
        physical = self._physical_devices()
        self.device_ids = resolve_device_ids(self.config.devices, world_size, physical)
        logging.info("[mc2] rank -> device: %s", self.device_ids)

    def execute(self) -> int:
        """Run the scene.  Returns a process exit code."""
        from .runner import SceneRun, run_by_scene

        if self.config.dry_run:
            self._report_dry_run()
            return 0
        if not is_implemented(self.config.scene):
            raise NotImplementedError(
                f"scene {self.config.scene!r} is not implemented yet; "
                "P1 covers one_hccl_cpu / one_hccl_npu / one_hccl_graph"
            )
        errors = run_by_scene(
            SceneRun(
                scene=self.config.scene,
                cases=self.cases,
                device_ids=self.device_ids,
                world_size=int(self.config.world_size or 1),
                weight_same=int(self.config.weight_same or 0),
                ep=int(self.config.ep or 0),
                tp=int(self.config.tp or 0),
                comm_engine=self.comm_engine,
                soc=self.config.soc or "910B",
                recheck_num=int(self.config.recheck_num or 0),
                recheck_base_seed=int(self.config.recheck_base_seed or 1000),
                case_isolation=str(self.config.case_isolation or "shared"),
            )
        )
        if errors:
            for rank, detail in sorted(errors.items()):
                logging.error("[mc2] rank%d failed:\n%s", rank, detail)
            return 1
        return 0

    # ── helpers ──

    @staticmethod
    def _physical_devices() -> List[int]:
        """Cards this host exposes, ascending.  Empty when detection is unavailable."""
        try:
            from ttk.core_modules.common.device.dsmi import DSMIInterface

            count = int(DSMIInterface().get_device_count())
        except Exception:  # noqa: BLE001 - no driver / no card is not an error here
            return list(range(int(os.environ.get("TTK_MC2_ASSUMED_DEVICES", "0"))))
        return list(range(count))

    def _report_dry_run(self) -> None:
        scene = get_scene(self.config.scene)
        print(f"scene      : {scene.name}  ({scene.summary})")
        print(f"stage      : {scene.stage}  implemented={is_implemented(scene.name)}")
        print(f"table      : {self.config.table}")
        print(f"sheet      : {self.config.sheet}")
        print(f"--ti       : {list(self.config.indexes)}")
        print(f"world_size : {self.config.world_size}")
        print(f"comm_engine: {self.comm_engine}")
        print(f"devices    : rank -> {self.device_ids}")
        print(f"cases      : {len(self.cases)}")
        for index, case in enumerate(self.cases, 1):
            print(f"  [{index}] {case.get('case_name')}  op={case.get('op_name')}  bin={case.get('bin_name')}")
