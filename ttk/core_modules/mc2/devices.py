#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""rank -> device mapping.

The reference computes ``rank - server_index * dev_num``, i.e. devices always start at 0.
``--devices`` reuses the parser the CLI already has (``ttk.cli.bridge._apply_devices``)
so a run can pick any free cards; without it the mapping is exactly the reference's, which
keeps the two paths comparable case by case.
"""

from typing import List, Optional, Sequence

__all__ = ["resolve_device_ids"]


def resolve_device_ids(spec: Optional[str], world_size: int, physical: Sequence[int]) -> List[int]:
    """Map rank index -> physical device id.

    ``spec`` is the ``--devices`` expression (``"2,3"``, ``"0-3"``, ``"0-7,^3"``) or
    ``None``.  ``physical`` lists the devices the caller may use, ascending.

    Without ``spec`` the mapping is ``range(world_size)`` -- the reference behaviour.
    Every chosen id is checked against ``physical``; an empty ``physical`` skips the
    check so callers without a detected device list keep their explicit mapping.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")

    if not spec:
        chosen = list(range(world_size))
        if world_size > len(physical):
            raise RuntimeError(
                f"world_size={world_size} needs {world_size} device(s), "
                f"only {len(physical)} available: {list(physical)}"
            )
    else:
        from ttk.utilities.device_ids import parse_id_expression

        picks, excludes = parse_id_expression(spec)
        if not picks:
            raise ValueError(f"--devices {spec!r} must name at least one device; '^' only excludes")

        picks -= excludes
        if not picks:
            raise ValueError(f"--devices {spec!r} resolves to an empty device set")
        ordered = sorted(picks)
        if len(ordered) < world_size:
            raise RuntimeError(
                f"world_size={world_size} needs {world_size} device(s), "
                f"--devices {spec!r} names {len(ordered)}: {ordered}"
            )
        chosen = ordered[:world_size]

    # Naming a card does not prove it exists, and the mismatch would only surface
    # inside HCCL init. An empty `physical` means detection was unavailable.
    if physical:
        available = set(physical)
        missing = [device for device in chosen if device not in available]
        if missing:
            source = f"--devices {spec!r}" if spec else "the default rank->device mapping"
            raise RuntimeError(f"{source} names unavailable device(s) {missing}; available: {list(physical)}")
    return chosen
