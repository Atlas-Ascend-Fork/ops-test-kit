#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device id expression parsing.

Shared by the CLI (``--devices``) and by callers below the CLI layer, which must not
import ``ttk.cli`` (dependency direction).
"""

import re
from typing import Set

__all__ = ["parse_ids", "parse_id_expression"]


def parse_ids(token: str) -> Set[int]:
    """``"3"`` -> {3}, ``"0-7"`` -> {0..7}."""
    if re.fullmatch(r"\d+", token):
        return {int(token)}
    match = re.fullmatch(r"(\d+)-(\d+)", token)
    if match:
        low, high = int(match.group(1)), int(match.group(2))
        if low > high:
            raise ValueError(f"invalid device range: {token!r} (start > end)")
        return set(range(low, high + 1))
    raise ValueError(f"invalid device id expression: {token!r}")


def parse_id_expression(spec: str):
    """``"0-7,^3"`` -> (picks, excludes).

    ``^`` marks an exclusion.  An expression with only exclusions returns an empty
    ``picks`` set, which the caller resolves against the full device list.
    """
    picks: Set[int] = set()
    excludes: Set[int] = set()
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            continue
        if part.startswith("^"):
            excludes.update(parse_ids(part[1:].strip()))
        else:
            picks.update(parse_ids(part))
    return picks, excludes
