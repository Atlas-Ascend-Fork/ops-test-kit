#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Read mc2 cases from the case table (csv or xlsx).

The table's first row holds column titles and each following row is one case.  Cells
contain Python literals (``[64, 1024]``, ``(-10.0, 10.0)``), which the reference reads
with ``eval``; this module parses them with ``ast.literal_eval`` so a case table cannot
execute code, and keeps the raw string when a cell is not a literal (dtype names such as
``fp8_e4m3fn`` are plain text).
"""

import ast
import logging
from typing import Any, Dict, List, Optional, Sequence

__all__ = ["parse_cell", "load_cases"]

# Case fields the reference derives from the CLI rather than the table.
_FLAG_FIELDS = (
    "soc",
    "master_ip",
    "master_port",
    "server_num",
    "server_index",
    "dev_num",
    "weight_same",
    "scene",
    "world_size",
    "ep_size",
    "tp_size",
    "ep_ranks_list",
    "tp_ranks_list",
    "comm_engine",
    "comm_type",
)


def parse_cell(value: Any) -> Any:
    """Cell value -> Python object.

    Numbers and already-typed values pass through; a string that is a Python literal is
    parsed (``"[64, 1024]"`` -> ``[64, 1024]``); anything else stays the original string
    (``"fp8_e4m3fn"``).  Empty cells become ``None``.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        # Dtype names, op names and free text are deliberately not literals.
        return value


#: Cells the reference reads with ``eval`` that resolve to a *builtin*, not a string.
#: ``reduce_op`` is compared against ``sum``/``max``/``min`` (the functions) by the
#: operator code, so the string spelling has to be mapped back explicitly.
_BUILTIN_CELLS = {
    "reduce_op": {"sum": sum, "max": max, "min": min},
}


def _resolve_builtin_cell(title: str, value: Any) -> Any:
    table = _BUILTIN_CELLS.get(title)
    if table is None or not isinstance(value, str):
        return value
    return table.get(value.strip().lower(), value)


def _bin_name(case: Dict[str, Any]) -> str:
    """Reference naming: dtypes joined by ``_`` + ``-`` + flattened shapes joined by ``_``."""
    try:
        dtypes = "_".join(str(d) for d in case["input_tensor_dtype"])
        shapes = "_".join(str(j) for shape in case["input_tensor_shape"] for j in shape)
        return f"{dtypes}-{shapes}"
    except (KeyError, TypeError):
        return str(case.get("case_name", ""))


def load_cases(
    table_file: str,
    sheet: str,
    indexes: Sequence[int],
    op_name: Optional[str] = None,
    flags: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Load the cases at ``indexes`` from ``table_file``.

    ``indexes`` are 0-based case positions -- the ``--ti`` convention shared with the other
    TTK pathways -- and may be given in any order, repeated, or non-contiguous.
    ``flags`` supplies the CLI-derived fields (soc, server_*, ...).

    The table is read through the shared reader, so csv and xlsx work the same way they
    do for the other pathways; ``sheet`` only applies to the workbooks.

    A zip is rejected rather than half-read. The shared reader yields one table per csv
    member, but ``--ti`` counts rows within a single table, so taking the first member
    would silently drop the rest and shift every index after it.
    """
    from ttk.core_modules.common.testcase.reader import iter_tables

    tables = list(iter_tables(table_file, sheet))
    if not tables:
        return []
    if len(tables) > 1:
        raise ValueError(
            f"{table_file} holds {len(tables)} tables ({', '.join(t.name for t in tables)}); "
            "ttk mc2 takes one table per file -- extract the member you need or convert it to csv"
        )
    table_in = tables[0]
    titles = [str(t).strip() if t is not None else "" for t in table_in.header]
    body = table_in.rows
    if not body:
        return []
    table = _Table(titles, sheet, op_name, dict(flags or {}))
    positions = []
    for idx in indexes:
        if 0 <= idx < len(body):
            positions.append(idx)
        else:
            logging.warning("--ti %s is outside the %d case row(s) of sheet %s", idx, len(body), sheet)
    if not positions:
        # Selecting nothing is not a valid run -- it would execute zero cases and
        # exit 0. A partial miss stays a warning above so a shrunken table still runs.
        raise ValueError(
            f"--ti {list(indexes)} selects no case in {table_file} (sheet {sheet!r}, "
            f"{len(body)} case row(s)); the indexes are 0-based and must be < {len(body)}"
        )
    return [table.build(body[pos], pos + 1) for pos in positions]


class _Table:
    """Table-wide context shared by every row."""

    __slots__ = ("titles", "sheet", "op_name", "flags")

    def __init__(self, titles, sheet, op_name, flags):
        self.titles = titles
        self.sheet = sheet
        self.op_name = op_name
        self.flags = flags

    def build(self, raw, row_line):
        """One table row -> the case dict the operator code expects."""
        return _build_case(self, raw, row_line)


def _build_case(table, raw, row_line):
    titles, flags = table.titles, table.flags
    case = {title: _resolve_builtin_cell(title, parse_cell(value)) for title, value in zip(titles, raw) if title}
    case["sheet_name"] = table.sheet
    case["row_line"] = row_line
    # The CLI historically overrides world_size on legacy sheets. A row with
    # an explicit execution scene instead describes a fixed rank topology.
    if case.get("ttk_scene") and flags.get("world_size"):
        expected = case.get("world_size")
        if not expected or int(expected) != int(flags["world_size"]):
            raise ValueError(
                f"{case.get('case_name')} requires world_size={expected}, got --world-size {flags['world_size']}"
            )
    # CLI-derived fields win over the table, as in the reference implementation.
    for field in _FLAG_FIELDS:
        if field in flags:
            case[field] = flags[field]
    if not case.get("op_name") and table.op_name:
        case["op_name"] = table.op_name
    dev_num = int(case.get("dev_num") or 0)
    case["save_rank"] = int(case.get("server_index") or 0) * dev_num
    for server in range(int(case.get("server_num") or 1)):
        case[f"rank_list{server}"] = list(range(server * dev_num, (server + 1) * dev_num))
    case.setdefault("graph_type", 0)
    case.setdefault("seed", 1)
    case.setdefault("is_trans", 0)
    case.setdefault("is_trans_b", 0)
    case.setdefault("ep_size", 0)
    case.setdefault("tp_size", 0)
    case.setdefault("ep_ranks_list", None)
    case.setdefault("tp_ranks_list", None)
    case.setdefault("golden_type", None)
    case["bin_name"] = _bin_name(case)
    return case
