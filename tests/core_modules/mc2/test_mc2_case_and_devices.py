#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for the mc2 case table reader and the rank -> device mapping."""

import pytest

from ttk.core_modules.mc2.devices import resolve_device_ids
from ttk.core_modules.mc2.instance import Mc2RunConfig, short_soc
from ttk.core_modules.mc2.scenes import SCENES, get_scene, is_implemented, two_stage
from ttk.core_modules.mc2.xlsx_case import parse_cell


class TestParseCell:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("[64, 1024]", [64, 1024]),
            ("(-10.0, 10.0)", (-10.0, 10.0)),
            ("((64, 8), (64, 1024))", ((64, 8), (64, 1024))),
            ("2", 2),
            ("'ND'", "ND"),
        ],
    )
    def test_literals_are_parsed(self, text, expected):
        assert parse_cell(text) == expected

    @pytest.mark.parametrize("text", ["fp8_e4m3fn", "int8", "aclnnQuantAllReduce", "T-G"])
    def test_non_literals_are_kept_verbatim(self, text):
        assert parse_cell(text) == text

    def test_empty_becomes_none(self):
        assert parse_cell("   ") is None
        assert parse_cell(None) is None

    def test_number_passes_through(self):
        assert parse_cell(3.5) == 3.5

    def test_reduce_op_maps_to_the_builtin(self):
        """The operator code compares ``reduce_op`` against ``sum``/``max``/``min`` themselves."""
        from ttk.core_modules.mc2.xlsx_case import _resolve_builtin_cell

        assert _resolve_builtin_cell("reduce_op", "sum") is sum
        assert _resolve_builtin_cell("reduce_op", "max") is max
        assert _resolve_builtin_cell("reduce_op", "min") is min

    def test_reduce_op_keeps_an_unknown_value(self):
        from ttk.core_modules.mc2.xlsx_case import _resolve_builtin_cell

        assert _resolve_builtin_cell("reduce_op", "prod") == "prod"

    def test_builtin_mapping_only_applies_to_its_own_column(self):
        from ttk.core_modules.mc2.xlsx_case import _resolve_builtin_cell

        assert _resolve_builtin_cell("op_name", "sum") == "sum"

    def test_code_is_not_executed(self):
        """A cell must never run code: the reference uses eval() here."""
        marker = "__mc2_parse_cell_should_not_run__"
        result = parse_cell(f"__import__('os').environ.setdefault('{marker}', '1')")
        assert isinstance(result, str), "non-literal cells stay strings"
        import os

        assert marker not in os.environ


class TestResolveDeviceIds:
    def test_default_matches_reference(self):
        """No --devices: rank i -> device i, exactly like mc2_test."""
        assert resolve_device_ids(None, 2, [0, 1, 2, 3]) == [0, 1]
        assert resolve_device_ids(None, 4, [0, 1, 2, 3]) == [0, 1, 2, 3]

    def test_explicit_pick(self):
        assert resolve_device_ids("2,3", 2, [0, 1, 2, 3]) == [2, 3]

    def test_range_and_exclude(self):
        assert resolve_device_ids("0-3", 2, list(range(8))) == [0, 1]
        assert resolve_device_ids("0-7,^3", 3, list(range(8))) == [0, 1, 2]

    def test_pick_more_than_world_size_truncates(self):
        assert resolve_device_ids("4,5,6,7", 2, list(range(8))) == [4, 5]

    def test_too_few_devices_raises(self):
        with pytest.raises(RuntimeError, match="needs 8 device"):
            resolve_device_ids("2,3", 8, [0, 1, 2, 3])

    def test_host_without_enough_cards_raises(self):
        with pytest.raises(RuntimeError, match="only 2 available"):
            resolve_device_ids(None, 4, [0, 1])

    def test_exclude_only_is_rejected(self):
        with pytest.raises(ValueError, match="must name at least one device"):
            resolve_device_ids("^3", 2, [0, 1, 2, 3])

    def test_world_size_must_be_positive(self):
        with pytest.raises(ValueError, match="must be positive"):
            resolve_device_ids(None, 0, [0, 1])


class TestStartMethod:
    """Graph scenes must fork: TBE's compile subprocess dies under forkserver."""

    def test_graph_scene_forks(self):
        from ttk.core_modules.mc2.runner import RankRunner

        runner = RankRunner([0, 1], 2, "one_hccl_graph")
        assert runner.start_method() == "fork"

    def test_npu_scene_uses_forkserver(self):
        from ttk.core_modules.mc2.runner import RankRunner

        runner = RankRunner([0, 1], 2, "one_hccl_npu")
        assert runner.start_method() == "forkserver"

    def test_environment_override_wins(self, monkeypatch):
        from ttk.core_modules.mc2.runner import RankRunner

        monkeypatch.setenv("TTK_MC2_START_METHOD", "spawn")
        assert RankRunner([0, 1], 2, "one_hccl_graph").start_method() == "spawn"


class TestScenes:
    def test_p1_scenes_are_implemented(self):
        for name in ("one_hccl_cpu", "one_hccl_npu", "one_hccl_graph"):
            assert is_implemented(name), name

    def test_unknown_scene_names_the_known_ones(self):
        with pytest.raises(ValueError, match="known scenes"):
            get_scene("no_such_scene")

    def test_two_stage_flags(self):
        """The NPU legs read a CPU golden that the cpu scene wrote."""
        assert two_stage("one_hccl_npu")
        assert two_stage("one_hccl_graph")
        assert not two_stage("one_hccl_cpu")

    def test_multi_rank_scenes_are_marked(self):
        """The one_hccl* scenes and the recheck pair need >= 2 ranks; the rest do not."""
        for name, scene in SCENES.items():
            expected = name.startswith(("one_hccl", "recheck_"))
            assert scene.multi_rank == expected, name

    def test_every_scene_declares_a_stage(self):
        assert {s.stage for s in SCENES.values()} <= {"P1", "P4"}


class TestShortSoc:
    """--plat is the CANN platform name; the operator code still switches on the
    reference's short label, so the two have to line up.

    The mapping decides the default comm engine, and engine 0 on 910D hangs the
    fused call instead of failing, so a wrong label is silent -- hence the pins.
    """

    @pytest.mark.parametrize(
        ("platform", "expected"),
        [
            ("Ascend910B2", "910B"),
            ("Ascend910B4-1", "910B"),
            ("Ascend910_9362", "910C"),
            ("Ascend950PR_9589", "910D"),
            ("Ascend950DT_9571", "910D"),
            ("Ascend310P3", "310P"),
        ],
    )
    def test_platform_name_maps_to_short_label(self, platform, expected):
        assert short_soc(platform) == expected

    @pytest.mark.parametrize("label", ["910B", "910C", "910D", "310P"])
    def test_bare_label_passes_through(self, label):
        assert short_soc(label) == label

    def test_unknown_platform_passes_through(self):
        """Unlisted families reach the operator code unchanged; see short_soc."""
        assert short_soc("Ascend960DT_9571") == "Ascend960DT_9571"

    def test_empty_defaults_to_910b(self):
        assert short_soc(None) == "910B"
        assert short_soc("") == "910B"

    def test_config_derives_soc_from_platform(self):
        assert Mc2RunConfig(platform="Ascend950PR_9589", scene="one_hccl_graph").soc == "910D"

    def test_soc_follows_platform_and_is_read_only(self):
        """soc must not be settable on its own, or the two could drift apart."""
        config = Mc2RunConfig(platform="Ascend950PR_9589", scene="one_hccl_graph")
        assert config.soc == "910D"
        with pytest.raises(AttributeError):
            config.soc = "910B"

    @pytest.mark.parametrize(
        ("platform", "engine"),
        [
            ("Ascend950PR_9589", 2),
            ("Ascend910B2", 0),
            ("Ascend910_9362", 0),
        ],
    )
    def test_default_comm_engine_by_platform(self, platform, engine):
        """910D must default to engine 2; engine 0 there hangs instead of failing."""
        config = Mc2RunConfig(platform=platform, scene="one_hccl_graph")
        assert config.flag_fields()["comm_engine"] == engine
