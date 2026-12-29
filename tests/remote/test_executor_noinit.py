# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""_invoke class 分支契约: __init__/__call__ 参数(除kwargs)并集 ⊆ inputs∪attrs;
input/attr 喂给声明它的方法(都声明则都喂)。device 保留注入, 有默认值用默认。
_invoke_phases：类形式拆 prepare/call 供 profiler 阶段归属，函数形式 prepare 为 no-op。
"""

import pytest

pytest.importorskip("torch")
from ttk.remote.server import executor  # noqa: E402


def test_invoke_no_init_class_with_attrs():
    """无自定义 __init__ 的类 + 非空 attrs 不应 TypeError(object.__init__ 不收任意 kwarg)。"""

    class NoInit:
        def __call__(self, x):
            return [x]

    out = executor._invoke(
        NoInit,
        named={"x": 1},
        attrs={"axis": 9, "eps": 1e-5},
        provider="torch",
        device_id="cpu",
        use_device=False,
    )
    assert out == [1]


def test_invoke_phases_class_form_prepare_then_call():
    """类形式：prepare 构造实例（含 __init__ 参数绑定），call 执行 __call__。"""

    class Impl:
        def __init__(self, x):
            self.x = x
            self.built = True

        def __call__(self, y):
            return [self.x + y]

    prepare, call = executor._invoke_phases(
        Impl,
        named={"x": 1, "y": 2},
        attrs={},
        provider="torch",
        device_id="cpu",
        use_device=False,
    )
    inst = prepare()
    assert inst.built is True
    assert inst.x == 1
    assert call(inst) == [3]


def test_invoke_phases_class_form_without_custom_init():
    """无自定义 __init__ 的类：prepare 直接实例化，call 绑定 __call__。"""

    class NoInit:
        def __call__(self, x):
            return [x * 2]

    prepare, call = executor._invoke_phases(
        NoInit,
        named={"x": 3},
        attrs={},
        provider="torch",
        device_id="cpu",
        use_device=False,
    )
    inst = prepare()
    assert isinstance(inst, NoInit)
    assert call(inst) == [6]


def test_invoke_phases_function_form_noop_prepare():
    """函数形式：prepare 恒返回 None，call 直接执行。"""

    def add(x, y):
        return [x + y]

    prepare, call = executor._invoke_phases(
        add,
        named={"x": 1, "y": 2},
        attrs={},
        provider="torch",
        device_id="cpu",
        use_device=False,
    )
    assert prepare() is None
    assert call(None) == [3]


def test_invoke_still_equals_call_prepare():
    """_invoke 保持原语义：等价于 call(prepare())。"""

    class Impl:
        def __init__(self, x):
            self.x = x

        def __call__(self, y):
            return [self.x * y]

    out = executor._invoke(
        Impl,
        named={"x": 3, "y": 4},
        attrs={},
        provider="torch",
        device_id="cpu",
        use_device=False,
    )
    assert out == [12]
