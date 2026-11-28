# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Read back the whole ACLNN storage for nested non-contiguous views."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ttk.core_modules.aclnn.execute import Phase1ParamBuilder


def test_sliced_output_reads_whole_storage():
    storage = np.arange(42, dtype=np.float16).reshape(6, 7)
    sliced = storage[:, 1::2]
    output = np.lib.stride_tricks.as_strided(sliced, shape=sliced.shape, strides=sliced.strides)
    context = SimpleNamespace(
        flat_output_tensor_indexes=[0],
        flat_tensors=[output],
        flat_tensor_dtypes=["float16"],
        flat_storage_shape=lambda idx: storage.shape,
        dyn_input_slot_indexes=(),
    )
    device = Mock()
    device.get_data_from_hbm.side_effect = lambda ptr, size: storage.tobytes()[:size]
    builder = Phase1ParamBuilder(context, device)
    builder._flatten_acl_tensor = (1,)
    (readback,) = builder.copy_output_from_hbm()
    actual = np.frombuffer(readback, dtype=storage.dtype).reshape(storage.shape)
    np.testing.assert_array_equal(actual[:, 1::2], sliced)
