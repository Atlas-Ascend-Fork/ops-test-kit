# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Tests for remote dispatcher: serialization, dispatch, backoff, round-trip."""

import io
import json
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest


@pytest.fixture(scope="module")
def xpu_server():
    proc = subprocess.Popen(
        [sys.executable, "-m", "server.xpu_server", "--port", "19092", "--dry-run"],
        # 服务端输出丢弃, 不能用 PIPE: 没人读时管道缓冲区(64 KB)写满会让服务端
        # **永久阻塞**(框架预载一次就能吐 100 KB+), 表现为请求超时而非报错。
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(20):
        time.sleep(0.5)
        try:
            import http.client

            conn = http.client.HTTPConnection("127.0.0.1", 19092, timeout=1)
            conn.request("GET", "/v1/heartbeat")
            conn.getresponse().read()
            conn.close()
            break
        except (ConnectionRefusedError, OSError):
            continue
    yield proc
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class TestDispatchApiMode:
    def test_dispatch_api_string(self, xpu_server):
        from ttk.remote.dispatcher import dispatch_to_remote

        inputs = [np.random.randn(4, 8).astype(np.float32)]
        outputs = dispatch_to_remote(
            op_name="softmax_v2",
            inputs=inputs,
            provider="torch",
            attrs={"axis": -1},
            endpoint_host="127.0.0.1",
            endpoint_port=19092,
            tenant_id="disp_test_001",
        )
        assert isinstance(outputs, list)
        assert len(outputs) >= 1
        assert isinstance(outputs[0], np.ndarray)


class TestSerializationRoundtrip:
    def test_numpy_roundtrip(self):
        import ml_dtypes

        from ttk.remote.dispatcher import _load_npz_outputs, _serialize_to_file

        # float8 家族 npz 存不回原 dtype：wire 只传原始字节，schema 声明元数据
        fp8 = np.array([1.0, -2.0, 0.5, 3.0], dtype=ml_dtypes.float8_e5m2)
        original = [
            np.random.randn(4, 8).astype(np.float32),
            np.random.randn(3, 5).astype(np.int64),
            fp8,
        ]
        tmp = _serialize_to_file(original)
        try:
            schema = [
                {"index": 0, "dtype": "float32"},
                {"index": 1, "dtype": "int64"},
                {"index": 2, "dtype": "float8_e5m2"},
            ]
            npz = np.load(tmp)
            assert npz["a2"].dtype == np.uint8  # float8 以原始位传输
            outputs = _load_npz_outputs(tmp, schema)
            assert len(outputs) == 3
            np.testing.assert_array_equal(outputs[0], original[0])
            np.testing.assert_array_equal(outputs[1], original[1])
            np.testing.assert_array_equal(np.ascontiguousarray(outputs[2]).view(np.uint8), fp8.view(np.uint8))
        finally:
            import os

            os.unlink(tmp)


class TestInputSchema:
    @pytest.mark.parametrize(("method", "value"), [("nearest", 0.5), ("bilinear", 0.0)])
    def test_padded_names_preserve_wrapper_attrs(self, method, value):
        from ttk.remote.dispatcher import dispatch_to_remote
        from ttk.remote.server.executor import _bind, match_params_v1

        def crop_and_resize(image, boxes, box_indices, crop_size, method, extrapolation_value):
            return method, float(extrapolation_value)

        inputs = [np.zeros((1, 2, 2, 1)), np.zeros((1, 4)), np.array([0]), np.array([2, 2])]
        names = ["image", "boxes", "box_indices", "crop_size", "method", "extrapolation_value"]
        with patch("ttk.remote.dispatcher._dispatch_loop") as send:
            dispatch_to_remote(
                "tf.image.crop_and_resize",
                inputs,
                input_names=names,
                provider="tf",
                attrs={"method": method, "extrapolation_value": value},
            )
        headers = send.call_args.args[0].headers
        assert headers["X-Input-Count"] == "4"
        named = match_params_v1(json.loads(headers["X-Input-Schema"]), inputs)
        args, kwargs = _bind(crop_and_resize, named, json.loads(headers["X-Attrs"]), device="cpu")
        assert crop_and_resize(*args, **kwargs) == (method, value)

    def test_explicit_slots_and_missing_optional_names_keep_their_positions(self):
        from ttk.remote.dispatcher import dispatch_to_remote

        with patch("ttk.remote.dispatcher._dispatch_loop") as send:
            dispatch_to_remote(
                "test",
                [[np.zeros(2), np.ones(2)], None],
                input_names=["values", "mask", "flag", "optional"],
                attrs={"values": 1, "mask": True, "flag": False},
            )
        headers = send.call_args.args[0].headers
        schema = json.loads(headers["X-Input-Schema"])
        assert headers["X-Input-Count"] == "2"
        assert [slot["name"] for slot in schema] == ["values", "mask", "optional"]
        assert schema[0]["indices"] == [0, 1]
        assert schema[1]["index"] is None
        assert schema[2]["index"] is None

    def test_build_schema_tensor_list(self):
        # 守卫：list slot 发 indices + 真实 dtype（卡 index/dtype 错配）
        import numpy as np

        from ttk.remote.dispatcher import _build_input_schema

        a, b, c = np.array([1.0]), np.array([2.0]), np.array([3.0])
        schema = _build_input_schema(inputs=[[a, b], c], input_names=["x", "y"])
        assert schema == [
            {"name": "x", "indices": [0, 1], "dtype": "float64", "format": None, "logical_dtype": None},
            {"name": "y", "index": 2, "dtype": "float64", "format": None, "logical_dtype": None},
        ]

    def test_build_schema_logical_dtypes(self):
        # logical_dtype：逐 slot 嵌入 CSV 声明值（complex32 等）；TensorList 的
        # 嵌套 dtype 取首叶子；越界/缺失 → None
        import numpy as np

        from ttk.remote.dispatcher import _build_input_schema

        a = np.zeros((2, 3, 2), dtype=np.float16)  # complex32 物理存储布局
        b = np.zeros((2, 3), dtype=np.float32)
        c = np.zeros(4, dtype=np.float16)
        schema = _build_input_schema(
            inputs=[a, b, c],
            input_names=["x", "y", "z"],
            input_dtypes=["complex32", "float32", "float16"],
        )
        assert schema[0]["dtype"] == "float16"  # 物理 dtype 不变
        assert schema[0]["logical_dtype"] == "complex32"
        assert schema[1]["logical_dtype"] == "float32"
        assert schema[2]["logical_dtype"] == "float16"

    def test_build_schema_logical_dtype_tensor_list_first_leaf(self):
        import numpy as np

        from ttk.remote.dispatcher import _build_input_schema

        a, b = np.zeros(2, dtype=np.float16), np.zeros(2, dtype=np.float16)
        schema = _build_input_schema(
            inputs=[[a, b]],
            input_names=["x"],
            input_dtypes=[("complex32", "complex32")],  # TensorList 嵌套声明
        )
        assert schema[0]["logical_dtype"] == "complex32"
        # 无声明 → None；None slot / 尾部补齐 name 同样为 None
        schema2 = _build_input_schema(inputs=[None, a], input_names=["p", "q", "r"])
        assert schema2[0]["logical_dtype"] is None
        assert schema2[1]["logical_dtype"] is None
        assert schema2[2]["logical_dtype"] is None


class TestSerialize:
    def test_serialize_flattens_nested_and_skips_none(self):
        # npz 叶子数守卫（卡 merge corruption —— 原 bug 把 [a,b] 堆成 (2,1)）
        import os

        import numpy as np

        from ttk.remote.dispatcher import _serialize_to_file

        a, b, c, d, e = [np.array([float(i)]) for i in range(1, 6)]
        tmp = _serialize_to_file([[a, b], c, [d, e], None])
        try:
            npz = np.load(tmp)
            assert len(npz.files) == 5  # a0..a4,不是 3
            for i in range(5):
                assert npz[f"a{i}"].shape == (1,)  # 每个 (1,),不是 (2,1)
        finally:
            os.unlink(tmp)


class TestSchemaLeafCount:
    def test_count_equals_npz_and_schema(self):
        # 两路不变量—— _schema_leaf_count(schema) == npz 叶子数
        import os

        import numpy as np

        from ttk.remote.dispatcher import _build_input_schema, _schema_leaf_count, _serialize_to_file

        a, b, c, d, e = [np.array([float(i)]) for i in range(1, 6)]
        inputs = [[a, b], c, [d, e], None]
        names = ["p0", "p1", "p2", "p3"]
        schema = _build_input_schema(inputs, names)
        npz_path = _serialize_to_file(inputs)
        try:
            npz_n = len(np.load(npz_path).files)
            assert _schema_leaf_count(schema) == npz_n == 5
        finally:
            os.unlink(npz_path)


class TestErrorHandling:
    def test_connection_refused(self):
        from ttk.remote.dispatcher import RemoteConnectionError, dispatch_to_remote

        with pytest.raises(RemoteConnectionError):
            dispatch_to_remote(
                op_name="test",
                inputs=[np.array([1.0])],
                endpoint_host="127.0.0.1",
                endpoint_port=19999,  # nobody listening
                tenant_id="err_test",
                timeout=2,
            )


class TestSyncSemaphore:
    def test_acquire_true_syncs_and_sets_ok(self, tmp_path):
        from ttk.remote import dispatcher

        class FakeCtx:
            def __init__(self):
                self.set_calls = []

            def acquire_semaphore(self, name):
                return True

            def set_semaphore(self, name, value):
                self.set_calls.append((name, value))

            def get_semaphore(self, name):
                raise AssertionError("should not poll when acquired")

        fake = FakeCtx()
        with patch("ttk.remote.dispatcher._do_http_sync", return_value=True) as do_sync, patch(
            "ttk.core_modules.common.process.process_context", return_value=fake
        ):
            ok = dispatcher._sync_missing_dependency("m", [str(tmp_path)], "127.0.0.1", 19090, "t1", 5)
        assert ok is True
        assert do_sync.called
        assert fake.set_calls == [("xpu_sync_127.0.0.1:19090:m", "ok")]

    def test_off_main_thread_syncs_directly_without_semaphore(self, tmp_path):
        """XPU 重叠的后台线程不做信号量 RPC（命令管道双读者互吞消息）——直接上传。"""
        import threading

        from ttk.remote import dispatcher

        class FakeCtx:
            def acquire_semaphore(self, name):
                raise AssertionError("background thread must not use semaphore RPC")

            def set_semaphore(self, name, value):
                raise AssertionError("background thread must not use semaphore RPC")

            def get_semaphore(self, name):
                raise AssertionError("background thread must not use semaphore RPC")

        result = {}
        with patch("ttk.remote.dispatcher._do_http_sync", return_value=True) as do_sync, patch(
            "ttk.core_modules.common.process.process_context", return_value=FakeCtx()
        ):
            worker = threading.Thread(
                target=lambda: result.setdefault(
                    "ok", dispatcher._sync_missing_dependency("m", [str(tmp_path)], "127.0.0.1", 19090, "t1", 5)
                )
            )
            worker.start()
            worker.join(10)

        assert not worker.is_alive()
        assert result["ok"] is True
        assert do_sync.called


class TestClientHelpers:
    def test_backoff_delay_caps_and_jitters(self):
        from ttk.remote.dispatcher import _backoff_delay

        assert _backoff_delay(0, 0.5, 10.0, 0.25, lambda a, b: b) == 0.5 * 1.25
        assert _backoff_delay(5, 0.5, 10.0, 0.25, lambda a, b: b) == 10.0 * 1.25
        assert _backoff_delay(0, 0.5, 10.0, 0.25, lambda a, b: a) == 0.5 * 0.75


class _FakeResp:
    def __init__(self, status, headers=None, body=b""):
        self.status = status
        self._h = headers or {}
        self._body = body

    def getheader(self, name, default=None):
        return self._h.get(name, default)

    def read(self):
        return self._body


class _ScriptedConn:
    script = []
    sent_modes = []
    sent_headers = []

    def __init__(self, host, port, timeout=None):
        self.timeout = timeout

    def putrequest(self, *a, **k):
        pass

    def putheader(self, k, v):
        if k == "X-Mode":
            _ScriptedConn.sent_modes.append(v)
        _ScriptedConn.sent_headers.append((k, v))

    def endheaders(self):
        pass

    def send(self, chunk):
        pass

    def getresponse(self):
        return _ScriptedConn.script.pop(0) if _ScriptedConn.script else _FakeResp(500)

    def close(self):
        pass


@pytest.fixture
def scripted(monkeypatch):
    _ScriptedConn.script = []
    _ScriptedConn.sent_modes = []
    _ScriptedConn.sent_headers = []
    monkeypatch.setattr("ttk.remote.dispatcher.http.client.HTTPConnection", _ScriptedConn)
    monkeypatch.setattr("ttk.remote.dispatcher.time.sleep", lambda *a, **k: None)
    return _ScriptedConn


def _npz_body(*arrs):
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"a{i}": a for i, a in enumerate(arrs)})
    return buf.getvalue()


class TestDispatchBackoff:
    def test_503_then_200(self, scripted):
        from ttk.remote import DATA
        from ttk.remote.dispatcher import dispatch_to_remote

        scripted.script = [
            _FakeResp(503),
            _FakeResp(503),
            _FakeResp(
                200,
                {"X-Output-Count": "1", "X-Output-Schema": json.dumps([{"index": 0, "dtype": "float64"}])},
                _npz_body(np.array([2.0])),
            ),
        ]
        out = dispatch_to_remote(
            op_name="add", inputs=[np.array([1.0])], input_names=["x"], mode=DATA, endpoint_port=9, tenant_id="t"
        )
        assert len(out) == 1

    def test_500_no_retry(self, scripted):
        from ttk.remote import DATA
        from ttk.remote.dispatcher import RemoteExecutionError, dispatch_to_remote

        scripted.script = [_FakeResp(500, body=b"boom")]
        with pytest.raises(RemoteExecutionError):
            dispatch_to_remote(
                op_name="add", inputs=[np.array([1.0])], input_names=["x"], mode=DATA, endpoint_port=9, tenant_id="t"
            )
        assert len(scripted.script) == 0  # only one attempt; no retry


class TestOutputDtypesHeader:
    """X-Output-Dtypes 头：output_dtypes 随 /v1/run 下发；缺省不发（协议兼容）。"""

    def test_header_sent_when_provided(self, scripted):
        from ttk.remote import DATA
        from ttk.remote.dispatcher import dispatch_to_remote

        scripted.script = [_FakeResp(200, {"X-Output-Count": "0"})]
        out = dispatch_to_remote(
            op_name="add",
            inputs=[np.array([1.0])],
            input_names=["x"],
            output_dtypes=["float16", "float16", "float32"],
            mode=DATA,
            endpoint_port=9,
            tenant_id="t",
        )
        assert out == []
        hdrs = dict(scripted.sent_headers)
        assert hdrs["X-Output-Dtypes"] == json.dumps(["float16", "float16", "float32"])

    def test_header_absent_when_omitted(self, scripted):
        from ttk.remote import DATA
        from ttk.remote.dispatcher import dispatch_to_remote

        scripted.script = [_FakeResp(200, {"X-Output-Count": "0"})]
        dispatch_to_remote(
            op_name="add", inputs=[np.array([1.0])], input_names=["x"], mode=DATA, endpoint_port=9, tenant_id="t"
        )
        assert all(k != "X-Output-Dtypes" for k, _ in scripted.sent_headers)


class TestRoundTrip:
    def test_nested_round_trips_through_match_params_v1(self):
        # 端到端 schema→serialize→server match_params_v1 结构对等
        # 未修代码上必红（p0 是 merged (2,1) 数组,不是 list）
        import numpy as np

        from ttk.remote.dispatcher import _build_input_schema, _serialize_to_file
        from ttk.remote.server.executor import match_params_v1

        a, b, c, d, e = [np.array([float(i)]) for i in range(1, 6)]
        inputs = [[a, b], c, [d, e], None]
        names = ["p0", "p1", "p2", "p3"]
        schema = _build_input_schema(inputs, names)
        npz_path = _serialize_to_file(inputs)
        try:
            npz = np.load(npz_path)
            flat = [npz[k] for k in npz.files]
            named = match_params_v1(schema, flat)  # 真实 server 函数
            # p0/p2 是 list（不是 merged 数组）,p3 是 None
            assert isinstance(named["p0"], list)
            assert len(named["p0"]) == 2
            np.testing.assert_array_equal(named["p0"][0], a)
            np.testing.assert_array_equal(named["p0"][1], b)
            assert isinstance(named["p2"], list)
            assert len(named["p2"]) == 2
            assert named["p3"] is None
        finally:
            import os

            os.unlink(npz_path)


class TestSpecTreeSync:
    """424 整树同步：目录式 spec（spec.py + impl/ 包）按相对子路径一次上齐。"""

    def _write_assets(self, root):
        (root / "impl").mkdir()
        (root / "spec.py").write_text("class S: pass")
        (root / "impl" / "__init__.py").write_text("")
        (root / "impl" / "golden.py").write_text("def golden(): pass")
        return str(root / "spec.py")

    def test_sync_rel_path_preserves_package_structure(self, tmp_path):
        from ttk.remote.dispatcher import _sync_rel_path

        impl = tmp_path / "impl"
        impl.mkdir()
        golden = impl / "golden.py"
        golden.write_text("x")
        assert _sync_rel_path(str(golden), [str(tmp_path)]) == "impl/golden.py"
        # 不在任何 root 树内 → 退回 basename（防御路径）
        assert _sync_rel_path(str(golden), [str(tmp_path / "other")]) == "golden.py"

    def test_spec_tree_files_recursive_relative_and_filtered(self, tmp_path):
        import base64
        import hashlib

        from ttk.remote.dispatcher import _spec_tree_files

        (tmp_path / "impl").mkdir()
        (tmp_path / "spec.py").write_text("S")
        (tmp_path / "impl" / "__init__.py").write_text("I")
        (tmp_path / "impl" / "golden.py").write_text("G")
        pycache = tmp_path / "impl" / "__pycache__"
        pycache.mkdir()
        (pycache / "golden.cpython-312.pyc").write_bytes(b"\x00")
        (tmp_path / "notes.txt").write_text("skip")
        files = _spec_tree_files(str(tmp_path))
        assert sorted(files) == ["impl/__init__.py", "impl/golden.py", "spec.py"]
        assert base64.b64decode(files["impl/golden.py"]["content"]) == b"G"
        assert files["spec.py"]["hash"] == hashlib.sha256(b"S").hexdigest()

    def test_spec_tree_sync_dedup_per_process(self, tmp_path, monkeypatch):
        from ttk.remote import dispatcher

        self._write_assets(tmp_path)
        calls = []
        monkeypatch.setattr(dispatcher, "_do_http_sync_tree", lambda *a, **k: calls.append(a) or True)
        dispatcher._SPEC_TREE_SYNCED.clear()
        dispatcher._SPEC_TREE_REJECTED.clear()
        try:
            assert dispatcher._sync_spec_tree(str(tmp_path), "h", 1, "t", 5) is True
            assert dispatcher._sync_spec_tree(str(tmp_path), "h", 1, "t", 5) is True
            assert len(calls) == 1  # 进程内第二次短路，不再上传
        finally:
            dispatcher._SPEC_TREE_SYNCED.clear()
            dispatcher._SPEC_TREE_REJECTED.clear()

    def test_spec_tree_sync_aborts_over_file_limit(self, tmp_path, monkeypatch):
        from ttk.remote import dispatcher

        for i in range(dispatcher._SPEC_TREE_MAX_FILES + 1):
            (tmp_path / f"m{i:02d}.py").write_text("x")
        calls = []
        monkeypatch.setattr(dispatcher, "_do_http_sync_tree", lambda *a, **k: calls.append(a) or True)
        dispatcher._SPEC_TREE_SYNCED.clear()
        dispatcher._SPEC_TREE_REJECTED.clear()
        try:
            assert dispatcher._sync_spec_tree(str(tmp_path), "h", 1, "t", 5) is False
            assert calls == []  # 超限中断：未发起上传
            assert dispatcher._sync_spec_tree(str(tmp_path), "h", 1, "t", 5) is False
            assert calls == []  # 拒绝名单短路，本运行内不再整树重试
        finally:
            dispatcher._SPEC_TREE_SYNCED.clear()
            dispatcher._SPEC_TREE_REJECTED.clear()

    def test_424_triggers_tree_sync_with_subpaths(self, tmp_path, monkeypatch):
        from ttk.remote import PERF
        from ttk.remote.dispatcher import dispatch_to_remote

        spec_file = self._write_assets(tmp_path)
        requests = []
        script = [
            _FakeResp(424, body=json.dumps({"error": "missing spec dependency: spec", "missing": "spec"}).encode()),
            _FakeResp(200),  # tree /v1/sync
            _FakeResp(200),  # module /v1/sync（hash 比对服务端跳过）
            _FakeResp(200),  # retry /v1/run（PERF-only，无输出体）
        ]

        class _CaptureConn:
            def __init__(self, host, port, timeout=None):
                self.path = None
                self.body = None

            def request(self, method, path, body=None, headers=None):
                self.path = path
                self.body = body

            def putrequest(self, method, path):
                self.path = path

            def putheader(self, k, v):
                pass

            def endheaders(self):
                pass

            def send(self, chunk):
                pass

            def getresponse(self):
                return script.pop(0) if script else _FakeResp(500)

            def close(self):
                pass

        monkeypatch.setattr("ttk.remote.dispatcher.http.client.HTTPConnection", _CaptureConn)
        monkeypatch.setattr("ttk.remote.dispatcher.time.sleep", lambda *a, **k: None)

        import ttk.remote.dispatcher as dispatcher_mod

        def _capture_create(host, port, timeout=None):
            conn = _CaptureConn(host, port, timeout=timeout)
            requests.append(conn)
            return conn

        monkeypatch.setattr(dispatcher_mod, "_create_connection", _capture_create)
        dispatcher_mod._SPEC_TREE_SYNCED.clear()
        dispatcher_mod._SPEC_TREE_REJECTED.clear()
        try:
            out = dispatch_to_remote(
                op_name="op",
                inputs=[np.array([1.0])],
                input_names=["x"],
                mode=PERF,
                endpoint_port=9,
                tenant_id="t",
                execution_type="spec",
                spec_file=spec_file,
                spec_module="spec",
                spec_class="S",
            )
            assert out == []
            syncs = [r for r in requests if r.path == "/v1/sync"]
            assert len(syncs) == 2  # 整树 + 单文件兜底
            tree_files = sorted(json.loads(syncs[0].body)["files"])
            assert tree_files == ["impl/__init__.py", "impl/golden.py", "spec.py"]
            assert sorted(json.loads(syncs[1].body)["files"]) == ["spec.py"]
        finally:
            dispatcher_mod._SPEC_TREE_SYNCED.clear()
            dispatcher_mod._SPEC_TREE_REJECTED.clear()


class TestParseClientMode:
    """X-Mode 客户端解析：data/data_perf/perf 全档映射，未知回 DATA。"""

    def test_mode_mapping(self):
        from ttk.remote import DATA, PERF
        from ttk.remote.dispatcher import _parse_client_mode

        assert _parse_client_mode("data") == DATA
        assert _parse_client_mode("data_perf") == DATA | PERF
        assert _parse_client_mode("perf") == PERF
        assert _parse_client_mode(None) == DATA
        assert _parse_client_mode(3) == 3  # int 直传


class TestPoolReuseTimeout:
    """连接池复用：复用连接的 socket timeout 对齐本次请求。"""

    def test_reused_connection_timeout_refreshed(self, monkeypatch):
        import ttk.remote.dispatcher as dispatcher_mod

        class _FakeSock:
            def __init__(self):
                self.timeouts = []

            def settimeout(self, value):
                self.timeouts.append(value)

        class _FakeConn:
            def __init__(self):
                self.sock = _FakeSock()

            def close(self):
                pass

        pool_conn = _FakeConn()
        monkeypatch.setattr(dispatcher_mod, "_CONN_POOL", {})
        monkeypatch.setattr(dispatcher_mod, "_create_connection", lambda h, p, timeout: pool_conn)

        conn1, reused1 = dispatcher_mod._acquire_connection("h", 1, timeout=300)
        assert reused1 is False

        dispatcher_mod._settle_connection("h", 1, conn1, reusable=True)
        conn2, reused2 = dispatcher_mod._acquire_connection("h", 1, timeout=10)
        assert reused2 is True
        assert pool_conn.sock.timeouts[-1] == 10  # 复用时被刷新为本请求 timeout


class TestProbeUsesTlsConfig:
    """恢复探活经 _create_connection（与 dispatch 同一 TLS 配置链路）。"""

    def test_probe_goes_through_tls_factory(self, monkeypatch):
        from types import SimpleNamespace

        from ttk.remote import client as client_mod
        from ttk.remote import dispatcher as dispatcher_mod

        created = []

        class _FakeResp:
            status = 200

        class _FakeConn:
            def request(self, method, path):
                created.append((method, path))

            def getresponse(self):
                return _FakeResp()

            def close(self):
                pass

        monkeypatch.setattr(dispatcher_mod, "_create_connection", lambda h, p, timeout: _FakeConn())
        ep = SimpleNamespace(host="h", port=1)
        ev = SimpleNamespace(_endpoints=[ep])

        assert client_mod._probe_endpoints_alive(ev) is True
        assert created == [("GET", "/v1/heartbeat")]
