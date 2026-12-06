"""Recover native cache before the existing reader's VBAR-pressure fallback."""

from types import SimpleNamespace

import pytest

from comfy_aimdo import control, host_buffer, model_vbar


@pytest.fixture
def copy_owner(monkeypatch):
    events = []
    state = {"deficit": 1}

    def deficit(device, allocation_bytes=0):
        events.append(("budget", device, allocation_bytes))
        return state["deficit"]

    def recover(device):
        events.append(("recover", device))
        return True

    monkeypatch.setattr(host_buffer, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(control, "implementation", "xpu")
    monkeypatch.setattr(control, "get_xpu_memory_deficit", deficit)
    monkeypatch.setattr(model_vbar, "_release_native_cache", recover)
    monkeypatch.setattr(host_buffer, "_device_stream_ptr", lambda s, d: 17)
    monkeypatch.setattr(host_buffer, "_file_handle", lambda f: 23)

    def read(*args):
        events.append("copy")
        return True

    monkeypatch.setattr(host_buffer, "lib", SimpleNamespace(
        hostbuf_file_reader_read=read, hostbuf_read_file_slice=read,
    ))
    return events, state


@pytest.mark.parametrize("reader", ["ring", "hostbuf"])
def test_copy_pressure_recovers_cache_before_native_fallback(copy_owner, reader):
    events, _ = copy_owner
    if reader == "ring":
        host_buffer.read_file_to_device(None, 0, 64 << 20, 17, 4096, 0)
    else:
        obj = SimpleNamespace(_ptr=1, size=0)
        host_buffer.HostBuffer.read_file_slice(obj, None, 0, 64 << 20,
                                               device_ptr=4096, device=0)
    assert events == [("budget", 0, 0), ("recover", 0), "copy"]


@pytest.mark.parametrize("deficit", [None, -1, 0])
def test_no_live_shortage_does_not_flush(copy_owner, deficit):
    events, state = copy_owner
    state["deficit"] = deficit
    host_buffer.read_file_to_device(None, 0, 64 << 20, 17, 4096, 0)
    assert events == [("budget", 0, 0), "copy"]


@pytest.mark.parametrize("device,pointer,size", [(-1, 4096, 1), (0, 0, 1), (0, 4096, 0)])
def test_non_device_read_does_not_query_budget(copy_owner, device, pointer, size):
    events, _ = copy_owner
    host_buffer._prepare_xpu_copy(device, pointer, size)
    assert events == []


def test_completion_failure_prevents_copy(copy_owner, monkeypatch):
    events, _ = copy_owner

    def failed(device):
        raise RuntimeError("queue completion failed")

    monkeypatch.setattr(model_vbar, "_release_native_cache", failed)
    with pytest.raises(RuntimeError, match="queue completion failed"):
        host_buffer.read_file_to_device(None, 0, 1024, 17, 4096, 0)
    assert events == [("budget", 0, 0)]


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, False),
        ({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0"}, False),
        ({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1"}, True),
        ({"SYCL_UR_USE_LEVEL_ZERO_V2": "1"}, True),
        ({"AIMDO_XPU_NATIVE_CACHE_TRIM": "1"}, True),
        ({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1", "AIMDO_XPU_NATIVE_CACHE_TRIM": "0"}, False),
    ],
)
def test_windows_native_cache_trim_respects_commandlist_mode(monkeypatch, env, expected):
    monkeypatch.setattr(model_vbar.sys, "platform", "win32")
    monkeypatch.setattr(model_vbar, "_native_cache_trim_enabled", True)
    monkeypatch.setattr(model_vbar, "_native_cache_trim_batched_logged", False)
    for key in (
        "UR_L0_USE_IMMEDIATE_COMMANDLISTS",
        "SYCL_UR_USE_LEVEL_ZERO_V2",
        "AIMDO_XPU_NATIVE_CACHE_TRIM",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert model_vbar._windows_native_cache_trim_allowed() is expected


@pytest.fixture
def prioritize_owner(monkeypatch):
    import torch

    events = []
    state = {"sync_error": None, "empty_error": None}

    def fake_prioritize(devctx, ptr, clamp):
        events.append(("vbar_prioritize", devctx, ptr))

    def fake_prepare(devctx, ptr, growth):
        events.append(("vbars_prepare_allocation", devctx, ptr, growth))

    def fake_sync(device=None):
        events.append(("synchronize", device))
        if state["sync_error"] is not None:
            raise state["sync_error"]

    def fake_empty():
        events.append("empty_cache")
        if state["empty_error"] is not None:
            raise state["empty_error"]

    def fake_publish(device):
        events.append(("publish", device))

    def fake_stats(device):
        return (0, 100, 0, 164)

    native = SimpleNamespace(
        vbar_prioritize=fake_prioritize,
        vbars_prepare_allocation=fake_prepare,
        vbar_get_watermark=lambda *a: 0,
    )
    monkeypatch.setattr(model_vbar, "lib", native)
    monkeypatch.setattr(model_vbar.sys, "platform", "win32")
    monkeypatch.setattr(model_vbar, "_native_cache_trim_enabled", True)
    monkeypatch.setattr(model_vbar, "_native_cache_trim_batched_logged", False)
    monkeypatch.setattr(model_vbar, "_boundary_trace_enabled", False)
    monkeypatch.setattr(control, "publish_torch_cached_bytes", fake_publish)
    monkeypatch.setattr(control, "get_xpu_allocator_memory_stats", fake_stats)
    monkeypatch.setattr(torch.xpu, "synchronize", fake_sync)
    monkeypatch.setattr(torch.xpu, "empty_cache", fake_empty)
    for key in (
        "UR_L0_USE_IMMEDIATE_COMMANDLISTS",
        "SYCL_UR_USE_LEVEL_ZERO_V2",
        "AIMDO_XPU_NATIVE_CACHE_TRIM",
    ):
        monkeypatch.delenv(key, raising=False)
    vbar = SimpleNamespace(
        _devctx=11, _ptr=22, device=0, base_addr=4096, _prioritized_once=False
    )
    return vbar, events, state


@pytest.mark.parametrize("implementation", ["xpu", "cuda"])
@pytest.mark.parametrize(
    "env,expect_empty",
    [
        ({}, False),
        ({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0"}, False),
        ({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1"}, True),
        ({"SYCL_UR_USE_LEVEL_ZERO_V2": "1"}, True),
        ({"AIMDO_XPU_NATIVE_CACHE_TRIM": "1"}, True),
        ({"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1", "AIMDO_XPU_NATIVE_CACHE_TRIM": "0"}, False),
    ],
)
def test_prioritize_gates_windows_empty_cache_for_both_branches(
    prioritize_owner, monkeypatch, caplog, implementation, env, expect_empty
):
    vbar, events, _ = prioritize_owner
    monkeypatch.setattr(control, "implementation", implementation)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with caplog.at_level("INFO"):
        model_vbar.ModelVBAR.prioritize(vbar)

    expected = [("vbar_prioritize", 11, 22), ("synchronize", 0)]
    if expect_empty:
        expected.append("empty_cache")
    expected.extend([("publish", 0), ("vbars_prepare_allocation", 11, 22, 64)])
    assert events == expected
    if not env or env == {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0"}:
        assert "skipping mid-streaming torch.xpu.empty_cache()" in caplog.text


@pytest.mark.parametrize("trim_allowed", [False, True])
def test_prioritize_xpu_propagates_sync_failure_before_cache_trim_or_reclaim(
    prioritize_owner, monkeypatch, trim_allowed
):
    vbar, events, state = prioritize_owner
    monkeypatch.setattr(control, "implementation", "xpu")
    if trim_allowed:
        monkeypatch.setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1")
    state["sync_error"] = RuntimeError("xpu sync failed")

    with pytest.raises(RuntimeError, match="xpu sync failed"):
        model_vbar.ModelVBAR.prioritize(vbar)

    assert events == [("vbar_prioritize", 11, 22), ("synchronize", 0)]


def test_prioritize_xpu_propagates_empty_cache_failure_when_allowed(
    prioritize_owner, monkeypatch
):
    vbar, events, state = prioritize_owner
    monkeypatch.setattr(control, "implementation", "xpu")
    monkeypatch.setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1")
    state["empty_error"] = RuntimeError("empty_cache failed")

    with pytest.raises(RuntimeError, match="empty_cache failed"):
        model_vbar.ModelVBAR.prioritize(vbar)

    assert events == [("vbar_prioritize", 11, 22), ("synchronize", 0), "empty_cache"]


def test_prioritize_non_xpu_swallows_sync_failure_without_calling_empty_cache(
    prioritize_owner, monkeypatch
):
    vbar, events, state = prioritize_owner
    monkeypatch.setattr(control, "implementation", "cuda")
    monkeypatch.setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1")
    state["sync_error"] = RuntimeError("no xpu device")

    model_vbar.ModelVBAR.prioritize(vbar)

    assert events == [
        ("vbar_prioritize", 11, 22),
        ("synchronize", 0),
        ("publish", 0),
        ("vbars_prepare_allocation", 11, 22, 64),
    ]


def test_prioritize_non_xpu_swallows_empty_cache_failure_when_allowed(
    prioritize_owner, monkeypatch
):
    vbar, events, state = prioritize_owner
    monkeypatch.setattr(control, "implementation", "cuda")
    monkeypatch.setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1")
    state["empty_error"] = RuntimeError("empty_cache ignored")

    model_vbar.ModelVBAR.prioritize(vbar)

    assert events == [
        ("vbar_prioritize", 11, 22),
        ("synchronize", 0),
        "empty_cache",
        ("publish", 0),
        ("vbars_prepare_allocation", 11, 22, 64),
    ]
