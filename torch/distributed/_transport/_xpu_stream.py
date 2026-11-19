"""Order host-driven transport operations on XPU streams.

Same design as ``_cuda_stream``: a Level Zero host function enqueued on the
stream schedules the transfer on the shared asyncio loop, and the stream then
waits on a Level Zero event that the loop signals when the transfer completes.
An in-stream reset re-arms the event for the next use or graph replay. The
event wait stands in for ``cuStreamWaitValue32``: the closer Level Zero analogue,
``zexCommandListAppendWaitOnMemory``, is not recorded by XPU graph capture.

Level Zero is called through ctypes on handles from
``torch._C._xpu_getNativeHandles`` and ``torch._C._xpu_getNativeCommandList``.
Commands are appended straight to the stream's in-order immediate command list,
since SYCL native commands are unsupported on Level Zero.

UCX ``ze_ipc`` signals copy completion with host-scope events, so a completed
transfer is visible to later stream work; NIC RDMA into device memory has not
been verified to give the same guarantee.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Any, TYPE_CHECKING

import torch

from ._cuda_stream import _closed_captures, _event_loop, _fatal, _HostFn, _NUM_SLOTS


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


_ZE_STRUCTURE_TYPE_EVENT_POOL_DESC = 0x10
_ZE_STRUCTURE_TYPE_EVENT_DESC = 0x11
_ZE_EVENT_POOL_FLAG_HOST_VISIBLE = 1
_ZE_EVENT_SCOPE_FLAG_HOST = 4


class _EventPoolDesc(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
    ]


class _EventDesc(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("index", ctypes.c_uint32),
        ("signal", ctypes.c_uint32),
        ("wait", ctypes.c_uint32),
    ]


# zeCommandListAppendHostFunction(list, fn, user_data, pNext, signal_event,
# num_wait_events, wait_events), from driver_experimental/zex_cmdlist.h.
_AppendHostFunction = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    _HostFn,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
)

_libze: ctypes.CDLL | None = None
_append_host_function: Any = None
_ze_lock = threading.Lock()


def _level_zero() -> tuple[ctypes.CDLL, Any]:
    global _libze, _append_host_function
    with _ze_lock:
        if _libze is None:
            if sys.platform != "linux":
                raise RuntimeError("XPU stream transfers require Linux")
            lib = ctypes.CDLL("libze_loader.so.1")
            ptr = ctypes.c_void_p
            lib.zeEventPoolCreate.argtypes = [
                ptr,
                ctypes.POINTER(_EventPoolDesc),
                ctypes.c_uint32,
                ptr,
                ctypes.POINTER(ptr),
            ]
            lib.zeEventPoolDestroy.argtypes = [ptr]
            lib.zeEventCreate.argtypes = [
                ptr,
                ctypes.POINTER(_EventDesc),
                ctypes.POINTER(ptr),
            ]
            lib.zeEventDestroy.argtypes = [ptr]
            lib.zeEventHostSignal.argtypes = [ptr]
            lib.zeCommandListAppendWaitOnEvents.argtypes = [
                ptr,
                ctypes.c_uint32,
                ctypes.POINTER(ptr),
            ]
            lib.zeCommandListAppendEventReset.argtypes = [ptr, ptr]
            lib.zeDriverGetExtensionFunctionAddress.argtypes = [
                ptr,
                ctypes.c_char_p,
                ctypes.POINTER(ptr),
            ]
            driver, _ = torch._C._xpu_getNativeHandles()
            address = ptr()
            # Experimental entry point, so look it up instead of linking it.
            result = lib.zeDriverGetExtensionFunctionAddress(
                driver, b"zeCommandListAppendHostFunction", ctypes.byref(address)
            )
            if result or not address.value:
                raise RuntimeError(
                    "Level Zero driver lacks zeCommandListAppendHostFunction"
                )
            _append_host_function = _AppendHostFunction(address.value)
            _libze = lib
        return _libze, _append_host_function


def _check(result: int, what: str) -> None:
    if result:
        raise RuntimeError(f"{what} failed with Level Zero error {result}")


class _XpuStreamOrdering:
    """Orders transfers on one XPU stream and owns their callbacks."""

    def __init__(self, stream: torch.xpu.Stream) -> None:
        # With copy offload, a copy queued after the transfer can occupy the
        # copy engine (one queue on e.g. B60) that UCX ze_ipc needs for it.
        if os.environ.get("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD") != "1":
            raise RuntimeError(
                "XPU stream transfers require UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 "
                "before XPU initialization; with copy offload, later stream copies "
                "can deadlock in-flight transfers on the copy engine"
            )
        self._ze, self._append_host_function = _level_zero()
        self._loop = _event_loop()
        self._stream = stream
        _, context = torch._C._xpu_getNativeHandles()
        pool_desc = _EventPoolDesc(
            _ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
            None,
            _ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
            _NUM_SLOTS,
        )
        self._pool = ctypes.c_void_p()
        _check(
            self._ze.zeEventPoolCreate(
                context, ctypes.byref(pool_desc), 0, None, ctypes.byref(self._pool)
            ),
            "zeEventPoolCreate",
        )
        self._events: list[ctypes.c_void_p] = []
        for index in range(_NUM_SLOTS):
            desc = _EventDesc(
                _ZE_STRUCTURE_TYPE_EVENT_DESC,
                None,
                index,
                _ZE_EVENT_SCOPE_FLAG_HOST,
                _ZE_EVENT_SCOPE_FLAG_HOST,
            )
            event = ctypes.c_void_p()
            _check(
                self._ze.zeEventCreate(
                    self._pool, ctypes.byref(desc), ctypes.byref(event)
                ),
                "zeEventCreate",
            )
            self._events.append(event)
        self._free_slots = list(range(_NUM_SLOTS))
        self._lock = threading.Lock()
        self._closed = False
        # Entries are (retired event, view, slot, callback); captured entries
        # have no event and are released only on close.
        self._retained: list[tuple[torch.xpu.Event | None, Any, int, Any]] = []

    def _reap(self) -> None:
        retained = []
        for item in self._retained:
            if item[0] is not None and item[0].query():
                self._free_slots.append(item[2])
            else:
                retained.append(item)
        self._retained = retained

    def retained_views(self) -> list[Any]:
        with self._lock:
            return [
                item[1]
                for item in self._retained
                if item[0] is None or not item[0].query()
            ]

    def enqueue(
        self, submit: Callable[[], Coroutine[Any, Any, None]], view: Any
    ) -> None:
        with self._lock, torch.xpu.stream(self._stream):
            if self._closed:
                raise RuntimeError("transport is closed")
            capturing = torch.xpu.is_current_stream_capturing()
            if not capturing:
                self._reap()
            if not self._free_slots:
                raise RuntimeError(
                    "too many pending XPU stream transfers; synchronize the stream"
                )
            slot = self._free_slots.pop()
            event = self._events[slot]
            device = self._stream.device
            ze = self._ze

            async def transfer() -> None:
                try:
                    torch.xpu.set_device(device)
                    await submit()
                    _check(ze.zeEventHostSignal(event), "zeEventHostSignal")
                except BaseException as error:
                    _fatal("XPU stream transfer failed", error)

            def start() -> None:
                self._loop.create_task(transfer())

            # Runs on a driver thread: only hand off to the loop, never block.
            @_HostFn
            def callback(_: int) -> None:
                try:
                    if self._closed:
                        raise RuntimeError("XPU graph replayed after transport close")
                    self._loop.call_soon_threadsafe(start)
                except BaseException as error:
                    _fatal("XPU stream transfer callback failed", error)

            try:
                command_list = torch._C._xpu_getNativeCommandList(
                    self._stream.stream_id,
                    self._stream.device_index,
                    self._stream.device_type,
                )
                _check(
                    self._append_host_function(
                        command_list, callback, None, None, None, 0, None
                    ),
                    "zeCommandListAppendHostFunction",
                )
            except BaseException:
                self._free_slots.append(slot)
                raise
            # The host function is queued; without the wait, later work would
            # run before the transfer, so a failure here is fatal.
            if ze.zeCommandListAppendWaitOnEvents(
                command_list, 1, ctypes.byref(event)
            ) or ze.zeCommandListAppendEventReset(command_list, event):
                _fatal(
                    "XPU stream transfer completion wait failed",
                    RuntimeError("appending the Level Zero event wait failed"),
                )
            retired = None
            if not capturing:
                retired = torch.xpu.Event()
                retired.record(self._stream)
            self._retained.append((retired, view, slot, callback))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            torch.xpu.synchronize(self._stream.device)
            captured = [item[3] for item in self._retained if item[0] is None]
            self._retained.clear()
            self._closed = True
            if captured:
                # A graph may replay after close and still waits on the events,
                # so the pool is never destroyed.
                _closed_captures.extend(captured)
                return
            for event in self._events:
                self._ze.zeEventDestroy(event)
            self._ze.zeEventPoolDestroy(self._pool)
