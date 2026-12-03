"""Order host-driven transport operations on XPU streams.

Same contract as ``_cuda_stream``, built on SYCL host tasks
(``torch._C._xpu_enqueueHostTask``): a task calls the callback, which schedules
the transfer on the shared asyncio loop, then blocks until the loop signals the
slot's flag. Eagerly this is a handler host task, which the SYCL runtime orders
on the host, so later stream work isn't handed to the device until the transfer
completes. Under graph capture it is the enqueue-functions host task, the only
one graph capture accepts, which waits in the device queue: while a captured
transfer is pending, other streams in the process stall, and copy offload must
be disabled. TODO(<JIRA-ID>): use the enqueue-functions host task in both cases
once the SYCL runtime fixes this.

UCX ``ze_ipc`` signals copy completion with host-scope events, so a completed
transfer is visible to later stream work; NIC RDMA into device memory has not
been verified to give the same guarantee.
"""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any, TYPE_CHECKING

import torch

from ._cuda_stream import _closed_captures, _event_loop, _fatal, _HostFn, _NUM_SLOTS


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


class _XpuStreamOrdering:
    """Orders transfers on one XPU stream and owns their callbacks."""

    def __init__(self, stream: torch.xpu.Stream) -> None:
        self._loop = _event_loop()
        self._stream = stream
        # Host-task completion flags; graphs that captured a task keep using them.
        self._flags = (ctypes.c_uint32 * _NUM_SLOTS)()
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
            # Only captured transfers need this: they use the enqueue-functions
            # host task, which waits in the device queue, where copy offload can
            # put a later copy on the copy engine (one queue on e.g. B60) that
            # UCX ze_ipc needs for the transfer. Eager handler host tasks don't.
            # TODO(<JIRA-ID>): drop once the SYCL runtime fixes this.
            if (
                capturing
                and os.environ.get("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD") != "1"
            ):
                raise RuntimeError(
                    "capturing XPU stream transfers requires "
                    "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 before XPU initialization; "
                    "with copy offload, later stream copies can deadlock the transfer"
                )
            if not capturing:
                self._reap()
            if not self._free_slots:
                raise RuntimeError(
                    "too many pending XPU stream transfers; synchronize the stream"
                )
            slot = self._free_slots.pop()
            flag = ctypes.addressof(self._flags) + slot * ctypes.sizeof(ctypes.c_uint32)
            device = self._stream.device

            async def transfer() -> None:
                try:
                    torch.xpu.set_device(device)
                    await submit()
                    torch._C._xpu_signalHostTask(flag)
                except BaseException as error:
                    _fatal("XPU stream transfer failed", error)

            def start() -> None:
                self._loop.create_task(transfer())

            # Runs on a runtime or driver thread: only hand off to the loop.
            @_HostFn
            def callback(_: int) -> None:
                try:
                    if self._closed:
                        raise RuntimeError("XPU graph replayed after transport close")
                    self._loop.call_soon_threadsafe(start)
                except BaseException as error:
                    _fatal("XPU stream transfer callback failed", error)

            host_fn = ctypes.cast(callback, ctypes.c_void_p).value
            if host_fn is None:
                raise AssertionError("expected an address for the host callback")
            try:
                torch._C._xpu_enqueueHostTask(
                    self._stream.stream_id,
                    self._stream.device_index,
                    self._stream.device_type,
                    host_fn,
                    flag,
                )
            except BaseException:
                self._free_slots.append(slot)
                raise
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
                # A graph may replay after close and still waits on the flags.
                _closed_captures.extend(captured)
                _closed_captures.append(self._flags)
