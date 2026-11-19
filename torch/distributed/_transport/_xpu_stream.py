"""Order host-driven transport operations on XPU streams.

Same design as ``_cuda_stream``: a Level Zero host function enqueued on the
stream schedules the transfer on the shared asyncio loop, and the stream then
waits on a Level Zero event that the loop signals when the transfer completes.
An in-stream reset re-arms the event for the next use or graph replay
(``torch._C._xpu_enqueueHostFunctionAndWait``, in torch/csrc/xpu/Module.cpp). The
event wait stands in for ``cuStreamWaitValue32``: the closer Level Zero analogue,
``zexCommandListAppendWaitOnMemory``, is not recorded by XPU graph capture.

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
        # With copy offload, a copy queued after the transfer can occupy the
        # copy engine (one queue on e.g. B60) that UCX ze_ipc needs for it.
        if os.environ.get("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD") != "1":
            raise RuntimeError(
                "XPU stream transfers require UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 "
                "before XPU initialization; with copy offload, later stream copies "
                "can deadlock in-flight transfers on the copy engine"
            )
        self._loop = _event_loop()
        self._stream = stream
        self._pool, self._events = torch._C._xpu_createHostEvents(_NUM_SLOTS)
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

            async def transfer() -> None:
                try:
                    torch.xpu.set_device(device)
                    await submit()
                except BaseException as error:
                    _fatal("XPU stream transfer failed", error)
                torch._C._xpu_hostEventSignal(event)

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

            host_fn = ctypes.cast(callback, ctypes.c_void_p).value
            if host_fn is None:
                raise AssertionError("expected an address for the host callback")
            try:
                appended = torch._C._xpu_enqueueHostFunctionAndWait(
                    self._stream.stream_id,
                    self._stream.device_index,
                    self._stream.device_type,
                    host_fn,
                    event,
                )
            except BaseException:
                self._free_slots.append(slot)
                raise
            if not appended:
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
                # A graph may replay after close and still waits on these events.
                _closed_captures.extend(captured)
                _closed_captures.append((self._pool, self._events))
            else:
                torch._C._xpu_destroyHostEvents(self._pool, self._events)
