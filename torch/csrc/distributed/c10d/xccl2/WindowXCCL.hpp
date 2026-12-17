#pragma once

#ifdef USE_C10D_XCCL

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <ATen/ATen.h>
#include <torch/csrc/distributed/c10d/Window.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

namespace c10d::xccl2 {

class ProcessGroupXCCL;

// Signal slots shared by every window of a process group, so a signal sent
// through one window satisfies a wait on another (nccl2 parity). Backed by a
// small symmetric-memory allocation whose signal pad holds one binary flag
// per (channel, peer). The k-th signal to a peer uses channel k mod
// num_channels_, and the k-th wait from that peer the same channel, which
// turns the flags into a counter. A sender more than num_channels_ signals
// ahead of the receiver spins on the device until the receiver catches up.
class WindowSignals {
 public:
  // Collective over pg.
  explicit WindowSignals(ProcessGroupXCCL& pg);

  // Enqueue on the current stream.
  void signal(int peer, size_t timeout_ms);
  void wait(int peer, size_t timeout_ms);

 private:
  at::Tensor buf_;
  c10::intrusive_ptr<::c10d::symmetric_memory::SymmetricMemory> handle_;
  size_t num_channels_{0};
  std::mutex mutex_;
  std::vector<uint64_t> sent_;
  std::vector<uint64_t> received_;
};

// One-sided window over XPU symmetric memory (XPUSymmetricMemory). oneCCL
// 2022.2 has no host-side put/signal/waitSignal, so put is a copy into the
// peer's IPC-mapped buffer followed by a signal, both on the operation stream.
//
// Divergences from nccl2's WindowNCCL: the window tensor must come from the
// symmetric-memory MemPool
// (torch.xpu.MemPool(torch.distributed._symmetric_memory.get_mempool_allocator(device)))
// rather than backend.mem_allocator; put's source may be any tensor on the
// device; peers are directly mapped, so map_remote_tensor works for every
// rank and get_attr reports UNIFIED; and the signal kernels have no device
// timeout, so a missing signal is caught only by the watchdog.
class WindowXCCL : public ::c10d::Window {
 public:
  WindowXCCL(
      c10::intrusive_ptr<ProcessGroupXCCL> pg,
      std::shared_ptr<WindowSignals> signals);
  ~WindowXCCL() override = default;

  WindowXCCL(const WindowXCCL&) = delete;
  WindowXCCL(WindowXCCL&&) = delete;
  WindowXCCL& operator=(const WindowXCCL&) = delete;
  WindowXCCL& operator=(WindowXCCL&&) = delete;

  void tensor_register(const at::Tensor& tensor, bool owning = true) override;
  void tensor_deregister() override;

  c10::intrusive_ptr<::c10d::Work> put(
      const at::Tensor& tensor,
      int64_t dstRank,
      int64_t targetOffsetNelems,
      bool asyncOp,
      const ::c10d::PutOptions& opts = ::c10d::PutOptions()) override;
  c10::intrusive_ptr<::c10d::Work> signal(
      int64_t peerRank,
      bool asyncOp,
      const ::c10d::SignalOptions& opts = ::c10d::SignalOptions()) override;
  c10::intrusive_ptr<::c10d::Work> wait_signal(
      int64_t peerRank,
      bool asyncOp,
      const ::c10d::WaitSignalOptions& opts =
          ::c10d::WaitSignalOptions()) override;

  at::Tensor map_remote_tensor(int64_t rank) override;
  ::c10d::WindowAttr get_attr(int64_t peerRank) override;

 private:
  void checkWindowAndThrow() const;
  void checkDeviceAndThrow(const at::Tensor& tensor) const;
  void checkPeerRankAndThrow(int64_t rank) const;
  void exchangePeerMetadata(
      size_t local_offset,
      size_t local_size,
      at::ScalarType local_dtype);
  c10::intrusive_ptr<::c10d::Work> signalOp(
      const char* name,
      int64_t peerRank,
      bool asyncOp,
      std::chrono::milliseconds opt_timeout,
      void (WindowSignals::*op)(int, size_t));

  c10::intrusive_ptr<ProcessGroupXCCL> pg_;
  std::shared_ptr<WindowSignals> signals_;

  // Byte offset of each rank's window tensor within its symmetric block, whose
  // base is handle_->get_buffer_ptrs()[rank].
  c10::intrusive_ptr<::c10d::symmetric_memory::SymmetricMemory> handle_;
  std::vector<size_t> peer_win_offsets_;
  std::vector<size_t> peer_win_sizes_;
  std::vector<at::ScalarType> peer_dtypes_;
  std::optional<at::Tensor> buf_tensor_;
};

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
