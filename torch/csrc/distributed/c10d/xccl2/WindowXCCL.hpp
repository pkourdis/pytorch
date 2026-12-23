#pragma once

#ifdef USE_C10D_XCCL

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <ATen/ATen.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <c10/xpu/XPUStream.h>
#include <torch/csrc/distributed/c10d/Window.hpp>
#include <torch/csrc/distributed/c10d/xccl2/XcclApi.hpp>

namespace c10d::xccl2 {

class ProcessGroupXCCL;

// Signal slots shared by every window of a process group, so a signal sent
// through one window satisfies a wait on another (nccl2 parity). Runs
// torch-xpu-ops' signal kernels (src/xccl/Signal.cpp) on a pad that lives in a
// oneCCL symmetric window of its own, which the process group must release
// before destroying its communicator.
//
// The pad holds one binary flag per (channel, peer). The k-th signal to a peer
// uses channel k mod kNumChannels, and the k-th wait from that peer the same
// channel, which turns the flags into a counter. A sender more than
// kNumChannels signals ahead of the receiver spins on the device until the
// receiver catches up.
class WindowSignals {
 public:
  static constexpr size_t kNumChannels = 512;

  // Collective over pg.
  explicit WindowSignals(ProcessGroupXCCL& pg);
  ~WindowSignals();

  WindowSignals(const WindowSignals&) = delete;
  WindowSignals(WindowSignals&&) = delete;
  WindowSignals& operator=(const WindowSignals&) = delete;
  WindowSignals& operator=(WindowSignals&&) = delete;

  void signal(int peer, size_t timeout_ms, c10::xpu::XPUStream stream);
  void wait(int peer, size_t timeout_ms, c10::xpu::XPUStream stream);
  // Deregisters the pad's window; signal and wait fail afterwards. Rank-local.
  void release(XcclApi* api, onecclComm_t comm);

 private:
  uint32_t** padsLocked();

  // The oneCCL allocator (onecclMemAlloc), which owns pad_.
  std::shared_ptr<c10::xpu::XPUCachingAllocator::XPUAllocator> allocator_;
  void* pad_{nullptr};
  onecclWindow_t win_{nullptr};
  // Device array of every rank's signal pad, as mapped into this process.
  at::Tensor pads_dev_;
  int rank_{0};
  int world_size_{0};
  std::mutex mutex_;
  std::vector<uint64_t> sent_;
  std::vector<uint64_t> received_;
};

// One-sided window over a oneCCL symmetric window. As in nccl2, the tensor
// must come from a MemPool(backend.mem_allocator), and tensor_register gives
// its segment a window if register_mem_pool(symm=True) has not. oneCCL 2022.2
// only creates such windows on Arc GPUs and has no host-side
// put/signal/waitSignal, so put copies into the peer's mapped buffer on the
// operation stream and then signals; see WindowSignals.
//
// Divergences from nccl2's WindowNCCL: peers are mapped directly, so
// map_remote_tensor works for every rank and get_attr reports UNIFIED; the
// signal kernels have no device timeout, so a missing signal is caught only by
// the watchdog; and every rank must be on one node. Peer mappings are owned by
// the segments' registration, so they are valid until deregister_mem_pool.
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
  // Returns each rank's window offset; sets peer_win_sizes_ and peer_dtypes_.
  std::vector<size_t> exchangePeerMetadata(
      size_t local_offset,
      size_t local_size,
      at::ScalarType local_dtype);
  c10::intrusive_ptr<::c10d::Work> signalOp(
      const char* name,
      int64_t peerRank,
      bool asyncOp,
      std::chrono::milliseconds opt_timeout,
      void (WindowSignals::*op)(int, size_t, c10::xpu::XPUStream));

  c10::intrusive_ptr<ProcessGroupXCCL> pg_;
  std::shared_ptr<WindowSignals> signals_;

  bool registered_{false};
  // Each rank's window tensor, as mapped into this process.
  std::vector<char*> peer_ptrs_;
  std::vector<size_t> peer_win_sizes_;
  std::vector<at::ScalarType> peer_dtypes_;
  std::optional<at::Tensor> buf_tensor_;
};

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
