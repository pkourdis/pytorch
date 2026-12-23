#ifdef USE_C10D_XCCL

#include <torch/csrc/distributed/c10d/xccl2/WindowXCCL.hpp>

#include <array>
#include <cstring>
#include <limits>

#include <c10/core/DeviceGuard.h>
#include <c10/util/irange.h>
#include <c10/util/safe_numerics.h>
#include <torch/csrc/distributed/c10d/xccl2/ProcessGroupXCCL.hpp>

// Defined in torch-xpu-ops' src/xccl/Signal.cpp, which links into the same
// library as xccl2. Its header, Signal.hpp, pulls in SYCL kernel headers, so
// the host prototypes are restated here; a signature change upstream fails at
// link time.
namespace c10d::symmetric_memory {
void put_signal_impl_xpu(
    uint32_t** signal_pads,
    int dst_rank,
    int channel,
    int rank,
    int world_size,
    size_t timeout_ms,
    c10::xpu::XPUStream& stream);
void wait_signal_impl_xpu(
    uint32_t** signal_pads,
    int src_rank,
    int channel,
    int rank,
    int world_size,
    size_t timeout_ms,
    c10::xpu::XPUStream& stream);
} // namespace c10d::symmetric_memory

namespace c10d::xccl2 {

namespace symm_mem = ::c10d::symmetric_memory;

namespace {
constexpr const char* kAllocationError =
    "WindowXCCL: the tensor must be allocated from a MemPool with oneCCL "
    "symmetric windows, i.e. torch.xpu.MemPool(backend.mem_allocator) "
    "registered with backend.register_mem_pool(pool, symm=True)";
} // namespace

WindowSignals::WindowSignals(ProcessGroupXCCL& pg)
    : rank_(pg.getRank()), world_size_(pg.getSize()) {
  const auto world_size = static_cast<size_t>(world_size_);
  const size_t pad_bytes = kNumChannels * world_size * sizeof(uint32_t);
  c10::DeviceGuard device_guard(pg.getDevice());
  // oneCCL only creates symmetric windows over its own allocations. Freed
  // through the allocator object: a DataPtr from it would be freed by the
  // current pluggable allocator instead.
  allocator_ =
      std::dynamic_pointer_cast<c10::xpu::XPUCachingAllocator::XPUAllocator>(
          pg.getMemAllocator());
  TORCH_CHECK(allocator_, "WindowXCCL: the oneCCL allocator is unavailable");
  pad_ = allocator_->raw_alloc(pad_bytes);
  // Cleared before the collective registration, so no peer maps it dirty.
  c10::xpu::getCurrentXPUStream(pg.getDevice().index())
      .queue()
      .memset(pad_, 0, pad_bytes)
      .wait();

  auto* api = pg.getXcclApi();
  const auto rc = api->commWindowRegister(
      pg.xccl_comm_, pad_, pad_bytes, &win_, kXcclWinCollSymmetric);
  if (rc != onecclSuccess || win_ == nullptr) {
    win_ = nullptr;
    allocator_->raw_delete(pad_);
    TORCH_CHECK(
        false,
        "WindowXCCL: oneCCL cannot create a symmetric window for the signal "
        "pad (",
        api->getErrorString(rc == onecclSuccess ? onecclNotImplemented : rc),
        "); oneCCL 2022.2 only creates symmetric windows on Arc GPUs");
  }

  std::vector<int64_t> pads(world_size, 0);
  onecclResult_t peer_rc = onecclSuccess;
  int failed_peer = -1;
  for (const auto r : c10::irange(world_size_)) {
    void* ptr = pad_;
    if (r != rank_) {
      peer_rc = api->getPeerDevicePointer(win_, 0, r, &ptr);
    }
    if (peer_rc != onecclSuccess || ptr == nullptr) {
      failed_peer = r;
      break;
    }
    pads[r] = reinterpret_cast<int64_t>(ptr);
  }
  if (failed_peer >= 0) {
    release(api, pg.xccl_comm_);
    allocator_->raw_delete(pad_);
    TORCH_CHECK(
        false,
        "WindowXCCL: oneCCL has no device mapping of rank ",
        failed_peer,
        "'s signal pad (",
        api->getErrorString(peer_rc),
        "); every rank must be on this node");
  }
  pads_dev_ = at::tensor(pads, at::kLong).to(pg.getDevice());
  sent_.assign(world_size, 0);
  received_.assign(world_size, 0);
}

WindowSignals::~WindowSignals() {
  // The process group deregisters the window before destroying its comm.
  try {
    allocator_->raw_delete(pad_);
  } catch (const std::exception& e) {
    LOG(ERROR) << "WindowXCCL: failed to free the signal pad: " << e.what();
  }
}

void WindowSignals::release(XcclApi* api, onecclComm_t comm) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (win_ == nullptr) {
    return;
  }
  XCCL_CHECK_IGNORE(
      api,
      api->commWindowDeregister(comm, win_),
      "onecclCommWindowDeregister failed for the window signal pad");
  win_ = nullptr;
}

uint32_t** WindowSignals::padsLocked() {
  TORCH_CHECK(
      win_ != nullptr,
      "WindowXCCL: the process group's communicator has been torn down");
  return reinterpret_cast<uint32_t**>(pads_dev_.data_ptr());
}

void WindowSignals::signal(
    int peer,
    size_t timeout_ms,
    c10::xpu::XPUStream stream) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto channel = static_cast<int>(sent_[peer] % kNumChannels);
  symm_mem::put_signal_impl_xpu(
      padsLocked(), peer, channel, rank_, world_size_, timeout_ms, stream);
  ++sent_[peer];
}

void WindowSignals::wait(
    int peer,
    size_t timeout_ms,
    c10::xpu::XPUStream stream) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto channel = static_cast<int>(received_[peer] % kNumChannels);
  symm_mem::wait_signal_impl_xpu(
      padsLocked(), peer, channel, rank_, world_size_, timeout_ms, stream);
  ++received_[peer];
}

WindowXCCL::WindowXCCL(
    c10::intrusive_ptr<ProcessGroupXCCL> pg,
    std::shared_ptr<WindowSignals> signals)
    : pg_(std::move(pg)), signals_(std::move(signals)) {
  TORCH_CHECK(pg_ && signals_, "WindowXCCL: null ProcessGroupXCCL");
}

std::vector<size_t> WindowXCCL::exchangePeerMetadata(
    size_t local_offset,
    size_t local_size,
    at::ScalarType local_dtype) {
  const std::array<uint64_t, 3> metadata = {
      static_cast<uint64_t>(local_offset),
      static_cast<uint64_t>(local_size),
      static_cast<uint64_t>(local_dtype)};
  auto local_metadata = at::empty({3}, at::TensorOptions().dtype(at::kLong));
  std::memcpy(local_metadata.data_ptr(), metadata.data(), sizeof(metadata));
  local_metadata = local_metadata.to(pg_->getDevice());
  auto gathered_metadata = at::empty(
      {pg_->getSize(), local_metadata.numel()}, local_metadata.options());
  ::c10d::AllgatherOptions opts;
  opts.asyncOp = false;
  opts.timeout = pg_->options_c10d_->timeout;
  pg_->_allgather_base(gathered_metadata, local_metadata, opts)
      ->wait(opts.timeout);
  const auto gathered_metadata_cpu = gathered_metadata.cpu();
  const auto* gathered_data = gathered_metadata_cpu.const_data_ptr<int64_t>();

  const auto world_size = static_cast<size_t>(pg_->getSize());
  std::vector<size_t> peer_offsets;
  std::vector<size_t> peer_sizes;
  std::vector<at::ScalarType> peer_dtypes;
  peer_offsets.reserve(world_size);
  peer_sizes.reserve(world_size);
  peer_dtypes.reserve(world_size);
  for (const auto rank : c10::irange(world_size)) {
    std::array<uint64_t, 3> peer_metadata{};
    std::memcpy(
        peer_metadata.data(),
        gathered_data + rank * peer_metadata.size(),
        sizeof(peer_metadata));
    TORCH_CHECK(
        peer_metadata[0] <= std::numeric_limits<size_t>::max() &&
            peer_metadata[1] <= std::numeric_limits<size_t>::max() &&
            peer_metadata[2] <
                static_cast<uint64_t>(at::ScalarType::NumOptions),
        "WindowXCCL: invalid peer window metadata");
    peer_offsets.push_back(static_cast<size_t>(peer_metadata[0]));
    peer_sizes.push_back(static_cast<size_t>(peer_metadata[1]));
    peer_dtypes.push_back(static_cast<at::ScalarType>(peer_metadata[2]));
  }
  peer_win_sizes_ = std::move(peer_sizes);
  peer_dtypes_ = std::move(peer_dtypes);
  return peer_offsets;
}

void WindowXCCL::tensor_register(const at::Tensor& tensor, bool owning) {
  TORCH_CHECK(tensor.defined(), "WindowXCCL: a valid tensor is required");
  checkDeviceAndThrow(tensor);
  TORCH_CHECK(!registered_, "WindowXCCL: double registration");
  TORCH_CHECK(tensor.is_contiguous(), "WindowXCCL: contiguous tensor required");
  auto* data = static_cast<char*>(tensor.data_ptr());
  // Rank-local, so a bad tensor fails before any collective.
  const auto [win, offset] = pg_->lookupSegmentWindow(data);
  TORCH_CHECK(win != nullptr, kAllocationError);
  c10::DeviceGuard device_guard(pg_->getDevice());

  size_t win_size = 0;
  TORCH_CHECK(
      !c10::mul_overflows(
          static_cast<size_t>(tensor.numel()),
          tensor.element_size(),
          &win_size),
      "WindowXCCL: tensor size overflows size_t");
  const auto peer_offsets =
      exchangePeerMetadata(offset, win_size, tensor.scalar_type());

  const auto rank = pg_->getRank();
  std::vector<char*> peer_ptrs(pg_->getSize(), nullptr);
  for (const auto r : c10::irange(pg_->getSize())) {
    if (r == rank) {
      peer_ptrs[r] = data;
      continue;
    }
    void* ptr = nullptr;
    const auto rc = pg_->getXcclApi()->getPeerDevicePointer(
        win, peer_offsets[r], static_cast<int>(r), &ptr);
    TORCH_CHECK(
        rc == onecclSuccess && ptr != nullptr,
        "WindowXCCL: oneCCL has no device mapping of rank ",
        r,
        "'s window (",
        pg_->getXcclApi()->getErrorString(rc),
        "); every rank must be on this node");
    peer_ptrs[r] = static_cast<char*>(ptr);
  }
  peer_ptrs_ = std::move(peer_ptrs);
  registered_ = true;
  if (owning) {
    buf_tensor_ = tensor;
  }
}

void WindowXCCL::tensor_deregister() {
  // Peer mappings live until the segment's oneCCL window is deregistered; the
  // barriers only keep ranks aligned so no peer still puts into this tensor.
  pg_->barrier()->wait();
  TORCH_CHECK(registered_, "WindowXCCL: double deregistration");
  registered_ = false;
  peer_ptrs_.clear();
  peer_win_sizes_.clear();
  peer_dtypes_.clear();
  buf_tensor_.reset();
  pg_->barrier()->wait();
}

c10::intrusive_ptr<::c10d::Work> WindowXCCL::put(
    const at::Tensor& tensor,
    int64_t dstRank,
    int64_t targetOffsetNelems,
    bool asyncOp,
    const ::c10d::PutOptions& opts) {
  checkWindowAndThrow();
  checkDeviceAndThrow(tensor);
  checkPeerRankAndThrow(dstRank);
  TORCH_CHECK(
      tensor.is_contiguous(), "WindowXCCL: source tensor must be contiguous");
  TORCH_CHECK(
      targetOffsetNelems >= 0,
      "WindowXCCL: target offset must be nonnegative, got ",
      targetOffsetNelems);

  const auto peer = static_cast<size_t>(dstRank);
  TORCH_CHECK(
      tensor.scalar_type() == peer_dtypes_[peer],
      "WindowXCCL: source dtype ",
      tensor.scalar_type(),
      " does not match destination window dtype ",
      peer_dtypes_[peer],
      " on rank ",
      dstRank);

  const size_t elem_size = tensor.element_size();
  size_t put_bytes = 0;
  size_t target_offset_bytes = 0;
  TORCH_CHECK(
      !c10::mul_overflows(
          static_cast<size_t>(tensor.numel()), elem_size, &put_bytes) &&
          !c10::mul_overflows(
              static_cast<size_t>(targetOffsetNelems),
              elem_size,
              &target_offset_bytes),
      "WindowXCCL: requested put size or target offset overflows size_t");
  TORCH_CHECK(
      target_offset_bytes <= peer_win_sizes_[peer] &&
          put_bytes <= peer_win_sizes_[peer] - target_offset_bytes,
      "WindowXCCL: requested size (",
      put_bytes,
      " bytes at offset ",
      target_offset_bytes,
      " bytes) exceeds the window size (",
      peer_win_sizes_[peer],
      " bytes)");
  // The copy could read any device tensor, but nccl2's ncclPutSignal needs
  // its source in a symmetric window, so this matches it. Rank-local, as
  // registration is collective.
  TORCH_CHECK(
      pg_->lookupSegmentWindow(tensor.const_data_ptr()).first != nullptr,
      "WindowXCCL: source tensor is not in a registered symmetric window; "
      "register it collectively before calling put");

  c10::DeviceGuard device_guard(pg_->getDevice());
  auto stream = pg_->getOperationStream(asyncOp);
  auto timeout = pg_->operationTimeout(opts.timeout);
  auto work = pg_->createWork(stream, timeout, tensor);
  work->recordStart("put", tensor);
  // The queue is in order, so the copy lands before the signal is raised.
  stream.queue().memcpy(
      peer_ptrs_[peer] + target_offset_bytes,
      tensor.const_data_ptr(),
      put_bytes);
  signals_->signal(
      static_cast<int>(dstRank), static_cast<size_t>(timeout.count()), stream);
  work->recordEnd();
  pg_->enqueueWork(work, stream);
  return work;
}

c10::intrusive_ptr<::c10d::Work> WindowXCCL::signalOp(
    const char* name,
    int64_t peerRank,
    bool asyncOp,
    std::chrono::milliseconds opt_timeout,
    void (WindowSignals::*op)(int, size_t, c10::xpu::XPUStream)) {
  checkWindowAndThrow();
  checkPeerRankAndThrow(peerRank);
  c10::DeviceGuard device_guard(pg_->getDevice());
  auto stream = pg_->getOperationStream(asyncOp);
  auto timeout = pg_->operationTimeout(opt_timeout);
  auto work = pg_->createWork(stream, timeout);
  work->recordStart(name);
  ((*signals_).*op)(
      static_cast<int>(peerRank), static_cast<size_t>(timeout.count()), stream);
  work->recordEnd();
  pg_->enqueueWork(work, stream);
  return work;
}

c10::intrusive_ptr<::c10d::Work> WindowXCCL::signal(
    int64_t peerRank,
    bool asyncOp,
    const ::c10d::SignalOptions& opts) {
  return signalOp(
      "signal", peerRank, asyncOp, opts.timeout, &WindowSignals::signal);
}

c10::intrusive_ptr<::c10d::Work> WindowXCCL::wait_signal(
    int64_t peerRank,
    bool asyncOp,
    const ::c10d::WaitSignalOptions& opts) {
  return signalOp(
      "wait_signal", peerRank, asyncOp, opts.timeout, &WindowSignals::wait);
}

at::Tensor WindowXCCL::map_remote_tensor(int64_t rank) {
  checkWindowAndThrow();
  checkPeerRankAndThrow(rank);
  if (rank == pg_->getRank() && buf_tensor_.has_value()) {
    return *buf_tensor_;
  }
  // Peers only exchange byte size and dtype, so the mapping is 1-D.
  const auto peer = static_cast<size_t>(rank);
  const auto numel = static_cast<int64_t>(
      peer_win_sizes_[peer] / c10::elementSize(peer_dtypes_[peer]));
  const auto& device = pg_->getDevice();
  return at::for_blob(peer_ptrs_[peer], {numel})
      .options(at::TensorOptions().dtype(peer_dtypes_[peer]).device(device))
      .target_device(device)
      .make_tensor();
}

::c10d::WindowAttr WindowXCCL::get_attr(int64_t peerRank) {
  checkWindowAndThrow();
  checkPeerRankAndThrow(peerRank);
  return ::c10d::WindowAttr{.access_type = ::c10d::WindowAccessType::UNIFIED};
}

void WindowXCCL::checkWindowAndThrow() const {
  TORCH_CHECK(
      registered_,
      "WindowXCCL: window not registered (call tensor_register first)");
}

void WindowXCCL::checkDeviceAndThrow(const at::Tensor& tensor) const {
  TORCH_CHECK(
      tensor.device() == pg_->getDevice(),
      "WindowXCCL: device mismatch: process group on device ",
      pg_->getDevice(),
      ", tensor on device ",
      tensor.device());
}

void WindowXCCL::checkPeerRankAndThrow(int64_t rank) const {
  TORCH_CHECK(
      rank >= 0 && rank < pg_->getSize(),
      "WindowXCCL: peer rank ",
      rank,
      " is outside [0, ",
      pg_->getSize(),
      ")");
}

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
