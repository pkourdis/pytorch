#ifdef USE_C10D_XCCL

#include <torch/csrc/distributed/c10d/xccl2/WindowXCCL.hpp>

#include <array>
#include <cstring>
#include <limits>

#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/util/irange.h>
#include <c10/util/safe_numerics.h>
#include <torch/csrc/distributed/c10d/xccl2/ProcessGroupXCCL.hpp>

namespace c10d::xccl2 {

namespace symm_mem = ::c10d::symmetric_memory;

WindowSignals::WindowSignals(ProcessGroupXCCL& pg) {
  const auto& group_name = pg.getGroupUid();
  buf_ = symm_mem::empty_strided_p2p(
      {1}, {1}, at::kByte, pg.getDevice(), group_name, std::nullopt);
  handle_ = symm_mem::rendezvous(buf_, group_name);
  TORCH_CHECK(handle_, "WindowXCCL: rendezvous of the signal buffer failed");
  const auto world_size = static_cast<size_t>(pg.getSize());
  num_channels_ =
      symm_mem::get_signal_pad_size() / sizeof(uint32_t) / world_size;
  TORCH_CHECK(
      num_channels_ > 0,
      "WindowXCCL: the symmetric-memory signal pad (",
      symm_mem::get_signal_pad_size(),
      " bytes) has no channel for ",
      world_size,
      " ranks");
  sent_.assign(world_size, 0);
  received_.assign(world_size, 0);
}

void WindowSignals::signal(int peer, size_t timeout_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  handle_->put_signal(
      peer, static_cast<int>(sent_[peer] % num_channels_), timeout_ms);
  ++sent_[peer];
}

void WindowSignals::wait(int peer, size_t timeout_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  handle_->wait_signal(
      peer, static_cast<int>(received_[peer] % num_channels_), timeout_ms);
  ++received_[peer];
}

WindowXCCL::WindowXCCL(
    c10::intrusive_ptr<ProcessGroupXCCL> pg,
    std::shared_ptr<WindowSignals> signals)
    : pg_(std::move(pg)), signals_(std::move(signals)) {
  TORCH_CHECK(pg_ && signals_, "WindowXCCL: null ProcessGroupXCCL");
}

void WindowXCCL::exchangePeerMetadata(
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
  peer_win_offsets_ = std::move(peer_offsets);
  peer_win_sizes_ = std::move(peer_sizes);
  peer_dtypes_ = std::move(peer_dtypes);
}

void WindowXCCL::tensor_register(const at::Tensor& tensor, bool owning) {
  TORCH_CHECK(tensor.defined(), "WindowXCCL: a valid tensor is required");
  checkDeviceAndThrow(tensor);
  TORCH_CHECK(handle_ == nullptr, "WindowXCCL: double registration");
  TORCH_CHECK(tensor.is_contiguous(), "WindowXCCL: contiguous tensor required");
  // Rank-local, so a bad tensor fails before the collective rendezvous.
  TORCH_CHECK(
      symm_mem::is_symm_mem_tensor(tensor),
      "WindowXCCL: the tensor must be allocated from the symmetric-memory "
      "MemPool, e.g. torch.xpu.MemPool("
      "torch.distributed._symmetric_memory.get_mempool_allocator(device))");
  c10::DeviceGuard device_guard(pg_->getDevice());

  // Collective. Every rank's buffer pointer is the base of its block, which
  // all ranks must have allocated with the same size.
  auto handle = symm_mem::rendezvous(tensor, pg_->getGroupUid());
  TORCH_CHECK(handle, "WindowXCCL: symmetric-memory rendezvous failed");
  const auto* base = static_cast<const char*>(
      handle->get_buffer_ptrs().at(handle->get_rank()));
  const auto offset = static_cast<size_t>(
      static_cast<const char*>(tensor.const_data_ptr()) - base);
  size_t win_size = 0;
  TORCH_CHECK(
      !c10::mul_overflows(
          static_cast<size_t>(tensor.numel()),
          tensor.element_size(),
          &win_size),
      "WindowXCCL: tensor size overflows size_t");
  exchangePeerMetadata(offset, win_size, tensor.scalar_type());
  handle_ = std::move(handle);
  if (owning) {
    buf_tensor_ = tensor;
  }
}

void WindowXCCL::tensor_deregister() {
  // The symmetric block's peer mappings live until the block is freed; the
  // barriers only keep ranks aligned so no peer still puts into this tensor.
  pg_->barrier()->wait();
  TORCH_CHECK(handle_ != nullptr, "WindowXCCL: double deregistration");
  handle_.reset();
  peer_win_offsets_.clear();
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
  size_t peer_offset = 0;
  TORCH_CHECK(
      !c10::add_overflows(
          peer_win_offsets_[peer], target_offset_bytes, &peer_offset),
      "WindowXCCL: target byte offset overflows size_t");

  c10::DeviceGuard device_guard(pg_->getDevice());
  auto stream = pg_->getOperationStream(asyncOp);
  c10::StreamGuard stream_guard(stream);
  auto timeout = pg_->operationTimeout(opts.timeout);
  auto work = pg_->createWork(stream, timeout, tensor);
  work->recordStart("put", tensor);
  auto* dst =
      static_cast<char*>(handle_->get_buffer_ptrs()[peer]) + peer_offset;
  // The queue is in order, so the copy lands before the signal is raised.
  stream.queue().memcpy(dst, tensor.const_data_ptr(), put_bytes);
  signals_->signal(
      static_cast<int>(dstRank), static_cast<size_t>(timeout.count()));
  work->recordEnd();
  pg_->enqueueWork(work, stream);
  return work;
}

c10::intrusive_ptr<::c10d::Work> WindowXCCL::signalOp(
    const char* name,
    int64_t peerRank,
    bool asyncOp,
    std::chrono::milliseconds opt_timeout,
    void (WindowSignals::*op)(int, size_t)) {
  checkWindowAndThrow();
  checkPeerRankAndThrow(peerRank);
  c10::DeviceGuard device_guard(pg_->getDevice());
  auto stream = pg_->getOperationStream(asyncOp);
  c10::StreamGuard stream_guard(stream);
  auto timeout = pg_->operationTimeout(opt_timeout);
  auto work = pg_->createWork(stream, timeout);
  work->recordStart(name);
  ((*signals_).*op)(
      static_cast<int>(peerRank), static_cast<size_t>(timeout.count()));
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
  auto* ptr = static_cast<char*>(handle_->get_buffer_ptrs()[peer]) +
      peer_win_offsets_[peer];
  const auto numel = static_cast<int64_t>(
      peer_win_sizes_[peer] / c10::elementSize(peer_dtypes_[peer]));
  const auto& device = pg_->getDevice();
  return at::for_blob(ptr, {numel})
      .options(at::TensorOptions().dtype(peer_dtypes_[peer]).device(device))
      .target_device(device)
      // Keeps the peer mappings alive with the tensor.
      .deleter([handle = handle_](void* /*unused*/) {})
      .make_tensor();
}

::c10d::WindowAttr WindowXCCL::get_attr(int64_t peerRank) {
  checkWindowAndThrow();
  checkPeerRankAndThrow(peerRank);
  return ::c10d::WindowAttr{.access_type = ::c10d::WindowAccessType::UNIFIED};
}

void WindowXCCL::checkWindowAndThrow() const {
  TORCH_CHECK(
      handle_ != nullptr,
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
