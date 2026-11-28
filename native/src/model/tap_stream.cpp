#include "model/tap_stream.h"

#include "core/device.h"
#include "model/model_data.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ingine::model {
namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;  // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;  // "ITOK"
constexpr std::size_t kPayloadBytes = std::size_t(NUM_TAPS) * std::size_t(HIDDEN) * 2;
constexpr std::size_t kPacketBytes = sizeof(TapHeaderV1) + kPayloadBytes;

std::uint64_t now_us() noexcept {
  const auto dt = std::chrono::steady_clock::now().time_since_epoch();
  return std::uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(dt).count());
}

}  // namespace

TapStreamer::TapStreamer(std::string socket_path) : path_(std::move(socket_path)) {
  if (path_.empty()) throw std::invalid_argument("TapStreamer: empty socket path");
  if (path_.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::invalid_argument("TapStreamer: socket path exceeds sun_path limit");
  }
  fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd_ < 0) throw std::runtime_error("TapStreamer: socket() failed");
  const int sndbuf = 1 << 20;  // 1 MiB so rapid decode bursts never block
  (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

  CUDA_CHECK(cudaHostAlloc(&host_packet_, kPacketBytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ready_event_, cudaEventDisableTiming));
}

TapStreamer::~TapStreamer() {
  if (copy_stream_) {
    (void)cudaStreamSynchronize(copy_stream_);
    (void)cudaStreamDestroy(copy_stream_);
  }
  if (ready_event_) (void)cudaEventDestroy(ready_event_);
  if (host_packet_) (void)cudaFreeHost(host_packet_);
  if (fd_ >= 0) ::close(fd_);
}

void TapStreamer::emit_device(const void* taps_dev, int row, cudaStream_t producer_stream, TapPhase phase,
                              std::int32_t token_id, std::int32_t pos, std::uint16_t spec_accepted,
                              std::uint16_t spec_width) noexcept {
  if (!taps_dev || row < 0 || !host_packet_) return;
  const auto* src = static_cast<const std::uint8_t*>(taps_dev) + std::size_t(row) * kPayloadBytes;
  auto* dst = static_cast<std::uint8_t*>(host_packet_) + sizeof(TapHeaderV1);

  if (producer_stream) {
    if (cudaEventRecord(ready_event_, producer_stream) != cudaSuccess) return;
    if (cudaStreamWaitEvent(copy_stream_, ready_event_, 0) != cudaSuccess) return;
  }
  if (cudaMemcpyAsync(dst, src, kPayloadBytes, cudaMemcpyDeviceToHost, copy_stream_) != cudaSuccess) return;
  if (cudaStreamSynchronize(copy_stream_) != cudaSuccess) return;

  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_taps = static_cast<std::uint16_t>(NUM_TAPS);
  hdr.hidden_dim = static_cast<std::uint16_t>(HIDDEN);
  hdr.seq = ++seq_;
  hdr.token_id = token_id;
  hdr.pos = pos;
  hdr.spec_accepted = spec_accepted;
  hdr.spec_width = spec_width;
  hdr.reserved = 0;
  hdr.timestamp_us = now_us();
  std::memcpy(host_packet_, &hdr, sizeof(hdr));
  send_bytes(host_packet_, kPacketBytes);
}

void TapStreamer::emit_idle(std::int32_t pos) noexcept {
  TapHeaderV1 hdr{};
  hdr.magic = kTapMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(TapPhase::Idle);
  hdr.num_taps = 0;
  hdr.hidden_dim = 0;
  hdr.seq = ++seq_;
  hdr.token_id = -1;
  hdr.pos = pos;
  hdr.spec_accepted = 0;
  hdr.spec_width = 0;
  hdr.reserved = 0;
  hdr.timestamp_us = now_us();
  send_bytes(&hdr, sizeof(hdr));
}

void TapStreamer::emit_tokens(TapPhase phase, std::int32_t pos, std::span<const std::int32_t> tokens) noexcept {
  if (fd_ < 0 || tokens.empty()) return;
  constexpr std::size_t kMaxChunk = 128;
  const std::size_t count = tokens.size() > kMaxChunk ? kMaxChunk : tokens.size();
  alignas(8) std::uint8_t buf[sizeof(TapTokenHeaderV1) + kMaxChunk * sizeof(std::int32_t)];
  TapTokenHeaderV1 hdr{};
  hdr.magic = kTokMagic;
  hdr.version = 1;
  hdr.phase = static_cast<std::uint16_t>(phase);
  hdr.num_tokens = static_cast<std::uint16_t>(count);
  hdr.reserved = 0;
  hdr.pos = pos;
  hdr.timestamp_us = now_us();
  std::memcpy(buf, &hdr, sizeof(hdr));
  std::memcpy(buf + sizeof(hdr), tokens.data(), count * sizeof(std::int32_t));
  send_bytes(buf, sizeof(hdr) + count * sizeof(std::int32_t));
}

void TapStreamer::send_bytes(const void* buf, std::size_t len) noexcept {
  if (fd_ < 0) return;
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path_.data(), path_.size());
  const auto addr_len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path_.size() + 1);
  // Best-effort non-blocking datagram: silently drop if no listener is bound or queue is full.
  (void)::sendto(fd_, buf, len, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&addr), addr_len);
}

}  // namespace ingine::model
