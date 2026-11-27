// Native CUDA Closed-Form Null-Space Cholesky Solver (cuBLAS + cuSOLVER).
#include "model/fp_solve.h"

#include "core/arena.h"
#include "core/device.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace ingine::model {
namespace {

#define CUBLAS_CHECK(call)                                                                                       \
  do {                                                                                                           \
    cublasStatus_t st_ = (call);                                                                                 \
    if (st_ != CUBLAS_STATUS_SUCCESS)                                                                            \
      throw std::runtime_error(std::string("cuBLAS failed: status ") + std::to_string(int(st_)) + " at " #call); \
  } while (0)

#define CUSOLVER_CHECK(call)                                                                                        \
  do {                                                                                                              \
    cusolverStatus_t st_ = (call);                                                                                  \
    if (st_ != CUSOLVER_STATUS_SUCCESS)                                                                             \
      throw std::runtime_error(std::string("cuSOLVER failed: status ") + std::to_string(int(st_)) + " at " #call);  \
  } while (0)

unsigned grid_of(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }

__global__ void gather_rows_f32_kernel(const void* __restrict__ src, bool is_f32, int n_sel, int cols, int row_start,
                                       int row_stride, float* __restrict__ dst) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(n_sel) * cols;
  if (i >= n) return;
  const int r = static_cast<int>(i / cols);
  const int c = static_cast<int>(i - std::size_t(r) * cols);
  const int src_r = row_start + r * row_stride;
  const std::size_t sidx = std::size_t(src_r) * cols + c;
  dst[i] = is_f32 ? static_cast<const float*>(src)[sidx]
                  : __bfloat162float(static_cast<const __nv_bfloat16*>(src)[sidx]);
}

__global__ void sub_diff_kernel(const float* __restrict__ y_tgt, const float* __restrict__ y_cur,
                                float* __restrict__ dy, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dy[i] = y_tgt[i] - y_cur[i];
}

__global__ void trace_diag_kernel(const float* __restrict__ G, int D, float inv_ne, float* __restrict__ out_sum) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (i < D) ? G[std::size_t(i) * D + i] * inv_ne : 0.f;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(out_sum, v);
}

__global__ void form_ridge_system_kernel(const float* __restrict__ G_edit, const float* __restrict__ G_keep,
                                         float* __restrict__ A, int D, float inv_ne, float keep_scale, float lam2) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(D) * D;
  if (i >= n) return;
  const int r = static_cast<int>(i / D);
  const int c = static_cast<int>(i - std::size_t(r) * D);
  float v = G_edit[i] * inv_ne;
  if (keep_scale > 0.f) v += keep_scale * G_keep[i];
  if (r == c) v += lam2;
  A[i] = v;
}

__global__ void scale_buf_kernel(float* __restrict__ buf, float s, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) buf[i] *= s;
}

int count_selected(int T, int row_start, int row_stride) {
  if (row_start >= T || row_stride <= 0) return 0;
  return (T - 1 - row_start) / row_stride + 1;
}

}  // namespace

struct NullspaceRidgeSolver::Impl {
  cublasHandle_t cublas = nullptr;
  cusolverDnHandle_t cusolver = nullptr;
  int d_in = 0, d_out = 0;
  int n_edit = 0, n_keep = 0;
  DeviceBuffer G_edit, G_keep, A, B;
  DeviceBuffer x_tmp, y_cur_tmp, y_tgt_tmp;
  DeviceBuffer trace_buf, dev_info, work;

  Impl() {
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUSOLVER_CHECK(cusolverDnCreate(&cusolver));
    trace_buf = DeviceBuffer(sizeof(float));
    dev_info = DeviceBuffer(sizeof(int));
  }
  ~Impl() {
    if (cusolver) cusolverDnDestroy(cusolver);
    if (cublas) cublasDestroy(cublas);
  }

  void ensure(DeviceBuffer& b, std::size_t bytes) {
    if (b.bytes < bytes) b = DeviceBuffer(bytes);
  }
};

NullspaceRidgeSolver::NullspaceRidgeSolver() : impl_(std::make_unique<Impl>()) {}
NullspaceRidgeSolver::~NullspaceRidgeSolver() = default;

int NullspaceRidgeSolver::n_edit() const { return impl_->n_edit; }
int NullspaceRidgeSolver::n_keep() const { return impl_->n_keep; }

void NullspaceRidgeSolver::reset(int d_in, int d_out, cudaStream_t stream) {
  impl_->d_in = d_in;
  impl_->d_out = d_out;
  impl_->n_edit = 0;
  impl_->n_keep = 0;
  const std::size_t gg_bytes = std::size_t(d_in) * d_in * sizeof(float);
  const std::size_t b_bytes = std::size_t(d_in) * d_out * sizeof(float);
  impl_->ensure(impl_->G_edit, gg_bytes);
  impl_->ensure(impl_->G_keep, gg_bytes);
  impl_->ensure(impl_->A, gg_bytes);
  impl_->ensure(impl_->B, b_bytes);
  CUDA_CHECK(cudaMemsetAsync(impl_->G_edit.p, 0, gg_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(impl_->G_keep.p, 0, gg_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(impl_->B.p, 0, b_bytes, stream));
}

void NullspaceRidgeSolver::add_keep(const void* x_dev, bool x_f32, int T, int row_start, int row_stride,
                                    cudaStream_t stream) {
  const int n_sel = count_selected(T, row_start, row_stride);
  if (n_sel <= 0) return;
  const int D = impl_->d_in;
  const std::size_t xn = std::size_t(n_sel) * D;
  impl_->ensure(impl_->x_tmp, xn * sizeof(float));
  gather_rows_f32_kernel<<<grid_of(xn), 256, 0, stream>>>(x_dev, x_f32, n_sel, D, row_start, row_stride,
                                                          static_cast<float*>(impl_->x_tmp.p));
  CUBLAS_CHECK(cublasSetStream(impl_->cublas, stream));
  const float one = 1.0f;
  // Row-major X [n_sel, D] == col-major [D, n_sel] -> X_cm @ X_cm^T = X^T X [D, D]
  CUBLAS_CHECK(cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, D, n_sel, &one,
                           static_cast<const float*>(impl_->x_tmp.p), D, static_cast<const float*>(impl_->x_tmp.p), D,
                           &one, static_cast<float*>(impl_->G_keep.p), D));
  impl_->n_keep += n_sel;
}

void NullspaceRidgeSolver::add_edit(const void* x_dev, bool x_f32, const void* y_cur_dev, bool y_f32,
                                    const float* y_target_host, int T, int row_start, int row_stride,
                                    cudaStream_t stream) {
  const int n_sel = count_selected(T, row_start, row_stride);
  if (n_sel <= 0) return;
  const int Din = impl_->d_in;
  const int Dout = impl_->d_out;
  const std::size_t xn = std::size_t(n_sel) * Din;
  const std::size_t yn = std::size_t(n_sel) * Dout;
  impl_->ensure(impl_->x_tmp, xn * sizeof(float));
  impl_->ensure(impl_->y_cur_tmp, yn * sizeof(float));
  impl_->ensure(impl_->y_tgt_tmp, yn * sizeof(float));

  gather_rows_f32_kernel<<<grid_of(xn), 256, 0, stream>>>(x_dev, x_f32, n_sel, Din, row_start, row_stride,
                                                          static_cast<float*>(impl_->x_tmp.p));
  gather_rows_f32_kernel<<<grid_of(yn), 256, 0, stream>>>(y_cur_dev, y_f32, n_sel, Dout, row_start, row_stride,
                                                          static_cast<float*>(impl_->y_cur_tmp.p));
  CUDA_CHECK(cudaMemcpyAsync(impl_->y_tgt_tmp.p, y_target_host, yn * sizeof(float), cudaMemcpyHostToDevice, stream));
  sub_diff_kernel<<<grid_of(yn), 256, 0, stream>>>(static_cast<const float*>(impl_->y_tgt_tmp.p),
                                                   static_cast<const float*>(impl_->y_cur_tmp.p),
                                                   static_cast<float*>(impl_->y_tgt_tmp.p), yn);

  CUBLAS_CHECK(cublasSetStream(impl_->cublas, stream));
  const float one = 1.0f;
  // G_edit += X^T X
  CUBLAS_CHECK(cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_T, Din, Din, n_sel, &one,
                           static_cast<const float*>(impl_->x_tmp.p), Din, static_cast<const float*>(impl_->x_tmp.p),
                           Din, &one, static_cast<float*>(impl_->G_edit.p), Din));
  // B_cm [Din, Dout] += X_cm [Din, n_sel] @ dY_cm^T [n_sel, Dout]
  CUBLAS_CHECK(cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_T, Din, Dout, n_sel, &one,
                           static_cast<const float*>(impl_->x_tmp.p), Din,
                           static_cast<const float*>(impl_->y_tgt_tmp.p), Dout, &one,
                           static_cast<float*>(impl_->B.p), Din));
  impl_->n_edit += n_sel;
}

const float* NullspaceRidgeSolver::solve(float lam_keep, float ridge_frac, cudaStream_t stream) {
  if (impl_->n_edit <= 0) return nullptr;
  const int Din = impl_->d_in;
  const int Dout = impl_->d_out;
  const float inv_ne = 1.0f / float(impl_->n_edit);
  const float keep_scale = (impl_->n_keep > 0 && lam_keep > 0.f) ? (lam_keep / float(impl_->n_keep)) : 0.f;

  // Compute tr(G_edit / N_e) / D_in for scale-invariant ridge regularization
  CUDA_CHECK(cudaMemsetAsync(impl_->trace_buf.p, 0, sizeof(float), stream));
  trace_diag_kernel<<<grid_of(Din), 256, 0, stream>>>(static_cast<const float*>(impl_->G_edit.p), Din, inv_ne,
                                                      static_cast<float*>(impl_->trace_buf.p));
  float tr = 0.f;
  CUDA_CHECK(cudaMemcpyAsync(&tr, impl_->trace_buf.p, sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const float tr_scale = tr / float(std::max(1, Din));
  const float lam2 = std::max(ridge_frac * tr_scale, 1e-4f);

  const std::size_t gg_n = std::size_t(Din) * Din;
  form_ridge_system_kernel<<<grid_of(gg_n), 256, 0, stream>>>(
      static_cast<const float*>(impl_->G_edit.p), static_cast<const float*>(impl_->G_keep.p),
      static_cast<float*>(impl_->A.p), Din, inv_ne, keep_scale, lam2);
  scale_buf_kernel<<<grid_of(std::size_t(Din) * Dout), 256, 0, stream>>>(static_cast<float*>(impl_->B.p), inv_ne,
                                                                         std::size_t(Din) * Dout);

  // Cholesky factorization A = L L^T and solve A @ Sol_cm = B_cm (Sol_cm col-major [Din, Dout] == row-major dW [Dout, Din])
  CUSOLVER_CHECK(cusolverDnSetStream(impl_->cusolver, stream));
  int lwork = 0;
  CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(impl_->cusolver, CUBLAS_FILL_MODE_LOWER, Din,
                                             static_cast<float*>(impl_->A.p), Din, &lwork));
  impl_->ensure(impl_->work, std::size_t(std::max(1, lwork)) * sizeof(float));
  CUSOLVER_CHECK(cusolverDnSpotrf(impl_->cusolver, CUBLAS_FILL_MODE_LOWER, Din, static_cast<float*>(impl_->A.p), Din,
                                  static_cast<float*>(impl_->work.p), lwork, static_cast<int*>(impl_->dev_info.p)));
  int info = 0;
  CUDA_CHECK(cudaMemcpyAsync(&info, impl_->dev_info.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (info != 0) {
    std::fprintf(stderr, "[fp-solve] warning: Cholesky failed (info=%d) for Din=%d Dout=%d; skipping matrix\n", info,
                 Din, Dout);
    return nullptr;
  }
  CUSOLVER_CHECK(cusolverDnSpotrs(impl_->cusolver, CUBLAS_FILL_MODE_LOWER, Din, Dout, static_cast<float*>(impl_->A.p),
                                  Din, static_cast<float*>(impl_->B.p), Din, static_cast<int*>(impl_->dev_info.p)));
  CUDA_CHECK(cudaMemcpyAsync(&info, impl_->dev_info.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (info != 0) return nullptr;
  return static_cast<const float*>(impl_->B.p);
}

void capture_rows_to_host(const void* dev, bool is_f32, int T, int cols, int row_start, int row_stride,
                          float* host_out, cudaStream_t stream) {
  const int n_sel = count_selected(T, row_start, row_stride);
  if (n_sel <= 0) return;
  const std::size_t n = std::size_t(n_sel) * cols;
  DeviceBuffer tmp(n * sizeof(float));
  gather_rows_f32_kernel<<<grid_of(n), 256, 0, stream>>>(dev, is_f32, n_sel, cols, row_start, row_stride,
                                                         static_cast<float*>(tmp.p));
  CUDA_CHECK(cudaMemcpyAsync(host_out, tmp.p, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace ingine::model
