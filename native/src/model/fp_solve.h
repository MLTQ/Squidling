// Native CUDA Closed-Form Null-Space Cholesky Solver (FP-Solve & Null-Space Context Distillation).
//
// Solves per matrix (100% zero-backprop, cuBLAS + cuSOLVER on GPU):
//   min_{dW} (1/N_e) ||X_edit dW^T - dY||_F^2 + (lam_keep/N_k) ||X_keep dW^T||_F^2 + lam2 ||dW||_F^2
// via exact Cholesky factorization:
//   (G_edit + lam_keep * G_keep + lam2 * I) @ dW^T = X_edit^T dY / N_e.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>

namespace ingine::model {

// Reusable GPU accumulator and Cholesky solver for one linear matrix [D_out, D_in].
class NullspaceRidgeSolver {
 public:
  NullspaceRidgeSolver();
  ~NullspaceRidgeSolver();
  NullspaceRidgeSolver(const NullspaceRidgeSolver&) = delete;
  NullspaceRidgeSolver& operator=(const NullspaceRidgeSolver&) = delete;

  // Resets accumulators G_edit [d_in, d_in], G_keep [d_in, d_in], and B [d_in, d_out] to zero.
  void reset(int d_in, int d_out, cudaStream_t stream);

  // Accumulates G_keep += X^T X for `n_rows` rows (subsampled by `stride` if > 1).
  // x_dev is device BF16 (x_f32=false) or FP32 (x_f32=true) of shape [T, d_in].
  void add_keep(const void* x_dev, bool x_f32, int T, int row_start, int row_stride, cudaStream_t stream);

  // Accumulates G_edit += X^T X and B += X^T (Y_target - Y_cur) for rows [row_start, T) step `row_stride`.
  // y_target_host is host FP32 [n_sel, d_out] matching those exact selected rows.
  void add_edit(const void* x_dev, bool x_f32, const void* y_cur_dev, bool y_f32, const float* y_target_host,
                int T, int row_start, int row_stride, cudaStream_t stream);

  // Solves (G_edit/N_e + lam_keep * G_keep/N_k + lam2 * I) @ dW^T = B/N_e on GPU.
  // Returns device pointer to solved `dW` in row-major FP32 [d_out, d_in] (valid until next reset/solve).
  // Returns nullptr if n_edit == 0 or non-finite.
  const float* solve(float lam_keep, float ridge_frac, cudaStream_t stream);

  int n_edit() const;
  int n_keep() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Copies selected rows [row_start, T) step `row_stride` of device BF16 or FP32 [T, cols] into host FP32.
void capture_rows_to_host(const void* dev, bool is_f32, int T, int cols, int row_start, int row_stride,
                          float* host_out, cudaStream_t stream);

}  // namespace ingine::model
