// kernel.cu — Graph/recurrent CUDA DLL v2.3.0
// FIX SUMMARY: P01, P02, P03, P04/P12, P05, P06, P07, P08, P09, P10, P11, P13, P14
// Pure LSTM implementation with CUDA acceleration
// Features: Async training, Dropout, Multi-layer, Persistent buffers, Progress
// Build as: Dynamic Library (.dll)
// ============================================================================
//
// cuBLAS LAYOUT CONVENTION (applies to entire codebase):
// ======================================================
// All matrices are stored COLUMN-MAJOR (cuBLAS native).
//   "W is [M x N]" means M rows, N columns, element (i,j) at W[i + j*M].
//   Leading dimension (lda) = M = number of rows.
//
// LSTM weight W: [concat_dim x gate_dim] col-major, lda = concat_dim
//   concat_dim = input_size + hidden_size
//   gate_dim   = 4 * hidden_size
//
//   Forward:  gates = W^T * hx   → sgemm(OP_T, OP_N, gate_dim, batch, concat_dim, W, concat_dim, hx, concat_dim, gates, gate_dim)
//   Backward: dW   += hx * dg^T  → sgemm(OP_N, OP_T, concat_dim, gate_dim, batch, hx, concat_dim, dg, gate_dim, dW, concat_dim)
//             dhx   = W  * dg    → sgemm(OP_N, OP_N, concat_dim, batch, gate_dim, W, concat_dim, dg, gate_dim, dhx, concat_dim)
//
// Output W_out: [in_dim x out_dim] col-major, lda = in_dim
//   Forward:  Y  = W^T * h      → sgemm(OP_T, OP_N, out_dim, batch, in_dim, W, in_dim, h, in_dim, Y, out_dim)
//   Backward: dW = h * dY^T     → sgemm(OP_N, OP_T, in_dim, out_dim, batch, h, in_dim, dY, out_dim, dW, in_dim)
//             dh = W * dY       → sgemm(OP_N, OP_N, in_dim, batch, out_dim, W, in_dim, dY, out_dim, dh, in_dim)
// ============================================================================

#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>
#include <device_launch_parameters.h>

#include <vector>
#include <memory>
#include <cmath>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <atomic>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <utility>
#include <random>
#include <numeric>
#include <thread>
#include <limits>
#include <chrono>
#include <locale>
#include "include/model_validation.h"
#include "include/checkpoint.h"
#define DN_BUILDING_LIBRARY
#include "include/MQL5GPULibrary.h"

#pragma comment(lib, "cudart.lib")
#pragma comment(lib, "cublas.lib")
#pragma comment(lib, "curand.lib")

typedef int MQL_BOOL;
#define MQL_TRUE  1
#define MQL_FALSE 0

#define DLL_EXPORT extern "C" __declspec(dllexport)
#define DLL_CALL   __stdcall

enum TrainingState : int {
    TS_IDLE = 0,
    TS_TRAINING = 1,
    TS_COMPLETED = 2,
    TS_ERROR = -1
};

// ============================================================================
// Error handling
// ============================================================================
static std::atomic<int>       g_last_cuda{ 0 };
static std::atomic<int>       g_last_cublas{ 0 };
static std::atomic<int>       g_last_curand{ 0 };
static std::mutex             g_err_mtx;
static std::wstring           g_last_err_w;
static std::atomic<long long> g_mem_usage{ 0 };

static void SetError(const wchar_t* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_err_mtx);
    wchar_t buf[1024];
    va_list ap; va_start(ap, fmt);
    _vsnwprintf_s(buf, _countof(buf), _TRUNCATE, fmt, ap);
    va_end(ap);
    g_last_err_w = buf;
}

#define CUDA_CHECK_RET(x) do{                                         \
    cudaError_t e=(x);                                                \
    if(e!=cudaSuccess){                                               \
        g_last_cuda.store((int)e);                                    \
        SetError(L"[CUDA] %S @ %S:%d", cudaGetErrorString(e),        \
                 __FILE__, __LINE__);                                 \
        return MQL_FALSE;                                             \
    }                                                                 \
}while(0)

#define CUDA_CHECK_KERNEL_RET() do{                                   \
    cudaError_t e = cudaGetLastError();                               \
    if(e!=cudaSuccess){                                               \
        g_last_cuda.store((int)e);                                    \
        SetError(L"[CUDA LAUNCH] %S", cudaGetErrorString(e));        \
        return MQL_FALSE;                                             \
    }                                                                 \
}while(0)

#define CUDA_CHECK_MSE(x) do { \
    cudaError_t error = (x); \
    if (error != cudaSuccess) { \
        SetError(L"Loss evaluation CUDA error: %S", cudaGetErrorString(error)); \
        return -1.0; \
    } \
} while (0)

#define CUDA_CHECK_VOID(x) do{                                        \
    cudaError_t e=(x);                                                \
    if(e!=cudaSuccess){                                               \
        g_last_cuda.store((int)e);                                    \
        SetError(L"[CUDA VOID] %S", cudaGetErrorString(e));          \
    }                                                                 \
}while(0)

#define CUBLAS_CHECK_RET(x) do{                                       \
    cublasStatus_t s=(x);                                             \
    if(s!=CUBLAS_STATUS_SUCCESS){                                     \
        g_last_cublas.store((int)s);                                  \
        SetError(L"[CUBLAS] Status %d @ %S:%d", (int)s,              \
                 __FILE__, __LINE__);                                 \
        return MQL_FALSE;                                             \
    }                                                                 \
}while(0)

#define CURAND_CHECK_RET(x) do{                                       \
    curandStatus_t s=(x);                                             \
    if(s!=CURAND_STATUS_SUCCESS){                                     \
        g_last_curand.store((int)s);                                  \
        SetError(L"[CURAND] Status %d @ %S:%d", (int)s,              \
                 __FILE__, __LINE__);                                 \
        return MQL_FALSE;                                             \
    }                                                                 \
}while(0)

// ============================================================================
// GPUMemory RAII
// ============================================================================
template<typename T>
struct GPUMemory {
    T* ptr = nullptr;
    size_t count = 0;
    size_t capacity = 0;

    GPUMemory() = default;
    ~GPUMemory() { free(); }
    GPUMemory(const GPUMemory&) = delete;
    GPUMemory& operator=(const GPUMemory&) = delete;

    GPUMemory(GPUMemory&& o) noexcept
        : ptr(o.ptr), count(o.count), capacity(o.capacity)
    {
        o.ptr = nullptr; o.count = 0; o.capacity = 0;
    }

    GPUMemory& operator=(GPUMemory&& o) noexcept {
        if (this != &o) {
            free();
            ptr = o.ptr; count = o.count; capacity = o.capacity;
            o.ptr = nullptr; o.count = 0; o.capacity = 0;
        }
        return *this;
    }

    MQL_BOOL alloc(size_t n) {
        if (n == 0) { free(); return MQL_TRUE; }
        if (n <= capacity) { count = n; return MQL_TRUE; }
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            SetError(L"GPU allocation size overflow");
            return MQL_FALSE;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            g_last_cuda.store((int)e);
            SetError(L"OOM %llu bytes", (unsigned long long)(n * sizeof(T)));
            return MQL_FALSE;
        }
        free();
        ptr = (T*)p;
        capacity = n;
        count = n;
        g_mem_usage.fetch_add((long long)(n * sizeof(T)));
        return MQL_TRUE;
    }

    MQL_BOOL zero() {
        if (!ptr || count == 0) return MQL_TRUE;
        CUDA_CHECK_RET(cudaMemset(ptr, 0, count * sizeof(T)));
        return MQL_TRUE;
    }

    MQL_BOOL zeroAsync(cudaStream_t s) {
        if (!ptr || count == 0) return MQL_TRUE;
        CUDA_CHECK_RET(cudaMemsetAsync(ptr, 0, count * sizeof(T), s));
        return MQL_TRUE;
    }

    void free() {
        if (ptr) {
            CUDA_CHECK_VOID(cudaFree(ptr));
            g_mem_usage.fetch_sub((long long)(capacity * sizeof(T)));
            ptr = nullptr;
        }
        count = 0; capacity = 0;
    }

    size_t bytes() const { return count * sizeof(T); }
};

// ============================================================================
// GPUContext — per-thread CUDA handle set (RAII)
// ============================================================================
struct GPUContext {
    cudaStream_t      stream = nullptr;
    cublasHandle_t    blas = nullptr;
    curandGenerator_t curand_gen = nullptr;
    bool              ok = false;

    GPUContext() = default;
    GPUContext(const GPUContext&) = delete;
    GPUContext& operator=(const GPUContext&) = delete;
    ~GPUContext() { Destroy(); }

    MQL_BOOL Init(int device = 0) {
        ok = false;
        if (cudaSetDevice(device) != cudaSuccess) {
            SetError(L"[GPUContext] cudaSetDevice(%d) failed", device);
            return MQL_FALSE;
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            SetError(L"[GPUContext] cudaStreamCreate failed");
            return MQL_FALSE;
        }
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
            cudaStreamDestroy(stream); stream = nullptr;
            SetError(L"[GPUContext] cublasCreate failed");
            return MQL_FALSE;
        }
        CUBLAS_CHECK_RET(cublasSetStream(blas, stream));
        if (curandCreateGenerator(&curand_gen, CURAND_RNG_PSEUDO_DEFAULT) != CURAND_STATUS_SUCCESS) {
            cublasDestroy(blas); blas = nullptr;
            cudaStreamDestroy(stream); stream = nullptr;
            SetError(L"[GPUContext] curandCreateGenerator failed");
            return MQL_FALSE;
        }
        CURAND_CHECK_RET(curandSetPseudoRandomGeneratorSeed(curand_gen,
            (unsigned long long)std::random_device{}()));
        CURAND_CHECK_RET(curandSetStream(curand_gen, stream));
        ok = true;
        return MQL_TRUE;
    }

    void Destroy() {
        if (curand_gen) { curandDestroyGenerator(curand_gen); curand_gen = nullptr; }
        if (blas) { cublasDestroy(blas);                blas = nullptr; }
        if (stream) { cudaStreamDestroy(stream);          stream = nullptr; }
        ok = false;
    }
};

// ============================================================================
// Utilities
// ============================================================================
static inline size_t RoundUpEven(size_t n) {
    return (n + 1) & ~(size_t)1;
}

static inline unsigned toU32(size_t v) {
    return (unsigned)std::min(v, (size_t)std::numeric_limits<unsigned>::max());
}

// ============================================================================
// Training Progress Structure (lock-free readable from MQL5)
// ============================================================================
struct TrainingProgress {
    std::atomic<int>       current_epoch{ 0 };
    std::atomic<int>       total_epochs{ 0 };
    std::atomic<int>       current_minibatch{ 0 };
    std::atomic<int>       total_minibatches{ 0 };
    std::atomic<float>     current_lr{ 0.0f };
    std::atomic<float>     last_mse{ 0.0f };
    std::atomic<float>     best_mse{ std::numeric_limits<float>::max() };
    std::atomic<float>     grad_norm{ 0.0f };
    std::atomic<int>       total_steps{ 0 };
    std::atomic<float>     progress_pct{ 0.0f };   // 0.0 — 100.0
    std::atomic<long long> elapsed_ms{ 0 };
    std::atomic<long long> eta_ms{ 0 };
    std::atomic<long long> start_time_ms{ 0 };

    void Reset() {
        current_epoch.store(0);
        total_epochs.store(0);
        current_minibatch.store(0);
        total_minibatches.store(0);
        current_lr.store(0.0f);
        last_mse.store(0.0f);
        best_mse.store(std::numeric_limits<float>::max());
        grad_norm.store(0.0f);
        total_steps.store(0);
        progress_pct.store(0.0f);
        elapsed_ms.store(0);
        eta_ms.store(0);
        start_time_ms.store(0);
    }

    void UpdateTiming() {
        auto now = std::chrono::steady_clock::now().time_since_epoch();
        long long now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
        long long start = start_time_ms.load();
        if (start > 0) {
            long long el = now_ms - start;
            elapsed_ms.store(el);
            float pct = progress_pct.load();
            if (pct > 0.1f && pct < 100.0f) {
                long long total_estimated = (long long)((double)el / (pct / 100.0));
                eta_ms.store(std::max(0LL, total_estimated - el));
            }
        }
    }
};

// ============================================================================
// Warp reduction helpers
// ============================================================================
__device__ __forceinline__ float warpReduceSumFloat(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

// ============================================================================
// CUDA kernels
// ============================================================================
__global__ void kCopyD2F_vec4(int n, const double* __restrict__ in,
    float* __restrict__ out)
{
    // FIX P04/P12: vec4 kernel now uses grid-stride loop (no hard coverage cap)
    for (int tid = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
         tid < n;
         tid += (gridDim.x * blockDim.x * 4))
    {
        if (tid + 3 < n) {
            float4 v;
            v.x = (float)in[tid];
            v.y = (float)in[tid + 1];
            v.z = (float)in[tid + 2];
            v.w = (float)in[tid + 3];
            *reinterpret_cast<float4*>(out + tid) = v;
        }
        else {
            out[tid] = (float)in[tid];
            if (tid + 1 < n) out[tid + 1] = (float)in[tid + 1];
            if (tid + 2 < n) out[tid + 2] = (float)in[tid + 2];
        }
    }
}

__global__ void kCopyF2D_vec4(int n, const float* __restrict__ in,
    double* __restrict__ out)
{
    // FIX P04: vec4 kernel now uses grid-stride loop
    for (int tid = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
         tid < n;
         tid += (gridDim.x * blockDim.x * 4))
    {
        if (tid + 3 < n) {
            float4 v = *reinterpret_cast<const float4*>(in + tid);
            out[tid] = (double)v.x;
            out[tid + 1] = (double)v.y;
            out[tid + 2] = (double)v.z;
            out[tid + 3] = (double)v.w;
        }
        else {
            out[tid] = (double)in[tid];
            if (tid + 1 < n) out[tid + 1] = (double)in[tid + 1];
            if (tid + 2 < n) out[tid + 2] = (double)in[tid + 2];
        }
    }
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void kLSTMGatesForward(
    int hidden_size, int batch,
    const float* __restrict__ gates_raw,
    const float* __restrict__ c_prev,
    float* __restrict__ c_new,
    float* __restrict__ h_new,
    float* __restrict__ f_cache,
    float* __restrict__ i_cache,
    float* __restrict__ g_cache,
    float* __restrict__ o_cache)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch;
    if (idx >= total) return;

    int h = idx % hidden_size;
    int b = idx / hidden_size;
    int stride = 4 * hidden_size;

    float f = d_sigmoid(gates_raw[h + 0 * hidden_size + b * stride]);
    float i = d_sigmoid(gates_raw[h + 1 * hidden_size + b * stride]);
    float g = tanhf(gates_raw[h + 2 * hidden_size + b * stride]);
    float o = d_sigmoid(gates_raw[h + 3 * hidden_size + b * stride]);

    float cp = c_prev[idx];
    float cn = f * cp + i * g;
    float hn = o * tanhf(cn);

    c_new[idx] = cn;
    h_new[idx] = hn;
    f_cache[idx] = f;
    i_cache[idx] = i;
    g_cache[idx] = g;
    o_cache[idx] = o;
}

__global__ void kLSTMGatesBackward(
    int hidden_size, int batch,
    const float* __restrict__ dh,
    const float* __restrict__ dc_next,
    const float* __restrict__ c_prev,
    const float* __restrict__ c_cur,
    const float* __restrict__ f_cache,
    const float* __restrict__ i_cache,
    const float* __restrict__ g_cache,
    const float* __restrict__ o_cache,
    float* __restrict__ dc_prev_out,
    float* __restrict__ dgates_raw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch;
    if (idx >= total) return;

    int h = idx % hidden_size;
    int b = idx / hidden_size;

    float o = o_cache[idx];
    float tanh_c = tanhf(c_cur[idx]);
    float do_val = dh[idx] * tanh_c;
    float dc = dh[idx] * o * (1.0f - tanh_c * tanh_c) + dc_next[idx];

    float f = f_cache[idx];
    float i = i_cache[idx];
    float g = g_cache[idx];
    float cp = c_prev[idx];

    dc_prev_out[idx] = dc * f;

    int stride = 4 * hidden_size;
    dgates_raw[h + 0 * hidden_size + b * stride] = dc * cp * f * (1.0f - f);
    dgates_raw[h + 1 * hidden_size + b * stride] = dc * g * i * (1.0f - i);
    dgates_raw[h + 2 * hidden_size + b * stride] = dc * i * (1.0f - g * g);
    dgates_raw[h + 3 * hidden_size + b * stride] = do_val * o * (1.0f - o);
}

__global__ void kGRUGatesForward(
    int hidden_size, int batch,
    const float* __restrict__ zr_raw,
    const float* __restrict__ nx_raw,
    const float* __restrict__ nh_raw,
    const float* __restrict__ h_prev,
    float* __restrict__ h_new,
    float* __restrict__ z_cache,
    float* __restrict__ r_cache,
    float* __restrict__ n_cache,
    float* __restrict__ nh_cache)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch;
    if (idx >= total) return;

    int h = idx % hidden_size;
    int b = idx / hidden_size;
    int zr_stride = 2 * hidden_size;
    float z = d_sigmoid(zr_raw[h + 0 * hidden_size + b * zr_stride]);
    float r = d_sigmoid(zr_raw[h + 1 * hidden_size + b * zr_stride]);
    float nh = nh_raw[idx];
    float n_pre = nx_raw[idx] + r * nh;
    float n = tanhf(n_pre);
    float hp = h_prev[idx];
    float hn = (1.0f - z) * hp + z * n;

    h_new[idx] = hn;
    z_cache[idx] = z;
    r_cache[idx] = r;
    n_cache[idx] = n;
    nh_cache[idx] = nh;
}

__global__ void kGRUGatesBackward(
    int hidden_size, int batch,
    const float* __restrict__ dh,
    const float* __restrict__ z_cache,
    const float* __restrict__ r_cache,
    const float* __restrict__ n_cache,
    const float* __restrict__ nh_cache,
    const float* __restrict__ h_prev,
    float* __restrict__ dh_prev_direct,
    float* __restrict__ dz_raw,
    float* __restrict__ dr_raw,
    float* __restrict__ dnx_raw,
    float* __restrict__ dnh_raw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch;
    if (idx >= total) return;

    float hp = h_prev[idx];
    float z = z_cache[idx];
    float r = r_cache[idx];
    float n = n_cache[idx];
    float nh = nh_cache[idx];
    float dht = dh[idx];

    float dz = dht * (n - hp);
    float dn = dht * z;
    float da_n = dn * (1.0f - n * n);
    float dr = da_n * nh;
    float da_r = dr * r * (1.0f - r);
    float da_z = dz * z * (1.0f - z);
    dh_prev_direct[idx] = dht * (1.0f - z); // via h_t equation only
    dz_raw[idx] = da_z;
    dr_raw[idx] = da_r;
    dnx_raw[idx] = da_n;
    dnh_raw[idx] = da_n * r;
}

__global__ void kRNNForward(
    int hidden_size, int batch,
    const float* __restrict__ preact,
    float* __restrict__ h_new)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch;
    if (idx < total) h_new[idx] = tanhf(preact[idx]);
}

__global__ void kRNNBackward(
    int hidden_size, int batch,
    const float* __restrict__ dh,
    const float* __restrict__ h_cur,
    float* __restrict__ dpreact)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch;
    if (idx >= total) return;
    float h = h_cur[idx];
    dpreact[idx] = dh[idx] * (1.0f - h * h);
}

__global__ void kAddBiasInplace(int rows, int cols,
    float* __restrict__ A, const float* __restrict__ bias)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols)
        A[row + col * rows] += bias[row];
}

__global__ void kConcatHX(int hidden_size, int input_size, int batch,
    const float* __restrict__ h_prev,
    const float* __restrict__ x,
    float* __restrict__ hx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int concat_dim = hidden_size + input_size;
    int total = concat_dim * batch;
    if (idx >= total) return;

    int d = idx % concat_dim;
    int b = idx / concat_dim;

    if (d < hidden_size)
        hx[idx] = h_prev[d + b * hidden_size];
    else
        hx[idx] = x[(d - hidden_size) + b * input_size];
}

__global__ void kSplitDHX(int hidden_size, int input_size, int batch,
    const float* __restrict__ dhx,
    float* __restrict__ dh_prev,
    float* __restrict__ dx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int concat_dim = hidden_size + input_size;
    int total = concat_dim * batch;
    if (idx >= total) return;

    int d = idx % concat_dim;
    int b = idx / concat_dim;

    if (d < hidden_size) {
        if (dh_prev) dh_prev[d + b * hidden_size] = dhx[idx];
    }
    else {
        if (dx) dx[(d - hidden_size) + b * input_size] = dhx[idx];
    }
}

__global__ void kBiasLinear(int rows, int cols,
    float* __restrict__ A, const float* __restrict__ bias)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols)
        A[row + col * rows] += bias[row];
}

__global__ void kMSEGrad(int n, const float* __restrict__ y,
    const float* __restrict__ t, float* __restrict__ d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = 2.0f * (y[i] - t[i]) / (float)n;
}

__global__ void kMSEReduceWarp(int n, const float* __restrict__ y,
    const float* __restrict__ t, float* __restrict__ out_sum)
{
    float sum = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_val = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride_val) {
        float d = y[i] - t[i];
        sum += d * d;
    }
    sum = warpReduceSumFloat(sum);
    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warpSums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nWarps = (blockDim.x + 31) / 32;
        float bs = (lane < nWarps) ? warpSums[lane] : 0.0f;
        bs = warpReduceSumFloat(bs);
        if (lane == 0) atomicAdd(out_sum, bs);
    }
}

__global__ void kL2NormReduceWarp(int n, const float* __restrict__ buf,
    float* __restrict__ out_sum)
{
    float sum = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_val = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride_val) {
        float v = buf[i];
        sum += v * v;
    }
    sum = warpReduceSumFloat(sum);
    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warpSums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nWarps = (blockDim.x + 31) / 32;
        float bs = (lane < nWarps) ? warpSums[lane] : 0.0f;
        bs = warpReduceSumFloat(bs);
        if (lane == 0) atomicAdd(out_sum, bs);
    }
}

__global__ void kAdamW(int n, float* __restrict__ p,
    float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ g,
    float lr, float b1, float b2, float eps,
    float wd, float c1, float c2, float /*clip_val*/)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // FIX P07: per-element clipping removed, global norm clipping is applied before AdamW.
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * (gi * gi);
        m[i] = mi; v[i] = vi;
        float denom = sqrtf(vi * c2) + eps;
        float upd = (mi * c1) / denom;
        p[i] -= lr * (upd + wd * p[i]);
    }
}

__global__ void kScaleGradients(int n, float* __restrict__ grad, float scale) {
    // FIX P07: scale gradients uniformly for global norm clipping.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) grad[i] *= scale;
}

__global__ void kGatherTimesteps(int hidden_size, int batch, int seq_len,
    float* __restrict__ dst, const float* const* __restrict__ src_ptrs)
{
    // FIX P13: one kernel gathers all timesteps when per-step buffers are non-contiguous.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hidden_size * batch * seq_len;
    if (idx >= total) return;
    int hb = hidden_size * batch;
    int t = idx / hb;
    int off = idx - t * hb;
    dst[idx] = src_ptrs[t][off];
}

__global__ void kDropoutForward(int n, float* __restrict__ A,
    const float* __restrict__ rand_vals, float drop_rate,
    unsigned char* __restrict__ mask)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bool keep = (rand_vals[i] >= drop_rate);
        mask[i] = keep ? 1 : 0;
        A[i] = keep ? A[i] / (1.0f - drop_rate) : 0.0f;
    }
}

__global__ void kDropoutBackward(int n, float* __restrict__ dA,
    const unsigned char* __restrict__ mask, float drop_rate)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dA[i] = mask[i] ? dA[i] / (1.0f - drop_rate) : 0.0f;
}

__global__ void kTransposeToTimestep(int batch, int seq_len, int feat,
    const float* __restrict__ src, float* __restrict__ dst)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * feat;
    if (idx >= total) return;

    int f = idx % feat;
    int rem = idx / feat;
    int t = rem % seq_len;
    int b = rem / seq_len;

    dst[f + (t * batch + b) * feat] = src[idx];
}

__global__ void kGatherTransposeSeq(int mb_size, int seq_len, int feat,
    const int* __restrict__ indices,
    const float* __restrict__ src, float* __restrict__ dst)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = mb_size * seq_len * feat;
    if (idx >= total) return;

    int f = idx % feat;
    int rem = idx / feat;
    int t = rem % seq_len;
    int local_b = rem / seq_len;

    int global_b = indices[local_b];
    int src_idx = global_b * seq_len * feat + t * feat + f;
    int dst_idx = f + (t * mb_size + local_b) * feat;
    dst[dst_idx] = src[src_idx];
}

__global__ void kGatherRows(int dim, int batch,
    const float* __restrict__ src, const int* __restrict__ indices,
    float* __restrict__ dst)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = dim * batch;
    if (idx < n) {
        int b = idx / dim;
        int d = idx % dim;
        int src_row = indices[b];
        dst[d + b * dim] = src[d + src_row * dim];
    }
}

__global__ void kMinMaxReduce256(int n, const float* __restrict__ buf,
    float* __restrict__ out_min, float* __restrict__ out_max)
{
    __shared__ float sh_min[256], sh_max[256];
    float lo = 1e30f, hi = -1e30f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += 256 * gridDim.x) {
        float v = buf[i];
        lo = fminf(lo, v); hi = fmaxf(hi, v);
    }
    sh_min[threadIdx.x] = lo; sh_max[threadIdx.x] = hi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned)s) {
            sh_min[threadIdx.x] = fminf(sh_min[threadIdx.x], sh_min[threadIdx.x + s]);
            sh_max[threadIdx.x] = fmaxf(sh_max[threadIdx.x], sh_max[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_min[blockIdx.x] = sh_min[0];
        out_max[blockIdx.x] = sh_max[0];
    }
}

__global__ void kAddInplace(int n, float* __restrict__ dst,
    const float* __restrict__ src)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ============================================================================
// Recurrent layer abstraction (RNN/GRU/LSTM + future attention blocks)
// ============================================================================
enum class SequenceLayerType : int {
    RNN = 0,
    GRU = 1,
    LSTM = 2,
    DENSE = 3,
    IDENTITY = 4
};

class RecurrentLayer {
public:
    // FIX P14: shared recurrent parameters and caches moved to base.
    int  input_size = 0;
    int  hidden_size = 0;
    bool is_valid = false;
    GPUMemory<float> W, b;
    GPUMemory<float> mW, vW, mb, vb;
    GPUMemory<float> dW, db;
    GPUMemory<float> W_best, b_best;
    bool has_snapshot = false;
    std::vector<GPUMemory<float>> hx_cache;
    std::vector<GPUMemory<float>> f_cache, i_cache, g_cache, o_cache;
    std::vector<GPUMemory<float>> c_cache, h_cache;
    GPUMemory<float> h_init, c_init;
    bool  use_dropout = false;
    float dropout_rate = 0.0f;
    std::vector<GPUMemory<unsigned char>> dropout_mask;
    std::vector<bool>              dropout_mask_valid;
    std::vector<GPUMemory<float>>  h_drop_cache;
    GPUMemory<float> dropout_rand;
    GPUMemory<float> dx_buf;

    virtual ~RecurrentLayer() = default;
    virtual MQL_BOOL Forward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* x_seq, int seq_len, int batch, bool training,
        curandGenerator_t curand_gen) = 0;
    virtual MQL_BOOL Backward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* dh_last, const float* dh_above_seq,
        int seq_len, int batch, const float* ones_ptr) = 0;
    virtual MQL_BOOL Update(float lr, float c1, float c2, float wd, float clip,
        cudaStream_t stream_h) = 0;
    virtual MQL_BOOL SaveBest() = 0;
    virtual MQL_BOOL RestoreBest() = 0;
    virtual const float* GetOutputH(int t, bool training) const {
        if (training && use_dropout && dropout_rate > 0.0f &&
            t < (int)dropout_mask_valid.size() && dropout_mask_valid[t] &&
            t < (int)h_drop_cache.size() && h_drop_cache[t].ptr)
        {
            return h_drop_cache[t].ptr;
        }
        return h_cache[t].ptr;
    }

    MQL_BOOL ApplyOutputDropout(int sl, int batch, bool training,
        cudaStream_t stream, curandGenerator_t generator) {
        dropout_mask_valid.assign(sl, false);
        if (!training || !use_dropout) return MQL_TRUE;
        h_drop_cache.resize(sl); dropout_mask.resize(sl);
        const size_t n = (size_t)hidden_size * batch;
        if (!dropout_rand.alloc(RoundUpEven(n))) return MQL_FALSE;
        for (int t = 0; t < sl; ++t) {
            if (!h_drop_cache[t].alloc(n) || !dropout_mask[t].alloc(n)) return MQL_FALSE;
            CURAND_CHECK_RET(curandGenerateUniform(generator, dropout_rand.ptr, RoundUpEven(n)));
            CUDA_CHECK_RET(cudaMemcpyAsync(h_drop_cache[t].ptr, h_cache[t].ptr,
                n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            kDropoutForward<<<toU32((n + 255) / 256), 256, 0, stream>>>(
                (int)n, h_drop_cache[t].ptr, dropout_rand.ptr, dropout_rate, dropout_mask[t].ptr);
            CUDA_CHECK_KERNEL_RET();
            dropout_mask_valid[t] = true;
        }
        return MQL_TRUE;
    }
    virtual int GetInputSize() const = 0;
    virtual int GetHiddenSize() const = 0;
    virtual float GetDropoutRate() const = 0;
    virtual SequenceLayerType GetType() const = 0;
    virtual int GetGateDim() const = 0;
    virtual MQL_BOOL InitFromData(int in_sz, int hid_sz, float drop_rate = 0.0f) = 0;
    virtual MQL_BOOL Init(int in_sz, int hid_sz, float drop_rate = 0.0f) = 0;
    virtual void FreeAll() = 0;
};

// ============================================================================
// LSTMLayer
// ============================================================================
struct LSTMLayer : public RecurrentLayer {
    LSTMLayer() = default;

    int GetInputSize() const override { return input_size; }
    int GetHiddenSize() const override { return hidden_size; }
    float GetDropoutRate() const override { return dropout_rate; }
    SequenceLayerType GetType() const override { return SequenceLayerType::LSTM; }
    int GetGateDim() const override { return 4 * hidden_size; }

    virtual void FreeAll() {
        W.free(); b.free();
        mW.free(); vW.free(); mb.free(); vb.free();
        dW.free(); db.free();
        W_best.free(); b_best.free();
        has_snapshot = false;
        dropout_rand.free();
        dx_buf.free();
        h_init.free(); c_init.free();
        hx_cache.clear(); f_cache.clear(); i_cache.clear();
        g_cache.clear(); o_cache.clear(); c_cache.clear(); h_cache.clear();
        dropout_mask.clear(); dropout_mask_valid.clear(); h_drop_cache.clear();
        is_valid = false;
    }

    virtual MQL_BOOL Init(int in_sz, int hid_sz, float drop_rate = 0.0f) {
        FreeAll();
        input_size = in_sz;
        hidden_size = hid_sz;
        use_dropout = (drop_rate > 0.0f);
        dropout_rate = drop_rate;

        if (input_size <= 0 || hidden_size <= 0) return MQL_FALSE;

        int concat_dim = input_size + hidden_size;
        int gate_dim = 4 * hidden_size;
        size_t w_size = (size_t)concat_dim * gate_dim;

        if (!W.alloc(w_size))                      return MQL_FALSE;
        if (!b.alloc(gate_dim))                    return MQL_FALSE;
        if (!mW.alloc(w_size) || !mW.zero())      return MQL_FALSE;
        if (!vW.alloc(w_size) || !vW.zero())      return MQL_FALSE;
        if (!mb.alloc(gate_dim) || !mb.zero())     return MQL_FALSE;
        if (!vb.alloc(gate_dim) || !vb.zero())     return MQL_FALSE;

        std::vector<float> hW(w_size);
        std::mt19937 gen(std::random_device{}());
        float stddev = sqrtf(2.0f / (float)(concat_dim + gate_dim));
        std::normal_distribution<float> dist(0.0f, stddev);
        for (float& w : hW) w = dist(gen);
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, hW.data(), w_size * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> hb(gate_dim, 0.0f);
        for (int j = 0; j < hidden_size; j++) hb[j] = 1.0f;
        CUDA_CHECK_RET(cudaMemcpy(b.ptr, hb.data(), gate_dim * sizeof(float), cudaMemcpyHostToDevice));

        is_valid = true;
        return MQL_TRUE;
    }

    virtual MQL_BOOL InitFromData(int in_sz, int hid_sz, float drop_rate = 0.0f) {
        FreeAll();
        input_size = in_sz;
        hidden_size = hid_sz;
        use_dropout = (drop_rate > 0.0f);
        dropout_rate = drop_rate;

        if (input_size <= 0 || hidden_size <= 0) return MQL_FALSE;

        int concat_dim = input_size + hidden_size;
        int gate_dim = 4 * hidden_size;
        size_t w_size = (size_t)concat_dim * gate_dim;

        if (!W.alloc(w_size))                      return MQL_FALSE;
        if (!b.alloc(gate_dim))                    return MQL_FALSE;
        if (!mW.alloc(w_size) || !mW.zero())      return MQL_FALSE;
        if (!vW.alloc(w_size) || !vW.zero())      return MQL_FALSE;
        if (!mb.alloc(gate_dim) || !mb.zero())     return MQL_FALSE;
        if (!vb.alloc(gate_dim) || !vb.zero())     return MQL_FALSE;

        is_valid = true;
        return MQL_TRUE;
    }


    MQL_BOOL Forward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* X, int seq_len, int batch,
        bool training, curandGenerator_t curand_gen)
    {
        if (!is_valid || !blas_h || !stream_h || !X) return MQL_FALSE;

        const int H = hidden_size;
        const int I = input_size;
        const int concat_dim = H + I;
        const int gate_dim = 4 * H;
        const size_t hb_size = (size_t)H * batch;

        if (!h_init.alloc(hb_size) || !h_init.zeroAsync(stream_h)) return MQL_FALSE;
        if (!c_init.alloc(hb_size) || !c_init.zeroAsync(stream_h)) return MQL_FALSE;

        hx_cache.resize(seq_len);
        f_cache.resize(seq_len);
        i_cache.resize(seq_len);
        g_cache.resize(seq_len);
        o_cache.resize(seq_len);
        c_cache.resize(seq_len);
        h_cache.resize(seq_len);

        if (use_dropout && training && dropout_rate > 0.0f) {
            dropout_mask.resize(seq_len);
            dropout_mask_valid.assign(seq_len, false);
            h_drop_cache.resize(seq_len);
        }
        else {
            dropout_mask_valid.assign(seq_len, false);
        }

        GPUMemory<float> gates_raw;
        if (!gates_raw.alloc((size_t)gate_dim * batch)) return MQL_FALSE;

        size_t rand_count = 0;
        if (use_dropout && training && dropout_rate > 0.0f && curand_gen) {
            rand_count = RoundUpEven(hb_size);
            if (!dropout_rand.alloc(rand_count)) return MQL_FALSE;
        }

        float alpha = 1.0f, beta_zero = 0.0f;

        for (int t = 0; t < seq_len; t++) {
            if (!hx_cache[t].alloc((size_t)concat_dim * batch)) return MQL_FALSE;
            if (!f_cache[t].alloc(hb_size))  return MQL_FALSE;
            if (!i_cache[t].alloc(hb_size))  return MQL_FALSE;
            if (!g_cache[t].alloc(hb_size))  return MQL_FALSE;
            if (!o_cache[t].alloc(hb_size))  return MQL_FALSE;
            if (!c_cache[t].alloc(hb_size))  return MQL_FALSE;
            if (!h_cache[t].alloc(hb_size))  return MQL_FALSE;

            const float* h_prev = (t == 0) ? h_init.ptr : h_cache[t - 1].ptr;
            const float* c_prev = (t == 0) ? c_init.ptr : c_cache[t - 1].ptr;
            const float* x_t = X + (size_t)t * batch * I;

            int total_concat = concat_dim * batch;
            kConcatHX << <toU32((total_concat + 255) / 256), 256, 0, stream_h >> > (
                H, I, batch, h_prev, x_t, hx_cache[t].ptr);
            CUDA_CHECK_KERNEL_RET();

            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                gate_dim, batch, concat_dim,
                &alpha, W.ptr, concat_dim, hx_cache[t].ptr, concat_dim,
                &beta_zero, gates_raw.ptr, gate_dim));

            dim3 threads(16, 16);
            dim3 blocks_bias(toU32((batch + 15) / 16), toU32((gate_dim + 15) / 16));
            kAddBiasInplace << <blocks_bias, threads, 0, stream_h >> > (
                gate_dim, batch, gates_raw.ptr, b.ptr);
            CUDA_CHECK_KERNEL_RET();

            int total_hb = (int)hb_size;
            kLSTMGatesForward << <toU32((total_hb + 255) / 256), 256, 0, stream_h >> > (
                H, batch, gates_raw.ptr, c_prev,
                c_cache[t].ptr, h_cache[t].ptr,
                f_cache[t].ptr, i_cache[t].ptr,
                g_cache[t].ptr, o_cache[t].ptr);
            CUDA_CHECK_KERNEL_RET();

            if (use_dropout && training && dropout_rate > 0.0f && curand_gen) {
                CURAND_CHECK_RET(curandGenerateUniform(curand_gen,
                    dropout_rand.ptr, rand_count));

                if (!dropout_mask[t].alloc(hb_size))  return MQL_FALSE;
                if (!h_drop_cache[t].alloc(hb_size))  return MQL_FALSE;

                CUDA_CHECK_RET(cudaMemcpyAsync(h_drop_cache[t].ptr,
                    h_cache[t].ptr, hb_size * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_h));

                kDropoutForward << <toU32((total_hb + 255) / 256), 256, 0, stream_h >> > (
                    total_hb, h_drop_cache[t].ptr, dropout_rand.ptr,
                    dropout_rate, dropout_mask[t].ptr);
                CUDA_CHECK_KERNEL_RET();
                dropout_mask_valid[t] = true;
            }
        }

        return MQL_TRUE;
    }

    MQL_BOOL Backward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* dh_last,
        const float* dh_above_seq,
        int seq_len, int batch,
        const float* ones_ptr)
    {
        if (!is_valid || !blas_h || !stream_h) return MQL_FALSE;

        const int H = hidden_size;
        const int I = input_size;
        const int concat_dim = H + I;
        const int gate_dim = 4 * H;
        const size_t hb_size = (size_t)H * batch;

        if (!dW.alloc((size_t)concat_dim * gate_dim) || !dW.zeroAsync(stream_h))
            return MQL_FALSE;
        if (!db.alloc(gate_dim) || !db.zeroAsync(stream_h))
            return MQL_FALSE;

        GPUMemory<float> dh_cur, dc_cur, dgates_raw, dhx, dh_prev_tmp;
        if (!dh_cur.alloc(hb_size) || !dh_cur.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dc_cur.alloc(hb_size) || !dc_cur.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dgates_raw.alloc((size_t)gate_dim * batch))                return MQL_FALSE;
        if (!dhx.alloc((size_t)concat_dim * batch))                     return MQL_FALSE;
        if (!dh_prev_tmp.alloc(hb_size))                                return MQL_FALSE;

        GPUMemory<float> dh_inj;
        if (dh_above_seq) {
            if (!dh_inj.alloc(hb_size)) return MQL_FALSE;
        }

        if (!dx_buf.alloc((size_t)I * batch * seq_len) || !dx_buf.zeroAsync(stream_h))
            return MQL_FALSE;

        if (dh_last) {
            CUDA_CHECK_RET(cudaMemcpyAsync(dh_cur.ptr, dh_last,
                hb_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_h));
        }

        float alpha = 1.0f, beta_zero = 0.0f, beta_one = 1.0f;

        for (int t = seq_len - 1; t >= 0; t--) {
            if (dh_above_seq) {
                const float* dh_src_t = dh_above_seq + (size_t)t * hb_size;

                CUDA_CHECK_RET(cudaMemcpyAsync(dh_inj.ptr, dh_src_t,
                    hb_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_h));

                int total_hb = (int)hb_size;
                kAddInplace << <toU32((total_hb + 255) / 256), 256, 0, stream_h >> > (
                    total_hb, dh_cur.ptr, dh_inj.ptr);
                CUDA_CHECK_KERNEL_RET();
            }

            const float* c_prev = (t == 0) ? c_init.ptr : c_cache[t - 1].ptr;

            int total_hb = (int)hb_size;
            kLSTMGatesBackward << <toU32((total_hb + 255) / 256), 256, 0, stream_h >> > (
                H, batch,
                dh_cur.ptr, dc_cur.ptr,
                c_prev, c_cache[t].ptr,
                f_cache[t].ptr, i_cache[t].ptr,
                g_cache[t].ptr, o_cache[t].ptr,
                dc_cur.ptr,
                dgates_raw.ptr);
            CUDA_CHECK_KERNEL_RET();

            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_T,
                concat_dim, gate_dim, batch,
                &alpha, hx_cache[t].ptr, concat_dim, dgates_raw.ptr, gate_dim,
                &beta_one, dW.ptr, concat_dim));

            CUBLAS_CHECK_RET(cublasSgemv(blas_h, CUBLAS_OP_N, gate_dim, batch,
                &alpha, dgates_raw.ptr, gate_dim, ones_ptr, 1,
                &beta_one, db.ptr, 1));

            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_N,
                concat_dim, batch, gate_dim,
                &alpha, W.ptr, concat_dim, dgates_raw.ptr, gate_dim,
                &beta_zero, dhx.ptr, concat_dim));

            float* dx_t = dx_buf.ptr + (size_t)t * batch * I;
            int total_concat = concat_dim * batch;
            kSplitDHX << <toU32((total_concat + 255) / 256), 256, 0, stream_h >> > (
                H, I, batch, dhx.ptr, dh_prev_tmp.ptr, dx_t);
            CUDA_CHECK_KERNEL_RET();

            if (t > 0) {
                CUDA_CHECK_RET(cudaMemcpyAsync(dh_cur.ptr, dh_prev_tmp.ptr,
                    hb_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_h));
            }
        }

        return MQL_TRUE;
    }

    MQL_BOOL Update(float lr, float c1, float c2, float wd, float clip,
        cudaStream_t stream_h)
    {
        if (!is_valid || !stream_h) return MQL_FALSE;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;

        int concat_dim = input_size + hidden_size;
        int gate_dim = 4 * hidden_size;
        int nW = concat_dim * gate_dim;

        kAdamW << <toU32((nW + 255) / 256), 256, 0, stream_h >> > (
            nW, W.ptr, mW.ptr, vW.ptr, dW.ptr,
            lr, b1, b2, eps, wd, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();

        kAdamW << <toU32((gate_dim + 255) / 256), 256, 0, stream_h >> > (
            gate_dim, b.ptr, mb.ptr, vb.ptr, db.ptr,
            lr, b1, b2, eps, 0.0f, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();

        return MQL_TRUE;
    }

    MQL_BOOL SaveBest() {
        if (!is_valid) return MQL_FALSE;
        int concat_dim = input_size + hidden_size;
        int gate_dim = 4 * hidden_size;
        size_t wSize = (size_t)concat_dim * gate_dim;
        if (!W_best.alloc(wSize) || !b_best.alloc(gate_dim)) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpy(W_best.ptr, W.ptr, wSize * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b_best.ptr, b.ptr, gate_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        has_snapshot = true;
        return MQL_TRUE;
    }

    MQL_BOOL RestoreBest() {
        if (!is_valid || !has_snapshot) return MQL_FALSE;
        int concat_dim = input_size + hidden_size;
        int gate_dim = 4 * hidden_size;
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, W_best.ptr, (size_t)concat_dim * gate_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b.ptr, b_best.ptr, gate_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        return MQL_TRUE;
    }
};





struct GRULayer : public RecurrentLayer {
    // FIX P01: separated candidate projections.
    GPUMemory<float> Wn_x, Wn_h, bn_x, bn_h;
    GPUMemory<float> mWn_x, vWn_x, mWn_h, vWn_h, mbn_x, vbn_x, mbn_h, vbn_h;
    GPUMemory<float> dWn_x, dWn_h, dbn_x, dbn_h;
    GPUMemory<float> Wn_x_best, Wn_h_best, bn_x_best, bn_h_best;
    std::vector<GPUMemory<float>> nh_cache;

    SequenceLayerType GetType() const override { return SequenceLayerType::GRU; }
    int GetInputSize() const override { return input_size; }
    int GetHiddenSize() const override { return hidden_size; }
    float GetDropoutRate() const override { return dropout_rate; }
    int GetGateDim() const override { return 4 * hidden_size; } // zr(2H)+nx(H)+nh(H)

    void FreeAll() {
        W.free(); b.free(); mW.free(); vW.free(); mb.free(); vb.free(); dW.free(); db.free();
        W_best.free(); b_best.free();
        Wn_x.free(); Wn_h.free(); bn_x.free(); bn_h.free();
        mWn_x.free(); vWn_x.free(); mWn_h.free(); vWn_h.free();
        mbn_x.free(); vbn_x.free(); mbn_h.free(); vbn_h.free();
        dWn_x.free(); dWn_h.free(); dbn_x.free(); dbn_h.free();
        Wn_x_best.free(); Wn_h_best.free(); bn_x_best.free(); bn_h_best.free();
        h_init.free(); c_init.free(); dx_buf.free();
        hx_cache.clear(); h_cache.clear(); f_cache.clear(); i_cache.clear(); g_cache.clear(); nh_cache.clear();
        is_valid = false;
    }

    MQL_BOOL Init(int in_sz, int hid_sz, float drop_rate = 0.0f) {
        // FIX P08: no call to LSTMLayer::Init.
        FreeAll();
        input_size = in_sz; hidden_size = hid_sz; dropout_rate = drop_rate; use_dropout = (drop_rate > 0.0f);
        int H = hidden_size, I = input_size, concat_dim = I + H;
        size_t w_zr = (size_t)concat_dim * (2 * H);
        size_t w_nx = (size_t)I * H;
        size_t w_nh = (size_t)H * H;
        if (!W.alloc(w_zr) || !b.alloc(2 * H)) return MQL_FALSE;
        if (!Wn_x.alloc(w_nx) || !Wn_h.alloc(w_nh)) return MQL_FALSE;
        if (!bn_x.alloc(H) || !bn_h.alloc(H)) return MQL_FALSE;
        if (!mW.alloc(w_zr) || !mW.zero() || !vW.alloc(w_zr) || !vW.zero()) return MQL_FALSE;
        if (!mb.alloc(2 * H) || !mb.zero() || !vb.alloc(2 * H) || !vb.zero()) return MQL_FALSE;
        if (!mWn_x.alloc(w_nx) || !mWn_x.zero() || !vWn_x.alloc(w_nx) || !vWn_x.zero()) return MQL_FALSE;
        if (!mWn_h.alloc(w_nh) || !mWn_h.zero() || !vWn_h.alloc(w_nh) || !vWn_h.zero()) return MQL_FALSE;
        if (!mbn_x.alloc(H) || !mbn_x.zero() || !vbn_x.alloc(H) || !vbn_x.zero()) return MQL_FALSE;
        if (!mbn_h.alloc(H) || !mbn_h.zero() || !vbn_h.alloc(H) || !vbn_h.zero()) return MQL_FALSE;

        std::vector<float> hW(w_zr + w_nx + w_nh);
        std::mt19937 gen(std::random_device{}());
        float stddev = sqrtf(2.0f / (float)(concat_dim + 2 * H));
        std::normal_distribution<float> dist(0.0f, stddev);
        for (float& w : hW) w = dist(gen);
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, hW.data(), w_zr * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK_RET(cudaMemcpy(Wn_x.ptr, hW.data() + w_zr, w_nx * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK_RET(cudaMemcpy(Wn_h.ptr, hW.data() + w_zr + w_nx, w_nh * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK_RET(cudaMemset(b.ptr, 0, 2 * H * sizeof(float)));
        CUDA_CHECK_RET(cudaMemset(bn_x.ptr, 0, H * sizeof(float)));
        CUDA_CHECK_RET(cudaMemset(bn_h.ptr, 0, H * sizeof(float)));
        is_valid = true;
        return MQL_TRUE;
    }

    MQL_BOOL InitFromData(int in_sz, int hid_sz, float drop_rate = 0.0f) override { return Init(in_sz, hid_sz, drop_rate); }

    MQL_BOOL Forward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* x_seq, int seq_len, int batch, bool training,
        curandGenerator_t curand_gen) override
    {
        if (!is_valid || !blas_h || !stream_h || !x_seq) return MQL_FALSE;
        int H = hidden_size, I = input_size;
        int concat_dim = I + H;
        size_t hb_size = (size_t)H * batch;

        h_cache.resize(seq_len); hx_cache.resize(seq_len);
        f_cache.resize(seq_len); i_cache.resize(seq_len); g_cache.resize(seq_len);
        nh_cache.resize(seq_len);
        h_drop_cache.resize(seq_len); dropout_mask.resize(seq_len); dropout_mask_valid.assign(seq_len, false);
        if (!h_init.alloc(hb_size) || !h_init.zeroAsync(stream_h)) return MQL_FALSE;
        GPUMemory<float> zr_raw, nx_raw, nh_raw;
        if (!zr_raw.alloc((size_t)2 * H * batch)) return MQL_FALSE;   // FIX P01
        if (!nx_raw.alloc((size_t)H * batch)) return MQL_FALSE;
        if (!nh_raw.alloc((size_t)H * batch)) return MQL_FALSE;

        for (int t = 0; t < seq_len; t++) {
            if (!h_cache[t].alloc(hb_size)) return MQL_FALSE;
            if (!hx_cache[t].alloc((size_t)concat_dim * batch)) return MQL_FALSE;
            if (!f_cache[t].alloc(hb_size) || !i_cache[t].alloc(hb_size) || !g_cache[t].alloc(hb_size)) return MQL_FALSE;
            if (!nh_cache[t].alloc(hb_size)) return MQL_FALSE;

            const float* h_prev = (t == 0) ? h_init.ptr : h_cache[t - 1].ptr;
            const float* x_t = x_seq + (size_t)t * batch * I;
            kConcatHX<<<toU32(((size_t)concat_dim * batch + 255) / 256), 256, 0, stream_h>>>(H, I, batch, h_prev, x_t, hx_cache[t].ptr);
            CUDA_CHECK_KERNEL_RET();

            float alpha = 1.0f, beta_zero = 0.0f;
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                2 * H, batch, concat_dim, &alpha, W.ptr, concat_dim, hx_cache[t].ptr, concat_dim,
                &beta_zero, zr_raw.ptr, 2 * H));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                H, batch, I, &alpha, Wn_x.ptr, I, x_t, I, &beta_zero, nx_raw.ptr, H));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                H, batch, H, &alpha, Wn_h.ptr, H, h_prev, H, &beta_zero, nh_raw.ptr, H));

            dim3 th(16,16), bl_zr(toU32((batch + 15) / 16), toU32(((2 * H) + 15) / 16));
            kAddBiasInplace<<<bl_zr, th, 0, stream_h>>>(2 * H, batch, zr_raw.ptr, b.ptr);
            dim3 bl_h(toU32((batch + 15) / 16), toU32((H + 15) / 16));
            kAddBiasInplace<<<bl_h, th, 0, stream_h>>>(H, batch, nx_raw.ptr, bn_x.ptr);
            kAddBiasInplace<<<bl_h, th, 0, stream_h>>>(H, batch, nh_raw.ptr, bn_h.ptr);
            CUDA_CHECK_KERNEL_RET();

            kGRUGatesForward<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(
                H, batch, zr_raw.ptr, nx_raw.ptr, nh_raw.ptr, h_prev,
                h_cache[t].ptr, f_cache[t].ptr, i_cache[t].ptr, g_cache[t].ptr, nh_cache[t].ptr);
            CUDA_CHECK_KERNEL_RET();
        }
        return ApplyOutputDropout(seq_len, batch, training, stream_h, curand_gen);
    }

    MQL_BOOL Backward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* dh_last, const float* dh_above_seq,
        int seq_len, int batch, const float* ones_ptr) override
    {
        if (!is_valid || !blas_h || !stream_h) return MQL_FALSE;
        int H = hidden_size, I = input_size;
        int concat_dim = I + H;
        size_t hb_size = (size_t)H * batch;

        if (!dW.alloc((size_t)concat_dim * (2 * H)) || !dW.zeroAsync(stream_h)) return MQL_FALSE;
        if (!db.alloc(2 * H) || !db.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dWn_x.alloc((size_t)I * H) || !dWn_x.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dWn_h.alloc((size_t)H * H) || !dWn_h.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dbn_x.alloc(H) || !dbn_x.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dbn_h.alloc(H) || !dbn_h.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dx_buf.alloc((size_t)seq_len * batch * I)) return MQL_FALSE;

        GPUMemory<float> dh_cur, dh_prev_tmp, dhx_zr, dz_raw, dr_raw, dnx_raw, dnh_raw;
        GPUMemory<float> dgates_raw, dh_from_nh;
        if (!dgates_raw.alloc((size_t)2 * H * batch) || !dh_from_nh.alloc(hb_size)) return MQL_FALSE;
        if (!dh_cur.alloc(hb_size) || !dh_prev_tmp.alloc(hb_size)) return MQL_FALSE;
        if (!dhx_zr.alloc((size_t)concat_dim * batch)) return MQL_FALSE;
        if (!dz_raw.alloc((size_t)H * batch) || !dr_raw.alloc((size_t)H * batch)) return MQL_FALSE;
        if (!dnx_raw.alloc((size_t)H * batch) || !dnh_raw.alloc((size_t)H * batch)) return MQL_FALSE;
        if (dh_last) CUDA_CHECK_RET(cudaMemcpyAsync(dh_cur.ptr, dh_last, hb_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_h));
        else if (!dh_cur.zeroAsync(stream_h)) return MQL_FALSE;

        float alpha = 1.0f, beta_zero = 0.0f, beta_one = 1.0f;
        for (int t = seq_len - 1; t >= 0; --t) {
            if (dh_above_seq) {
                const float* dh_top_t = dh_above_seq + (size_t)t * batch * H;
                kAddInplace<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(hb_size, dh_cur.ptr, dh_top_t);
                CUDA_CHECK_KERNEL_RET();
            }
            const float* h_prev = (t == 0) ? h_init.ptr : h_cache[t - 1].ptr;
            kGRUGatesBackward<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(
                H, batch, dh_cur.ptr, f_cache[t].ptr, i_cache[t].ptr, g_cache[t].ptr, nh_cache[t].ptr,
                h_prev, dh_prev_tmp.ptr, dz_raw.ptr, dr_raw.ptr, dnx_raw.ptr, dnh_raw.ptr);
            CUDA_CHECK_KERNEL_RET();

            // Each sample column contains [dz(H), dr(H)], rather than all dz then all dr.
            kConcatHX<<<toU32((2 * hb_size + 255) / 256), 256, 0, stream_h>>>(
                H, H, batch, dz_raw.ptr, dr_raw.ptr, dgates_raw.ptr);
            CUDA_CHECK_KERNEL_RET();
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_T,
                concat_dim, 2 * H, batch, &alpha, hx_cache[t].ptr, concat_dim, dgates_raw.ptr, 2 * H,
                &beta_one, dW.ptr, concat_dim));
            CUBLAS_CHECK_RET(cublasSgemv(blas_h, CUBLAS_OP_N, 2 * H, batch,
                &alpha, dgates_raw.ptr, 2 * H, ones_ptr, 1, &beta_one, db.ptr, 1));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_N,
                concat_dim, batch, 2 * H, &alpha, W.ptr, concat_dim, dgates_raw.ptr, 2 * H,
                &beta_zero, dhx_zr.ptr, concat_dim));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_T,
                I, H, batch, &alpha, (hx_cache[t].ptr + H), concat_dim, dnx_raw.ptr, H, &beta_one, dWn_x.ptr, I));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_T,
                H, H, batch, &alpha, h_prev, H, dnh_raw.ptr, H, &beta_one, dWn_h.ptr, H));
            CUBLAS_CHECK_RET(cublasSgemv(blas_h, CUBLAS_OP_N, H, batch, &alpha, dnx_raw.ptr, H, ones_ptr, 1, &beta_one, dbn_x.ptr, 1));
            CUBLAS_CHECK_RET(cublasSgemv(blas_h, CUBLAS_OP_N, H, batch, &alpha, dnh_raw.ptr, H, ones_ptr, 1, &beta_one, dbn_h.ptr, 1));

            float* dx_t = dx_buf.ptr + (size_t)t * batch * I;
            kSplitDHX<<<toU32(((size_t)concat_dim * batch + 255) / 256), 256, 0, stream_h>>>(
                H, I, batch, dhx_zr.ptr, dh_cur.ptr, dx_t);
            CUDA_CHECK_KERNEL_RET();
            // Input gradient includes both the gates and the candidate projection.
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_N,
                I, batch, H, &alpha, Wn_x.ptr, I, dnx_raw.ptr, H, &beta_one, dx_t, I));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_N,
                H, batch, H, &alpha, Wn_h.ptr, H, dnh_raw.ptr, H, &beta_zero, dh_from_nh.ptr, H));
            // FIX P05: combine independent contributions without duplication.
            kAddInplace<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(hb_size, dh_cur.ptr, dh_prev_tmp.ptr);
            kAddInplace<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(hb_size, dh_cur.ptr, dh_from_nh.ptr);
            CUDA_CHECK_KERNEL_RET();
        }
        return MQL_TRUE;
    }

    MQL_BOOL Update(float lr, float c1, float c2, float wd, float clip,
        cudaStream_t stream_h) override
    {
        if (!is_valid || !stream_h) return MQL_FALSE;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        int H = hidden_size;
        int concat_dim = input_size + H;
        int nW = concat_dim * (2 * H);
        kAdamW<<<toU32((nW + 255) / 256), 256, 0, stream_h>>>(nW, W.ptr, mW.ptr, vW.ptr, dW.ptr, lr, b1, b2, eps, wd, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();
        kAdamW<<<toU32(((2 * H) + 255) / 256), 256, 0, stream_h>>>(2 * H, b.ptr, mb.ptr, vb.ptr, db.ptr, lr, b1, b2, eps, 0.0f, c1, c2, clip);
        kAdamW<<<toU32(((input_size * H) + 255) / 256), 256, 0, stream_h>>>(input_size * H, Wn_x.ptr, mWn_x.ptr, vWn_x.ptr, dWn_x.ptr, lr, b1, b2, eps, wd, c1, c2, clip);
        kAdamW<<<toU32(((H * H) + 255) / 256), 256, 0, stream_h>>>(H * H, Wn_h.ptr, mWn_h.ptr, vWn_h.ptr, dWn_h.ptr, lr, b1, b2, eps, wd, c1, c2, clip);
        kAdamW<<<toU32((H + 255) / 256), 256, 0, stream_h>>>(H, bn_x.ptr, mbn_x.ptr, vbn_x.ptr, dbn_x.ptr, lr, b1, b2, eps, 0.0f, c1, c2, clip);
        kAdamW<<<toU32((H + 255) / 256), 256, 0, stream_h>>>(H, bn_h.ptr, mbn_h.ptr, vbn_h.ptr, dbn_h.ptr, lr, b1, b2, eps, 0.0f, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();
        return MQL_TRUE;
    }

    MQL_BOOL SaveBest() override {
        if (!is_valid) return MQL_FALSE;
        if (!W_best.alloc(W.count) || !b_best.alloc(b.count)) return MQL_FALSE;
        if (!Wn_x_best.alloc(Wn_x.count) || !Wn_h_best.alloc(Wn_h.count)) return MQL_FALSE;
        if (!bn_x_best.alloc(bn_x.count) || !bn_h_best.alloc(bn_h.count)) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpy(W_best.ptr, W.ptr, W.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b_best.ptr, b.ptr, b.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(Wn_x_best.ptr, Wn_x.ptr, Wn_x.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(Wn_h_best.ptr, Wn_h.ptr, Wn_h.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(bn_x_best.ptr, bn_x.ptr, bn_x.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(bn_h_best.ptr, bn_h.ptr, bn_h.count * sizeof(float), cudaMemcpyDeviceToDevice));
        has_snapshot = true;
        return MQL_TRUE;
    }

    MQL_BOOL RestoreBest() override {
        if (!is_valid || !has_snapshot) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, W_best.ptr, W.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b.ptr, b_best.ptr, b.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(Wn_x.ptr, Wn_x_best.ptr, Wn_x.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(Wn_h.ptr, Wn_h_best.ptr, Wn_h.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(bn_x.ptr, bn_x_best.ptr, bn_x.count * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(bn_h.ptr, bn_h_best.ptr, bn_h.count * sizeof(float), cudaMemcpyDeviceToDevice));
        return MQL_TRUE;
    }
};

struct RNNLayer : public RecurrentLayer {
    SequenceLayerType GetType() const override { return SequenceLayerType::RNN; }
    int GetInputSize() const override { return input_size; }
    int GetHiddenSize() const override { return hidden_size; }
    float GetDropoutRate() const override { return dropout_rate; }
    int GetGateDim() const override { return hidden_size; }

    void FreeAll() {
        W.free(); b.free(); mW.free(); vW.free(); mb.free(); vb.free(); dW.free(); db.free();
        W_best.free(); b_best.free();
        h_init.free(); dx_buf.free();
        hx_cache.clear(); h_cache.clear();
        is_valid = false;
    }

    MQL_BOOL Init(int in_sz, int hid_sz, float drop_rate = 0.0f) {
        // FIX P08: no call to LSTMLayer::Init.
        FreeAll();
        input_size = in_sz; hidden_size = hid_sz; dropout_rate = drop_rate; use_dropout = (drop_rate > 0.0f);
        int concat_dim = input_size + hidden_size;
        int gate_dim = hidden_size;
        size_t w_size = (size_t)concat_dim * gate_dim;
        W.free(); b.free(); mW.free(); vW.free(); mb.free(); vb.free();
        if (!W.alloc(w_size) || !b.alloc(gate_dim)) return MQL_FALSE;
        if (!mW.alloc(w_size) || !mW.zero()) return MQL_FALSE;
        if (!vW.alloc(w_size) || !vW.zero()) return MQL_FALSE;
        if (!mb.alloc(gate_dim) || !mb.zero()) return MQL_FALSE;
        if (!vb.alloc(gate_dim) || !vb.zero()) return MQL_FALSE;
        std::vector<float> hW(w_size);
        std::mt19937 gen(std::random_device{}());
        float stddev = sqrtf(2.0f / (float)(concat_dim + gate_dim));
        std::normal_distribution<float> dist(0.0f, stddev);
        for (float& w : hW) w = dist(gen);
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, hW.data(), w_size * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK_RET(cudaMemset(b.ptr, 0, gate_dim * sizeof(float)));
        is_valid = true;
        return MQL_TRUE;
    }

    MQL_BOOL InitFromData(int in_sz, int hid_sz, float drop_rate = 0.0f) override { return Init(in_sz, hid_sz, drop_rate); }

    MQL_BOOL Forward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* x_seq, int seq_len, int batch, bool training,
        curandGenerator_t curand_gen) override
    {
        if (!is_valid || !blas_h || !stream_h || !x_seq) return MQL_FALSE;
        int H = hidden_size, I = input_size;
        int concat_dim = I + H, gate_dim = H;
        size_t hb_size = (size_t)H * batch;
        h_cache.resize(seq_len); hx_cache.resize(seq_len);
        if (!h_init.alloc(hb_size) || !h_init.zeroAsync(stream_h)) return MQL_FALSE;
        GPUMemory<float> preact;
        if (!preact.alloc((size_t)gate_dim * batch)) return MQL_FALSE; // FIX P09
        for (int t = 0; t < seq_len; t++) {
            if (!h_cache[t].alloc(hb_size)) return MQL_FALSE;
            if (!hx_cache[t].alloc((size_t)concat_dim * batch)) return MQL_FALSE;
            const float* h_prev = (t == 0) ? h_init.ptr : h_cache[t - 1].ptr;
            const float* x_t = x_seq + (size_t)t * batch * I;
            kConcatHX<<<toU32(((size_t)concat_dim * batch + 255) / 256), 256, 0, stream_h>>>(H, I, batch, h_prev, x_t, hx_cache[t].ptr);
            CUDA_CHECK_KERNEL_RET();
            float alpha = 1.0f, beta_zero = 0.0f;
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_T, CUBLAS_OP_N, gate_dim, batch, concat_dim,
                &alpha, W.ptr, concat_dim, hx_cache[t].ptr, concat_dim, &beta_zero, preact.ptr, gate_dim));
            dim3 th(16,16), bl(toU32((batch + 15) / 16), toU32((gate_dim + 15) / 16));
            kAddBiasInplace<<<bl, th, 0, stream_h>>>(gate_dim, batch, preact.ptr, b.ptr);
            CUDA_CHECK_KERNEL_RET();
            kRNNForward<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(H, batch, preact.ptr, h_cache[t].ptr);
            CUDA_CHECK_KERNEL_RET();
        }
        return ApplyOutputDropout(seq_len, batch, training, stream_h, curand_gen);
    }

    MQL_BOOL Backward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* dh_last, const float* dh_above_seq,
        int seq_len, int batch, const float* ones_ptr) override
    {
        if (!is_valid || !blas_h || !stream_h) return MQL_FALSE;
        int H = hidden_size, I = input_size;
        int concat_dim = I + H, gate_dim = H;
        size_t hb_size = (size_t)H * batch;
        if (!dW.alloc((size_t)concat_dim * gate_dim) || !dW.zeroAsync(stream_h)) return MQL_FALSE;
        if (!db.alloc(gate_dim) || !db.zeroAsync(stream_h)) return MQL_FALSE;
        if (!dx_buf.alloc((size_t)seq_len * batch * I)) return MQL_FALSE;
        GPUMemory<float> dh_cur, dhx, dpreact;
        if (!dh_cur.alloc(hb_size) || !dhx.alloc((size_t)concat_dim * batch) || !dpreact.alloc((size_t)gate_dim * batch)) return MQL_FALSE;
        if (dh_last) CUDA_CHECK_RET(cudaMemcpyAsync(dh_cur.ptr, dh_last, hb_size * sizeof(float), cudaMemcpyDeviceToDevice, stream_h));
        else if (!dh_cur.zeroAsync(stream_h)) return MQL_FALSE;
        float alpha = 1.0f, beta_zero = 0.0f, beta_one = 1.0f;
        for (int t = seq_len - 1; t >= 0; --t) {
            if (dh_above_seq) {
                const float* dh_top_t = dh_above_seq + (size_t)t * batch * H;
                kAddInplace<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(hb_size, dh_cur.ptr, dh_top_t);
                CUDA_CHECK_KERNEL_RET();
            }
            kRNNBackward<<<toU32((hb_size + 255) / 256), 256, 0, stream_h>>>(H, batch, dh_cur.ptr, h_cache[t].ptr, dpreact.ptr);
            CUDA_CHECK_KERNEL_RET();
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_T, concat_dim, gate_dim, batch,
                &alpha, hx_cache[t].ptr, concat_dim, dpreact.ptr, gate_dim, &beta_one, dW.ptr, concat_dim));
            CUBLAS_CHECK_RET(cublasSgemv(blas_h, CUBLAS_OP_N, gate_dim, batch,
                &alpha, dpreact.ptr, gate_dim, ones_ptr, 1, &beta_one, db.ptr, 1));
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_N, concat_dim, batch, gate_dim,
                &alpha, W.ptr, concat_dim, dpreact.ptr, gate_dim, &beta_zero, dhx.ptr, concat_dim));
            float* dx_t = dx_buf.ptr + (size_t)t * batch * I;
            kSplitDHX<<<toU32(((size_t)concat_dim * batch + 255) / 256), 256, 0, stream_h>>>(H, I, batch, dhx.ptr, dh_cur.ptr, dx_t);
            CUDA_CHECK_KERNEL_RET();
        }
        return MQL_TRUE;
    }

    MQL_BOOL Update(float lr, float c1, float c2, float wd, float clip,
        cudaStream_t stream_h) override
    {
        if (!is_valid || !stream_h) return MQL_FALSE;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        int concat_dim = input_size + hidden_size;
        int gate_dim = hidden_size;
        int nW = concat_dim * gate_dim;
        kAdamW<<<toU32((nW + 255) / 256), 256, 0, stream_h>>>(nW, W.ptr, mW.ptr, vW.ptr, dW.ptr, lr, b1, b2, eps, wd, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();
        kAdamW<<<toU32((gate_dim + 255) / 256), 256, 0, stream_h>>>(gate_dim, b.ptr, mb.ptr, vb.ptr, db.ptr, lr, b1, b2, eps, 0.0f, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();
        return MQL_TRUE;
    }

    MQL_BOOL SaveBest() override {
        if (!is_valid) return MQL_FALSE;
        int concat_dim = input_size + hidden_size;
        int gate_dim = hidden_size;
        size_t wSize = (size_t)concat_dim * gate_dim;
        if (!W_best.alloc(wSize) || !b_best.alloc(gate_dim)) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpy(W_best.ptr, W.ptr, wSize * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b_best.ptr, b.ptr, gate_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        has_snapshot = true;
        return MQL_TRUE;
    }

    MQL_BOOL RestoreBest() override {
        if (!is_valid || !has_snapshot) return MQL_FALSE;
        int concat_dim = input_size + hidden_size;
        int gate_dim = hidden_size;
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, W_best.ptr, (size_t)concat_dim * gate_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b.ptr, b_best.ptr, gate_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        return MQL_TRUE;
    }
};

// ============================================================================
// AttentionLayer (Transformer-ready placeholder)
// ============================================================================
struct AttentionLayer {
    int model_dim = 0;
    int heads = 0;
    bool is_valid = false;

    // Future extension points: MultiHeadAttention, FeedForward, LayerNorm, PositionalEncoding.
    // Buffers are kept column-major for cuBLAS/cuDNN compatibility.
    MQL_BOOL Init(int d_model, int n_heads) {
        model_dim = d_model;
        heads = n_heads;
        is_valid = (model_dim > 0 && heads > 0);
        return is_valid ? MQL_TRUE : MQL_FALSE;
    }
};

// ============================================================================
// OutputLayer (linear projection)
// ============================================================================
#include "src/graph_layers.cuh"

struct OutputLayer {
    int  in_dim = 0;
    int  out_dim = 0;
    bool is_valid = false;

    GPUMemory<float> W, b;
    GPUMemory<float> mW, vW, mb, vb;
    GPUMemory<float> dW, db;

    GPUMemory<float> W_best, b_best;
    bool has_snapshot = false;

    MQL_BOOL Init(int in_d, int out_d) {
        in_dim = in_d; out_dim = out_d;
        is_valid = false; has_snapshot = false;
        if (in_dim <= 0 || out_dim <= 0) return MQL_FALSE;

        size_t w_size = (size_t)in_dim * out_dim;
        if (!W.alloc(w_size))                    return MQL_FALSE;
        if (!b.alloc(out_dim) || !b.zero())     return MQL_FALSE;
        if (!mW.alloc(w_size) || !mW.zero())    return MQL_FALSE;
        if (!vW.alloc(w_size) || !vW.zero())    return MQL_FALSE;
        if (!mb.alloc(out_dim) || !mb.zero())    return MQL_FALSE;
        if (!vb.alloc(out_dim) || !vb.zero())    return MQL_FALSE;

        std::vector<float> hW(w_size);
        std::mt19937 gen(std::random_device{}());
        float stddev = sqrtf(2.0f / (float)(in_dim + out_dim));
        std::normal_distribution<float> dist(0.0f, stddev);
        for (float& w : hW) w = dist(gen);
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, hW.data(), w_size * sizeof(float), cudaMemcpyHostToDevice));

        is_valid = true;
        return MQL_TRUE;
    }

    MQL_BOOL InitFromData(int in_d, int out_d) {
        in_dim = in_d; out_dim = out_d;
        is_valid = false; has_snapshot = false;
        if (in_dim <= 0 || out_dim <= 0) return MQL_FALSE;

        size_t w_size = (size_t)in_dim * out_dim;
        if (!W.alloc(w_size))                    return MQL_FALSE;
        if (!b.alloc(out_dim))                   return MQL_FALSE;
        if (!mW.alloc(w_size) || !mW.zero())    return MQL_FALSE;
        if (!vW.alloc(w_size) || !vW.zero())    return MQL_FALSE;
        if (!mb.alloc(out_dim) || !mb.zero())    return MQL_FALSE;
        if (!vb.alloc(out_dim) || !vb.zero())    return MQL_FALSE;

        is_valid = true;
        return MQL_TRUE;
    }

    MQL_BOOL Forward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* h, float* Y, int batch)
    {
        if (!is_valid) return MQL_FALSE;
        float alpha = 1.0f, beta_val = 0.0f;
        CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, batch, in_dim, &alpha, W.ptr, in_dim, h, in_dim,
            &beta_val, Y, out_dim));
        dim3 threads(16, 16);
        dim3 blocks(toU32((batch + 15) / 16), toU32((out_dim + 15) / 16));
        kBiasLinear << <blocks, threads, 0, stream_h >> > (out_dim, batch, Y, b.ptr);
        CUDA_CHECK_KERNEL_RET();
        return MQL_TRUE;
    }

    MQL_BOOL Backward(cublasHandle_t blas_h, cudaStream_t stream_h,
        const float* dY, const float* h, float* dh_out,
        const float* ones_ptr, int batch)
    {
        if (!is_valid) return MQL_FALSE;
        float alpha = 1.0f, beta_val = 0.0f;

        if (!dW.alloc((size_t)in_dim * out_dim)) return MQL_FALSE;
        CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_T,
            in_dim, out_dim, batch, &alpha, h, in_dim, dY, out_dim,
            &beta_val, dW.ptr, in_dim));

        if (!db.alloc(out_dim)) return MQL_FALSE;
        CUBLAS_CHECK_RET(cublasSgemv(blas_h, CUBLAS_OP_N, out_dim, batch,
            &alpha, dY, out_dim, ones_ptr, 1, &beta_val, db.ptr, 1));

        if (dh_out) {
            CUBLAS_CHECK_RET(cublasSgemm(blas_h, CUBLAS_OP_N, CUBLAS_OP_N,
                in_dim, batch, out_dim, &alpha, W.ptr, in_dim, dY, out_dim,
                &beta_val, dh_out, in_dim));
        }
        return MQL_TRUE;
    }

    MQL_BOOL Update(float lr, float c1, float c2, float wd, float clip,
        cudaStream_t stream_h)
    {
        if (!is_valid) return MQL_FALSE;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        int nW = in_dim * out_dim;
        kAdamW << <toU32((nW + 255) / 256), 256, 0, stream_h >> > (
            nW, W.ptr, mW.ptr, vW.ptr, dW.ptr,
            lr, b1, b2, eps, wd, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();
        kAdamW << <toU32((out_dim + 255) / 256), 256, 0, stream_h >> > (
            out_dim, b.ptr, mb.ptr, vb.ptr, db.ptr,
            lr, b1, b2, eps, 0.0f, c1, c2, clip);
        CUDA_CHECK_KERNEL_RET();
        return MQL_TRUE;
    }

    MQL_BOOL SaveBest() {
        if (!is_valid) return MQL_FALSE;
        size_t wSize = (size_t)in_dim * out_dim;
        if (!W_best.alloc(wSize) || !b_best.alloc(out_dim)) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpy(W_best.ptr, W.ptr, wSize * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b_best.ptr, b.ptr, out_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        has_snapshot = true;
        return MQL_TRUE;
    }

    MQL_BOOL RestoreBest() {
        if (!is_valid || !has_snapshot) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpy(W.ptr, W_best.ptr, (size_t)in_dim * out_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK_RET(cudaMemcpy(b.ptr, b_best.ptr, out_dim * sizeof(float), cudaMemcpyDeviceToDevice));
        return MQL_TRUE;
    }
};

static double ComputeDeviceL2Norm(cudaStream_t stream_h, const float* buf, int n);

// ============================================================================
// Training scheduler abstraction
// ============================================================================
class LRScheduler {
public:
    virtual ~LRScheduler() = default;
    virtual float GetLR(int step, float base_lr) const = 0;
};

class CosineWarmupScheduler final : public LRScheduler {
public:
    int warmup_steps = 500;
    int total_steps = 50000;

    float GetLR(int step, float base_lr) const override {
        if (step < warmup_steps)
            return base_lr * ((float)(step + 1) / (float)std::max(1, warmup_steps));

        float progress = (float)(step - warmup_steps) /
            (float)std::max(1, total_steps - warmup_steps);
        progress = std::min(progress, 1.0f);
        float lr = base_lr * 0.5f * (1.0f + cosf(3.14159265f * progress));
        return std::max(lr, base_lr * 0.01f);
    }
};

// ============================================================================
// SequenceModel — Main network class
// ============================================================================
class SequenceModel {
    std::vector<std::unique_ptr<RecurrentLayer>> lstm_layers;
    std::vector<SequenceLayerType> layer_types;
    std::unique_ptr<OutputLayer> output_layer;

    int seq_len = 1;
    bool graph_mode = false;
    int graph_input = 0;
    int graph_output = -1;
    std::vector<dn::NodeSpec> graph_nodes;
    std::vector<GPUMemory<float>> graph_inputs, graph_values, graph_gradients;

    int OutputNode() const { return graph_mode ? graph_output : (int)lstm_layers.size()-1; }
    RecurrentLayer* OutputSource() const {
        int n=OutputNode();
        return n>=0 && n<(int)lstm_layers.size() ? lstm_layers[n].get() : nullptr;
    }


    GPUMemory<float> X_full, T_full;
    GPUMemory<float> ones;
    GPUMemory<float> mse_reduce_buf;
    GPUMemory<float> debug_sum;

    std::vector<GPUMemory<float>> inter_layer_ts;

    int loaded_samples = 0;
    int loaded_in_dim = 0;
    int loaded_out_dim = 0;

    unsigned long long step = 0;
    float b1_pow = 1.0f, b2_pow = 1.0f;
    float grad_clip = 5.0f;

    int mini_batch_size = 64;
    std::vector<int> host_indices;

    float base_lr = 0.001f;
    std::unique_ptr<LRScheduler> lr_scheduler;

    double last_full_train_mse = 0.0;

    bool init_ok = false;

    std::mt19937 host_rng;

    // Async training state
    std::atomic<int>  m_state{ TS_IDLE };
    std::atomic<bool> m_stop_flag{ false };
    std::thread       m_worker;
    std::atomic<double> m_final_mse{0.0};
    std::atomic<int> m_final_epochs{0};
    std::mutex m_worker_mtx;
    std::atomic<bool> m_closed{false};

    // Progress reporting
    TrainingProgress m_progress;
    // FIX P10: lazy diagnostic context (stream/cublas) reused by norm diagnostics.
    mutable GPUContext diag_ctx;
    mutable bool diag_ctx_ready = false;

    float GetScheduledLR(int current_step) const {
        if (lr_scheduler) return lr_scheduler->GetLR(current_step, base_lr);
        return base_lr;
    }

    MQL_BOOL ForwardGraph(GPUContext& ctx, const float* raw, int sl, int batch, bool training, float* y) {
        graph_inputs.resize(lstm_layers.size()); graph_values.resize(lstm_layers.size());
        int columns = sl*batch;
        for (size_t i=0; i<lstm_layers.size(); ++i) {
            auto& layer=*lstm_layers[i];
            auto& input=graph_inputs[i]; auto& output=graph_values[i];
            if (!input.alloc((size_t)columns*layer.input_size) ||
                !output.alloc((size_t)columns*layer.hidden_size)) return MQL_FALSE;
            if (graph_nodes[i].merge==1 && !input.zeroAsync(ctx.stream)) return MQL_FALSE;
            int offset=0;
            for (int parent : graph_nodes[i].parents) {
                int width=parent<0 ? graph_input : lstm_layers[parent]->hidden_size;
                const float* source=parent<0 ? raw : graph_values[parent].ptr;
                if (graph_nodes[i].merge==1)
                    kAddInplace<<<toU32(((size_t)columns*width+255)/256),256,0,ctx.stream>>>(columns*width,input.ptr,source);
                else {
                    kGraphSlice<<<toU32(((size_t)columns*width+255)/256),256,0,ctx.stream>>>(
                        columns,width,layer.input_size,offset,source,input.ptr,false);
                    offset+=width;
                }
                CUDA_CHECK_KERNEL_RET();
            }
            if (!layer.Forward(ctx.blas,ctx.stream,input.ptr,sl,batch,training,ctx.curand_gen)) return MQL_FALSE;
            for (int t=0; t<sl; ++t)
                CUDA_CHECK_RET(cudaMemcpyAsync(output.ptr+(size_t)t*batch*layer.hidden_size,
                    layer.GetOutputH(t,training),(size_t)batch*layer.hidden_size*sizeof(float),cudaMemcpyDeviceToDevice,ctx.stream));
        }
        return output_layer->Forward(ctx.blas,ctx.stream,OutputSource()->GetOutputH(sl-1,training),y,batch);
    }

    MQL_BOOL BackwardGraph(GPUContext& ctx, const float* final_gradient, int sl, int batch) {
        graph_gradients.resize(lstm_layers.size());
        for (size_t i=0; i<lstm_layers.size(); ++i) {
            if (!graph_gradients[i].alloc((size_t)sl*batch*lstm_layers[i]->hidden_size) ||
                !graph_gradients[i].zeroAsync(ctx.stream)) return MQL_FALSE;
        }
        int width=OutputSource()->hidden_size;
        CUDA_CHECK_RET(cudaMemcpyAsync(graph_gradients[graph_output].ptr+(size_t)(sl-1)*batch*width,
            final_gradient,(size_t)batch*width*sizeof(float),cudaMemcpyDeviceToDevice,ctx.stream));
        for (int i=(int)lstm_layers.size()-1; i>=0; --i) {
            auto& layer=*lstm_layers[i];
            if (!ApplyDropoutBackwardAllTimesteps(&layer,graph_gradients[i].ptr,sl,batch,ctx.stream) ||
                !layer.Backward(ctx.blas,ctx.stream,nullptr,graph_gradients[i].ptr,sl,batch,ones.ptr)) return MQL_FALSE;
            int offset=0;
            for (int parent : graph_nodes[i].parents) {
                int w=parent<0 ? graph_input : lstm_layers[parent]->hidden_size;
                if (parent>=0) {
                    kGraphSlice<<<toU32(((size_t)sl*batch*w+255)/256),256,0,ctx.stream>>>(
                        sl*batch,w,layer.input_size,graph_nodes[i].merge ? 0 : offset,
                        layer.dx_buf.ptr,graph_gradients[parent].ptr,true);
                    CUDA_CHECK_KERNEL_RET();
                }
                if (!graph_nodes[i].merge) offset+=w;
            }
        }
        return MQL_TRUE;
    }

    MQL_BOOL ForwardFull(GPUContext& ctx, const float* X_timestep_major,
        int sl, int batch, bool training, float* Y_buf)
    {
        if (graph_mode) return ForwardGraph(ctx,X_timestep_major,sl,batch,training,Y_buf);
        int nLayers = (int)lstm_layers.size();
        if (nLayers == 0 || !output_layer || !output_layer->is_valid)
            return MQL_FALSE;

        if ((int)inter_layer_ts.size() < std::max(0, nLayers - 1))
            inter_layer_ts.resize(std::max(0, nLayers - 1));

        for (int li = 0; li < nLayers; li++) {
            RecurrentLayer* layer = lstm_layers[li].get();

            if (li == 0) {
                if (!layer->Forward(ctx.blas, ctx.stream, X_timestep_major,
                    sl, batch, training, ctx.curand_gen))
                    return MQL_FALSE;
                continue;
            }

            RecurrentLayer* prev = lstm_layers[li - 1].get();
            int H_prev = prev->hidden_size;

            size_t needed = (size_t)H_prev * sl * batch;
            GPUMemory<float>& buf = inter_layer_ts[li - 1];
            if (!buf.alloc(needed)) return MQL_FALSE;

            bool contiguous = (sl > 0);
            if (contiguous) {
                const float* base = prev->GetOutputH(0, training);
                size_t stride = (size_t)H_prev * batch;
                for (int t = 1; t < sl; ++t) {
                    if (prev->GetOutputH(t, training) != base + (size_t)t * stride) {
                        contiguous = false; break;
                    }
                }
                if (contiguous) {
                    // FIX P13: single async memcpy for contiguous timestep cache.
                    CUDA_CHECK_RET(cudaMemcpyAsync(buf.ptr, base, needed * sizeof(float),
                        cudaMemcpyDeviceToDevice, ctx.stream));
                }
            }
            if (!contiguous) {
                // FIX P13: gather all timesteps with one kernel when timesteps are non-contiguous.
                std::vector<const float*> host_ptrs(sl);
                for (int t = 0; t < sl; ++t) host_ptrs[t] = prev->GetOutputH(t, training);
                GPUMemory<const float*> dev_ptrs;
                if (!dev_ptrs.alloc(sl)) return MQL_FALSE;
                CUDA_CHECK_RET(cudaMemcpyAsync(dev_ptrs.ptr, host_ptrs.data(), (size_t)sl * sizeof(const float*),
                    cudaMemcpyHostToDevice, ctx.stream));
                int total = H_prev * batch * sl;
                kGatherTimesteps<<<toU32((total + 255) / 256), 256, 0, ctx.stream>>>(
                    H_prev, batch, sl, buf.ptr, dev_ptrs.ptr);
                CUDA_CHECK_KERNEL_RET();
            }

            if (!layer->Forward(ctx.blas, ctx.stream, buf.ptr,
                sl, batch, training, ctx.curand_gen))
                return MQL_FALSE;
        }

        RecurrentLayer* last_lstm = OutputSource();
        const float* h_last = last_lstm->GetOutputH(sl - 1, training);

        if (!output_layer->Forward(ctx.blas, ctx.stream, h_last, Y_buf, batch))
            return MQL_FALSE;

        return MQL_TRUE;
    }

    double ComputeFullTrainMSE(GPUContext& ctx) {
        if (loaded_samples <= 0 || !X_full.ptr || !T_full.ptr ||
            lstm_layers.empty() || !output_layer)
            return -1.0;

        int batch = loaded_samples;
        int out_dim = loaded_out_dim;
        int in_dim = loaded_in_dim;

        int eval_batch = std::min(batch, 256);

        GPUMemory<float> X_mb_ts, T_mb, Y_eval;
        GPUMemory<int>   idx;
        if (!X_mb_ts.alloc((size_t)eval_batch * seq_len * in_dim)) return -1.0;
        if (!T_mb.alloc((size_t)eval_batch * out_dim))             return -1.0;
        if (!idx.alloc(eval_batch))                                return -1.0;
        if (!Y_eval.alloc((size_t)out_dim * eval_batch))           return -1.0;
        if (!mse_reduce_buf.alloc(1))                              return -1.0;

        std::vector<int> hidx(eval_batch);
        double total_mse_sum = 0.0;
        int total_out = 0;

        for (int start = 0; start < batch; start += eval_batch) {
            int cur_batch = std::min(eval_batch, batch - start);
            for (int i = 0; i < cur_batch; i++) hidx[i] = start + i;

            CUDA_CHECK_MSE(cudaMemcpyAsync(idx.ptr, hidx.data(),
                (size_t)cur_batch * sizeof(int), cudaMemcpyHostToDevice, ctx.stream));

            int total_x = cur_batch * seq_len * in_dim;
            kGatherTransposeSeq << <toU32((total_x + 255) / 256), 256, 0, ctx.stream >> > (
                cur_batch, seq_len, in_dim, idx.ptr, X_full.ptr, X_mb_ts.ptr);
            CUDA_CHECK_MSE(cudaGetLastError());

            int total_t = cur_batch * out_dim;
            kGatherRows << <toU32((total_t + 255) / 256), 256, 0, ctx.stream >> > (
                out_dim, cur_batch, T_full.ptr, idx.ptr, T_mb.ptr);
            CUDA_CHECK_MSE(cudaGetLastError());

            if (!ForwardFull(ctx, X_mb_ts.ptr, seq_len, cur_batch, false, Y_eval.ptr))
                return -1.0;

            int nOut = cur_batch * out_dim;
            CUDA_CHECK_MSE(cudaMemsetAsync(mse_reduce_buf.ptr, 0, sizeof(float), ctx.stream));

            kMSEReduceWarp << <std::min((nOut + 255) / 256, 1024), 256, 0, ctx.stream >> > (
                nOut, Y_eval.ptr, T_mb.ptr, mse_reduce_buf.ptr);
            CUDA_CHECK_MSE(cudaGetLastError());

            float sum = 0.0f;
            CUDA_CHECK_MSE(cudaMemcpyAsync(&sum, mse_reduce_buf.ptr,
                sizeof(float), cudaMemcpyDeviceToHost, ctx.stream));
            CUDA_CHECK_MSE(cudaStreamSynchronize(ctx.stream));

            total_mse_sum += (double)sum;
            total_out += nOut;
        }

        if (total_out <= 0) return -1.0;
        return total_mse_sum / (double)total_out;
    }

    MQL_BOOL ApplyDropoutBackwardAllTimesteps(
        RecurrentLayer* layer, float* grad_buf, int seq_len, int batch,
        cudaStream_t stream_h)
    {
        if (!layer->use_dropout || layer->dropout_rate <= 0.0f)
            return MQL_TRUE;

        size_t hb_size = (size_t)layer->hidden_size * batch;
        int total_hb = (int)hb_size;

        for (int t = 0; t < seq_len; t++) {
            if (t < (int)layer->dropout_mask_valid.size() &&
                layer->dropout_mask_valid[t] &&
                t < (int)layer->dropout_mask.size() &&
                layer->dropout_mask[t].ptr)
            {
                float* g_t = grad_buf + (size_t)t * hb_size;
                kDropoutBackward << <toU32((total_hb + 255) / 256), 256, 0, stream_h >> > (
                    total_hb, g_t, layer->dropout_mask[t].ptr, layer->dropout_rate);
            }
        }
        CUDA_CHECK_KERNEL_RET();
        return MQL_TRUE;
    }

    MQL_BOOL TrainInternal(GPUContext& ctx, int max_epochs,
        double target_mse, double lr, double wd)
    {
        if (!init_ok || !ctx.ok || loaded_samples <= 0 ||
            lstm_layers.empty() || !output_layer || !output_layer->is_valid)
            return MQL_FALSE;

        if (!ValidateShape(loaded_samples, loaded_in_dim * seq_len, loaded_out_dim, 0)) {
            SetError(L"Training buffers exceed supported tensor dimensions");
            return MQL_FALSE;
        }
        base_lr = (float)lr;
        int batch = loaded_samples;
        int out_dim = loaded_out_dim;
        int in_dim = loaded_in_dim;
        int nLayers = (int)lstm_layers.size();
        int H_last = OutputSource()->hidden_size;

        int nMiniBatches = 1 + (batch - 1) / mini_batch_size;
        const int total_schedule_steps = max_epochs * nMiniBatches;
        int warmup_steps = total_schedule_steps / 10;
        if (warmup_steps < 1) warmup_steps = 1;
        if (warmup_steps > 500) warmup_steps = 500;
        if (auto* cosine = dynamic_cast<CosineWarmupScheduler*>(lr_scheduler.get())) {
            cosine->total_steps = std::max(1, total_schedule_steps);
            cosine->warmup_steps = warmup_steps;
        }

        // ── Progress init ──────────────────────────────────────────────
        m_progress.Reset();
        m_progress.total_epochs.store(max_epochs);
        m_progress.total_minibatches.store(nMiniBatches);
        {
            auto now = std::chrono::steady_clock::now().time_since_epoch();
            m_progress.start_time_ms.store(
                std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
        }
        // ───────────────────────────────────────────────────────────────

        GPUMemory<float> X_mb_ts, T_mb, Y_pred_mb, dLoss_mb, dh_buf_mb;
        GPUMemory<int>   mb_idx;

        size_t max_mb_x = (size_t)mini_batch_size * seq_len * in_dim;
        size_t max_mb_t = (size_t)mini_batch_size * out_dim;

        if (!X_mb_ts.alloc(max_mb_x))                          return MQL_FALSE;
        if (!T_mb.alloc(max_mb_t))                             return MQL_FALSE;
        if (!mb_idx.alloc(mini_batch_size))                    return MQL_FALSE;
        if (!Y_pred_mb.alloc(max_mb_t))                        return MQL_FALSE;
        if (!dLoss_mb.alloc(max_mb_t))                         return MQL_FALSE;
        if (!dh_buf_mb.alloc((size_t)mini_batch_size * H_last)) return MQL_FALSE;

        int max_b = std::max(batch, mini_batch_size);
        if (ones.count < (size_t)max_b) {
            if (!ones.alloc((size_t)max_b)) return MQL_FALSE;
            std::vector<float> h1((size_t)max_b, 1.0f);
            CUDA_CHECK_RET(cudaMemcpyAsync(ones.ptr, h1.data(),
                max_b * sizeof(float), cudaMemcpyHostToDevice, ctx.stream));
        }

        // Reusable buffer for grad-norm measurement
        GPUMemory<float> grad_norm_reduce;
        if (!grad_norm_reduce.alloc(1)) return MQL_FALSE;

        int final_epoch = 0;

        for (int epoch = 1; epoch <= max_epochs; ++epoch) {
            if (m_stop_flag.load()) break;

            // ── Progress: epoch start ──────────────────────────────────
            m_progress.current_epoch.store(epoch);
            m_progress.current_minibatch.store(0);
            // ───────────────────────────────────────────────────────────

            std::shuffle(host_indices.begin(), host_indices.end(), host_rng);

            for (int mb = 0; mb < nMiniBatches; mb++) {
                if (m_stop_flag.load()) break;

                int mb_start = mb * mini_batch_size;
                int mb_size = std::min(mini_batch_size, batch - mb_start);

                step++;
                b1_pow *= 0.9f;
                b2_pow *= 0.999f;
                float c1 = 1.0f / (1.0f - b1_pow);
                float c2 = 1.0f / (1.0f - b2_pow);
                float cur_lr = GetScheduledLR((epoch - 1) * nMiniBatches + mb);

                // ── Progress: minibatch update ─────────────────────────
                m_progress.current_minibatch.store(mb + 1);
                m_progress.current_lr.store(cur_lr);
                m_progress.total_steps.store((int)step);
                {
                    float done_epochs = (float)(epoch - 1)
                        + (float)(mb + 1) / (float)nMiniBatches;
                    m_progress.progress_pct.store(
                        done_epochs / (float)max_epochs * 100.0f);
                    m_progress.UpdateTiming();
                }
                // ───────────────────────────────────────────────────────

                CUDA_CHECK_RET(cudaMemcpyAsync(mb_idx.ptr,
                    host_indices.data() + mb_start,
                    (size_t)mb_size * sizeof(int),
                    cudaMemcpyHostToDevice, ctx.stream));

                int total_x = mb_size * seq_len * in_dim;
                kGatherTransposeSeq << <toU32((total_x + 255) / 256), 256, 0, ctx.stream >> > (
                    mb_size, seq_len, in_dim, mb_idx.ptr, X_full.ptr, X_mb_ts.ptr);
                CUDA_CHECK_KERNEL_RET();

                int total_t = mb_size * out_dim;
                kGatherRows << <toU32((total_t + 255) / 256), 256, 0, ctx.stream >> > (
                    out_dim, mb_size, T_full.ptr, mb_idx.ptr, T_mb.ptr);
                CUDA_CHECK_KERNEL_RET();

                if (!ForwardFull(ctx, X_mb_ts.ptr, seq_len, mb_size, true, Y_pred_mb.ptr))
                    return MQL_FALSE;

                int nOut = mb_size * out_dim;
                kMSEGrad << <toU32((nOut + 255) / 256), 256, 0, ctx.stream >> > (
                    nOut, Y_pred_mb.ptr, T_mb.ptr, dLoss_mb.ptr);
                CUDA_CHECK_KERNEL_RET();

                // --- BACKWARD ---
                RecurrentLayer* last_lstm = OutputSource();
                const float* h_for_output = last_lstm->GetOutputH(seq_len - 1, true);
                bool used_dropout_on_h =
                    (h_for_output != last_lstm->h_cache[seq_len - 1].ptr);

                if (!output_layer->Backward(ctx.blas, ctx.stream, dLoss_mb.ptr,
                    h_for_output, dh_buf_mb.ptr, ones.ptr, mb_size))
                    return MQL_FALSE;

                if (graph_mode) {
                    if (!BackwardGraph(ctx,dh_buf_mb.ptr,seq_len,mb_size)) return MQL_FALSE;
                } else {
                if (used_dropout_on_h) {
                    size_t hb_size = (size_t)H_last * mb_size;
                    int total_hb = (int)hb_size;
                    if (seq_len > 0 &&
                        (int)last_lstm->dropout_mask_valid.size() >= seq_len &&
                        last_lstm->dropout_mask_valid[seq_len - 1] &&
                        (int)last_lstm->dropout_mask.size() >= seq_len &&
                        last_lstm->dropout_mask[seq_len - 1].ptr)
                    {
                        kDropoutBackward << <toU32((total_hb + 255) / 256), 256, 0, ctx.stream >> > (
                            total_hb, dh_buf_mb.ptr,
                            last_lstm->dropout_mask[seq_len - 1].ptr,
                            last_lstm->dropout_rate);
                        CUDA_CHECK_KERNEL_RET();
                    }
                }

                for (int li = nLayers - 1; li >= 0; li--) {
                    RecurrentLayer* layer = lstm_layers[li].get();
                    const float* dh_last_ptr = nullptr;
                    const float* dh_above = nullptr;

                    if (li == nLayers - 1) {
                        dh_last_ptr = dh_buf_mb.ptr;
                    }
                    else {
                        RecurrentLayer* next_layer = lstm_layers[li + 1].get();
                        if (!ApplyDropoutBackwardAllTimesteps(
                            layer, next_layer->dx_buf.ptr, seq_len, mb_size,
                            ctx.stream))
                            return MQL_FALSE;
                        dh_above = next_layer->dx_buf.ptr;
                    }

                    if (!layer->Backward(ctx.blas, ctx.stream, dh_last_ptr,
                        dh_above, seq_len, mb_size, ones.ptr))
                        return MQL_FALSE;
                }

                }

                // FIX P07: global gradient norm clipping across all trainable tensors.
                struct GradBuf { float* p; int n; };
                std::vector<GradBuf> grads;
                for (int li = 0; li < nLayers; ++li) {
                    RecurrentLayer* l = lstm_layers[li].get();
                    if (l->dW.ptr && l->dW.count) grads.push_back({ l->dW.ptr, (int)l->dW.count });
                    if (l->db.ptr && l->db.count) grads.push_back({ l->db.ptr, (int)l->db.count });
                    if (auto* g = dynamic_cast<GRULayer*>(l)) {
                        if (g->dWn_x.ptr && g->dWn_x.count) grads.push_back({ g->dWn_x.ptr, (int)g->dWn_x.count });
                        if (g->dWn_h.ptr && g->dWn_h.count) grads.push_back({ g->dWn_h.ptr, (int)g->dWn_h.count });
                        if (g->dbn_x.ptr && g->dbn_x.count) grads.push_back({ g->dbn_x.ptr, (int)g->dbn_x.count });
                        if (g->dbn_h.ptr && g->dbn_h.count) grads.push_back({ g->dbn_h.ptr, (int)g->dbn_h.count });
                    }
                }
                if (output_layer) {
                    if (output_layer->dW.ptr && output_layer->dW.count) grads.push_back({ output_layer->dW.ptr, (int)output_layer->dW.count });
                    if (output_layer->db.ptr && output_layer->db.count) grads.push_back({ output_layer->db.ptr, (int)output_layer->db.count });
                }
                CUDA_CHECK_RET(cudaMemsetAsync(grad_norm_reduce.ptr, 0, sizeof(float), ctx.stream));
                for (const auto& g : grads) {
                    kL2NormReduceWarp<<<std::min((g.n + 255) / 256, 1024), 256, 0, ctx.stream>>>(g.n, g.p, grad_norm_reduce.ptr);
                }
                CUDA_CHECK_KERNEL_RET();
                float gsum = 0.0f;
                CUDA_CHECK_RET(cudaMemcpyAsync(&gsum, grad_norm_reduce.ptr, sizeof(float), cudaMemcpyDeviceToHost, ctx.stream));
                CUDA_CHECK_RET(cudaStreamSynchronize(ctx.stream));
                if (!std::isfinite(gsum)) {
                    SetError(L"Non-finite gradient norm; reduce learning rate or rescale inputs");
                    return MQL_FALSE;
                }
                float gnorm = sqrtf(std::max(0.0f, gsum));
                if (grad_clip > 0.0f && gnorm > grad_clip && gnorm > 1e-12f) {
                    float scale = grad_clip / gnorm;
                    for (const auto& g : grads) {
                        kScaleGradients<<<toU32((g.n + 255) / 256), 256, 0, ctx.stream>>>(g.n, g.p, scale);
                    }
                    CUDA_CHECK_KERNEL_RET();
                }

                // Update all layers
                for (int li = 0; li < nLayers; li++)
                    if (!lstm_layers[li]->Update(cur_lr, c1, c2, (float)wd,
                        grad_clip, ctx.stream))
                        return MQL_FALSE;
                if (!output_layer->Update(cur_lr, c1, c2, (float)wd,
                    grad_clip, ctx.stream))
                    return MQL_FALSE;

                m_progress.grad_norm.store(gnorm);

            }

            final_epoch = epoch;

            bool collect = (epoch == 1 || epoch == max_epochs || (epoch % 50) == 0);
            if (collect) {
                last_full_train_mse = ComputeFullTrainMSE(ctx);
                if (!std::isfinite(last_full_train_mse) || last_full_train_mse < 0.0) {
                    SetError(L"Loss evaluation failed or training diverged");
                    return MQL_FALSE;
                }

                // ── Progress: MSE update ───────────────────────────────
                m_progress.last_mse.store((float)last_full_train_mse);
                float cur_best = m_progress.best_mse.load();
                if ((float)last_full_train_mse < cur_best)
                    m_progress.best_mse.store((float)last_full_train_mse);
                // ───────────────────────────────────────────────────────

                if (target_mse > 0.0 && last_full_train_mse >= 0.0 &&
                    last_full_train_mse <= target_mse)
                    break;
            }
        }

        // ── Progress: final ────────────────────────────────────────────
        m_progress.progress_pct.store(100.0f);
        m_progress.UpdateTiming();
        // ───────────────────────────────────────────────────────────────

        // Always evaluate the actual final weights, including after cancellation.
        last_full_train_mse = ComputeFullTrainMSE(ctx);
        if (!std::isfinite(last_full_train_mse) || last_full_train_mse < 0.0) {
            SetError(L"Final loss evaluation failed or produced a non-finite value");
            return MQL_FALSE;
        }
        m_progress.best_mse.store(std::min(m_progress.best_mse.load(), (float)last_full_train_mse));
        m_progress.eta_ms.store(0);

        m_progress.last_mse.store((float)last_full_train_mse);

        m_final_mse = last_full_train_mse;
        m_final_epochs = final_epoch;
        return MQL_TRUE;
    }

public:
    std::shared_mutex net_mtx;

    float GetOutputMin()  const { return 0.0f; }
    float GetOutputMax()  const { return 0.0f; }
    float GetGradNorm()   const {
        if (!diag_ctx_ready) {
            diag_ctx_ready = diag_ctx.Init(0);
        }
        if (!diag_ctx_ready) return 0.0f;

        double sq_sum = 0.0;
        for (const auto& l : lstm_layers) {
            if (l->dW.ptr && l->dW.count > 0) {
                double n = ComputeDeviceL2Norm(diag_ctx.stream, l->dW.ptr, (int)l->dW.count);
                sq_sum += n * n;
            }
            if (l->db.ptr && l->db.count > 0) {
                double n = ComputeDeviceL2Norm(diag_ctx.stream, l->db.ptr, (int)l->db.count);
                sq_sum += n * n;
            }
            if (const auto* g = dynamic_cast<const GRULayer*>(l.get())) {
                for (const auto* buf : { &g->dWn_x, &g->dWn_h, &g->dbn_x, &g->dbn_h }) {
                    if (buf->ptr && buf->count) {
                        double n = ComputeDeviceL2Norm(diag_ctx.stream, buf->ptr, (int)buf->count);
                        sq_sum += n * n;
                    }
                }
            }
        }
        if (output_layer) {
            if (output_layer->dW.ptr && output_layer->dW.count > 0) {
                double n = ComputeDeviceL2Norm(diag_ctx.stream, output_layer->dW.ptr,
                    (int)output_layer->dW.count);
                sq_sum += n * n;
            }
            if (output_layer->db.ptr && output_layer->db.count > 0) {
                double n = ComputeDeviceL2Norm(diag_ctx.stream, output_layer->db.ptr,
                    (int)output_layer->db.count);
                sq_sum += n * n;
            }
        }

        return (float)std::sqrt(sq_sum);
    }
    int   GetLayerCount() const { return (int)lstm_layers.size() + (output_layer ? 1 : 0); }
    float GetLayerWeightNorm(int layer_idx) const {
        if (!diag_ctx_ready) {
            diag_ctx_ready = diag_ctx.Init(0);
        }
        if (!diag_ctx_ready) return 0.0f;

        if (layer_idx >= 0 && layer_idx < (int)lstm_layers.size()) {
            const RecurrentLayer* layer = lstm_layers[(size_t)layer_idx].get();
            if (!layer->W.ptr || layer->W.count == 0) return 0.0f;
            return (float)ComputeDeviceL2Norm(diag_ctx.stream, layer->W.ptr, (int)layer->W.count);
        }

        if (output_layer && layer_idx == (int)lstm_layers.size()) {
            if (!output_layer->W.ptr || output_layer->W.count == 0) return 0.0f;
            return (float)ComputeDeviceL2Norm(diag_ctx.stream, output_layer->W.ptr,
                (int)output_layer->W.count);
        }

        return 0.0f;
    }
    float GetLayerGradNorm(int)   const { return 0.0f; }
    float GetLayerActMin(int)     const { return 0.0f; }
    float GetLayerActMax(int)     const { return 0.0f; }
    float GetLayerAliveRatio(int) const { return 1.0f; }
    bool  IsInitOK()              const { return init_ok; }

    // Lock-free async interface (atomics only)
    int GetStatus() const { return m_state.load(); }

    void GetResult(double& mse, int& ep) const {
        mse = m_final_mse.load();
        ep = m_final_epochs.load();
    }

    void StopTraining() {
        m_stop_flag.store(true);
    }
    void WaitForTrainingComplete() {
        std::lock_guard<std::mutex> worker_lock(m_worker_mtx);
        if (m_worker.joinable()) m_worker.join();
    }

    // ── Progress getters (all lock-free) ───────────────────────────────
    int       GetProgressEpoch()            const { return m_progress.current_epoch.load(); }
    int       GetProgressTotalEpochs()      const { return m_progress.total_epochs.load(); }
    int       GetProgressMiniBatch()        const { return m_progress.current_minibatch.load(); }
    int       GetProgressTotalMiniBatches() const { return m_progress.total_minibatches.load(); }
    float     GetProgressLR()               const { return m_progress.current_lr.load(); }
    float     GetProgressMSE()              const { return m_progress.last_mse.load(); }
    float     GetProgressBestMSE()          const { return m_progress.best_mse.load(); }
    float     GetProgressGradNorm()         const { return m_progress.grad_norm.load(); }
    int       GetProgressTotalSteps()       const { return m_progress.total_steps.load(); }
    float     GetProgressPercent()          const { return m_progress.progress_pct.load(); }
    long long GetProgressElapsedMs()        const { return m_progress.elapsed_ms.load(); }
    long long GetProgressETAMs()            const { return m_progress.eta_ms.load(); }
    // ───────────────────────────────────────────────────────────────────

    MQL_BOOL StartTrainingAsync_Locked(int max_epochs, double target_mse,
        double lr, double wd)
    {
        if (m_closed.load() || m_state.load() == TS_TRAINING) {
            SetError(L"Model is closed or already training");
            return MQL_FALSE;
        }
        if (!dn::training(max_epochs, target_mse, lr, wd) ||
            loaded_samples <= 0 || lstm_layers.empty() || !output_layer ||
            !dn::product(max_epochs, 1 + (loaded_samples - 1) / mini_batch_size)) {
            SetError(L"Invalid training parameters or no loaded training data");
            return MQL_FALSE;
        }
        std::lock_guard<std::mutex> worker_lock(m_worker_mtx);
        if (m_worker.joinable()) m_worker.join();
        m_stop_flag.store(false);
        // Clear cancellation before checking closed, so a racing Close cannot lose its stop request.
        if (m_closed.load()) { SetError(L"Model is closed"); return MQL_FALSE; }
        m_final_mse.store(0.0);
        m_final_epochs.store(0);
        m_progress.Reset();
        m_state.store(TS_TRAINING);
        try {
            m_worker = std::thread([this, max_epochs, target_mse, lr, wd]() {
                MQL_BOOL result = MQL_FALSE;
                {
                    std::unique_lock<std::shared_mutex> excl_lock(net_mtx);
                    try {
                        GPUContext ctx;
                        if (ctx.Init(0)) {
                            result = TrainInternal(ctx, max_epochs, target_mse, lr, wd);
                            if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
                                SetError(L"Training stream synchronization failed");
                                result = MQL_FALSE;
                            }
                        }
                    } catch (const std::exception& e) {
                        SetError(L"Training exception: %S", e.what());
                    } catch (...) {
                        SetError(L"Unknown training exception");
                    }
                }
                m_state.store(result ? TS_COMPLETED : TS_ERROR);
            });
        } catch (const std::exception& e) {
            m_state.store(TS_ERROR);
            SetError(L"Cannot start training thread: %S", e.what());
            return MQL_FALSE;
        }

        return MQL_TRUE;
    }

    SequenceModel() : host_rng(std::random_device{}()) {
        init_ok = false;
        lr_scheduler = std::make_unique<CosineWarmupScheduler>();
        if (cudaSetDevice(0) != cudaSuccess) return;
        init_ok = true;
    }

    ~SequenceModel() {
        m_stop_flag.store(true);
        if (m_worker.joinable()) m_worker.join();
        lstm_layers.clear();
        layer_types.clear();
        output_layer.reset();
    }

    MQL_BOOL BeginGraph(int features, int sequence) {
        if (!dn::product(features,sequence)) { SetError(L"Invalid graph input dimensions"); return MQL_FALSE; }
        lstm_layers.clear(); layer_types.clear(); output_layer.reset();
        graph_nodes.clear(); graph_inputs.clear(); graph_values.clear(); graph_gradients.clear();
        inter_layer_ts.clear(); InvalidateBatch(); serialize_buf.clear();
        graph_mode=true; graph_input=features; graph_output=-1; seq_len=sequence;
        step=0; b1_pow=b2_pow=1.0f; m_progress.Reset(); m_state.store(TS_IDLE);
        m_final_mse.store(0); m_final_epochs.store(0);
        return MQL_TRUE;
    }
    int AddGraphNode(int type,int width,int activation,double drop,const int* parents,int count,int merge) {
        if (!graph_mode || !parents || count<=0 || count>64 || graph_nodes.size()>=1024 ||
            type<0 || type>4 || activation<0 || activation>3 || (type!=3 && activation!=0)) {
            SetError(L"Invalid graph node configuration"); return -1;
        }
        dn::NodeSpec spec; spec.activation=activation; spec.merge=merge;
        spec.parents.assign(parents,parents+count);
        std::vector<int> widths;
        for (const auto& l : lstm_layers) widths.push_back(l->hidden_size);
        int in=dn::merged_width(spec,graph_input,widths);
        if (type==4 && width==0) width=in;
        if (!dn::layer(in,width,drop) || (type==4 && width!=in)) {
            SetError(L"Invalid graph width or dropout"); return -1;
        }
        std::unique_ptr<RecurrentLayer> layer;
        if (type==0) layer=std::make_unique<LSTMLayer>();
        else if (type==1) layer=std::make_unique<GRULayer>();
        else if (type==2) layer=std::make_unique<RNNLayer>();
        else layer=std::make_unique<PointwiseLayer>(activation,type==4);
        if (!layer->Init(in,width,(float)drop)) return -1;
        auto disk_type=layer->GetType();
        // Reserve all containers before committing a new node.
        lstm_layers.reserve(lstm_layers.size()+1); layer_types.reserve(layer_types.size()+1);
        graph_nodes.reserve(graph_nodes.size()+1);
        lstm_layers.push_back(std::move(layer)); layer_types.push_back(disk_type); graph_nodes.push_back(std::move(spec));
        output_layer.reset(); graph_output=-1; InvalidateBatch();
        return (int)graph_nodes.size()-1;
    }
    MQL_BOOL SetGraphOutput(int node,int out) {
        if (!graph_mode || !dn::all_reach_output(graph_nodes,node) ||
            !dn::product(lstm_layers[node]->hidden_size,out)) {
            SetError(L"Every graph node must reach the selected output; output width must be positive"); return MQL_FALSE;
        }
        auto head=std::make_unique<OutputLayer>();
        if (!head->Init(lstm_layers[node]->hidden_size,out)) return MQL_FALSE;
        output_layer=std::move(head); graph_output=node; InvalidateBatch();
        return MQL_TRUE;
    }
    int GetInputDim() const { return graph_mode ? graph_input : lstm_layers.empty() ? 0 : lstm_layers.front()->input_size; }
    int GetOutputDim() const { return output_layer ? output_layer->out_dim : 0; }
    int GetSequenceLength() const { return seq_len; }

    bool IsClosed() const { return m_closed.load(); }
    void Close() {
        m_closed.store(true);
        StopTraining();
        WaitForTrainingComplete();
        std::unique_lock<std::shared_mutex> lock(net_mtx);
    }
    void InvalidateBatch() {
        loaded_samples = loaded_in_dim = loaded_out_dim = 0;
        X_full.free(); T_full.free(); host_indices.clear();
    }
    void SetGradClip(float v) { grad_clip = v; }
    void SetSequenceLength(int sl) {
        if (sl != seq_len) InvalidateBatch();
        seq_len = sl;
    }
    void SetMiniBatchSize(int mbs) { mini_batch_size = mbs; }

    // Used only by the optional RemindNN trainer. DN_Train keeps its historical
    // per-call cosine schedule unless this handle explicitly opts out.
    void UseExternalRate(unsigned seed) {
        host_rng.seed(seed);
        // Rychlost řídím podle validace. Kdyby mi do toho ještě kecal kosinus, můžu rovnou házet korunou.
        lr_scheduler.reset();
    }

    bool ValidateShape(int batch, int in_dim, int out_dim, int layout) const {
        if (layout != 0 || seq_len <= 0 || in_dim <= 0 || in_dim % seq_len ||
            !dn::product(batch, in_dim) || !dn::product(batch, out_dim)) return false;
        int features = in_dim / seq_len;
        int work_batch = std::max(batch, mini_batch_size);
        if (!dn::product(work_batch, in_dim) || !dn::product(work_batch, out_dim)) return false;
        if (graph_mode) {
            if (features!=graph_input || !dn::all_reach_output(graph_nodes,graph_output)) return false;
            for (const auto& l : lstm_layers) {
                if (!dn::product(work_batch,l->input_size,seq_len) || !dn::product(work_batch,l->hidden_size,seq_len) ||
                    !dn::product(work_batch,l->hidden_size,4) || !dn::product(work_batch,l->input_size+l->hidden_size)) return false;
            }
            return dn::product(OutputSource()->hidden_size,out_dim);
        }
        for (const auto& l : lstm_layers) {
            if (!dn::layer(features, l->hidden_size, l->dropout_rate) ||
                (l->input_size != 0 && l->input_size != features) ||
                !dn::product(work_batch, l->hidden_size, seq_len) ||
                !dn::product(work_batch, l->hidden_size, 4) ||
                !dn::product(work_batch, features + l->hidden_size)) return false;
            features = l->hidden_size;
        }
        return !lstm_layers.empty() && dn::product(features, out_dim);
    }

    MQL_BOOL AddTypedLayer(SequenceLayerType lt, int in_dim, int hidden_size, float dropout = 0.0f) {
        if (graph_mode) { SetError(L"Use DN_AddGraphNode while building a graph"); return MQL_FALSE; }
        if (!init_ok || lstm_layers.size() >= 1024 || !dn::layer(in_dim, hidden_size, dropout) ||
            (in_dim > 0 && !lstm_layers.empty() && in_dim != lstm_layers.back()->hidden_size)) {
            SetError(L"Invalid recurrent layer dimensions or dropout");
            return MQL_FALSE;
        }
        std::unique_ptr<RecurrentLayer> l;
        if (lt == SequenceLayerType::GRU) l = std::make_unique<GRULayer>();
        else if (lt == SequenceLayerType::RNN) l = std::make_unique<RNNLayer>();
        else l = std::make_unique<LSTMLayer>();
        if (in_dim > 0) {
            if (!l->Init(in_dim, hidden_size, dropout)) return MQL_FALSE;
        }
        else {
            l->input_size = 0; l->hidden_size = hidden_size;
            l->is_valid = false; l->use_dropout = (dropout > 0.0f);
            l->dropout_rate = dropout;
        }
        lstm_layers.push_back(std::move(l));
        layer_types.push_back(lt);
        output_layer.reset();
        InvalidateBatch();
        return MQL_TRUE;
    }

    MQL_BOOL AddLSTMLayer(int in_dim, int hidden_size, float dropout = 0.0f) {
        return AddTypedLayer(SequenceLayerType::LSTM, in_dim, hidden_size, dropout);
    }

    MQL_BOOL AddGRULayer(int in_dim, int hidden_size, float dropout = 0.0f) {
        return AddTypedLayer(SequenceLayerType::GRU, in_dim, hidden_size, dropout);
    }

    MQL_BOOL AddRNNLayer(int in_dim, int hidden_size, float dropout = 0.0f) {
        return AddTypedLayer(SequenceLayerType::RNN, in_dim, hidden_size, dropout);
    }

    MQL_BOOL SetOutputLayer(int out_dim) {
        if (graph_mode) return SetGraphOutput((int)lstm_layers.size()-1,out_dim);
        if (!init_ok || lstm_layers.empty() || !dn::product(lstm_layers.back()->hidden_size, out_dim)) {
            SetError(L"Invalid output dimensions or no recurrent layers");
            return MQL_FALSE;
        }
        auto next = std::make_unique<OutputLayer>();
        if (!next->Init(lstm_layers.back()->hidden_size, out_dim)) return MQL_FALSE;
        output_layer = std::move(next);
        InvalidateBatch();
        return MQL_TRUE;
    }

    MQL_BOOL AddLayer(int in, int out, int act, int use_ln, float dropout) {
        if (act < 0 || act > 2 || use_ln != 0) {
            SetError(L"Layer type must be 0 (LSTM), 1 (GRU), or 2 (RNN); layer normalization is unsupported");
            return MQL_FALSE;
        }
        if (act == 1) return AddGRULayer(in, out, dropout);
        if (act == 2) return AddRNNLayer(in, out, dropout);
        return AddLSTMLayer(in, out, dropout);
    }

    MQL_BOOL BindInputIfNeeded(int in_dim) {
        if (graph_mode) return in_dim==graph_input ? MQL_TRUE : MQL_FALSE;
        if (lstm_layers.empty()) return MQL_FALSE;
        RecurrentLayer* L0 = lstm_layers[0].get();
        if (L0->input_size != 0 && L0->input_size != in_dim) {
            SetError(L"Input feature count differs from model architecture");
            return MQL_FALSE;
        }
        if (!L0->is_valid) {
            return L0->Init(in_dim, L0->hidden_size, L0->dropout_rate);
        }
        return MQL_TRUE;
    }

    MQL_BOOL BindIntermediateLayers() {
        if (graph_mode) return MQL_TRUE;
        for (int i = 1; i < (int)lstm_layers.size(); i++) {
            int prev_hidden = lstm_layers[i - 1]->hidden_size;
            RecurrentLayer* cur = lstm_layers[i].get();
            if (!cur->is_valid || cur->input_size != prev_hidden) {
                float dr = cur->dropout_rate;
                int hs = cur->hidden_size;
                cur->FreeAll();
                if (!cur->Init(prev_hidden, hs, dr)) return MQL_FALSE;
            }
        }
        return MQL_TRUE;
    }

    MQL_BOOL SnapshotWeights() {
        for (auto& l : lstm_layers) if (!l->SaveBest()) return MQL_FALSE;
        if (output_layer) return output_layer->SaveBest();
        return MQL_TRUE;
    }

    MQL_BOOL RestoreWeights() {
        if (!output_layer || !output_layer->has_snapshot) {
            SetError(L"No complete weight snapshot"); return MQL_FALSE;
        }
        for (const auto& l : lstm_layers) if (!l->has_snapshot) {
            SetError(L"No complete weight snapshot"); return MQL_FALSE;
        }
        for (auto& l : lstm_layers) {
            if (!l->RestoreBest()) return MQL_FALSE;
            for (auto* buf : { &l->mW, &l->vW, &l->mb, &l->vb })
                if (!buf->zero()) return MQL_FALSE;
            if (auto* g = dynamic_cast<GRULayer*>(l.get())) {
                for (auto* buf : { &g->mWn_x, &g->vWn_x, &g->mWn_h, &g->vWn_h,
                    &g->mbn_x, &g->vbn_x, &g->mbn_h, &g->vbn_h })
                    if (!buf->zero()) return MQL_FALSE;
            }
        }
        if (!output_layer->RestoreBest()) return MQL_FALSE;
        for (auto* buf : { &output_layer->mW, &output_layer->vW, &output_layer->mb, &output_layer->vb })
            if (!buf->zero()) return MQL_FALSE;
        step = 0; b1_pow = b2_pow = 1.0f;
        return MQL_TRUE;
    }

    MQL_BOOL LoadBatch(const double* X, const double* T, int batch,
        int in_dim, int out_dim, int layout)
    {
        if (!init_ok || !X || !T || !ValidateShape(batch, in_dim, out_dim, layout) ||
            (output_layer && output_layer->out_dim != out_dim)) {
            SetError(L"Invalid training tensor shape, layout, or null buffer");
            return MQL_FALSE;
        }
        for (size_t i = 0; i < (size_t)batch * in_dim; ++i)
            if (!dn::finite_float(X[i])) { SetError(L"Non-finite input data"); return MQL_FALSE; }
        for (size_t i = 0; i < (size_t)batch * out_dim; ++i)
            if (!dn::finite_float(T[i])) { SetError(L"Non-finite target data"); return MQL_FALSE; }
        InvalidateBatch();

        GPUContext ctx;
        if (!ctx.Init(0)) return MQL_FALSE;

        int feature_dim = in_dim / seq_len;
        if (feature_dim * seq_len != in_dim) return MQL_FALSE;

        if (!BindInputIfNeeded(feature_dim)) return MQL_FALSE;
        if (!BindIntermediateLayers())       return MQL_FALSE;

        if (!output_layer || !output_layer->is_valid ||
            output_layer->out_dim != out_dim ||
            output_layer->in_dim != lstm_layers.back()->hidden_size) {
            output_layer = std::make_unique<OutputLayer>();
            if (!output_layer->Init(lstm_layers.back()->hidden_size, out_dim))
                return MQL_FALSE;
        }

        size_t nX = (size_t)batch * seq_len * feature_dim;
        size_t nT = (size_t)batch * out_dim;

        if (!X_full.alloc(nX) || !T_full.alloc(nT)) return MQL_FALSE;
        GPUMemory<double> tmpX, tmpT;
        if (!tmpX.alloc(nX) || !tmpT.alloc(nT)) return MQL_FALSE;

        CUDA_CHECK_RET(cudaMemcpyAsync(tmpX.ptr, X, nX * sizeof(double),
            cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK_RET(cudaMemcpyAsync(tmpT.ptr, T, nT * sizeof(double),
            cudaMemcpyHostToDevice, ctx.stream));

        // FIX P04/P12: launch supports large tensors with grid-stride kernels.
        kCopyD2F_vec4 << <std::min((int)((nX + 1023) / 1024), 65535), 256, 0, ctx.stream >> >
            ((int)nX, tmpX.ptr, X_full.ptr);
        kCopyD2F_vec4 << <std::min((int)((nT + 1023) / 1024), 65535), 256, 0, ctx.stream >> >
            ((int)nT, tmpT.ptr, T_full.ptr);

        int max_b = std::max(batch, mini_batch_size);
        if (ones.count < (size_t)max_b) {
            if (!ones.alloc((size_t)max_b)) return MQL_FALSE;
            std::vector<float> h1((size_t)max_b, 1.0f);
            CUDA_CHECK_RET(cudaMemcpyAsync(ones.ptr, h1.data(),
                max_b * sizeof(float), cudaMemcpyHostToDevice, ctx.stream));
        }
        if (!mse_reduce_buf.alloc(1)) return MQL_FALSE;

        host_indices.resize(batch);
        std::iota(host_indices.begin(), host_indices.end(), 0);
        CUDA_CHECK_KERNEL_RET();
        CUDA_CHECK_RET(cudaStreamSynchronize(ctx.stream));
        loaded_samples = batch;
        loaded_in_dim = feature_dim;
        loaded_out_dim = out_dim;
        last_full_train_mse = 0.0;
        return MQL_TRUE;
    }

    MQL_BOOL PredictBatch(const double* X, int batch, int in_dim,
        int layout, double* out_Y)
    {
        if (!init_ok || !X || !out_Y || !output_layer ||
            !ValidateShape(batch, in_dim, output_layer->out_dim, layout)) {
            SetError(L"Invalid prediction shape, layout, null buffer, or missing output layer");
            return MQL_FALSE;
        }
        for (size_t i = 0; i < (size_t)batch * in_dim; ++i)
            if (!dn::finite_float(X[i])) { SetError(L"Non-finite prediction data"); return MQL_FALSE; }

        GPUContext ctx;
        if (!ctx.Init(0)) return MQL_FALSE;

        int feature_dim = in_dim / seq_len;
        if (feature_dim * seq_len != in_dim) return MQL_FALSE;
        if (!BindInputIfNeeded(feature_dim)) return MQL_FALSE;
        if (!BindIntermediateLayers())       return MQL_FALSE;

        if (!output_layer || !output_layer->is_valid) return MQL_FALSE;

        int out_dim = output_layer->out_dim;
        size_t nX = (size_t)in_dim * batch;
        size_t nY = (size_t)out_dim * batch;

        GPUMemory<float>  X_float, X_ts, Y_float;
        GPUMemory<double> tmpDX, outDY;

        if (!X_float.alloc(nX) || !tmpDX.alloc(nX)) return MQL_FALSE;
        CUDA_CHECK_RET(cudaMemcpyAsync(tmpDX.ptr, X, nX * sizeof(double),
            cudaMemcpyHostToDevice, ctx.stream));
        kCopyD2F_vec4 << <toU32((nX + 1023) / 1024), 256, 0, ctx.stream >> >
            ((int)nX, tmpDX.ptr, X_float.ptr);

        if (!X_ts.alloc(nX)) return MQL_FALSE;
        kTransposeToTimestep << <toU32((nX + 255) / 256), 256, 0, ctx.stream >> >
            (batch, seq_len, feature_dim, X_float.ptr, X_ts.ptr);

        if (ones.count < (size_t)batch) {
            if (!ones.alloc((size_t)batch)) return MQL_FALSE;
            std::vector<float> h1((size_t)batch, 1.0f);
            CUDA_CHECK_RET(cudaMemcpyAsync(ones.ptr, h1.data(),
                batch * sizeof(float), cudaMemcpyHostToDevice, ctx.stream));
        }

        if (!Y_float.alloc(nY)) return MQL_FALSE;
        if (!ForwardFull(ctx, X_ts.ptr, seq_len, batch, false, Y_float.ptr))
            return MQL_FALSE;

        if (!outDY.alloc(nY)) return MQL_FALSE;
        kCopyF2D_vec4 << <toU32((nY + 1023) / 1024), 256, 0, ctx.stream >> >
            ((int)nY, Y_float.ptr, outDY.ptr);
        CUDA_CHECK_RET(cudaMemcpyAsync(out_Y, outDY.ptr, nY * sizeof(double),
            cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(ctx.stream));
        return MQL_TRUE;
    }

    MQL_BOOL EvalMSE(double* out_mse) {
        GPUContext ctx;
        if (!ctx.Init(0)) return MQL_FALSE;
        double mse = ComputeFullTrainMSE(ctx);
        if (mse < 0) return MQL_FALSE;
        if (out_mse) *out_mse = mse;
        return MQL_TRUE;
    }

    // Serialization
    std::string serialize_buf;

    MQL_BOOL Save(std::string& out_buf) {
        if (lstm_layers.empty() || !output_layer || !output_layer->is_valid) return MQL_FALSE;
        for (const auto& l : lstm_layers) if (!l->is_valid) {
            SetError(L"Cannot serialize an unbound layer; load data or predict first");
            return MQL_FALSE;
        }
        std::stringstream ss;
        ss.imbue(std::locale::classic());
        ss << std::setprecision(std::numeric_limits<float>::max_digits10)
            << (graph_mode ? "SEQMODEL_V4\nSEQ_LEN " : "SEQMODEL_V3\nSEQ_LEN ") << seq_len;
        if (graph_mode) ss << "\nINPUT " << graph_input;
        ss << "\nLAYERS " << lstm_layers.size() << "\n";
        for (size_t li = 0; li < lstm_layers.size(); ++li) {
            auto& l = lstm_layers[li];
            int dim = l->input_size + l->hidden_size;
            int lt = (int)((li < layer_types.size()) ? layer_types[li] : SequenceLayerType::LSTM);
            ss << lt << " " << l->input_size << " " << l->hidden_size << " "
                << l->dropout_rate << "\n";
            if (graph_mode) {
                const auto& node=graph_nodes[li];
                ss << "NODE " << node.activation << " " << node.merge << " " << node.parents.size();
                for (int parent : node.parents) ss << " " << parent;
                ss << "\n";
            }
            // FIX P02: layer-type specific gate dimensions and tensor layout.
            std::vector<float> Wv(l->W.count), bv(l->b.count);
            if (!Wv.empty()) CUDA_CHECK_RET(cudaMemcpy(Wv.data(), l->W.ptr, Wv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (!bv.empty()) CUDA_CHECK_RET(cudaMemcpy(bv.data(), l->b.ptr, bv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ss << Wv.size() << " " << bv.size() << "\n";
            for (float x : Wv) ss << x << " "; ss << "\n";
            for (float x : bv) ss << x << " "; ss << "\n";
            if (lt == (int)SequenceLayerType::GRU) {
                auto* g = dynamic_cast<GRULayer*>(l.get());
                if (!g) return MQL_FALSE;
                std::vector<float> Wnx(g->Wn_x.count), Wnh(g->Wn_h.count), bnx(g->bn_x.count), bnh(g->bn_h.count);
                CUDA_CHECK_RET(cudaMemcpy(Wnx.data(), g->Wn_x.ptr, Wnx.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK_RET(cudaMemcpy(Wnh.data(), g->Wn_h.ptr, Wnh.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK_RET(cudaMemcpy(bnx.data(), g->bn_x.ptr, bnx.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK_RET(cudaMemcpy(bnh.data(), g->bn_h.ptr, bnh.size() * sizeof(float), cudaMemcpyDeviceToHost));
                ss << Wnx.size() << " " << Wnh.size() << " " << bnx.size() << " " << bnh.size() << "\n";
                for (float x : Wnx) ss << x << " "; ss << "\n";
                for (float x : Wnh) ss << x << " "; ss << "\n";
                for (float x : bnx) ss << x << " "; ss << "\n";
                for (float x : bnh) ss << x << " "; ss << "\n";
            }
        }
        if (graph_mode) ss << "OUTPUT_NODE " << graph_output << "\n";
        ss << "OUTPUT " << output_layer->in_dim << " "
            << output_layer->out_dim << "\n";
        int dim = output_layer->in_dim * output_layer->out_dim;
        std::vector<float> Wv(dim), bv(output_layer->out_dim);
        CUDA_CHECK_RET(cudaMemcpy(Wv.data(), output_layer->W.ptr, dim * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK_RET(cudaMemcpy(bv.data(), output_layer->b.ptr, bv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float x : Wv) ss << x << " "; ss << "\n";
        for (float x : bv) ss << x << " "; ss << "\n";
        out_buf = ss.str();
        return MQL_TRUE;
    }

    MQL_BOOL Load(const char* data) {
        if (!data || !init_ok) { SetError(L"Null checkpoint or uninitialized model"); return MQL_FALSE; }
        std::istringstream input(data);
        const auto state = dn::read_checkpoint(input);
        std::vector<std::unique_ptr<RecurrentLayer>> next_layers;
        std::vector<SequenceLayerType> next_types;
        auto copy = [](GPUMemory<float>& dst, const std::vector<float>& src) -> MQL_BOOL {
            if (dst.count != src.size()) return MQL_FALSE;
            if (src.empty()) return MQL_TRUE;
            CUDA_CHECK_RET(cudaMemcpy(dst.ptr, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
            return MQL_TRUE;
        };
        for (const auto& saved : state.layers) {
            std::unique_ptr<RecurrentLayer> layer;
            if (saved.type == 1) layer = std::make_unique<GRULayer>();
            else if (saved.type == 0) layer = std::make_unique<RNNLayer>();
            else if (saved.type >= 3) layer = std::make_unique<PointwiseLayer>(saved.node.activation,saved.type==4);
            else layer = std::make_unique<LSTMLayer>();
            if (!layer->InitFromData(saved.input, saved.hidden, saved.dropout) ||
                !copy(layer->W, saved.weights) || !copy(layer->b, saved.bias)) return MQL_FALSE;
            if (saved.type == 1) {
                auto* gru = static_cast<GRULayer*>(layer.get());
                if (!copy(gru->Wn_x, saved.candidate_x) || !copy(gru->Wn_h, saved.candidate_h) ||
                    !copy(gru->bn_x, saved.bias_x) || !copy(gru->bn_h, saved.bias_h)) return MQL_FALSE;
            }
            next_layers.push_back(std::move(layer));
            next_types.push_back(static_cast<SequenceLayerType>(saved.type));
        }
        auto next_output = std::make_unique<OutputLayer>();
        if (!next_output->InitFromData(state.output_input, state.output) ||
            !copy(next_output->W, state.weights) || !copy(next_output->b, state.bias)) return MQL_FALSE;

        std::vector<dn::NodeSpec> next_nodes;
        if (state.graph) for (const auto& saved : state.layers) next_nodes.push_back(saved.node);
        // Commit only after parsing, allocations and all uploads succeed.
        lstm_layers.swap(next_layers);
        layer_types.swap(next_types);
        output_layer.swap(next_output);
        graph_mode=state.graph; graph_input=state.input; graph_output=state.output_node;
        graph_nodes.swap(next_nodes); graph_inputs.clear(); graph_values.clear(); graph_gradients.clear();
        seq_len = state.sequence;
        InvalidateBatch();
        inter_layer_ts.clear();
        serialize_buf.clear();
        step = 0; b1_pow = b2_pow = 1.0f;
        last_full_train_mse = 0.0;
        m_final_mse.store(0.0); m_final_epochs.store(0);
        m_progress.Reset(); m_state.store(TS_IDLE);
        return MQL_TRUE;
    }

};

// ============================================================================
// DLL Exports
// ============================================================================
static std::map<int, std::shared_ptr<SequenceModel>> g_nets;
static int        g_id = 1;
static std::mutex g_map_mtx;

static std::shared_ptr<SequenceModel> FindAndLockExclusive(int h, std::unique_lock<std::shared_mutex>& lk) {
    std::shared_ptr<SequenceModel> net;
    {
        std::lock_guard<std::mutex> map_lk(g_map_mtx);
        auto it = g_nets.find(h);
        if (it == g_nets.end()) { SetError(L"Invalid model handle %d", h); return nullptr; }
        net = it->second;
    }
    lk = std::unique_lock<std::shared_mutex>(net->net_mtx, std::try_to_lock);
    if (!lk.owns_lock() || net->GetStatus() == TS_TRAINING || net->IsClosed()) {
        if (lk.owns_lock()) lk.unlock();
        SetError(L"Model is busy training, in use, or closed");
        return nullptr;
    }
    return net;
}

static std::shared_ptr<SequenceModel> FindNetNoLock(int h) {
    std::lock_guard<std::mutex> map_lk(g_map_mtx);
    auto it = g_nets.find(h);
    if (it == g_nets.end()) return nullptr;
    return it->second;
}

static double ComputeDeviceL2Norm(cudaStream_t stream_h, const float* buf, int n) {
    if (!buf || n <= 0) return 0.0;

    GPUMemory<float> reduce;
    if (!reduce.alloc(1)) return 0.0;

    CUDA_CHECK_VOID(cudaMemsetAsync(reduce.ptr, 0, sizeof(float), stream_h));
    kL2NormReduceWarp << <std::min((n + 255) / 256, 1024), 256, 0, stream_h >> > (
        n, buf, reduce.ptr);
    CUDA_CHECK_VOID(cudaGetLastError());

    float sum = 0.0f;
    CUDA_CHECK_VOID(cudaMemcpyAsync(&sum, reduce.ptr, sizeof(float),
        cudaMemcpyDeviceToHost, stream_h));
    CUDA_CHECK_VOID(cudaStreamSynchronize(stream_h));

    return std::sqrt((double)sum);
}

DLL_EXPORT int DLL_CALL DN_GetVersion() try {
    return 20300;
} catch (const std::exception& e) { SetError(L"DN_GetVersion: %S",e.what()); return 0; } catch (...) { SetError(L"Graph API exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_BeginGraph(int h, int features, int sequence) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net=FindAndLockExclusive(h,lk);
    return net ? net->BeginGraph(features,sequence) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"DN_BeginGraph: %S",e.what()); return 0; } catch (...) { SetError(L"Graph API exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_AddGraphNode(int h, int type, int width, int activation, double dropout, const int* parents, int parent_count, int merge) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net=FindAndLockExclusive(h,lk);
    return net ? net->AddGraphNode(type,width,activation,dropout,parents,parent_count,merge) : -1;
} catch (const std::exception& e) { SetError(L"DN_AddGraphNode: %S",e.what()); return -1; } catch (...) { SetError(L"Graph API exception"); return -1; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_SetGraphOutput(int h, int node, int outputs) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net=FindAndLockExclusive(h,lk);
    return net ? net->SetGraphOutput(node,outputs) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"DN_SetGraphOutput: %S",e.what()); return 0; } catch (...) { SetError(L"Graph API exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetInputDim(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net=FindAndLockExclusive(h,lk);
    return net ? net->GetInputDim() : 0;
} catch (const std::exception& e) { SetError(L"DN_GetInputDim: %S",e.what()); return 0; } catch (...) { SetError(L"Graph API exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetOutputDim(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net=FindAndLockExclusive(h,lk);
    return net ? net->GetOutputDim() : 0;
} catch (const std::exception& e) { SetError(L"DN_GetOutputDim: %S",e.what()); return 0; } catch (...) { SetError(L"Graph API exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetSequenceLength(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net=FindAndLockExclusive(h,lk);
    return net ? net->GetSequenceLength() : 0;
} catch (const std::exception& e) { SetError(L"DN_GetSequenceLength: %S",e.what()); return 0; } catch (...) { SetError(L"Graph API exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_Create() try {
    auto net = std::make_shared<SequenceModel>();
    if (!net->IsInitOK()) return 0;
    std::lock_guard<std::mutex> l(g_map_mtx);
    if (g_id == std::numeric_limits<int>::max()) {
        SetError(L"Model handle space exhausted"); return 0;
    }
    int id = g_id++;
    g_nets[id] = net;
    return id;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_Create", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT void DLL_CALL DN_Free(int h) try {
    std::shared_ptr<SequenceModel> victim;
    {
        std::lock_guard<std::mutex> map_lk(g_map_mtx);
        auto it = g_nets.find(h);
        if (it == g_nets.end()) return;
        victim = it->second;
        g_nets.erase(it);
    }
    victim->Close();
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_Free", e.what()); return; } catch (...) { SetError(L"Unhandled DLL exception"); return; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_SetSequenceLength(int h, int seq_len) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    if (seq_len <= 0) { SetError(L"Sequence length must be positive"); return MQL_FALSE; }
    net->SetSequenceLength(seq_len);
    return MQL_TRUE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_SetSequenceLength", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_UseExternalRate(int h, int seed) try {
    std::unique_lock<std::shared_mutex> lock;
    auto net=FindAndLockExclusive(h,lock);
    if (!net) return MQL_FALSE;
    net->UseExternalRate(static_cast<unsigned>(seed));
    return MQL_TRUE;
} catch (...) { SetError(L"Cannot enable external learning rate"); return MQL_FALSE; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_SetMiniBatchSize(int h, int mbs) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    if (mbs <= 0) { SetError(L"Mini-batch size must be positive"); return MQL_FALSE; }
    net->SetMiniBatchSize(mbs);
    return MQL_TRUE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_SetMiniBatchSize", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_AddLayerEx(int h, int in, int out, int act,
    int ln, double drop)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->AddLayer(in, out, act, ln, (float)drop) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_AddLayerEx", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }


DLL_EXPORT MQL_BOOL DLL_CALL DN_AddGRULayer(int h, int in, int out, double drop)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->AddGRULayer(in, out, (float)drop) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_AddGRULayer", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_AddRNNLayer(int h, int in, int out, double drop)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->AddRNNLayer(in, out, (float)drop) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_AddRNNLayer", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_SetGradClip(int h, double clip) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    if (!dn::finite_float(clip) || clip < 0) { SetError(L"Gradient clip must be finite and nonnegative"); return MQL_FALSE; }
    net->SetGradClip((float)clip);
    return MQL_TRUE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_SetGradClip", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_SetOutputDim(int h, int out_dim) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    return net->SetOutputLayer(out_dim);
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_SetOutputDim", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_LoadBatch(int h, const double* X,
    const double* T, int batch, int in, int out, int l)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->LoadBatch(X, T, batch, in, out, l) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_LoadBatch", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_PredictBatch(int h, const double* X,
    int batch, int in, int l, double* Y)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->PredictBatch(X, batch, in, l, Y) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_PredictBatch", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_SnapshotWeights(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->SnapshotWeights() : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_SnapshotWeights", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_RestoreWeights(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->RestoreWeights() : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_RestoreWeights", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

// --- Async exports ---

DLL_EXPORT MQL_BOOL DLL_CALL DN_Train(int h, int epochs,
    double target_mse, double lr, double wd)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    // FIX P06: DN_Train is synchronous.
    MQL_BOOL ok = net->StartTrainingAsync_Locked(epochs, target_mse, lr, wd);
    lk.unlock();
    if (!ok) return MQL_FALSE;
    net->WaitForTrainingComplete();
    return (net->GetStatus() == TS_COMPLETED) ? MQL_TRUE : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_Train", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_TrainAsync(int h, int epochs,
    double target_mse, double lr, double wd)
try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    MQL_BOOL result = net->StartTrainingAsync_Locked(epochs, target_mse, lr, wd);
    return result;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_TrainAsync", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetTrainingStatus(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? net->GetStatus() : -1;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetTrainingStatus", e.what()); return TS_ERROR; } catch (...) { SetError(L"Unhandled DLL exception"); return TS_ERROR; }

DLL_EXPORT void DLL_CALL DN_GetTrainingResult(int h, double* out_mse,
    int* out_epochs)
try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    if (out_mse) *out_mse = 0.0;
    if (out_epochs) *out_epochs = 0;
    if (net) {
        double m; int e;
        net->GetResult(m, e);
        if (out_mse)    *out_mse = m;
        if (out_epochs) *out_epochs = e;
    }
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetTrainingResult", e.what()); return; } catch (...) { SetError(L"Unhandled DLL exception"); return; }

DLL_EXPORT void DLL_CALL DN_StopTraining(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    if (net) net->StopTraining();
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_StopTraining", e.what()); return; } catch (...) { SetError(L"Unhandled DLL exception"); return; }

// --- Progress exports (ALL LOCK-FREE) ---

DLL_EXPORT int DLL_CALL DN_GetProgressEpoch(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? net->GetProgressEpoch() : 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressEpoch", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetProgressTotalEpochs(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? net->GetProgressTotalEpochs() : 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressTotalEpochs", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetProgressMiniBatch(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? net->GetProgressMiniBatch() : 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressMiniBatch", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetProgressTotalMiniBatches(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? net->GetProgressTotalMiniBatches() : 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressTotalMiniBatches", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressLR(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressLR() : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressLR", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressMSE(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressMSE() : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressMSE", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressBestMSE(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressBestMSE() : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressBestMSE", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressGradNorm(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressGradNorm() : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressGradNorm", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_GetProgressTotalSteps(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? net->GetProgressTotalSteps() : 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressTotalSteps", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressPercent(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressPercent() : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressPercent", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressElapsedSec(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressElapsedMs() / 1000.0 : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressElapsedSec", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetProgressETASec(int h) try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    return net ? (double)net->GetProgressETAMs() / 1000.0 : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressETASec", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_GetProgressAll(int h,
    int* out_epoch, int* out_total_epochs,
    int* out_mb, int* out_total_mb,
    double* out_lr, double* out_mse, double* out_best_mse,
    double* out_grad_norm, double* out_pct,
    double* out_elapsed_sec, double* out_eta_sec)
try {
    std::shared_ptr<SequenceModel> net = FindNetNoLock(h);
    if (!net) return MQL_FALSE;

    if (out_epoch)        *out_epoch = net->GetProgressEpoch();
    if (out_total_epochs) *out_total_epochs = net->GetProgressTotalEpochs();
    if (out_mb)           *out_mb = net->GetProgressMiniBatch();
    if (out_total_mb)     *out_total_mb = net->GetProgressTotalMiniBatches();
    if (out_lr)           *out_lr = (double)net->GetProgressLR();
    if (out_mse)          *out_mse = (double)net->GetProgressMSE();
    if (out_best_mse)     *out_best_mse = (double)net->GetProgressBestMSE();
    if (out_grad_norm)    *out_grad_norm = (double)net->GetProgressGradNorm();
    if (out_pct)          *out_pct = (double)net->GetProgressPercent();
    if (out_elapsed_sec)  *out_elapsed_sec = (double)net->GetProgressElapsedMs() / 1000.0;
    if (out_eta_sec)      *out_eta_sec = (double)net->GetProgressETAMs() / 1000.0;

    return MQL_TRUE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetProgressAll", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

// --- State / diagnostics ---

DLL_EXPORT int DLL_CALL DN_GetLayerCount(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->GetLayerCount() : 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetLayerCount", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetLayerWeightNorm(int h, int l) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? (double)net->GetLayerWeightNorm(l) : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetLayerWeightNorm", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT double DLL_CALL DN_GetGradNorm(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? (double)net->GetGradNorm() : 0.0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetGradNorm", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT int DLL_CALL DN_SaveState(int h) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return 0;
    if (!net->Save(net->serialize_buf)) return 0;
    return (int)net->serialize_buf.size() + 1;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_SaveState", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_GetState(int h, char* buf, int max_len) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    if (!net) return MQL_FALSE;
    const auto& s = net->serialize_buf;
    if (!buf || s.empty() || max_len <= 0 || (size_t)max_len <= s.size()) { SetError(L"State buffer is null or too small; call DN_SaveState first"); return MQL_FALSE; }
    memcpy(buf, s.c_str(), s.size());
    buf[s.size()] = 0;
    return MQL_TRUE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetState", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT MQL_BOOL DLL_CALL DN_LoadState(int h, const char* buf) try {
    std::shared_ptr<SequenceModel> net;
    std::unique_lock<std::shared_mutex> lk;
    net = FindAndLockExclusive(h, lk);
    return net ? net->Load(buf) : MQL_FALSE;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_LoadState", e.what()); return 0; } catch (...) { SetError(L"Unhandled DLL exception"); return 0; }

DLL_EXPORT void DLL_CALL DN_GetError(short* buf, int len) try {
    if (!buf || len <= 0) return;
    std::lock_guard<std::mutex> lk(g_err_mtx);
    int copy_len = std::min((int)g_last_err_w.size(), len - 1);
    for (int i = 0; i < copy_len; i++)
        buf[i] = (short)g_last_err_w[(size_t)i];
    buf[copy_len] = 0;
} catch (const std::exception& e) { SetError(L"%S: %S", "DN_GetError", e.what()); return; } catch (...) { SetError(L"Unhandled DLL exception"); return; }

BOOL APIENTRY DllMain(HMODULE, DWORD, LPVOID) { return TRUE; }
