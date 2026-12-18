r"""CUDA/CuPy GPU backend for QuFlow.

Provides automatic CUDA GPU and Google Colab detection, NVRTC-compiled CUDA
kernels for the quantized spherical Laplacian and Poisson solver (with zero
``nvmath`` dependency), and a GPU-resident isospectral midpoint integrator.

This module is safe to import on CPU-only machines without ``cupy`` installed.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
from numba import njit

from .geometry import hbar


# -------------------------
# ENVIRONMENT / DEVICE STATE
# -------------------------

_DEVICE_PREFERENCE = os.environ.get("QUFLOW_DEVICE", "auto").strip().lower()
_CUDA_AVAILABLE_CACHE: bool | None = None
_TRIDIAG_CACHE: dict = {}
_KERNEL_MODULE_CACHE: dict = {}


def in_colab() -> bool:
    """Return True if running inside a Google Colab runtime."""
    return (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
        or "google.colab" in sys.modules
        or os.path.isdir("/content")
    )


def cuda_available(force_refresh: bool = False) -> bool:
    """Return True if CuPy is installed and a usable CUDA GPU is present."""
    global _CUDA_AVAILABLE_CACHE
    if _CUDA_AVAILABLE_CACHE is not None and not force_refresh:
        return _CUDA_AVAILABLE_CACHE
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
            _CUDA_AVAILABLE_CACHE = False
            return False
        # Sanity-check allocation so broken drivers fall back cleanly to CPU.
        _ = cp.zeros(1, dtype=cp.float32)
        _CUDA_AVAILABLE_CACHE = True
    except Exception:
        _CUDA_AVAILABLE_CACHE = False
    return _CUDA_AVAILABLE_CACHE


def get_device() -> str:
    """Return the global device preference (``'auto'``, ``'gpu'``, or ``'cpu'``)."""
    return _DEVICE_PREFERENCE


def set_device(device: str) -> str:
    """Set the global device preference (``'auto'``, ``'gpu'``/``'cuda'``, or ``'cpu'``).

    Returns the previous preference.
    """
    global _DEVICE_PREFERENCE
    prev = _DEVICE_PREFERENCE
    normalized = str(device).strip().lower()
    if normalized == "cuda":
        normalized = "gpu"
    if normalized not in ("auto", "gpu", "cpu"):
        raise ValueError(
            f"device must be 'auto', 'gpu', 'cuda', or 'cpu', got {device!r}."
        )
    if normalized == "gpu" and not cuda_available():
        raise RuntimeError(
            "Requested device='gpu', but no usable CUDA GPU / CuPy installation was found."
        )
    _DEVICE_PREFERENCE = normalized
    return prev


def use_gpu(device: str | bool | None = None) -> bool:
    """Resolve whether an operation should run on GPU.

    Parameters
    ----------
    device : None, bool, or {'auto', 'gpu', 'cuda', 'cpu'}
        Explicit override. ``None`` or ``'auto'`` follows :func:`get_device`.
    """
    if isinstance(device, bool):
        if device and not cuda_available():
            raise RuntimeError(
                "Requested GPU execution, but no usable CUDA GPU / CuPy installation was found."
            )
        return device

    choice = _DEVICE_PREFERENCE if device is None else str(device).strip().lower()
    if choice == "cuda":
        choice = "gpu"
    if choice == "cpu":
        return False
    if choice == "gpu":
        if not cuda_available():
            raise RuntimeError(
                "Requested device='gpu', but no usable CUDA GPU / CuPy installation was found."
            )
        return True
    if choice == "auto":
        return cuda_available()
    raise ValueError(
        f"device must be None, bool, 'auto', 'gpu', 'cuda', or 'cpu', got {device!r}."
    )


def device_info() -> dict:
    """Return a summary dictionary describing the current Colab/GPU environment."""
    info = {
        "in_colab": in_colab(),
        "preference": _DEVICE_PREFERENCE,
        "cuda_available": cuda_available(),
        "active_device": "gpu" if use_gpu() else "cpu",
    }
    if info["cuda_available"]:
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        info.update(
            {
                "gpu_name": name,
                "compute_capability": f"{props['major']}.{props['minor']}",
                "memory_total_gb": round(total_b / 1e9, 2),
                "memory_free_gb": round(free_b / 1e9, 2),
                "cupy_version": cp.__version__,
            }
        )
    return info


def is_gpu_array(x) -> bool:
    """Return True if ``x`` is a CuPy ndarray."""
    if not cuda_available():
        return False
    import cupy as cp

    return isinstance(x, cp.ndarray)


def to_gpu(x, dtype=None):
    """Transfer an array to GPU (no-op if already a CuPy array of matching dtype)."""
    import cupy as cp

    if isinstance(x, cp.ndarray):
        arr = x.view(cp.ndarray) if type(x) is not cp.ndarray else x
        if dtype is not None and arr.dtype != cp.dtype(dtype):
            return arr.astype(dtype, copy=False)
        return arr
    return cp.asarray(x, dtype=dtype)


def to_cpu(x) -> np.ndarray:
    """Return a NumPy array on CPU (no-op if already a NumPy array)."""
    if isinstance(x, np.ndarray):
        return x
    if is_gpu_array(x):
        import cupy as cp

        return cp.asnumpy(x)
    return np.asarray(x)


# -------------------------
# TRANSPARENT GPU/NUMPY ARRAY VIEW
# -------------------------

def _to_gpu_cached(arr: np.ndarray, cache: dict | None):
    """Convert a NumPy array to CuPy, reusing a cached copy when unchanged."""
    import cupy as cp

    if cache is None:
        return cp.asarray(arr)
    key = (id(arr), arr.ctypes.data, arr.shape, arr.dtype)
    flat = arr.ravel()
    stride = max(1, flat.size // 16)
    sample = flat[::stride].tobytes()
    entry = cache.get(key)
    if entry is not None and entry[0] is arr and entry[1] == sample:
        return entry[2]
    gpu_arr = cp.asarray(arr)
    cache[key] = (arr, sample, gpu_arr)
    return gpu_arr


_AUTO_GPU_ARRAY_CLS = None


def _get_auto_gpu_array_class():
    """Return a lightweight ``cp.ndarray`` subclass that promotes NumPy operands."""
    global _AUTO_GPU_ARRAY_CLS
    if _AUTO_GPU_ARRAY_CLS is not None:
        return _AUTO_GPU_ARRAY_CLS

    import cupy as cp

    class _AutoGPUArray(cp.ndarray):
        """CuPy ndarray view that transparently promotes NumPy arrays on GPU.

        Allows existing user Hamiltonians such as::

            def solve_function(W):
                return solver.solve(W - sum_circulation_functions)

        to stay 100% resident on GPU without rewriting user notebook code.
        """

        _quflow_host_cache: dict | None = None

        def _base(self):
            return self.view(cp.ndarray)

        def _promote(self, other):
            if isinstance(other, np.ndarray):
                return _to_gpu_cached(other, self._quflow_host_cache)
            if isinstance(other, _AutoGPUArray):
                return other._base()
            return other

        def __sub__(self, other):
            return cp.subtract(self._base(), self._promote(other))

        def __rsub__(self, other):
            return cp.subtract(self._promote(other), self._base())

        def __add__(self, other):
            return cp.add(self._base(), self._promote(other))

        def __radd__(self, other):
            return cp.add(self._promote(other), self._base())

        def __mul__(self, other):
            return cp.multiply(self._base(), self._promote(other))

        def __rmul__(self, other):
            return cp.multiply(self._promote(other), self._base())

        def __truediv__(self, other):
            return cp.true_divide(self._base(), self._promote(other))

        def __rtruediv__(self, other):
            return cp.true_divide(self._promote(other), self._base())

        def __matmul__(self, other):
            return cp.matmul(self._base(), self._promote(other))

        def __rmatmul__(self, other):
            return cp.matmul(self._promote(other), self._base())

        def __neg__(self):
            return cp.negative(self._base())

        def __pos__(self):
            return self._base().copy()

        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            # Delegate NumPy ufuncs (e.g. np_array - auto_gpu_array) to CuPy.
            cp_ufunc = getattr(cp, ufunc.__name__, None)
            if cp_ufunc is None or method != "__call__":
                return NotImplemented
            promoted_inputs = tuple(self._promote(inp) for inp in inputs)
            if "out" in kwargs and kwargs["out"] is not None:
                kwargs["out"] = tuple(self._promote(o) for o in kwargs["out"])
            return getattr(cp_ufunc, method)(*promoted_inputs, **kwargs)

    _AUTO_GPU_ARRAY_CLS = _AutoGPUArray
    return _AUTO_GPU_ARRAY_CLS


def wrap_auto_gpu(arr, cache: dict | None = None):
    """Return a zero-copy ``_AutoGPUArray`` view of CuPy array ``arr``."""
    cls = _get_auto_gpu_array_class()
    wrapped = arr.view(cls)
    wrapped._quflow_host_cache = cache
    return wrapped


# -------------------------
# CUDA KERNELS (PURE C, NO THRUST/NVMATH HEADERS)
# -------------------------

_CUDA_KERNEL_SRC = r"""
template <typename Real>
__device__ inline void thomas_poisson_body(
    const Real* __restrict__ w_coeff,
    const Real* __restrict__ off_coeff,
    const Real* __restrict__ inv_d,
    const Real* __restrict__ W_in,
    Real* __restrict__ P_out,
    int N,
    int B,
    int skewherm,
    int remove_trace
) {
    int num_diags = skewherm ? N : (2 * N - 1);
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * num_diags;
    if (tid >= total) return;

    int b = (int)(tid / num_diags);
    int d_idx = (int)(tid - (long long)b * num_diags);
    int m = skewherm ? d_idx : (d_idx - (N - 1));
    int absm = (m >= 0) ? m : -m;
    int L = N - absm;

    long long mat_base = (long long)b * N * N;
    int row0 = (m >= 0) ? 0 : absm;
    int col0 = (m >= 0) ? absm : 0;
    int stride = N + 1;
    long long diag_start = mat_base + (long long)row0 * N + col0;
    long long coeff_base = (long long)absm * N;

    Real trW_re = (Real)0.0;
    Real trW_im = (Real)0.0;
    if (m == 0 && remove_trace) {
        for (int k = 0; k < N; ++k) {
            long long idx = diag_start + (long long)k * stride;
            trW_re += W_in[2 * idx];
            trW_im += W_in[2 * idx + 1];
        }
        Real invN = (Real)1.0 / (Real)N;
        trW_re *= invN;
        trW_im *= invN;
    }

    // Forward sweep: store modified RHS into P_out along the diagonal
    Real prev_re = W_in[2 * diag_start] - trW_re;
    Real prev_im = W_in[2 * diag_start + 1] - trW_im;
    P_out[2 * diag_start] = prev_re;
    P_out[2 * diag_start + 1] = prev_im;

    for (int k = 1; k < L; ++k) {
        long long idx = diag_start + (long long)k * stride;
        Real wk = w_coeff[coeff_base + k];
        Real cur_re = (W_in[2 * idx] - trW_re) - wk * prev_re;
        Real cur_im = (W_in[2 * idx + 1] - trW_im) - wk * prev_im;
        P_out[2 * idx] = cur_re;
        P_out[2 * idx + 1] = cur_im;
        prev_re = cur_re;
        prev_im = cur_im;
    }

    // Backward sweep
    int k_last = L - 1;
    long long last_idx = diag_start + (long long)k_last * stride;
    Real inv_last = inv_d[coeff_base + k_last];
    Real next_re = prev_re * inv_last;
    Real next_im = prev_im * inv_last;
    P_out[2 * last_idx] = next_re;
    P_out[2 * last_idx + 1] = next_im;

    if (skewherm && m > 0) {
        int i = k_last;
        int j = k_last + m;
        long long sym_idx = mat_base + (long long)j * N + i;
        P_out[2 * sym_idx] = -next_re;
        P_out[2 * sym_idx + 1] = next_im;
    }

    for (int k = L - 2; k >= 0; --k) {
        long long idx = diag_start + (long long)k * stride;
        Real off_next = off_coeff[coeff_base + (k + 1)];
        Real inv_k = inv_d[coeff_base + k];
        Real cur_re = (P_out[2 * idx] - off_next * next_re) * inv_k;
        Real cur_im = (P_out[2 * idx + 1] - off_next * next_im) * inv_k;
        P_out[2 * idx] = cur_re;
        P_out[2 * idx + 1] = cur_im;
        next_re = cur_re;
        next_im = cur_im;

        if (skewherm && m > 0) {
            int i = k;
            int j = k + m;
            long long sym_idx = mat_base + (long long)j * N + i;
            P_out[2 * sym_idx] = -cur_re;
            P_out[2 * sym_idx + 1] = cur_im;
        }
    }

    if (m == 0 && remove_trace) {
        Real trP_re = (Real)0.0;
        Real trP_im = (Real)0.0;
        for (int k = 0; k < N; ++k) {
            long long idx = diag_start + (long long)k * stride;
            trP_re += P_out[2 * idx];
            trP_im += P_out[2 * idx + 1];
        }
        Real invN = (Real)1.0 / (Real)N;
        trP_re *= invN;
        trP_im *= invN;
        for (int k = 0; k < N; ++k) {
            long long idx = diag_start + (long long)k * stride;
            P_out[2 * idx] -= trP_re;
            P_out[2 * idx + 1] -= trP_im;
        }
    }
}

template <typename Real>
__device__ inline void laplace_apply_body(
    const Real* __restrict__ d_coeff,
    const Real* __restrict__ off_coeff,
    const Real* __restrict__ P_in,
    Real* __restrict__ W_out,
    int N,
    int B
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * N * N;
    if (tid >= total) return;

    int b = (int)(tid / ((long long)N * N));
    long long rem = tid - (long long)b * N * N;
    int i = (int)(rem / N);
    int j = (int)(rem - (long long)i * N);

    int m = j - i;
    int absm = (m >= 0) ? m : -m;
    int k = (m >= 0) ? i : j;
    long long coeff_idx = (long long)absm * N + k;

    Real d0 = d_coeff[coeff_idx];
    Real re = d0 * P_in[2 * tid];
    Real im = d0 * P_in[2 * tid + 1];

    if (i > 0 && j > 0) {
        Real off0 = off_coeff[coeff_idx];
        long long prev = tid - (N + 1);
        re += off0 * P_in[2 * prev];
        im += off0 * P_in[2 * prev + 1];
    }
    if (i < N - 1 && j < N - 1) {
        Real off1 = off_coeff[coeff_idx + 1];
        long long nxt = tid + (N + 1);
        re += off1 * P_in[2 * nxt];
        im += off1 * P_in[2 * nxt + 1];
    }

    W_out[2 * tid] = re;
    W_out[2 * tid + 1] = im;
}

template <typename Real>
__device__ inline void conj_subtract_body(
    Real* __restrict__ A,
    int N,
    int B
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (i >= N || j > i || b >= B) return;

    long long base = (long long)b * N * N;
    long long ij = base + (long long)i * N + j;
    if (i == j) {
        A[2 * ij] = (Real)0.0;
        A[2 * ij + 1] = (Real)2.0 * A[2 * ij + 1];
    } else {
        long long ji = base + (long long)j * N + i;
        Real a_re = A[2 * ij];
        Real a_im = A[2 * ij + 1];
        Real b_re = A[2 * ji];
        Real b_im = A[2 * ji + 1];
        Real d_re = a_re - b_re;
        Real d_im = a_im + b_im;
        A[2 * ij] = d_re;
        A[2 * ij + 1] = d_im;
        A[2 * ji] = -d_re;
        A[2 * ji + 1] = d_im;
    }
}

extern "C" __global__
void thomas_poisson_d(
    const double* w_coeff, const double* off_coeff, const double* inv_d,
    const double* W_in, double* P_out, int N, int B, int skewherm, int remove_trace
) {
    thomas_poisson_body<double>(w_coeff, off_coeff, inv_d, W_in, P_out, N, B, skewherm, remove_trace);
}

extern "C" __global__
void thomas_poisson_f(
    const float* w_coeff, const float* off_coeff, const float* inv_d,
    const float* W_in, float* P_out, int N, int B, int skewherm, int remove_trace
) {
    thomas_poisson_body<float>(w_coeff, off_coeff, inv_d, W_in, P_out, N, B, skewherm, remove_trace);
}

extern "C" __global__
void laplace_apply_d(
    const double* d_coeff, const double* off_coeff,
    const double* P_in, double* W_out, int N, int B
) {
    laplace_apply_body<double>(d_coeff, off_coeff, P_in, W_out, N, B);
}

extern "C" __global__
void laplace_apply_f(
    const float* d_coeff, const float* off_coeff,
    const float* P_in, float* W_out, int N, int B
) {
    laplace_apply_body<float>(d_coeff, off_coeff, P_in, W_out, N, B);
}

extern "C" __global__
void conj_subtract_d(double* A, int N, int B) {
    conj_subtract_body<double>(A, N, B);
}

extern "C" __global__
void conj_subtract_f(float* A, int N, int B) {
    conj_subtract_body<float>(A, N, B);
}
"""


def _get_kernels():
    """Compile (once per CUDA device) and return the NVRTC kernel functions."""
    import cupy as cp

    dev_id = cp.cuda.runtime.getDevice()
    if dev_id not in _KERNEL_MODULE_CACHE:
        mod = cp.RawModule(code=_CUDA_KERNEL_SRC)
        _KERNEL_MODULE_CACHE[dev_id] = {
            "thomas_d": mod.get_function("thomas_poisson_d"),
            "thomas_f": mod.get_function("thomas_poisson_f"),
            "laplace_d": mod.get_function("laplace_apply_d"),
            "laplace_f": mod.get_function("laplace_apply_f"),
            "conj_sub_d": mod.get_function("conj_subtract_d"),
            "conj_sub_f": mod.get_function("conj_subtract_f"),
        }
    return _KERNEL_MODULE_CACHE[dev_id]


@njit
def _compute_tridiag_factors_cpu(N, bc):
    """Precompute quantized Laplacian and Thomas factors in float64."""
    d_mat = np.zeros((N, N), dtype=np.float64)
    off_mat = np.zeros((N, N), dtype=np.float64)
    w_mat = np.zeros((N, N), dtype=np.float64)
    inv_d_mat = np.zeros((N, N), dtype=np.float64)

    for absm in range(N):
        L = N - absm
        for idx in range(L):
            k = float(idx)
            d_k = -((N - 1) * (2.0 * k + 1.0 + absm) - 2.0 * k * (k + absm))
            off_k = math.sqrt(((k + absm) * (N - k - absm)) * (k * (N - k)))
            if bc and absm == 0 and idx == 0:
                d_k -= 0.5
            d_mat[absm, idx] = d_k
            off_mat[absm, idx] = off_k

        if bc:
            d_eff = d_mat[absm, 0]
            inv_d_mat[absm, 0] = 1.0 / d_eff
            for idx in range(1, L):
                off_k = off_mat[absm, idx]
                w_k = off_k / d_eff
                w_mat[absm, idx] = w_k
                d_eff = d_mat[absm, idx] - w_k * off_k
                inv_d_mat[absm, idx] = 1.0 / d_eff

    return d_mat, off_mat, w_mat, inv_d_mat


def _get_tridiag_factors(N: int, real_dtype, bc: bool = True):
    """Precompute and cache Thomas-algorithm factors on GPU for size ``N``."""
    import cupy as cp

    real_dtype = np.dtype(real_dtype)
    dev_id = cp.cuda.runtime.getDevice()
    key = (dev_id, int(N), real_dtype, bool(bc))
    if key in _TRIDIAG_CACHE:
        return _TRIDIAG_CACHE[key]

    d_mat, off_mat, w_mat, inv_d_mat = _compute_tridiag_factors_cpu(int(N), bool(bc))

    factors = {
        "d": cp.asarray(d_mat.astype(real_dtype, copy=False)),
        "off": cp.asarray(off_mat.astype(real_dtype, copy=False)),
    }
    if bc:
        factors["w"] = cp.asarray(w_mat.astype(real_dtype, copy=False))
        factors["inv_d"] = cp.asarray(inv_d_mat.astype(real_dtype, copy=False))
    _TRIDIAG_CACHE[key] = factors
    return factors


# -------------------------
# GPU LAPLACIAN / POISSON SOLVER
# -------------------------

def _real_dtype_for_complex(dtype):
    dt = np.dtype(dtype)
    if dt == np.complex64:
        return np.float32
    if dt == np.complex128:
        return np.float64
    raise TypeError(f"Expected complex64 or complex128, got {dtype}.")


def solve_poisson_gpu(W, out=None, skewherm: bool | None = None):
    """Solve the quantized Poisson equation ``Delta P = W`` on GPU.

    Supports both single matrices ``(N, N)`` and batches ``(B, N, N)``.
    If ``W`` is a NumPy array, it is transferred to GPU and a NumPy array is
    returned; if ``W`` is a CuPy array, a CuPy array is returned.

    Parameters
    ----------
    W : ndarray or cupy.ndarray, shape (N, N) or (B, N, N)
        Vorticity matrix (or batch of matrices).
    out : cupy.ndarray, optional
        Preallocated output buffer on GPU (same shape and dtype as ``W``).
    skewherm : bool or None, optional
        If True, only solve diagonals ``m >= 0`` and fill the lower triangle
        by skew-Hermitian symmetry. If None, uses QuFlow's current CPU
        Laplacian skew-Hermitian mode (default True).
    """
    import cupy as cp

    input_was_cpu = isinstance(W, np.ndarray)
    W_gpu = to_gpu(W)
    if W_gpu.dtype not in (cp.complex64, cp.complex128):
        W_gpu = W_gpu.astype(cp.complex128, copy=False)
    W_gpu = cp.ascontiguousarray(W_gpu)

    if W_gpu.ndim == 2:
        B = 1
        N = W_gpu.shape[0]
        if W_gpu.shape[1] != N:
            raise ValueError(f"W must be square, got {W_gpu.shape}.")
    elif W_gpu.ndim == 3:
        B, N, N2 = W_gpu.shape
        if N != N2:
            raise ValueError(f"W must end with square matrix axes, got {W_gpu.shape}.")
    else:
        raise ValueError(f"W must be 2D or 3D, got shape {W_gpu.shape}.")

    if skewherm is None:
        from .laplacian import cpu as lap_cpu

        skewherm = lap_cpu.solve_cpu_ is lap_cpu._solve_cpu_skewh

    real_dtype = _real_dtype_for_complex(W_gpu.dtype)
    factors = _get_tridiag_factors(N, real_dtype, bc=True)
    kernels = _get_kernels()
    ker = kernels["thomas_f"] if real_dtype == np.float32 else kernels["thomas_d"]

    if out is None:
        P_gpu = cp.empty_like(W_gpu)
    else:
        P_gpu = out.view(cp.ndarray) if type(out) is not cp.ndarray else out

    num_diags = N if skewherm else (2 * N - 1)
    total = B * num_diags
    threads = 128
    blocks = max(1, (total + threads - 1) // threads)

    ker(
        (blocks,),
        (threads,),
        (
            factors["w"],
            factors["off"],
            factors["inv_d"],
            W_gpu.view(real_dtype),
            P_gpu.view(real_dtype),
            np.int32(N),
            np.int32(B),
            np.int32(1 if skewherm else 0),
            np.int32(1),
        ),
    )

    if input_was_cpu and out is None:
        return cp.asnumpy(P_gpu)
    return P_gpu


def laplace_gpu(P, out=None):
    """Apply the quantized Laplacian ``W = Delta P`` on GPU."""
    import cupy as cp

    input_was_cpu = isinstance(P, np.ndarray)
    P_gpu = to_gpu(P)
    if P_gpu.dtype not in (cp.complex64, cp.complex128):
        P_gpu = P_gpu.astype(cp.complex128, copy=False)
    P_gpu = cp.ascontiguousarray(P_gpu)

    if P_gpu.ndim == 2:
        B = 1
        N = P_gpu.shape[0]
        if P_gpu.shape[1] != N:
            raise ValueError(f"P must be square, got {P_gpu.shape}.")
    elif P_gpu.ndim == 3:
        B, N, N2 = P_gpu.shape
        if N != N2:
            raise ValueError(f"P must end with square matrix axes, got {P_gpu.shape}.")
    else:
        raise ValueError(f"P must be 2D or 3D, got shape {P_gpu.shape}.")

    real_dtype = _real_dtype_for_complex(P_gpu.dtype)
    factors = _get_tridiag_factors(N, real_dtype, bc=False)
    kernels = _get_kernels()
    ker = kernels["laplace_f"] if real_dtype == np.float32 else kernels["laplace_d"]

    if out is None:
        W_gpu = cp.empty_like(P_gpu)
    else:
        W_gpu = out.view(cp.ndarray) if type(out) is not cp.ndarray else out

    total = B * N * N
    threads = 256
    blocks = max(1, (total + threads - 1) // threads)
    ker(
        (blocks,),
        (threads,),
        (
            factors["d"],
            factors["off"],
            P_gpu.view(real_dtype),
            W_gpu.view(real_dtype),
            np.int32(N),
            np.int32(B),
        ),
    )

    if input_was_cpu and out is None:
        return cp.asnumpy(W_gpu)
    return W_gpu


def conj_subtract_gpu(A):
    """Compute ``A -= A.conj().T`` in-place on GPU (supports 2D and 3D)."""
    import cupy as cp

    A_base = A.view(cp.ndarray) if type(A) is not cp.ndarray else A
    if A_base.ndim == 2:
        B = 1
        N = A_base.shape[0]
    elif A_base.ndim == 3:
        B = A_base.shape[0]
        N = A_base.shape[1]
    else:
        raise ValueError(f"Expected 2D or 3D array, got {A_base.shape}.")

    real_dtype = _real_dtype_for_complex(A_base.dtype)
    kernels = _get_kernels()
    ker = kernels["conj_sub_f"] if real_dtype == np.float32 else kernels["conj_sub_d"]

    threads = (16, 16, 1)
    blocks = (
        math.ceil(N / threads[0]),
        math.ceil(N / threads[1]),
        B,
    )
    ker(blocks, threads, (A_base.view(real_dtype), np.int32(N), np.int32(B)))
    return A_base


# -------------------------
# GPU ISOSPECTRAL MIDPOINT INTEGRATOR
# -------------------------

class _GPUIsompWorkspace:
    """Reusable GPU buffers for :func:`isomp_fixedpoint_gpu`."""

    def __init__(self, shape, dtype):
        import cupy as cp

        self.shape = shape
        self.dtype = cp.dtype(dtype)
        self.dW = cp.zeros(shape, dtype=self.dtype)
        self.dW_old = cp.zeros(shape, dtype=self.dtype)
        self.Whalf = cp.zeros(shape, dtype=self.dtype)
        self.PWcomm = cp.zeros(shape, dtype=self.dtype)
        self.Phalf = None
        self.FW = None
        self.y_compsum = None
        self.c_compsum = None
        self.t_compsum = None
        self.delta_compsum = None
        self.host_cache: dict = {}

    def ensure_compsum(self):
        import cupy as cp

        if self.y_compsum is None:
            self.y_compsum = cp.zeros(self.shape, dtype=self.dtype)
            self.c_compsum = cp.zeros(self.shape, dtype=self.dtype)
            self.t_compsum = cp.zeros(self.shape, dtype=self.dtype)
            self.delta_compsum = cp.zeros(self.shape, dtype=self.dtype)


def _eval_hamiltonian_gpu(hamiltonian, Whalf_wrapped, Phalf_buf, time, autonomous, mode):
    """Call ``hamiltonian`` on GPU with automatic compatibility handling.

    ``mode`` is one of:
    - ``'gpu'``: ``hamiltonian(Whalf_wrapped)`` returns a CuPy array.
    - ``'inplace'``: legacy 2-arg ``hamiltonian(Phalf, Whalf)``.
    - ``'cpu_fallback'``: round-trip through NumPy.
    """
    import cupy as cp

    if mode == "inplace":
        hamiltonian(Phalf_buf, Whalf_wrapped.view(cp.ndarray))
        return Phalf_buf

    if mode == "cpu_fallback":
        W_cpu = cp.asnumpy(Whalf_wrapped.view(cp.ndarray))
        P_cpu = hamiltonian(W_cpu) if autonomous else hamiltonian(W_cpu, time=time)
        return cp.asarray(P_cpu, dtype=Whalf_wrapped.dtype)

    P = hamiltonian(Whalf_wrapped) if autonomous else hamiltonian(Whalf_wrapped, time=time)
    if not isinstance(P, cp.ndarray):
        P = cp.asarray(P, dtype=Whalf_wrapped.dtype)
    elif type(P) is not cp.ndarray:
        P = P.view(cp.ndarray)
    return P


def isomp_fixedpoint_gpu(
    W,
    dt,
    steps=100,
    hamiltonian=None,
    time=None,
    forcing=None,
    strang_splitting=None,
    stats=None,
    callback=None,
    tol="auto",
    maxit=10,
    minit=1,
    verbatim=False,
    compsum=False,
    reinitialize=False,
    *,
    return_gpu: bool = False,
    _workspace: _GPUIsompWorkspace | None = None,
    _step_hook=None,
):
    """GPU-accelerated isospectral midpoint fixed-point integrator using CuPy.

    Drop-in GPU counterpart of :func:`quflow.integrators.isospectral.isomp_fixedpoint`.
    Requires only ``cupy`` (no ``nvmath``).
    """
    import cupy as cp
    from .integrators import isospectral as _iso
    from .laplacian import solve_poisson as _cpu_solve_poisson

    input_was_gpu = isinstance(W, cp.ndarray)
    W_gpu = to_gpu(W)
    if W_gpu.dtype not in (cp.complex64, cp.complex128):
        W_gpu = W_gpu.astype(cp.complex128, copy=False)
    W_gpu = cp.ascontiguousarray(W_gpu)

    assert minit >= 1, "minit must be at least 1."
    assert maxit >= minit, "maxit must be at least minit."
    if compsum and forcing is not None:
        raise NotImplementedError("Compensated sum with forcing is not yet implemented.")

    # Use GPU Poisson solver automatically for the default CPU solve_poisson.
    if hamiltonian is None or hamiltonian is _cpu_solve_poisson:
        hamiltonian = solve_poisson_gpu

    ws = _workspace
    if ws is None or ws.shape != W_gpu.shape or ws.dtype != W_gpu.dtype:
        ws = _GPUIsompWorkspace(W_gpu.shape, W_gpu.dtype)
    if compsum:
        ws.ensure_compsum()

    Whalf_wrapped = wrap_auto_gpu(ws.Whalf, cache=ws.host_cache)

    # Probe hamiltonian calling convention (1-arg GPU, time-dependent, 2-arg legacy, or CPU fallback).
    autonomous = True
    ham_mode = "gpu"
    cp.copyto(ws.Whalf, W_gpu)

    def _probe_ham():
        nonlocal autonomous, ham_mode
        # Detect legacy 2-arg DiagTriDiagOp(P, W) signature
        if hasattr(hamiltonian, "solve_system") and hasattr(hamiltonian, "fill_rhs"):
            ham_mode = "inplace"
            ws.Phalf = cp.empty_like(W_gpu)
            return

        if time is not None:
            try:
                _ = hamiltonian(Whalf_wrapped, time=time)
                autonomous = False
                ham_mode = "gpu"
                return
            except TypeError as exc:
                # Could be either "unexpected keyword argument 'time'" or CuPy/NumPy incompatibility
                if "time" not in str(exc):
                    # Try 1-arg GPU first; if that also fails with TypeError, fall back to CPU.
                    try:
                        _ = hamiltonian(Whalf_wrapped)
                        autonomous = True
                        ham_mode = "gpu"
                        return
                    except Exception:
                        pass
                else:
                    try:
                        _ = hamiltonian(Whalf_wrapped)
                        autonomous = True
                        ham_mode = "gpu"
                        return
                    except Exception:
                        pass
            except Exception:
                pass
        else:
            try:
                _ = hamiltonian(Whalf_wrapped)
                autonomous = True
                ham_mode = "gpu"
                return
            except Exception:
                pass

        # CPU fallback probe
        W_cpu = cp.asnumpy(W_gpu)
        ham_mode = "cpu_fallback"
        if time is not None:
            try:
                _ = hamiltonian(W_cpu, time=time)
                autonomous = False
                return
            except TypeError:
                pass
        _ = hamiltonian(W_cpu)
        autonomous = True

    _probe_ham()
    if ham_mode == "cpu_fallback":
        warnings.warn(
            "Hamiltonian could not run directly on CuPy arrays; falling back to "
            "CPU transfer for Hamiltonian evaluations.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Probe forcing if provided
    autonomous_force = True
    force_on_gpu = True
    if forcing is not None:
        if ws.FW is None:
            ws.FW = cp.zeros_like(W_gpu)
        if time is not None:
            try:
                _ = forcing(Whalf_wrapped, Whalf_wrapped, time=time)
                autonomous_force = False
            except TypeError as exc:
                if "time" in str(exc):
                    try:
                        _ = forcing(Whalf_wrapped, Whalf_wrapped)
                    except Exception:
                        force_on_gpu = False
                else:
                    force_on_gpu = False
            except Exception:
                force_on_gpu = False
        else:
            try:
                _ = forcing(Whalf_wrapped, Whalf_wrapped)
            except Exception:
                force_on_gpu = False
        if not force_on_gpu and time is not None:
            W_cpu = cp.asnumpy(W_gpu)
            try:
                _ = forcing(W_cpu, W_cpu, time=time)
                autonomous_force = False
            except TypeError:
                autonomous_force = True

    total_iterations = 0
    number_of_maxit = 0

    hb = hbar(N=W_gpu.shape[-1])
    vareps = dt / (2.0 * hb)
    skew_herm = bool(_iso._SKEW_HERM_)

    # Tolerance
    if (tol == "auto") or (tol < 0):
        mach_eps = float(np.finfo(W_gpu.dtype).eps)
        if not compsum:
            mach_eps = math.sqrt(mach_eps)
        if W_gpu.ndim > 2:
            zeroind = (0,) * (W_gpu.ndim - 2) + (Ellipsis,)
            norm_val = float(cp.linalg.norm(W_gpu[zeroind], ord=np.inf))
        else:
            norm_val = float(cp.linalg.norm(W_gpu, ord=np.inf))
        tol = (mach_eps * abs(dt) / hb) * norm_val
        if verbatim:
            print(f"Tolerance set to {tol}.")
        if stats is not None:
            stats["tol_auto"] = tol

    dW = ws.dW
    dW_old = ws.dW_old
    Whalf = ws.Whalf
    PWcomm = ws.PWcomm
    Phalf = ws.Phalf
    FW = ws.FW
    dW.fill(0.0)

    for k in range(steps):
        if strang_splitting:
            W_gpu = to_gpu(strang_splitting(dt / 2.0, W_gpu), dtype=W_gpu.dtype)

        resnorm = np.inf
        if reinitialize:
            dW.fill(0.0)

        for i in range(maxit):
            total_iterations += 1

            cp.copyto(Whalf, W_gpu)
            Whalf += dW
            cp.copyto(dW_old, dW)

            t_mid = None if time is None else (time + dt / 2.0)
            P = _eval_hamiltonian_gpu(
                hamiltonian, Whalf_wrapped, Phalf, t_mid, autonomous, ham_mode
            )

            if Phalf is None or Phalf.shape != P.shape or Phalf.dtype != P.dtype:
                Phalf = cp.empty_like(P)
                ws.Phalf = Phalf
            cp.multiply(P, vareps, out=Phalf)

            cp.matmul(Phalf, Whalf, out=PWcomm)
            cp.matmul(PWcomm, Phalf, out=dW)
            if skew_herm:
                conj_subtract_gpu(PWcomm)
            else:
                PWcomm -= cp.matmul(Whalf, Phalf)

            dW += PWcomm

            if forcing is not None:
                if force_on_gpu:
                    F = (
                        forcing(P, Whalf_wrapped)
                        if autonomous_force
                        else forcing(P, Whalf_wrapped, time=t_mid)
                    )
                    F = to_gpu(F, dtype=W_gpu.dtype)
                else:
                    P_cpu = cp.asnumpy(P)
                    Wh_cpu = cp.asnumpy(Whalf)
                    F_cpu = (
                        forcing(P_cpu, Wh_cpu)
                        if autonomous_force
                        else forcing(P_cpu, Wh_cpu, time=t_mid)
                    )
                    F = cp.asarray(F_cpu, dtype=W_gpu.dtype)
                cp.multiply(F, dt / 2.0, out=FW)
                dW += FW

            if i + 1 >= minit:
                resnorm_old = resnorm
                dW_old -= dW
                if dW_old.ndim > 2:
                    # Match scipy.linalg.norm(ord=np.inf, axis=(-1, -2)): max row L1 sum
                    row_sums = cp.sum(cp.abs(dW_old), axis=-1)
                    resnormvec = cp.max(row_sums, axis=-1)
                    resnorm = float(resnormvec[0] if Phalf.ndim == 2 else cp.max(resnormvec))
                else:
                    resnorm = float(cp.max(cp.sum(cp.abs(dW_old), axis=-1)))
                if resnorm <= tol or resnorm >= resnorm_old:
                    break
        else:
            number_of_maxit += 1
            if verbatim:
                print(f"Max iterations {maxit} reached at step {k}.")

        PWcomm *= 2.0

        if callback is not None:
            callback(W_gpu, PWcomm)

        if compsum:
            cp.copyto(ws.y_compsum, PWcomm)
            ws.y_compsum -= ws.c_compsum

            cp.copyto(ws.t_compsum, W_gpu)
            ws.t_compsum += ws.y_compsum

            cp.copyto(ws.delta_compsum, ws.t_compsum)
            ws.delta_compsum -= W_gpu
            cp.copyto(ws.c_compsum, ws.delta_compsum)
            ws.c_compsum -= ws.y_compsum

            cp.copyto(W_gpu, ws.t_compsum)
        else:
            W_gpu += PWcomm
            if forcing is not None:
                FW *= 2.0
                W_gpu += FW

        if time is not None:
            time += dt

        if strang_splitting:
            W_gpu = to_gpu(strang_splitting(dt / 2.0, W_gpu), dtype=W_gpu.dtype)

        if _step_hook is not None:
            _step_hook()

    if verbatim:
        print(f"Average number of iterations per step: {total_iterations / steps:.2f}")
    if stats is not None:
        stats["iterations"] = total_iterations / steps
        stats["number_of_maxit"] = number_of_maxit / steps

    if return_gpu or input_was_gpu:
        return W_gpu

    W_out = cp.asnumpy(W_gpu)
    if isinstance(W, np.ndarray) and W.dtype == W_out.dtype and W.shape == W_out.shape:
        np.copyto(W, W_out)
        return W
    return W_out
