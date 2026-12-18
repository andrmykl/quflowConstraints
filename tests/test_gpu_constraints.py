"""Tests for CUDA/CuPy GPU backend, constraints GPU solver, and Colab helpers."""

import pickle

import numpy as np
import pytest
import scipy.linalg

import quflow as qf
from quflow.constraints import (
    CommutatorPoissonSolver,
    constraint_matrix,
    project_domain,
)


requires_gpu = pytest.mark.skipif(
    not qf.gpu.cuda_available(),
    reason="CUDA GPU with CuPy is not available",
)


def _random_skew_herm(N, seed=0, dtype=np.complex128):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    W = 0.5 * (A - A.conj().T)
    W -= np.trace(W) / N * np.eye(N)
    return W.astype(dtype)


def _random_general(N, seed=1, dtype=np.complex128):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    return A.astype(dtype)


def test_device_api_cpu_safe():
    info = qf.gpu.device_info()
    assert "in_colab" in info
    assert "cuda_available" in info
    assert info["active_device"] in ("cpu", "gpu")

    prev = qf.gpu.set_device("cpu")
    try:
        assert qf.gpu.get_device() == "cpu"
        assert qf.gpu.use_gpu() is False
        assert qf.gpu.use_gpu("cpu") is False
    finally:
        qf.gpu.set_device(prev)


@requires_gpu
@pytest.mark.parametrize("N", [16, 64, 128])
@pytest.mark.parametrize("skewherm", [True, False])
def test_solve_poisson_gpu_matches_cpu(N, skewherm):
    import cupy as cp

    W = _random_skew_herm(N, seed=N) if skewherm else _random_general(N, seed=N)
    prev = qf.laplacian.cpu.select_skewherm(skewherm)
    try:
        P_cpu = qf.solve_poisson(W).copy()
    finally:
        qf.laplacian.cpu.select_skewherm(prev)

    P_gpu_from_np = qf.gpu.solve_poisson_gpu(W, skewherm=skewherm)
    assert isinstance(P_gpu_from_np, np.ndarray)
    np.testing.assert_allclose(P_gpu_from_np, P_cpu, rtol=1e-12, atol=1e-12)

    P_gpu = qf.gpu.solve_poisson_gpu(cp.asarray(W), skewherm=skewherm)
    assert isinstance(P_gpu, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(P_gpu), P_cpu, rtol=1e-12, atol=1e-12)


@requires_gpu
def test_solve_poisson_gpu_batched_and_laplace():
    import cupy as cp

    N = 32
    B = 8
    batch = np.stack([_random_general(N, seed=10 + b) for b in range(B)], axis=0)

    prev = qf.laplacian.cpu.select_skewherm(False)
    try:
        P_cpu = np.stack([qf.solve_poisson(batch[b]).copy() for b in range(B)], axis=0)
    finally:
        qf.laplacian.cpu.select_skewherm(prev)

    P_gpu = cp.asnumpy(qf.gpu.solve_poisson_gpu(cp.asarray(batch), skewherm=False))
    np.testing.assert_allclose(P_gpu, P_cpu, rtol=1e-12, atol=1e-12)

    # Check laplace_gpu inverse property on trace-free matrices
    W_rec = cp.asnumpy(qf.gpu.laplace_gpu(cp.asarray(P_gpu)))
    for b in range(B):
        W_tf = batch[b] - np.trace(batch[b]) / N * np.eye(N)
        np.testing.assert_allclose(W_rec[b], W_tf, rtol=1e-11, atol=1e-11)


@requires_gpu
def test_conj_subtract_gpu():
    import cupy as cp

    A = _random_general(48, seed=7)
    A_gpu = cp.asarray(A)
    qf.gpu.conj_subtract_gpu(A_gpu)
    np.testing.assert_allclose(cp.asnumpy(A_gpu), A - A.conj().T, rtol=1e-14, atol=1e-14)


@requires_gpu
def test_auto_gpu_array_numpy_interop():
    import cupy as cp

    W = _random_skew_herm(32, seed=2)
    C = _random_skew_herm(32, seed=3)
    cache = {}
    W_wrap = qf.gpu.wrap_auto_gpu(cp.asarray(W), cache=cache)

    diff = W_wrap - C
    assert isinstance(diff, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(diff), W - C, rtol=1e-14, atol=1e-14)
    assert len(cache) == 1

    # Reverse subtraction via __array_ufunc__
    rdiff = C - W_wrap
    assert isinstance(rdiff, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(rdiff), C - W, rtol=1e-14, atol=1e-14)

    # In-place mutation of C must be detected and re-uploaded
    C[0, 0] += 5.0j
    diff2 = W_wrap - C
    np.testing.assert_allclose(cp.asnumpy(diff2), W - C, rtol=1e-14, atol=1e-14)


@requires_gpu
@pytest.mark.parametrize("mode", ["eigenvectors", "matrix"])
def test_commutator_poisson_solver_gpu_matches_cpu(mode):
    import cupy as cp

    N = 32
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    E = Q[:, :2]
    Fc = 1j * (1.0 * np.outer(E[:, 0], E[:, 0].conj()) + 2.0 * np.outer(E[:, 1], E[:, 1].conj()))

    if mode == "eigenvectors":
        solver_cpu = CommutatorPoissonSolver(eigenvectors=E, device="cpu")
        solver_gpu = CommutatorPoissonSolver(eigenvectors=E, device="gpu")
    else:
        solver_cpu = CommutatorPoissonSolver(Fc, 2, rng=0, device="cpu")
        solver_gpu = CommutatorPoissonSolver(Fc, 2, rng=0, device="gpu")

    for is_skew, W in [
        (True, _random_skew_herm(N, seed=11)),
        (False, _random_general(N, seed=12)),
    ]:
        prev_skew = qf.laplacian.cpu.select_skewherm(is_skew)
        try:
            P_cpu = solver_cpu.solve(W)
        finally:
            qf.laplacian.cpu.select_skewherm(prev_skew)

        P_gpu_from_np = solver_gpu.solve(W)
        P_gpu_from_cp = solver_gpu.solve(cp.asarray(W))

        assert isinstance(P_gpu_from_np, np.ndarray)
        assert isinstance(P_gpu_from_cp, cp.ndarray)
        np.testing.assert_allclose(P_gpu_from_np, P_cpu, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(cp.asnumpy(P_gpu_from_cp), P_cpu, rtol=1e-10, atol=1e-10)

        # Verify commutator constraint [Fc, P] == 0
        comm_err = np.linalg.norm(qf.geometry.bracket(Fc, P_gpu_from_np))
        assert comm_err < 1e-9

    # Pickling round-trip must produce a portable solver
    restored = pickle.loads(pickle.dumps(solver_gpu))
    W = _random_skew_herm(N, seed=13)
    np.testing.assert_allclose(restored.solve(W), solver_cpu.solve(W), rtol=1e-10, atol=1e-10)


@requires_gpu
def test_qf_solve_constrained_gpu_matches_cpu(tmp_path):
    N = 32
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    E = Q[:, :2]
    Fc = 1j * (1.0 * np.outer(E[:, 0], E[:, 0].conj()) + 2.0 * np.outer(E[:, 1], E[:, 1].conj()))
    W0 = _random_skew_herm(N, seed=5)
    circ = 0.2 * _random_skew_herm(N, seed=6)

    solver_cpu = CommutatorPoissonSolver(eigenvectors=E, device="cpu")
    solver_gpu = CommutatorPoissonSolver(eigenvectors=E, device="gpu")

    def ham_cpu(W):
        return solver_cpu.solve(W - circ)

    def ham_gpu(W):
        return solver_gpu.solve(W - circ)

    dt = 0.25 * qf.hbar(N)

    sim_cpu = qf.QuSimulation(
        str(tmp_path / "cpu.hdf5"),
        overwrite=True,
        state=W0.copy(),
        loggers={"energy": qf.physics.energy_euler, "enstrophy": qf.physics.enstrophy},
    )
    sim_gpu = qf.QuSimulation(
        str(tmp_path / "gpu.hdf5"),
        overwrite=True,
        state=W0.copy(),
        loggers={"energy": qf.physics.energy_euler, "enstrophy": qf.physics.enstrophy},
    )

    W_cpu = qf.solve(
        sim_cpu,
        dt=dt,
        steps=20,
        steps_out=5,
        hamiltonian=ham_cpu,
        progress_bar=False,
        device="cpu",
    )
    W_gpu = qf.solve(
        sim_gpu,
        dt=dt,
        steps=20,
        steps_out=5,
        hamiltonian=ham_gpu,
        progress_bar=False,
        device="gpu",
    )

    np.testing.assert_allclose(W_gpu, W_cpu, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(sim_gpu["energy"], sim_cpu["energy"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(sim_gpu["enstrophy"], sim_cpu["enstrophy"], rtol=1e-9, atol=1e-9)

    P_final = solver_gpu.solve(W_gpu - circ)
    assert np.linalg.norm(qf.geometry.bracket(Fc, P_final)) < 1e-9


@requires_gpu
def test_spectral_and_project_domain_gpu_matches_cpu():
    N = 128
    F = _random_skew_herm(N, seed=21)
    W = _random_skew_herm(N, seed=22)

    prev = qf.gpu.set_device("cpu")
    try:
        Fc_cpu, ev_cpu = constraint_matrix([F], [0.0])
        W_cpu = project_domain(W, [F], [0.0], prescribed_trace=1.5)
    finally:
        qf.gpu.set_device(prev)

    prev = qf.gpu.set_device("gpu")
    try:
        Fc_gpu, ev_gpu = constraint_matrix([F], [0.0])
        W_gpu = project_domain(W, [F], [0.0], prescribed_trace=1.5)
    finally:
        qf.gpu.set_device(prev)

    np.testing.assert_allclose(ev_gpu, ev_cpu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Fc_gpu, Fc_cpu, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(W_gpu, W_cpu, rtol=1e-11, atol=1e-11)
