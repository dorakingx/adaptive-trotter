"""Validity tests: exactness, unitarity, convergence orders, limits, conservation laws, ordering."""

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector
from scipy.linalg import expm

from adaptive_trotter import circuits as C
from adaptive_trotter import freefermion as ff
from adaptive_trotter import statevector as sv
from adaptive_trotter.schedule import (SUZUKI_MID, count_layers, floquet_schedule, mirror_schedule,
                                       trotter_schedule)

N, J, H, T = 5, 1.0, 0.8, 1.1


def test_hamiltonian_matches_qiskit_operator():
    assert np.allclose(C.tfim_hamiltonian(N, J, H, 0.3).to_matrix(), sv.hamiltonian_matrix(N, J, H, 0.3))


def test_exact_state_matches_matrix_exponential():
    psi0 = sv.initial_state(N, "neel")
    ref = expm(-1j * C.tfim_hamiltonian(N, J, H).to_matrix() * T) @ psi0
    assert np.allclose(sv.exact_state(psi0, N, J, H, T), ref, atol=1e-10)


def test_krylov_path_matches_dense_path(monkeypatch):
    psi0 = sv.initial_state(8, "up")
    dense = sv.exact_state(psi0, 8, J, H, T)
    monkeypatch.setattr(sv, "DENSE_MAX_QUBITS", 0)
    assert np.allclose(sv.exact_state(psi0, 8, J, H, T), dense, atol=1e-9)


@pytest.mark.parametrize("order", [1, 2, 4])
def test_time_zero_is_identity_and_unitarity(order):
    assert trotter_schedule(order, 0.0, 3) == []
    U = sv.schedule_unitary(4, trotter_schedule(order, T, 3), J, H)
    assert np.allclose(U.conj().T @ U, np.eye(16), atol=1e-12)
    assert np.allclose(sv.schedule_unitary(4, [], J, H), np.eye(16))


@pytest.mark.parametrize("order", [1, 2, 4])
@pytest.mark.parametrize("init", ["up", "neel", "plus"])
def test_qiskit_circuit_matches_numpy_engine(order, init):
    psi = sv.apply_schedule(sv.initial_state(N, init), N, trotter_schedule(order, T, 3), J, H, 0.2)
    qc = C.trotter_circuit(N, J, H, T, 3, order, init, hz=0.2)
    assert np.allclose(Statevector(qc).data, psi, atol=1e-12)


@pytest.mark.parametrize("order,expected", [(1, 1), (2, 2), (4, 4)])
def test_trotter_convergence_order(order, expected):
    """Operator-norm error of the product formula scales as r^-p."""
    n = 4
    Uex = sv.exact_unitary(n, J, H, T)
    errs = [np.linalg.norm(sv.schedule_unitary(n, trotter_schedule(order, T, r), J, H) - Uex, 2) for r in (8, 16, 32)]
    slopes = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.allclose(slopes, expected, atol=0.15)


def test_merged_schedule_equals_unmerged_and_layer_counts():
    for order, layers in ((1, 6), (2, 7), (4, 31)):
        a = sv.schedule_unitary(4, trotter_schedule(order, T, 6, merge=True), J, H)
        b = sv.schedule_unitary(4, trotter_schedule(order, T, 6, merge=False), J, H)
        assert np.allclose(a, b, atol=1e-12)
        assert count_layers(trotter_schedule(order, T, 6))["zz_layers"] == layers
        assert C.analytic_cz_count(4, order, 6) == C.two_qubit_gate_count(C.compile_native(C.trotter_circuit(4, J, H, T, 6, order)))
    assert SUZUKI_MID < 0 and count_layers(trotter_schedule(4, T, 2))["negative_layers"] > 0


def test_analytic_limits():
    psi0 = sv.initial_state(N, "up")
    # h = 0: |0..0> is an eigenstate, magnetisation stays 1 (exact and every Trotter order)
    assert np.isclose(sv.local_expectations(sv.exact_state(psi0, N, J, 0.0, T), N)["Mz"], 1.0)
    assert np.isclose(sv.local_expectations(sv.apply_schedule(psi0, N, trotter_schedule(1, T, 2), J, 0.0), N)["Mz"], 1.0)
    # J = 0: free precession, <Z_i>(t) = cos(2 h t); Trotterization is exact (single commuting term)
    for psi in (sv.exact_state(psi0, N, 0.0, H, T), sv.apply_schedule(psi0, N, trotter_schedule(1, T, 1), 0.0, H)):
        assert np.allclose(sv.local_expectations(psi, N)["Z"], np.cos(2 * H * T), atol=1e-12)


def test_conservation_laws():
    n = 6
    # parity P = prod X_i commutes with H and with every layer: <P> = 1 for |+..+> at all times
    psi = sv.apply_schedule(sv.initial_state(n, "plus"), n, trotter_schedule(2, T, 4), J, H)
    P = np.prod(sv.z_signs(n).astype(float), axis=0)       # in the X basis after Hadamards
    had = Statevector(psi).evolve(Operator.from_label("H" * n)).data
    assert np.isclose(np.sum(np.abs(had) ** 2 * P), 1.0, atol=1e-10)
    # energy is conserved by the exact evolution and approximately (improving with r) by Trotter
    psi0 = sv.initial_state(n, "up")
    e0 = sv.energy(psi0, n, J, H)
    assert np.isclose(sv.energy(sv.exact_state(psi0, n, J, H, T), n, J, H), e0, atol=1e-10)
    de = [abs(sv.energy(sv.apply_schedule(psi0, n, trotter_schedule(2, T, r), J, H), n, J, H) - e0) for r in (4, 8)]
    assert de[1] < de[0] / 3


def test_qubit_ordering_neel_and_observables():
    n = 4
    psi = sv.initial_state(n, "neel")                # qubit 0 up, qubit 1 down, ...
    e = sv.local_expectations(psi, n)
    assert np.allclose(e["Z"], [1, -1, 1, -1]) and np.allclose(e["ZZ"], -1)
    st = Statevector(C.schedule_circuit(n, [], J, H, init="neel"))
    for q in range(n):
        assert np.isclose(st.expectation_value(C.pauli_term(n, {q: "Z"})).real, e["Z"][q])
    # X expectation ordering
    psi = sv.apply_schedule(sv.initial_state(n, "up"), n, [("x", 0.3), ("zz", 0.4), ("x", 0.2)], J, H, 0.5)
    e = sv.local_expectations(psi, n)
    for q in range(n):
        assert np.isclose(Statevector(psi).expectation_value(C.pauli_term(n, {q: "X"})).real, e["X"][q])
    assert np.isclose(Statevector(psi).expectation_value(C.magnetization_op(n, "Z")).real, e["Mz"])


def test_floquet_operator_definition():
    """U_F = exp(-i H_ZZ tau_z) exp(-i H_X tau_x) exactly (no Trotter error by definition)."""
    n, tz, tx = 4, 0.7, 0.4
    Hzz = C.tfim_hamiltonian(n, J, 0.0).to_matrix()
    Hx = C.tfim_hamiltonian(n, 0.0, H).to_matrix()
    UF = expm(-1j * Hzz * tz) @ expm(-1j * Hx * tx)
    assert np.allclose(sv.schedule_unitary(n, floquet_schedule(tz, tx, 1), J, H), UF, atol=1e-12)
    qc = C.kicked_ising_circuit(n, J, H, tz, tx, 3, init="up")
    assert np.allclose(Statevector(qc).data, np.linalg.matrix_power(UF, 3) @ sv.initial_state(n, "up"), atol=1e-12)


def test_first_order_trotter_step_equals_floquet_period():
    assert trotter_schedule(1, 0.9, 3) == floquet_schedule(0.3, 0.3, 3)


def test_lt1_equals_st2_for_z_basis_states_and_z_observables():
    """For Z-product initial states and Z-diagonal observables LT1 and ST2 coincide exactly."""
    for init in ("up", "neel"):
        a = sv.local_expectations(sv.apply_schedule(sv.initial_state(N, init), N, trotter_schedule(1, T, 3), J, H), N)
        b = sv.local_expectations(sv.apply_schedule(sv.initial_state(N, init), N, trotter_schedule(2, T, 3), J, H), N)
        assert np.allclose(a["Z"], b["Z"], atol=1e-12) and np.allclose(a["ZZ"], b["ZZ"], atol=1e-12)
        assert not np.allclose(a["X"], b["X"], atol=1e-4)


def test_mirror_schedule_is_identity():
    sch = mirror_schedule(trotter_schedule(4, T, 2))
    assert np.allclose(sv.schedule_unitary(4, sch, J, H), np.eye(16), atol=1e-12)


@pytest.mark.parametrize("init", ["up", "neel", "01101"])
def test_free_fermion_solver_matches_statevector(init):
    sch = trotter_schedule(4, T, 2)
    e = sv.local_expectations(sv.apply_schedule(sv.initial_state(N, init), N, sch, J, H), N)
    f = ff.schedule_expectations(N, sch, J, H, init)
    assert np.allclose(e["X"], f["X"], atol=1e-12) and np.allclose(e["ZZ"], f["ZZ"], atol=1e-12)
    e = sv.local_expectations(sv.exact_state(sv.initial_state(N, init), N, J, H, T), N)
    f = ff.exact_expectations(N, J, H, T, init)
    assert np.allclose(e["X"], f["X"], atol=1e-10) and np.allclose(e["ZZ"], f["ZZ"], atol=1e-10)
    tr = ff.floquet_trajectory(N, J, H, 0.6, 0.3, 4, init)
    psi = sv.apply_schedule(sv.initial_state(N, init), N, floquet_schedule(0.6, 0.3, 4), J, H)
    assert np.allclose(tr["X"][-1], sv.local_expectations(psi, N)["X"], atol=1e-12)


def test_entropy_and_fidelity():
    n = 4
    assert np.isclose(sv.half_chain_entropy(sv.initial_state(n, "up"), n), 0.0)
    ghz = np.zeros(2**n, dtype=complex)
    ghz[0] = ghz[-1] = 2**-0.5
    assert np.isclose(sv.half_chain_entropy(ghz, n), 1.0)
    assert np.isclose(sv.fidelity(ghz, ghz), 1.0)
