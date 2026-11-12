"""Ideal QAOA statevector mathematical tests (synthetic inputs only)."""
from __future__ import annotations
import numpy as np
import pytest
from scipy.linalg import expm

from qpo.qubo_ising import IsingModel, ising_energies
from qpo.qaoa_simulation import (
    make_problem,ideal_statevector,ideal_probabilities,expected_cost,
    index_from_ticker_bits,ticker_bits_from_index,initial_angles,
    optimize_cobyla,sample_ideal_counts,
)


def small_problem(n=3):
    h=np.linspace(-.002,.001,n)
    j=np.zeros((n,n));j[0,1]=j[1,0]=0.0003
    if n>2:j[1,2]=j[2,1]=-.0002
    return make_problem(IsingModel(.003,h,j,tuple(f'E{i}' for i in range(n))))


def test_qiskit_little_endian_conversion_and_energy():
    p=small_problem(3)
    assert ticker_bits_from_index(1,3)=='100'
    assert ticker_bits_from_index(4,3)=='001'
    assert index_from_ticker_bits('101')==5
    with pytest.raises(ValueError):index_from_ticker_bits('ab')
    assert np.allclose(p.energies,ising_energies(p.ising,p.states_by_index),atol=1e-15)


def test_zero_phase_or_zero_mixer_leaves_uniform_distribution():
    p=small_problem()
    uniform=np.full(1<<p.n,1/(1<<p.n))
    assert np.allclose(ideal_probabilities(p,[0,.7],depth=1),uniform,atol=1e-15)
    assert np.allclose(ideal_probabilities(p,[1.8,0.],depth=1),uniform,atol=1e-15)
    assert np.isclose(expected_cost(p,[0.,1.],depth=1),p.energies.mean(),atol=1e-15)


def test_statevector_agrees_with_independent_full_matrix_exponential():
    # Test sign, ordering and layer order against independent dense-matrix algebra.
    p=small_problem(2)
    g,b=.91,.36
    x=np.array([[0,1],[1,0]],dtype=complex)
    identity=np.eye(2,dtype=complex)
    mixer=np.kron(x,identity)+np.kron(identity,x)
    uc=np.diag(np.exp(-1j*g*(p.energies-p.ising.offset)/p.scale))
    expected=expm(-1j*b*mixer)@uc@np.full(4,.5,dtype=complex)
    got=ideal_statevector(p,[g,b],depth=1)
    assert np.allclose(got,expected,atol=1e-13)
    # Nontrivial p=2 repeats the operators in the proper order.
    g2,b2=-.43,.8
    exp2=expm(-1j*b2*mixer)@np.diag(np.exp(-1j*g2*(p.energies-p.ising.offset)/p.scale))@expected
    got2=ideal_statevector(p,[g,g2,b,b2],depth=2)
    assert np.allclose(got2,exp2,atol=1e-13)


def test_norm_probs_shots_and_optimizer_reproducible():
    p=small_problem(3)
    a=initial_angles(1,4,0)
    assert np.isclose(np.linalg.norm(ideal_statevector(p,a,depth=1)),1.)
    run1=optimize_cobyla(p,depth=1,budget=32,seed=12,restart=0)
    run2=optimize_cobyla(p,depth=1,budget=32,seed=12,restart=0)
    assert run1.function_evaluations<=32
    assert np.allclose(run1.angles,run2.angles)
    assert np.isclose(run1.expected_objective,run2.expected_objective)
    assert run1.expected_objective<=expected_cost(p,a,depth=1)+1e-10
    assert np.all(np.diff(run1.trace_best_so_far)<=1e-12)
    counts1=sample_ideal_counts(p,run1.angles,depth=1,shots=400,seed=18)
    counts2=sample_ideal_counts(p,run1.angles,depth=1,shots=400,seed=18)
    assert counts1.sum()==400
    assert np.array_equal(counts1,counts2)


def test_circuit_builder_optional_qiskit_statevector():
    pytest.importorskip('qiskit')
    from qiskit.quantum_info import Statevector
    from qpo.qaoa_simulation import to_qiskit_circuit
    p=small_problem(3)
    for depth,angles in [(1,[.3,.7]),(2,[.3,-.8,.7,.23])]:
        qc=to_qiskit_circuit(p,angles,depth=depth)
        actual=Statevector.from_instruction(qc).probabilities()
        assert np.allclose(actual,ideal_probabilities(p,angles,depth=depth),atol=1e-12)
