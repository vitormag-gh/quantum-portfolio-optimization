"""S6 tests: all financial fixtures synthetic. Qiskit optional in this environment."""
from __future__ import annotations
import numpy as np
import pytest

from qpo.qubo_ising import IsingModel
from qpo.qaoa_simulation import make_problem
from qpo.qaoa_hardware import (
    clean_counts, count_summary, scrambled_cost_problem,
    qiskit_statevector_crosscheck, native_circuit_metrics, mock_sparse_backend,
)
from qpo.qaoa_simulation import to_qiskit_circuit


def sample_problem(n=3):
    h=np.array([.1,-.15,.22][:n])
    j=np.zeros((n,n))
    if n>=2:j[0,1]=j[1,0]=.03
    if n>=3:j[1,2]=j[2,1]=-.06
    return make_problem(IsingModel(.02,h,j,tuple(f'ETF{i}' for i in range(n))))


def test_s6_counts_bitorder_and_cash():
    p=sample_problem(2)
    # Qiskit '01' = index 1 = ticker-order '10', 50% cash for n=2.
    counts={'01':7,'00':3}
    r=count_summary(p,counts,[1], '00', [.4,.6], 1)
    assert r['shots']==10
    assert r['optimal_hits']==7
    assert r['measured_probability_exact_optimum']==.7
    assert r['measured_mean_cash_weight']==pytest.approx(.65)
    assert r['measured_mean_traded_notional']==pytest.approx(.35)
    assert 0 <= r['total_variation_from_ideal'] <= 1
    assert r['best_observed_ticker_bits'] in ('10','00')


def test_invalid_counts_rejected():
    for bad in ({'A1':4},{'1':4},{'001':4},{'01':-1},{'00':0}):
        with pytest.raises(ValueError):clean_counts(bad,2)


def test_scrambled_preserves_support_magnitudes_and_normalization():
    p=sample_problem(3)
    control=scrambled_cost_problem(p,seed=11)
    assert control.n==p.n
    assert np.isclose(control.scale,p.scale)
    assert np.allclose(np.abs(control.ising.fields),np.abs(p.ising.fields))
    assert np.allclose(np.abs(control.ising.couplings),np.abs(p.ising.couplings))
    assert np.array_equal(control.states_by_index,p.states_by_index)


def test_independent_qiskit_statevector_optional():
    pytest.importorskip('qiskit')
    for depth,angles in [(1,[.4,.8]),(2,[.4,-.3,.8,.5])]:
        p=sample_problem(3)
        out=qiskit_statevector_crosscheck(p,angles,depth)
        assert out['passed'] and out['max_probability_error'] < 1e-10


def test_sparse_mock_transpiler_optional():
    pytest.importorskip('qiskit')
    p=sample_problem(3)
    backend=mock_sparse_backend(3)
    qc=to_qiskit_circuit(p,[.5,.3],depth=1,measure=True)
    isa,info=native_circuit_metrics(qc,backend)
    assert info['native_two_qubit_gates'] >= 0
    assert info['transpiled_depth'] > 0
    assert isa.num_clbits == p.n
