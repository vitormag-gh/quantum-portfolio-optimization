"""S4 stochastic classical optimizer unit tests, synthetic portfolios only."""
import numpy as np
import pytest

from qpo.qubo_ising import QUBOModel, qubo_energies
from qpo.classical_optimizers import (
    exact_enumeration, one_flip_energy_delta, characteristic_flip_scale,
    simulated_annealing, random_search, wilson_interval,
)


def make_model(n=8):
    rng=np.random.default_rng(42)
    a=rng.normal(size=(n,n))
    q=(a.T@a)*.00015/n + np.diag(rng.normal(0,.002,n))
    return QUBOModel(q, .001, tuple(f'E{i}' for i in range(n)))


@pytest.mark.parametrize('n',[2,8,10,12])
def test_exact_matches_all_direct_energies(n):
    model=make_model(n)
    sol=exact_enumeration(model)
    assert sol.number_states == 2**n
    states=np.array([[int(c) for c in format(i,f'0{n}b')] for i in range(2**n)],dtype=np.int8)
    costs=qubo_energies(model,states)
    assert sol.best_energy==pytest.approx(float(costs.min()),abs=1e-12)
    assert sol.worst_energy==pytest.approx(float(costs.max()),abs=1e-12)
    assert set(sol.optimum_bitstrings)==set(''.join(map(str,s)) for s,c in zip(states,costs) if abs(c-costs.min())<=1e-12)


def test_flip_delta_matches_full_qbo_and_previous_cost():
    model=make_model(8)
    rng=np.random.default_rng(23)
    for _ in range(50):
        x=rng.integers(0,2,8,dtype=np.int8)
        for bit in range(8):
            changed=x.copy();changed[bit]=1-changed[bit]
            delta=qubo_energies(model,changed)[0]-qubo_energies(model,x)[0]
            assert one_flip_energy_delta(model,x,bit)==pytest.approx(delta,abs=1e-12)


def test_stochastic_reproducibility_and_nonincrease_best_trace():
    model=make_model(8)
    for solver in (simulated_annealing,random_search):
        a=solver(model,evaluations=96,seed=12345)
        b=solver(model,evaluations=96,seed=12345)
        assert a.best_bits==b.best_bits
        assert a.best_energy==pytest.approx(b.best_energy)
        assert np.allclose(a.best_energy_trace,b.best_energy_trace)
        assert np.all(np.diff(a.best_energy_trace)<=1e-12)
        assert len(a.best_energy_trace)==96
        assert a.best_energy==pytest.approx(qubo_energies(model,np.asarray([int(d) for d in a.best_bits]))[0])
        assert a.evaluations==96


def test_search_respects_budget_one_and_all_cash():
    q=np.diag([.002,.003,.004])
    model=QUBOModel(q, .0,('A','B','C'))
    assert exact_enumeration(model).optimum_bitstrings==('000',)
    assert random_search(model,evaluations=1,seed=3).evaluations==1
    assert simulated_annealing(model,evaluations=1,seed=3,start_bits=[0,0,0]).best_bits=='000'


def test_complete_degeneracy_includes_all_states():
    model=QUBOModel(np.zeros((3,3)),.002,('A','B','C'))
    result=exact_enumeration(model)
    assert result.n_optima==8
    assert result.span==0
    assert characteristic_flip_scale(model)==1


def test_wilson_interval_and_invalid_inputs():
    lo,hi=wilson_interval(5,20)
    assert 0 < lo < .25 < hi < 1
    assert wilson_interval(0,10)[0]==0
    with pytest.raises(ValueError):
        wilson_interval(11,10)
    with pytest.raises(ValueError):
        simulated_annealing(make_model(),evaluations=0)
    with pytest.raises(ValueError):
        random_search(make_model(),evaluations=0)
    with pytest.raises(ValueError):
        simulated_annealing(make_model(),end_temperature_ratio=2.)
